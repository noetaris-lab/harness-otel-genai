import type { Attributes, Context, Histogram, Meter, Span } from '@opentelemetry/api'
import { SpanKind, SpanStatusCode } from '@opentelemetry/api'
import type { StepContext } from '@noetaris/harness'
import type { LLMResponse } from '@noetaris/harness-types'
import type { LineageInfo, OtelExtension, OtelExtensionHooks } from '@noetaris/harness-otel'
import { json, limit, toInputMessages, toOutputMessages, toSystemInstructions, toToolDefinitions } from './content.js'
import { PACKAGE_VERSION } from './version.js'

/** Options for {@link genai}. Content is never captured by default: it may be large or sensitive. */
export interface GenAIOptions {
  /** Record `gen_ai.input.messages` and `gen_ai.tool.definitions` on chat spans. Default: `false`. */
  captureInputs?: boolean
  /** Record `gen_ai.output.messages` on chat spans. Default: `false`. */
  captureOutputs?: boolean
  /** Record `gen_ai.tool.call.arguments` / `.result` on tool spans. Default: `false`. */
  captureToolIO?: boolean
  /**
   * Longest captured string, in characters; longer strings keep this many characters plus `…`,
   * and an image over it keeps only its part. Default: `8192`.
   */
  maxContentLength?: number
}

// Bucket boundaries from the GenAI semantic conventions (gen-ai-metrics.md, gen-ai-token-metrics.md).
const OPERATION_SECONDS = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92]
const AGENT_SECONDS = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 51.2, 102.4, 204.8, 409.6]
const CALL_COUNTS = [1, 2, 4, 8, 16, 32, 64, 128]
const TOKEN_COUNTS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]

const FINISH_REASONS: Record<string, string> = { end: 'stop', tool_use: 'tool_call', max_tokens: 'length', refusal: 'content_filter' }

function createInstruments(meter: Meter) {
  const histogram = (name: string, unit: string, buckets: number[]): Histogram =>
    meter.createHistogram(name, { unit, advice: { explicitBucketBoundaries: buckets } })
  return {
    operationDuration: histogram('gen_ai.client.operation.duration', 's', OPERATION_SECONDS),
    usageInput: meter.createCounter('gen_ai.client.inference.usage.input_tokens', { unit: '{token}' }),
    usageOutput: meter.createCounter('gen_ai.client.inference.usage.output_tokens', { unit: '{token}' }),
    usageCacheRead: meter.createCounter('gen_ai.client.inference.usage.cache_read.input_tokens', { unit: '{token}' }),
    usageCacheWrite: meter.createCounter('gen_ai.client.inference.usage.cache_write.input_tokens', { unit: '{token}' }),
    usageReasoning: meter.createCounter('gen_ai.client.inference.usage.reasoning.output_tokens', { unit: '{token}' }),
    operationInput: histogram('gen_ai.client.inference.operation.input_tokens', '{token}', TOKEN_COUNTS),
    operationOutput: histogram('gen_ai.client.inference.operation.output_tokens', '{token}', TOKEN_COUNTS),
    agentDuration: histogram('gen_ai.invoke_agent.duration', 's', AGENT_SECONDS),
    toolDuration: histogram('gen_ai.execute_tool.duration', 's', OPERATION_SECONDS),
    inferenceCalls: histogram('gen_ai.invoke_agent.inference_calls', '{inference_call}', CALL_COUNTS),
    toolCalls: histogram('gen_ai.invoke_agent.tool_calls', '{tool_call}', CALL_COUNTS),
  }
}

/** An open chat or tool span, with the attributes its duration metric is recorded with. */
interface Open { span: Span; startedAt: number; attributes: Attributes }

interface State {
  lineage: LineageInfo
  chats: Map<string, Open>
  tools: Map<string, Open>
  /** `llm.request` events in this lineage, plus those rolled up from its branches. */
  inferenceCalls: number
  /** `tool.call` events in this lineage, plus those rolled up from its branches. */
  toolCalls: number
}

type Payload = Record<string, unknown>

const isString = (v: unknown): v is string => typeof v === 'string'
const isNumber = (v: unknown): v is number => typeof v === 'number'
const isFiniteNumber = (v: unknown): v is number => Number.isFinite(v)
const seconds = (startedAt: number): number => (Date.now() - startedAt) / 1000

/** The attributes a chat span starts with, and its duration and token metrics carry. */
const chatAttributes = (providerName: string, modelId: string): Attributes =>
  ({ 'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': providerName, 'gen_ai.request.model': modelId })

/**
 * The general `error.type` value: a `DOMException`'s name (`AbortError` for a cancelled call,
 * `TimeoutError` for `AbortSignal.timeout()`), else the class name of an `Error`, else `_OTHER`.
 */
function errorType(error: unknown): string {
  if (error instanceof DOMException) return error.name !== '' ? error.name : '_OTHER'
  return error instanceof Error && error.constructor.name !== '' ? error.constructor.name : '_OTHER'
}

function markError(span: Span, error: unknown): void {
  span.setStatus({ code: SpanStatusCode.ERROR, message: String(error) })
  span.setAttribute('error.type', errorType(error))
}

/**
 * The cache-write split by TTL as `[label, count]` pairs, or `undefined` when it can't be trusted:
 * it must be a plain object with at least one entry, non-empty labels and finite counts >= 0
 * that add up to `cacheWrite`. A split that contradicts the total is never recorded.
 */
function ttlSplit(cacheWrite: number, raw: unknown): Array<[string, number]> | undefined {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return undefined
  const entries = Object.entries(raw)
  if (entries.length === 0) return undefined
  let sum = 0
  for (const [label, count] of entries) {
    if (label === '' || !isFiniteNumber(count) || count < 0) return undefined
    sum += count
  }
  return sum === cacheWrite ? entries as Array<[string, number]> : undefined // as: every count checked above
}

/** Set `key` to the JSON of `value`, unless it cannot be serialized. */
function setJson(span: Span, key: string, value: unknown): void {
  const text = json(value)
  if (text !== undefined) span.setAttribute(key, text)
}

/**
 * An {@link OtelExtension} that records LLM calls and tool calls following the OpenTelemetry GenAI
 * semantic conventions: an `invoke_agent` root, `chat` and `execute_tool` spans, and the GenAI
 * client, agent and tool metrics. Pass it to `createOtelObserver({ extensions: [genai()] })`.
 */
export function genai(options?: GenAIOptions): OtelExtension {
  const max = options?.maxContentLength ?? 8192

  return ({ tracer, meterProvider }) => {
    const metrics = meterProvider === undefined
      ? undefined
      : createInstruments(meterProvider.getMeter('@noetaris/harness-otel-genai', PACKAGE_VERSION))

    function onRequest(ctx: StepContext, p: Payload, state: State, parent: Context): void {
      const { callId, modelId, providerName } = p
      if (!isString(callId) || !isString(modelId) || !isString(providerName)) return
      state.inferenceCalls++
      state.chats.get(callId)?.span.end()
      const attributes = chatAttributes(providerName, modelId)
      const span = tracer.startSpan(`chat ${modelId}`, {
        kind: SpanKind.CLIENT,
        attributes: { ...attributes, 'gen_ai.conversation.id': ctx.sessionId },
      }, parent)
      if (options?.captureInputs === true) {
        if (Array.isArray(p['messages'])) setJson(span, 'gen_ai.input.messages', toInputMessages(p['messages'], max))
        if (Array.isArray(p['tools'])) setJson(span, 'gen_ai.tool.definitions', toToolDefinitions(p['tools'], max))
        const system = p['system']
        if (isString(system) || Array.isArray(system)) setJson(span, 'gen_ai.system_instructions', toSystemInstructions(system, max))
      }
      state.chats.set(callId, { span, startedAt: Date.now(), attributes })
    }

    function onResponse(p: Payload, state: State): void {
      const { callId, modelId, providerName, stopReason, tokens } = p
      if (!isString(callId) || !isString(modelId) || !isString(providerName)) return
      // as: optional chaining reads nothing from a missing or non-object tokens value
      const input = (tokens as Payload | undefined)?.['input']
      const output = (tokens as Payload | undefined)?.['output'] // as: see input
      // Part of the output count; absent when the adapter cannot know it.
      const reasoning = (tokens as Payload | undefined)?.['reasoning'] // as: see input
      // Parts of the input count; absent when the adapter cannot know them.
      const cacheRead = (tokens as Payload | undefined)?.['cacheRead'] // as: see input
      const cacheWrite = (tokens as Payload | undefined)?.['cacheWrite'] // as: see input
      // Parts of cacheWrite by cache TTL, when the adapter reports a split that adds up.
      const byTtl = isNumber(cacheWrite) ? ttlSplit(cacheWrite, (tokens as Payload | undefined)?.['cacheWriteByTtl']) : undefined // as: see input
      const base = chatAttributes(providerName, modelId)
      if (metrics !== undefined && isNumber(input) && isNumber(output)) {
        const usage = { ...base, 'gen_ai.token.modality': 'unknown' }
        metrics.usageInput.add(input, usage)
        metrics.usageOutput.add(output, usage)
        if (isNumber(cacheRead)) metrics.usageCacheRead.add(cacheRead, usage)
        if (byTtl !== undefined) {
          for (const [ttl, count] of byTtl) metrics.usageCacheWrite.add(count, { ...usage, 'harness.cache.ttl': ttl })
        } else if (isNumber(cacheWrite)) {
          metrics.usageCacheWrite.add(cacheWrite, usage)
        }
        // The spec allows only positive counts here, and no modality.
        if (isNumber(reasoning) && reasoning > 0) metrics.usageReasoning.add(reasoning, base)
        metrics.operationInput.record(input, base)
        metrics.operationOutput.record(output, base)
      }
      const chat = state.chats.get(callId)
      if (chat === undefined) return
      state.chats.delete(callId)
      if (isNumber(input) && isNumber(output)) {
        chat.span.setAttribute('gen_ai.usage.input_tokens', input)
        chat.span.setAttribute('gen_ai.usage.output_tokens', output)
        if (isNumber(reasoning)) chat.span.setAttribute('gen_ai.usage.reasoning.output_tokens', reasoning)
        if (isNumber(cacheRead)) chat.span.setAttribute('gen_ai.usage.cache_read.input_tokens', cacheRead)
        if (isNumber(cacheWrite)) chat.span.setAttribute('gen_ai.usage.cache_write.input_tokens', cacheWrite)
        for (const [ttl, count] of byTtl ?? []) chat.span.setAttribute(`harness.usage.cache_write.${ttl}.input_tokens`, count)
      }
      const finish = isString(stopReason) ? FINISH_REASONS[stopReason] : undefined
      if (finish !== undefined) chat.span.setAttribute('gen_ai.response.finish_reasons', [finish])
      if (options?.captureOutputs === true && p['output'] !== undefined) {
        // as: the adapters' normalized response (LLMUsageEvent.output)
        setJson(chat.span, 'gen_ai.output.messages', toOutputMessages(p['output'] as LLMResponse, max))
      }
      chat.span.end()
      metrics?.operationDuration.record(seconds(chat.startedAt), chat.attributes)
    }

    function onError(p: Payload, state: State): void {
      const { callId } = p
      if (!isString(callId)) return
      const chat = state.chats.get(callId)
      if (chat === undefined) return
      state.chats.delete(callId)
      markError(chat.span, p['error'])
      chat.span.end()
      metrics?.operationDuration.record(seconds(chat.startedAt), { ...chat.attributes, 'error.type': errorType(p['error']) })
    }

    function onToolCall(ctx: StepContext, p: Payload, state: State, parent: Context): void {
      const { toolName, toolCallId } = p
      if (!isString(toolName) || !isString(toolCallId)) return
      state.toolCalls++
      state.tools.get(toolCallId)?.span.end()
      const span = tracer.startSpan(`execute_tool ${toolName}`, {
        kind: SpanKind.INTERNAL,
        attributes: {
          'gen_ai.operation.name': 'execute_tool',
          'gen_ai.tool.name': toolName,
          'gen_ai.agent.name': ctx.agentId,
          'gen_ai.tool.call.id': toolCallId,
          'gen_ai.conversation.id': ctx.sessionId,
        },
      }, parent)
      if (options?.captureToolIO === true && p['input'] !== undefined) setJson(span, 'gen_ai.tool.call.arguments', limit(p['input'], max))
      state.tools.set(toolCallId, {
        span,
        startedAt: Date.now(),
        attributes: { 'gen_ai.tool.name': toolName, 'gen_ai.agent.name': ctx.agentId },
      })
    }

    function onToolResult(p: Payload, state: State): void {
      const { toolCallId } = p
      if (!isString(toolCallId)) return
      const tool = state.tools.get(toolCallId)
      if (tool === undefined) return
      state.tools.delete(toolCallId)
      const failed = p['error'] !== undefined
      if (failed) markError(tool.span, p['error'])
      else if (options?.captureToolIO === true && p['result'] !== undefined) setJson(tool.span, 'gen_ai.tool.call.result', limit(p['result'], max))
      tool.span.end()
      metrics?.toolDuration.record(seconds(tool.startedAt), failed ? { ...tool.attributes, 'error.type': errorType(p['error']) } : tool.attributes)
    }

    const hooks: OtelExtensionHooks<State> = {
      name: 'genai',
      claims: ['llm.request', 'llm.response', 'llm.error', 'tool.call', 'tool.result'],

      decorateRun(ctx) {
        return {
          name: `invoke_agent ${ctx.agentId}`,
          attributes: { 'gen_ai.operation.name': 'invoke_agent', 'gen_ai.agent.name': ctx.agentId, 'gen_ai.conversation.id': ctx.sessionId },
        }
      },

      createState(lineage) {
        return { lineage, chats: new Map(), tools: new Map(), inferenceCalls: 0, toolCalls: 0 }
      },

      onEvent({ ctx, type, payload, state, parent }) {
        if (typeof payload !== 'object' || payload === null) return
        const p = payload as Payload // as: an object, checked above; each field is checked before use
        if (type === 'llm.request') onRequest(ctx, p, state, parent)
        else if (type === 'llm.response') onResponse(p, state)
        else if (type === 'llm.error') onError(p, state)
        else if (type === 'tool.call') onToolCall(ctx, p, state, parent)
        else if (type === 'tool.result') onToolResult(p, state)
      },

      scopeSpan(scope, state) {
        if (scope.kind !== 'event') return undefined
        // as: optional chaining reads nothing from a missing or non-object payload
        const id = (key: string): unknown => (scope.payload as Payload | null | undefined)?.[key]
        if (scope.type === 'llm.request') {
          const callId = id('callId')
          return isString(callId) ? state.chats.get(callId)?.span : undefined
        }
        if (scope.type === 'tool.call') {
          const toolCallId = id('toolCallId')
          return isString(toolCallId) ? state.tools.get(toolCallId)?.span : undefined
        }
        return undefined
      },

      onRunEnd(e) {
        // A call that never reported back still ends with its lineage.
        for (const open of [...e.state.chats.values(), ...e.state.tools.values()]) open.span.end()
        e.state.chats.clear()
        e.state.tools.clear()
        if (e.parent !== undefined) {
          e.parent.inferenceCalls += e.state.inferenceCalls
          e.parent.toolCalls += e.state.toolCalls
          return
        }
        if (metrics === undefined || e.lineage.branchPath !== undefined || e.signal === '$abandoned') return
        const agent: Attributes = { 'gen_ai.agent.name': e.lineage.agentId }
        metrics.agentDuration.record(e.durationMs / 1000, 'error' in e ? { ...agent, 'error.type': errorType(e.error) } : agent)
        metrics.inferenceCalls.record(e.state.inferenceCalls, agent)
        metrics.toolCalls.record(e.state.toolCalls, agent)
      },
    }
    return hooks
  }
}
