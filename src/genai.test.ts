import { describe, it, expect, vi, afterEach } from 'vitest'
import { type Span, type Tracer, type Context, type MeterProvider, type Attributes, SpanKind, SpanStatusCode, ROOT_CONTEXT, trace } from '@opentelemetry/api'
import { createOtelObserver } from '@noetaris/harness-otel'
import type { Observer, WrapScope } from '@noetaris/harness'
import type { Message, Tool, LLMResponse } from '@noetaris/harness-types'
import { genai, type GenAIOptions } from './genai.js'
import { json, toInputMessages, toOutputMessages, toToolDefinitions } from './content.js'
import { PACKAGE_VERSION } from './version.js'

// ---- Mock tracer and meter ----

function makeMockSpan(): Span {
  return {
    end: vi.fn(),
    setStatus: vi.fn(),
    addEvent: vi.fn(),
    setAttribute: vi.fn(),
    setAttributes: vi.fn(),
    recordException: vi.fn(),
    updateName: vi.fn(),
    isRecording: vi.fn().mockReturnValue(true),
    spanContext: vi.fn().mockReturnValue({}),
  } as unknown as Span // as: partial stub — only the methods under test are implemented
}

function makeRecordingTracer() {
  const startSpan = vi.fn((_name: string, _options?: unknown, _ctx?: Context) => makeMockSpan())
  const tracer = { startSpan } as unknown as Tracer // as: partial stub — only startSpan is needed
  const calls = (name: string) => startSpan.mock.calls.map((c, i) => ({ c, i })).filter(({ c }) => c[0] === name)
  const spanNamed = (name: string, nth = 0): Span => startSpan.mock.results[calls(name)[nth]!.i]!.value as Span
  const startOf = (name: string, nth = 0) => {
    const [, options, ctx] = calls(name)[nth]!.c
    return { options: options as { kind?: SpanKind; attributes?: Attributes }, parent: ctx === undefined ? undefined : trace.getSpan(ctx) }
  }
  return { tracer, startSpan, spanNamed, startOf }
}

interface Instrument { kind: 'histogram' | 'counter'; name: string; options: unknown; record: ReturnType<typeof vi.fn>; add: ReturnType<typeof vi.fn> }

function makeMeterProvider() {
  const instruments = new Map<string, Instrument>()
  const make = (kind: Instrument['kind']) => vi.fn((name: string, options?: unknown) => {
    const instrument: Instrument = { kind, name, options, record: vi.fn(), add: vi.fn() }
    instruments.set(name, instrument)
    return instrument
  })
  const meter = { createHistogram: make('histogram'), createCounter: make('counter') }
  const getMeter = vi.fn().mockReturnValue(meter)
  const get = (name: string): Instrument => instruments.get(name)!
  return { meterProvider: { getMeter } as unknown as MeterProvider, getMeter, meter, instruments, get } // as: partial stub
}

// ---- Contexts ----

function runCtx(o: { agentId?: string; runId?: string; branchPath?: readonly string[] } = {}) {
  return { agentId: o.agentId ?? 'agent-1', sessionId: 'sess-1', runId: o.runId ?? 'run-1', ...(o.branchPath !== undefined ? { branchPath: o.branchPath } : {}) }
}

function stepCtx(o: { agentId?: string; runId?: string; branchPath?: readonly string[]; stepName?: string } = {}) {
  return { agentId: o.agentId ?? 'agent-1', sessionId: 'sess-1', runId: o.runId ?? 'run-1', stepName: o.stepName ?? 'step-1', ...(o.branchPath !== undefined ? { branchPath: o.branchPath } : {}) }
}

// ---- Event payloads ----

const request = (callId: string, extra: Record<string, unknown> = {}) => ({ callId, modelId: 'm', providerName: 'p', ...extra })
const response = (callId: string, extra: Record<string, unknown> = {}) =>
  ({ callId, modelId: 'm', providerName: 'p', stopReason: 'end', tokens: { input: 10, output: 4 }, ...extra })
const failure = (callId: string, error: unknown) => ({ callId, modelId: 'm', providerName: 'p', error })
const toolCall = (toolCallId: string, extra: Record<string, unknown> = {}) => ({ toolName: 'search', toolCallId, ...extra })
const toolResult = (toolCallId: string, extra: Record<string, unknown> = {}) => ({ toolName: 'search', toolCallId, durationMs: 1, ...extra })

/** An observer with genai, run 'run-1' started and step 'step-1' open. */
function setup(options?: GenAIOptions, withMeter = true) {
  const rec = makeRecordingTracer()
  const meter = makeMeterProvider()
  const observer: Observer = createOtelObserver(rec.tracer, {
    ...(withMeter ? { meterProvider: meter.meterProvider } : {}),
    extensions: [genai(options)],
  })
  observer.onRunStart!(runCtx())
  observer.onStepStart!(stepCtx())
  return { ...rec, ...meter, observer, emit: (type: string, payload: unknown, ctx = stepCtx()) => observer.onEvent!(ctx, type, payload) }
}

const attrOf = (span: Span, key: string): unknown => vi.mocked(span.setAttribute).mock.calls.find(c => c[0] === key)?.[1]
const hasAttr = (span: Span, key: string): boolean => vi.mocked(span.setAttribute).mock.calls.some(c => c[0] === key)
// The per-TTL cache-write attributes set on a span, in order.
const ttlAttrs = (span: Span): unknown[][] =>
  vi.mocked(span.setAttribute).mock.calls.filter(c => c[0].startsWith('harness.usage.cache_write.')).map(c => [c[0], c[1]])

afterEach(() => {
  vi.restoreAllMocks()
  vi.useRealTimers()
})

// ---- Root ----

describe('root decoration', () => {

  it('names the root invoke_agent with the GenAI agent attributes, keeping the harness ones', () => {
    const { startOf } = setup()

    const { options } = startOf('invoke_agent agent-1')

    expect(options.attributes).toMatchObject({
      'gen_ai.operation.name': 'invoke_agent',
      'gen_ai.agent.name': 'agent-1',
      'gen_ai.conversation.id': 'sess-1',
      'harness.agent.id': 'agent-1',
      'harness.run.id': 'run-1',
    })
  })

  it('leaves branch spans to the core', () => {
    const { observer, startSpan } = setup()

    observer.onRunStart!(runCtx({ branchPath: ['credit'] }))

    expect(startSpan.mock.calls.at(-1)![0]).toBe('harness.branch credit')
  })
})

// ---- Chat span ----

describe('chat span', () => {

  it('opens a CLIENT span under the step with the sampling attributes at creation', () => {
    const { emit, startOf, spanNamed } = setup()

    emit('llm.request', request('c1'))

    const { options, parent } = startOf('chat m')
    expect(options.kind).toBe(SpanKind.CLIENT)
    expect(options.attributes).toEqual({
      'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': 'p', 'gen_ai.request.model': 'm', 'gen_ai.conversation.id': 'sess-1',
    })
    expect(parent).toBe(spanNamed('harness.step step-1'))
    expect(spanNamed('chat m').end).not.toHaveBeenCalled()
  })

  it.each([['end', 'stop'], ['tool_use', 'tool_call'], ['max_tokens', 'length'], ['refusal', 'content_filter']])(
    'closes on llm.response with usage and stopReason %s mapped to %s',
    (stopReason, finish) => {
      const { emit, spanNamed } = setup()
      emit('llm.request', request('c1'))

      emit('llm.response', response('c1', { stopReason }))

      const span = spanNamed('chat m')
      expect(attrOf(span, 'gen_ai.usage.input_tokens')).toBe(10)
      expect(attrOf(span, 'gen_ai.usage.output_tokens')).toBe(4)
      expect(attrOf(span, 'gen_ai.response.finish_reasons')).toEqual([finish])
      expect(span.end).toHaveBeenCalledOnce()
    },
  )

  it('omits finish_reasons for an unknown stopReason', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1', { stopReason: 'weird' }))

    expect(hasAttr(spanNamed('chat m'), 'gen_ai.response.finish_reasons')).toBe(false)
    expect(spanNamed('chat m').end).toHaveBeenCalledOnce()
  })

  it.each([
    ['a TypeError', new TypeError('t'), 'TypeError'],
    ['a string', 'boom', '_OTHER'],
    ['an abort', new DOMException('aborted', 'AbortError'), 'AbortError'],
    ['a timeout', new DOMException('timed out', 'TimeoutError'), 'TimeoutError'],
  ])(
    'marks the span ERROR on llm.error with %s',
    (_name, error, errorType) => {
      const { emit, spanNamed } = setup()
      emit('llm.request', request('c1'))

      emit('llm.error', failure('c1', error))

      const span = spanNamed('chat m')
      expect(span.setStatus).toHaveBeenCalledWith({ code: SpanStatusCode.ERROR, message: String(error) })
      expect(attrOf(span, 'error.type')).toBe(errorType)
      expect(hasAttr(span, 'gen_ai.usage.input_tokens')).toBe(false)
      expect(span.end).toHaveBeenCalledOnce()
    },
  )

  it('uses _OTHER for a DOMException with an empty name', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.error', failure('c1', new DOMException('x', '')))

    expect(attrOf(spanNamed('chat m'), 'error.type')).toBe('_OTHER')
  })

  it('records the cache-read and cache-write counts on the chat span', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1', { tokens: { input: 10, output: 4, cacheRead: 6, cacheWrite: 2 } }))

    expect(attrOf(spanNamed('chat m'), 'gen_ai.usage.cache_read.input_tokens')).toBe(6)
    expect(attrOf(spanNamed('chat m'), 'gen_ai.usage.cache_write.input_tokens')).toBe(2)
  })

  it('records a cache count of 0', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1', { tokens: { input: 10, output: 4, cacheRead: 0 } }))

    expect(attrOf(spanNamed('chat m'), 'gen_ai.usage.cache_read.input_tokens')).toBe(0)
    expect(hasAttr(spanNamed('chat m'), 'gen_ai.usage.cache_write.input_tokens')).toBe(false)
  })

  it('records the reasoning count on the chat span', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1', { tokens: { input: 10, output: 40, reasoning: 32 } }))

    expect(attrOf(spanNamed('chat m'), 'gen_ai.usage.reasoning.output_tokens')).toBe(32)
  })

  it('records a reasoning count of 0 and none when the response has no count', () => {
    const zero = setup()
    zero.emit('llm.request', request('c1'))
    zero.emit('llm.response', response('c1', { tokens: { input: 10, output: 4, reasoning: 0 } }))
    const absent = setup()
    absent.emit('llm.request', request('c1'))
    absent.emit('llm.response', response('c1'))

    expect(attrOf(zero.spanNamed('chat m'), 'gen_ai.usage.reasoning.output_tokens')).toBe(0)
    expect(hasAttr(absent.spanNamed('chat m'), 'gen_ai.usage.reasoning.output_tokens')).toBe(false)
  })

  it('sets no cache attributes when the response has no cache counts', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1'))

    expect(hasAttr(spanNamed('chat m'), 'gen_ai.usage.cache_read.input_tokens')).toBe(false)
    expect(hasAttr(spanNamed('chat m'), 'gen_ai.usage.cache_write.input_tokens')).toBe(false)
  })

  it('records the cache writes per TTL next to the total on the chat span', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1', { tokens: { input: 300, output: 4, cacheWrite: 248, cacheWriteByTtl: { '5m': 148, '1h': 100 } } }))

    expect(attrOf(spanNamed('chat m'), 'gen_ai.usage.cache_write.input_tokens')).toBe(248)
    expect(ttlAttrs(spanNamed('chat m'))).toEqual([
      ['harness.usage.cache_write.5m.input_tokens', 148],
      ['harness.usage.cache_write.1h.input_tokens', 100],
    ])
  })

  it('sets only the total on the span when the split does not add up', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1', { tokens: { input: 300, output: 4, cacheWrite: 248, cacheWriteByTtl: { '5m': 100, '1h': 100 } } }))

    expect(attrOf(spanNamed('chat m'), 'gen_ai.usage.cache_write.input_tokens')).toBe(248)
    expect(ttlAttrs(spanNamed('chat m'))).toEqual([])
  })

  it('keeps a zero TTL entry on the span', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1', { tokens: { input: 300, output: 4, cacheWrite: 248, cacheWriteByTtl: { '5m': 248, '1h': 0 } } }))

    expect(ttlAttrs(spanNamed('chat m'))).toContainEqual(['harness.usage.cache_write.1h.input_tokens', 0])
  })

  it('pairs concurrent calls by callId whatever order they complete in', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))
    emit('llm.request', request('c2'))

    emit('llm.response', response('c2', { tokens: { input: 2, output: 2 } }))

    expect(spanNamed('chat m', 1).end).toHaveBeenCalledOnce()
    expect(spanNamed('chat m', 0).end).not.toHaveBeenCalled()
    emit('llm.response', response('c1', { tokens: { input: 1, output: 1 } }))
    expect(attrOf(spanNamed('chat m', 0), 'gen_ai.usage.input_tokens')).toBe(1)
    expect(attrOf(spanNamed('chat m', 1), 'gen_ai.usage.input_tokens')).toBe(2)
  })

  it('ignores a response or error whose callId has no open span', () => {
    const { emit, startSpan } = setup()
    const startsBefore = startSpan.mock.calls.length

    expect(() => emit('llm.response', response('nope'))).not.toThrow()
    expect(() => emit('llm.error', failure('nope', new Error('x')))).not.toThrow()

    expect(startSpan.mock.calls.length).toBe(startsBefore)
  })

  it('ends a still-open span before reopening the same callId', () => {
    const { emit, spanNamed } = setup()
    emit('llm.request', request('c1'))

    emit('llm.request', request('c1'))

    expect(spanNamed('chat m', 0).end).toHaveBeenCalledOnce()
    expect(spanNamed('chat m', 1).end).not.toHaveBeenCalled()
  })

  it.each([
    ['llm.request without a string callId', 'llm.request', { modelId: 'm', providerName: 'p' }],
    ['llm.request without a string modelId', 'llm.request', { callId: 'c1', providerName: 'p' }],
    ['llm.request without a string providerName', 'llm.request', { callId: 'c1', modelId: 'm' }],
    ['tool.call without a string toolCallId', 'tool.call', { toolName: 'search' }],
    ['tool.call without a string toolName', 'tool.call', { toolCallId: 't1' }],
    ['a null payload', 'llm.request', null],
  ])('ignores %s', (_name, type, payload) => {
    const { emit, startSpan, get } = setup()
    const startsBefore = startSpan.mock.calls.length

    expect(() => emit(type, payload)).not.toThrow()

    expect(startSpan.mock.calls.length).toBe(startsBefore)
    expect(get('gen_ai.client.operation.duration').record).not.toHaveBeenCalled()
  })
})

// ---- Tool span ----

describe('tool span', () => {

  it('opens an INTERNAL span under the step with the tool attributes at creation', () => {
    const { emit, startOf, spanNamed } = setup()

    emit('tool.call', toolCall('t1'))

    const { options, parent } = startOf('execute_tool search')
    expect(options.kind).toBe(SpanKind.INTERNAL)
    expect(options.attributes).toEqual({
      'gen_ai.operation.name': 'execute_tool',
      'gen_ai.tool.name': 'search',
      'gen_ai.agent.name': 'agent-1',
      'gen_ai.tool.call.id': 't1',
      'gen_ai.conversation.id': 'sess-1',
    })
    expect(parent).toBe(spanNamed('harness.step step-1'))
  })

  it('closes on tool.result, marking ERROR with error.type when the tool threw', () => {
    const { emit, spanNamed } = setup()
    emit('tool.call', toolCall('ok'))
    emit('tool.call', toolCall('bad'))

    emit('tool.result', toolResult('ok'))
    emit('tool.result', toolResult('bad', { error: new RangeError('r') }))

    const ok = spanNamed('execute_tool search', 0)
    const bad = spanNamed('execute_tool search', 1)
    expect(ok.end).toHaveBeenCalledOnce()
    expect(ok.setStatus).not.toHaveBeenCalled()
    expect(bad.setStatus).toHaveBeenCalledWith({ code: SpanStatusCode.ERROR, message: 'RangeError: r' })
    expect(attrOf(bad, 'error.type')).toBe('RangeError')
    expect(bad.end).toHaveBeenCalledOnce()
  })

  it('marks a tool aborted with a DOMException by its name', () => {
    const { emit, spanNamed, get } = setup()
    emit('tool.call', toolCall('t1'))

    emit('tool.result', toolResult('t1', { error: new DOMException('aborted', 'AbortError') }))

    expect(attrOf(spanNamed('execute_tool search'), 'error.type')).toBe('AbortError')
    expect(get('gen_ai.execute_tool.duration').record.mock.calls[0]![1]).toMatchObject({ 'error.type': 'AbortError' })
  })

  it('ignores a result for an unknown toolCallId', () => {
    const { emit } = setup()

    expect(() => emit('tool.result', toolResult('nope'))).not.toThrow()
  })

  it('keeps tool spans of two runs apart when they reuse a toolCallId', () => {
    const { observer, emit, spanNamed } = setup()
    observer.onRunStart!(runCtx({ runId: 'R2' }))
    observer.onStepStart!(stepCtx({ runId: 'R2' }))
    emit('tool.call', toolCall('tc-1'))
    emit('tool.call', toolCall('tc-1'), stepCtx({ runId: 'R2' }))

    emit('tool.result', toolResult('tc-1'), stepCtx({ runId: 'R2' }))

    expect(spanNamed('execute_tool search', 1).end).toHaveBeenCalledOnce()
    expect(spanNamed('execute_tool search', 0).end).not.toHaveBeenCalled()
  })

  it('ends chat and tool spans still open when the run ends', () => {
    const { observer, emit, spanNamed } = setup()
    emit('llm.request', request('c1'))
    emit('tool.call', toolCall('t1'))

    observer.onRunEnd!(runCtx(), { signal: 'done', durationMs: 1 })

    for (const span of [spanNamed('chat m'), spanNamed('execute_tool search')]) {
      expect(span.end).toHaveBeenCalledOnce()
      expect(span.setStatus).not.toHaveBeenCalled()
    }
  })
})

// ---- Scope spans ----

describe('scopeSpan', () => {

  it('names the open chat or tool span for its event scope', () => {
    const { tracer, startSpan } = makeRecordingTracer()
    const hooks = genai()({ tracer, meterProvider: undefined })
    const state = hooks.createState({ agentId: 'agent-1', sessionId: 'sess-1', runId: 'run-1' })
    const parent = trace.setSpan(ROOT_CONTEXT, makeMockSpan())
    const on = (type: string, payload: unknown) => hooks.onEvent!({ ctx: stepCtx(), type, payload, state, parent })
    const scope = (type: string, payload: unknown): WrapScope => ({ kind: 'event', type, payload })
    on('llm.request', request('c1'))
    on('tool.call', toolCall('t1'))
    const chat = startSpan.mock.results[0]!.value as Span
    const tool = startSpan.mock.results[1]!.value as Span

    expect(hooks.scopeSpan!(scope('llm.request', { callId: 'c1' }), state)).toBe(chat)
    expect(hooks.scopeSpan!(scope('tool.call', { toolCallId: 't1' }), state)).toBe(tool)
    expect(hooks.scopeSpan!({ kind: 'step' }, state)).toBeUndefined()
    expect(hooks.scopeSpan!(scope('custom', { callId: 'c1' }), state)).toBeUndefined()
    on('llm.response', response('c1'))
    expect(hooks.scopeSpan!(scope('llm.request', { callId: 'c1' }), state)).toBeUndefined()
  })
})

// ---- Metrics ----

const DURATION_S = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92]
const AGENT_S = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8, 25.6, 51.2, 102.4, 204.8, 409.6]
const CALLS = [1, 2, 4, 8, 16, 32, 64, 128]
const TOKENS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]

describe('metrics', () => {

  it.each([
    ['gen_ai.client.operation.duration', 'histogram', 's', DURATION_S],
    ['gen_ai.client.inference.usage.input_tokens', 'counter', '{token}', undefined],
    ['gen_ai.client.inference.usage.output_tokens', 'counter', '{token}', undefined],
    ['gen_ai.client.inference.usage.cache_read.input_tokens', 'counter', '{token}', undefined],
    ['gen_ai.client.inference.usage.cache_write.input_tokens', 'counter', '{token}', undefined],
    ['gen_ai.client.inference.usage.reasoning.output_tokens', 'counter', '{token}', undefined],
    ['gen_ai.client.inference.operation.input_tokens', 'histogram', '{token}', TOKENS],
    ['gen_ai.client.inference.operation.output_tokens', 'histogram', '{token}', TOKENS],
    ['gen_ai.invoke_agent.duration', 'histogram', 's', AGENT_S],
    ['gen_ai.execute_tool.duration', 'histogram', 's', DURATION_S],
    ['gen_ai.invoke_agent.inference_calls', 'histogram', '{inference_call}', CALLS],
    ['gen_ai.invoke_agent.tool_calls', 'histogram', '{tool_call}', CALLS],
  ] as const)('creates %s as a %s in %s with the spec buckets', (name, kind, unit, buckets) => {
    const { getMeter, meter, get } = setup()

    const instrument = get(name)

    expect(getMeter).toHaveBeenCalledWith('@noetaris/harness-otel-genai', PACKAGE_VERSION)
    expect(instrument.kind).toBe(kind)
    expect(instrument.options).toEqual(buckets === undefined ? { unit } : { unit, advice: { explicitBucketBoundaries: buckets } })
    expect([...meter.createHistogram.mock.calls, ...meter.createCounter.mock.calls].filter(c => c[0] === name)).toHaveLength(1)
  })

  it('records the chat duration in seconds, with error.type for a failed call', () => {
    vi.useFakeTimers()
    vi.setSystemTime(10_000)
    const { emit, get } = setup()
    emit('llm.request', request('c1'))
    emit('llm.request', request('c2'))
    vi.setSystemTime(11_500)

    emit('llm.response', response('c1'))
    emit('llm.error', failure('c2', new TypeError('t')))

    const attrs = { 'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': 'p', 'gen_ai.request.model': 'm' }
    expect(get('gen_ai.client.operation.duration').record.mock.calls).toEqual([
      [1.5, attrs],
      [1.5, { ...attrs, 'error.type': 'TypeError' }],
    ])
  })

  it('records tokens on the usage counters with modality and on the operation histograms without', () => {
    const { emit, get } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1'))

    const base = { 'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': 'p', 'gen_ai.request.model': 'm' }
    expect(get('gen_ai.client.inference.usage.input_tokens').add).toHaveBeenCalledWith(10, { ...base, 'gen_ai.token.modality': 'unknown' })
    expect(get('gen_ai.client.inference.usage.output_tokens').add).toHaveBeenCalledWith(4, { ...base, 'gen_ai.token.modality': 'unknown' })
    expect(get('gen_ai.client.inference.operation.input_tokens').record).toHaveBeenCalledWith(10, base)
    expect(get('gen_ai.client.inference.operation.output_tokens').record).toHaveBeenCalledWith(4, base)
  })

  it('records tokens for a response with no open span', () => {
    const { emit, get } = setup()

    emit('llm.response', response('orphan'))

    expect(get('gen_ai.client.inference.usage.input_tokens').add).toHaveBeenCalledOnce()
    expect(get('gen_ai.client.inference.operation.output_tokens').record).toHaveBeenCalledOnce()
    expect(get('gen_ai.client.operation.duration').record).not.toHaveBeenCalled()
  })

  it("records cache counts on the cache counters with the input counter's attributes", () => {
    const { emit, get } = setup()
    emit('llm.request', request('c1'))

    emit('llm.response', response('c1', { tokens: { input: 10, output: 4, cacheRead: 6, cacheWrite: 2 } }))

    const attrs = { 'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': 'p', 'gen_ai.request.model': 'm', 'gen_ai.token.modality': 'unknown' }
    expect(get('gen_ai.client.inference.usage.cache_read.input_tokens').add.mock.calls).toEqual([[6, attrs]])
    expect(get('gen_ai.client.inference.usage.cache_write.input_tokens').add.mock.calls).toEqual([[2, attrs]])
    expect(get('gen_ai.client.inference.usage.input_tokens').add.mock.calls).toEqual([[10, attrs]])
  })

  it('adds nothing to a cache counter whose count is absent', () => {
    const { emit, get } = setup()
    emit('llm.request', request('c1'))
    emit('llm.request', request('c2'))

    emit('llm.response', response('c1', { tokens: { input: 10, output: 4, cacheRead: 6 } }))
    emit('llm.response', response('c2'))

    expect(get('gen_ai.client.inference.usage.cache_read.input_tokens').add).toHaveBeenCalledOnce()
    expect(get('gen_ai.client.inference.usage.cache_write.input_tokens').add).not.toHaveBeenCalled()
  })

  it('adds the reasoning count to the reasoning counter without modality, only when above 0', () => {
    const { emit, get } = setup()
    emit('llm.request', request('c1'))
    emit('llm.request', request('c2'))
    emit('llm.request', request('c3'))

    emit('llm.response', response('c1', { tokens: { input: 10, output: 40, reasoning: 32 } }))
    emit('llm.response', response('c2', { tokens: { input: 10, output: 4, reasoning: 0 } }))
    emit('llm.response', response('c3'))

    const base = { 'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': 'p', 'gen_ai.request.model': 'm' }
    expect(get('gen_ai.client.inference.usage.reasoning.output_tokens').add.mock.calls).toEqual([[32, base]])
  })

  it('records cache counts for a response with no open span', () => {
    const { emit, get } = setup()

    emit('llm.response', response('orphan', { tokens: { input: 10, output: 4, cacheRead: 6 } }))

    expect(get('gen_ai.client.inference.usage.cache_read.input_tokens').add).toHaveBeenCalledOnce()
  })

  describe('cache writes split by TTL', () => {
    const attrs = { 'gen_ai.operation.name': 'chat', 'gen_ai.provider.name': 'p', 'gen_ai.request.model': 'm', 'gen_ai.token.modality': 'unknown' }
    const W = 'gen_ai.client.inference.usage.cache_write.input_tokens'
    const split = { input: 300, output: 4, cacheWrite: 248, cacheWriteByTtl: { '5m': 148, '1h': 100 } }

    it('records the cache writes once per TTL, with harness.cache.ttl, when the split adds up', () => {
      const { emit, get } = setup()
      emit('llm.request', request('c1'))

      emit('llm.response', response('c1', { tokens: split }))

      expect(get(W).add.mock.calls).toEqual([
        [148, { ...attrs, 'harness.cache.ttl': '5m' }],
        [100, { ...attrs, 'harness.cache.ttl': '1h' }],
      ])
      expect(get('gen_ai.client.inference.usage.input_tokens').add.mock.calls).toEqual([[300, attrs]])
    })

    it('keeps a zero TTL entry', () => {
      const { emit, get } = setup()
      emit('llm.request', request('c1'))

      emit('llm.response', response('c1', { tokens: { input: 300, output: 4, cacheWrite: 248, cacheWriteByTtl: { '5m': 248, '1h': 0 } } }))

      expect(get(W).add.mock.calls).toEqual([
        [248, { ...attrs, 'harness.cache.ttl': '5m' }],
        [0, { ...attrs, 'harness.cache.ttl': '1h' }],
      ])
    })

    it.each([
      ['a split that does not add up', 248, { '5m': 100, '1h': 100 }],
      ['an array', 248, [148, 100]],
      ['null', 248, null],
      ['a non-number value', 248, { '5m': true, '1h': 247 }],
      ['a negative value', 248, { '5m': 300, '1h': -52 }],
      ['a non-finite value', Infinity, { '5m': Infinity }],
      ['an empty label', 248, { '': 248 }],
      ['an empty split', 0, {}],
    ])('falls back to one add of the total for %s', (_label, cacheWrite, cacheWriteByTtl) => {
      const { emit, get } = setup()
      emit('llm.request', request('c1'))

      emit('llm.response', response('c1', { tokens: { input: 300, output: 4, cacheWrite, cacheWriteByTtl } }))

      expect(get(W).add.mock.calls).toEqual([[cacheWrite, attrs]])
    })

    it('adds no cache write for a split without a total', () => {
      const { emit, get } = setup()
      emit('llm.request', request('c1'))

      emit('llm.response', response('c1', { tokens: { input: 300, output: 4, cacheWriteByTtl: { '5m': 5 } } }))

      expect(get(W).add).not.toHaveBeenCalled()
    })

    it('records the TTL split for a response with no open span', () => {
      const { emit, get } = setup()

      emit('llm.response', response('orphan', { tokens: split }))

      expect(get(W).add.mock.calls).toEqual([
        [148, { ...attrs, 'harness.cache.ttl': '5m' }],
        [100, { ...attrs, 'harness.cache.ttl': '1h' }],
      ])
    })
  })

  it('records the chat duration with the abort name as error.type', () => {
    const { emit, get } = setup()
    emit('llm.request', request('c1'))

    emit('llm.error', failure('c1', new DOMException('aborted', 'AbortError')))

    expect(get('gen_ai.client.operation.duration').record.mock.calls[0]![1]).toMatchObject({ 'error.type': 'AbortError' })
  })

  it('records the tool duration in seconds, with error.type for a failed tool', () => {
    vi.useFakeTimers()
    vi.setSystemTime(10_000)
    const { emit, get } = setup()
    emit('tool.call', toolCall('ok'))
    emit('tool.call', toolCall('bad'))
    vi.setSystemTime(10_250)

    emit('tool.result', toolResult('ok'))
    emit('tool.result', toolResult('bad', { error: new RangeError('r') }))

    const attrs = { 'gen_ai.tool.name': 'search', 'gen_ai.agent.name': 'agent-1' }
    expect(get('gen_ai.execute_tool.duration').record.mock.calls).toEqual([
      [0.25, attrs],
      [0.25, { ...attrs, 'error.type': 'RangeError' }],
    ])
  })

  it('records one invocation per top-level run, counting failed calls and branch calls', () => {
    const { observer, emit, get } = setup()
    emit('llm.request', request('c1'))
    emit('llm.response', response('c1'))
    emit('llm.request', request('c2'))
    emit('llm.error', failure('c2', new Error('x')))
    emit('tool.call', toolCall('t1'))
    observer.onRunStart!(runCtx({ branchPath: ['credit'] }))
    observer.onStepStart!(stepCtx({ branchPath: ['credit'] }))
    emit('llm.request', request('c3'), stepCtx({ branchPath: ['credit'] }))
    emit('tool.call', toolCall('t2'), stepCtx({ branchPath: ['credit'] }))

    observer.onRunEnd!(runCtx({ branchPath: ['credit'] }), { signal: 'done', durationMs: 1 })
    expect(get('gen_ai.invoke_agent.inference_calls').record).not.toHaveBeenCalled()

    observer.onRunEnd!(runCtx(), { signal: 'done', durationMs: 2500 })

    const agent = { 'gen_ai.agent.name': 'agent-1' }
    expect(get('gen_ai.invoke_agent.duration').record.mock.calls).toEqual([[2.5, agent]])
    expect(get('gen_ai.invoke_agent.inference_calls').record.mock.calls).toEqual([[3, agent]])
    expect(get('gen_ai.invoke_agent.tool_calls').record.mock.calls).toEqual([[2, agent]])
  })

  it('adds error.type to the invocation duration when the run ends with an error', () => {
    const { observer, get } = setup()

    observer.onRunEnd!(runCtx(), { signal: '$error', durationMs: 1000, error: new SyntaxError('s') })

    expect(get('gen_ai.invoke_agent.duration').record).toHaveBeenCalledWith(1, { 'gen_ai.agent.name': 'agent-1', 'error.type': 'SyntaxError' })
  })

  it("counts a sub agent's calls on its own run, not on the caller's", () => {
    const { observer, emit, get } = setup()
    emit('llm.request', request('c1'))
    observer.onRunStart!(runCtx({ agentId: 'sub', runId: 'R2' }))
    observer.onStepStart!(stepCtx({ agentId: 'sub', runId: 'R2' }))
    emit('llm.request', request('c2'), stepCtx({ agentId: 'sub', runId: 'R2' }))

    observer.onRunEnd!(runCtx({ agentId: 'sub', runId: 'R2' }), { signal: 'done', durationMs: 1 })
    observer.onRunEnd!(runCtx(), { signal: 'done', durationMs: 1 })

    expect(get('gen_ai.invoke_agent.inference_calls').record.mock.calls).toEqual([
      [1, { 'gen_ai.agent.name': 'sub' }],
      [1, { 'gen_ai.agent.name': 'agent-1' }],
    ])
  })

  it('records no invocation for a run abandoned by a restart', () => {
    const { observer, get } = setup()

    observer.onRunStart!(runCtx())

    expect(get('gen_ai.invoke_agent.duration').record).not.toHaveBeenCalled()
    expect(get('gen_ai.invoke_agent.inference_calls').record).not.toHaveBeenCalled()
    expect(get('gen_ai.invoke_agent.tool_calls').record).not.toHaveBeenCalled()
  })

  it('records nothing and does not throw without a meterProvider', () => {
    const { observer, emit, spanNamed } = setup(undefined, false)

    expect(() => {
      emit('llm.request', request('c1'))
      emit('llm.response', response('c1'))
      emit('tool.call', toolCall('t1'))
      emit('tool.result', toolResult('t1'))
      observer.onRunEnd!(runCtx(), { signal: 'done', durationMs: 1 })
    }).not.toThrow()
    expect(spanNamed('chat m').end).toHaveBeenCalledOnce()
  })

  it('gives each observer its own instruments when one genai value is shared', () => {
    const extension = genai()
    const { tracer } = makeRecordingTracer()
    const first = makeMeterProvider()
    const second = makeMeterProvider()
    const a = createOtelObserver(tracer, { meterProvider: first.meterProvider, extensions: [extension] })
    const b = createOtelObserver(tracer, { meterProvider: second.meterProvider, extensions: [extension] })
    a.onRunStart!(runCtx())
    a.onStepStart!(stepCtx())
    b.onRunStart!(runCtx())

    a.onEvent!(stepCtx(), 'llm.response', response('c1'))
    a.onRunEnd!(runCtx(), { signal: 'done', durationMs: 1 })

    expect(first.get('gen_ai.client.inference.usage.input_tokens').add).toHaveBeenCalledOnce()
    expect(second.get('gen_ai.client.inference.usage.input_tokens').add).not.toHaveBeenCalled()
    expect(first.get('gen_ai.invoke_agent.duration').record).toHaveBeenCalledOnce()
    expect(second.get('gen_ai.invoke_agent.duration').record).not.toHaveBeenCalled()
  })
})

// ---- Content capture ----

const messages: Message[] = [{ role: 'user', content: 'hello' }]
const tools: Tool[] = [{ name: 'search', description: 'd', inputSchema: { type: 'object' } }]
const output: LLMResponse = { text: 'hi', toolCalls: [], stopReason: 'end', usage: { inputTokens: 1, outputTokens: 1 } }
const CAPTURED = ['gen_ai.input.messages', 'gen_ai.tool.definitions', 'gen_ai.system_instructions', 'gen_ai.output.messages', 'gen_ai.tool.call.arguments', 'gen_ai.tool.call.result']

describe('content capture', () => {

  function fullCall(options?: GenAIOptions) {
    const s = setup(options)
    s.emit('llm.request', request('c1', { messages, tools, system: 'Be brief.' }))
    s.emit('llm.response', response('c1', { output }))
    s.emit('tool.call', toolCall('t1', { input: { q: 'x' } }))
    s.emit('tool.result', toolResult('t1', { result: { hits: 1 } }))
    return s
  }

  it('captures nothing by default', () => {
    const { spanNamed } = fullCall()

    for (const span of [spanNamed('chat m'), spanNamed('execute_tool search')]) {
      for (const key of CAPTURED) expect(hasAttr(span, key)).toBe(false)
    }
  })

  it('puts the mapped inputs and tool definitions on the chat span with captureInputs', () => {
    const { spanNamed } = fullCall({ captureInputs: true })

    const chat = spanNamed('chat m')
    expect(attrOf(chat, 'gen_ai.input.messages')).toBe(json(toInputMessages(messages, 8192)))
    expect(attrOf(chat, 'gen_ai.tool.definitions')).toBe(json(toToolDefinitions(tools, 8192)))
    expect(hasAttr(chat, 'gen_ai.output.messages')).toBe(false)
  })

  it('sets no tool definitions when the request has no tools', () => {
    const { emit, spanNamed } = setup({ captureInputs: true })

    emit('llm.request', request('c1', { messages }))

    expect(hasAttr(spanNamed('chat m'), 'gen_ai.input.messages')).toBe(true)
    expect(hasAttr(spanNamed('chat m'), 'gen_ai.tool.definitions')).toBe(false)
  })

  it('puts the mapped output on the chat span before it ends with captureOutputs', () => {
    const { spanNamed } = fullCall({ captureOutputs: true })

    const chat = spanNamed('chat m')
    expect(attrOf(chat, 'gen_ai.output.messages')).toBe(json(toOutputMessages(output, 8192)))
    const setAt = vi.mocked(chat.setAttribute).mock.invocationCallOrder[vi.mocked(chat.setAttribute).mock.calls.findIndex(c => c[0] === 'gen_ai.output.messages')]!
    expect(setAt).toBeLessThan(vi.mocked(chat.end).mock.invocationCallOrder[0]!)
    expect(hasAttr(chat, 'gen_ai.input.messages')).toBe(false)
  })

  it('puts tool arguments and a successful result on the tool span with captureToolIO', () => {
    const { emit, spanNamed } = fullCall({ captureToolIO: true })
    emit('tool.call', toolCall('t2', { input: { q: 'y' } }))
    emit('tool.result', toolResult('t2', { result: 'partial', error: new Error('x') }))

    const ok = spanNamed('execute_tool search', 0)
    const bad = spanNamed('execute_tool search', 1)
    expect(attrOf(ok, 'gen_ai.tool.call.arguments')).toBe('{"q":"x"}')
    expect(attrOf(ok, 'gen_ai.tool.call.result')).toBe('{"hits":1}')
    expect(attrOf(bad, 'gen_ai.tool.call.arguments')).toBe('{"q":"y"}')
    expect(hasAttr(bad, 'gen_ai.tool.call.result')).toBe(false)
  })

  it('skips an argument that cannot be serialized without failing the span', () => {
    const { emit, spanNamed } = setup({ captureToolIO: true })
    const circular: Record<string, unknown> = {}
    circular['self'] = circular

    expect(() => emit('tool.call', toolCall('t1', { input: circular }))).not.toThrow()
    emit('tool.result', toolResult('t1'))

    const tool = spanNamed('execute_tool search')
    expect(hasAttr(tool, 'gen_ai.tool.call.arguments')).toBe(false)
    expect(tool.end).toHaveBeenCalledOnce()
  })

  it('applies maxContentLength to captured inputs and tool arguments', () => {
    const { emit, spanNamed } = setup({ captureInputs: true, captureToolIO: true, maxContentLength: 5 })

    emit('llm.request', request('c1', { messages: [{ role: 'user', content: 'abcdefgh' }] }))
    emit('tool.call', toolCall('t1', { input: { q: 'abcdefgh' } }))

    expect(JSON.parse(attrOf(spanNamed('chat m'), 'gen_ai.input.messages') as string)).toEqual([{ role: 'user', parts: [{ type: 'text', content: 'abcde…' }] }])
    expect(JSON.parse(attrOf(spanNamed('execute_tool search'), 'gen_ai.tool.call.arguments') as string)).toEqual({ q: 'abcde…' })
  })

  it('cuts captured strings at 8192 characters by default', () => {
    const { emit, spanNamed } = setup({ captureInputs: true })
    const exact = 'a'.repeat(8192)

    emit('llm.request', request('c1', { messages: [{ role: 'user', content: exact + 'b' }, { role: 'user', content: exact }] }))

    const parsed = JSON.parse(attrOf(spanNamed('chat m'), 'gen_ai.input.messages') as string) as Array<{ parts: Array<{ content: string }> }>
    expect(parsed[0]!.parts[0]!.content).toBe(exact + '…')
    expect(parsed[1]!.parts[0]!.content).toBe(exact)
  })

  it('puts the system instructions on the chat span with captureInputs', () => {
    const { emit, spanNamed } = setup({ captureInputs: true })

    emit('llm.request', request('c1', { messages, system: 'Be brief.' }))

    expect(attrOf(spanNamed('chat m'), 'gen_ai.system_instructions')).toBe('[{"type":"text","content":"Be brief."}]')
  })

  it.each([
    ['text blocks', [{ type: 'text', text: 'a', cachePoint: true }, { type: 'text', text: 'b' }], '[{"type":"text","content":"a"},{"type":"text","content":"b"}]'],
    ['an empty string', '', '[{"type":"text","content":""}]'],
    ['an empty array', [], '[]'],
  ])('records system instructions given as %s on the chat span', (_label, system, expected) => {
    const { emit, spanNamed } = setup({ captureInputs: true })

    emit('llm.request', request('c1', { system }))

    expect(attrOf(spanNamed('chat m'), 'gen_ai.system_instructions')).toBe(expected)
  })

  it('sets no system instructions when the request has none', () => {
    const { emit, spanNamed } = setup({ captureInputs: true })

    emit('llm.request', request('c1', { messages }))

    expect(hasAttr(spanNamed('chat m'), 'gen_ai.system_instructions')).toBe(false)
  })

  it('cuts system instructions to maxContentLength', () => {
    const { emit, spanNamed } = setup({ captureInputs: true, maxContentLength: 5 })

    emit('llm.request', request('c1', { system: 'abcdefg' }))

    expect(attrOf(spanNamed('chat m'), 'gen_ai.system_instructions')).toBe('[{"type":"text","content":"abcde…"}]')
  })

  it('leaves provider state out of captured tool calls while keeping their id, name and arguments', () => {
    const { emit, startSpan, spanNamed } = setup({ captureInputs: true, captureOutputs: true, captureToolIO: true })
    const SECRET = 'provider-state-marker-7f3a'
    const providerState = {
      anthropic: { blocks: [{ type: 'thinking', thinking: `${SECRET} plain thoughts`, signature: `${SECRET}-sig` }] },
      gemini: { thoughtSignature: `${SECRET}-c2ln` },
    }
    const history: Message[] = [
      { role: 'user', content: 'find it' },
      { role: 'assistant', content: '', toolCalls: [{ id: 'tc-in', name: 'search', input: { q: 'in' }, providerState }] },
      { role: 'tool', toolCallId: 'tc-in', content: 'found' },
    ]
    const answer: LLMResponse = {
      text: '',
      toolCalls: [{ id: 'tc-out', name: 'lookup', input: { q: 'out' }, providerState }],
      stopReason: 'tool_use',
      usage: { inputTokens: 1, outputTokens: 1 },
    }

    emit('llm.request', request('c1', { messages: history }))
    emit('llm.response', response('c1', { output: answer }))

    const recorded = startSpan.mock.calls.map(c => c[1])
    for (const { value } of startSpan.mock.results) {
      const span = value as Span
      recorded.push(
        vi.mocked(span.setAttribute).mock.calls,
        vi.mocked(span.setAttributes).mock.calls,
        vi.mocked(span.addEvent).mock.calls,
      )
    }
    const all = JSON.stringify(recorded)
    expect(all).not.toContain(SECRET)
    expect(all).not.toContain('providerState')

    const chat = spanNamed('chat m')
    const input = JSON.parse(attrOf(chat, 'gen_ai.input.messages') as string) as Array<{ parts: unknown[] }>
    expect(input[1]!.parts).toEqual([{ type: 'tool_call', id: 'tc-in', name: 'search', arguments: { q: 'in' } }])
    const out = JSON.parse(attrOf(chat, 'gen_ai.output.messages') as string) as Array<{ parts: unknown[] }>
    expect(out[0]!.parts).toEqual([{ type: 'tool_call', id: 'tc-out', name: 'lookup', arguments: { q: 'out' } }])
  })
})
