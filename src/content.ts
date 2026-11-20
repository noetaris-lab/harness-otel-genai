import type { ContentBlock, LLMResponse, Message, TextBlock, Tool, ToolCall } from '@noetaris/harness-types'

// Harness shapes → GenAI semantic-convention shapes (`model/gen-ai/*.json`). Every captured string
// is cut to `max` characters; the structure is kept, so the JSON stays valid.

const CUT = '…'

/**
 * A copy of `value`, as `JSON.stringify` would see it, in which every string longer than `max`
 * keeps its first `max` characters plus `…`. Objects are walked the way JSON serializes them
 * (through `toJSON` when they have one, else their own enumerable properties); keys and every
 * other value are kept. A value already on the current path (a cycle), or whose `toJSON` throws,
 * is returned as is, so serializing it still fails.
 */
export function limit(value: unknown, max: number, path: ReadonlySet<object> = new Set()): unknown {
  if (typeof value === 'string') return value.length > max ? value.slice(0, max) + CUT : value
  if (typeof value !== 'object' || value === null || path.has(value)) return value
  const inner = new Set(path).add(value)
  if (Array.isArray(value)) return value.map(v => limit(v, max, inner))
  const toJSON = (value as { toJSON?: unknown }).toJSON // as: probing for the hook JSON.stringify honours
  if (typeof toJSON === 'function') {
    try {
      return limit(toJSON.call(value), max, inner)
    } catch {
      return value
    }
  }
  return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, limit(v, max, inner)]))
}

/** JSON text of `value`, or `undefined` when it cannot be serialized (a cycle, a BigInt). */
export function json(value: unknown): string | undefined {
  try {
    return JSON.stringify(value)
  } catch {
    return undefined
  }
}

type Part = Record<string, unknown>

const text = (content: string, max: number): Part => ({ type: 'text', content: limit(content, max) })

/** Base64 bytes cut short decode to nothing useful, so an image over the limit keeps only its part. */
function blobOrCut(data: string, max: number): string {
  return data.length > max ? CUT : data
}

function blockPart(block: ContentBlock, max: number): Part {
  return block.type === 'text'
    ? text(block.text, max)
    : { type: 'blob', modality: 'image', mime_type: block.mediaType, content: blobOrCut(block.data, max) }
}

function toolCallPart(call: ToolCall, max: number): Part {
  return { type: 'tool_call', id: call.id, name: call.name, arguments: limit(call.input, max) }
}

/** Assistant parts: the text when there is any, then one part per tool call. */
function assistantParts(content: string | undefined, toolCalls: readonly ToolCall[] | undefined, max: number): Part[] {
  return [
    ...(content !== undefined && content !== '' ? [text(content, max)] : []),
    ...(toolCalls ?? []).map(call => toolCallPart(call, max)),
  ]
}

/** `gen_ai.input.messages`. The system prompt is not a message; it goes on `gen_ai.system_instructions` (see {@link toSystemInstructions}). */
export function toInputMessages(messages: readonly Message[], max: number): Array<{ role: string; parts: Part[] }> {
  return messages.map(m => {
    switch (m.role) {
      case 'user':
        return { role: 'user', parts: typeof m.content === 'string' ? [text(m.content, max)] : m.content.map(b => blockPart(b, max)) }
      case 'assistant':
        return { role: 'assistant', parts: assistantParts(m.content, m.toolCalls, max) }
      case 'tool':
        return { role: 'tool', parts: [{ type: 'tool_call_response', id: m.toolCallId, response: limit(m.content, max) }] }
    }
  })
}

/** `gen_ai.system_instructions`: one text part for a string, one per block for text blocks (`cachePoint` is not recorded). */
export function toSystemInstructions(system: string | readonly TextBlock[], max: number): Part[] {
  return typeof system === 'string' ? [text(system, max)] : system.map(b => text(b.text, max))
}

/**
 * `gen_ai.output.messages`: the reasoning first when there is any, then the assistant parts. The
 * finish reason goes on `gen_ai.response.finish_reasons`, not here.
 */
export function toOutputMessages(response: LLMResponse, max: number): Array<{ role: string; parts: Part[] }> {
  const reasoning = response.reasoning !== undefined && response.reasoning !== ''
    ? [{ type: 'reasoning', content: limit(response.reasoning, max) }]
    : []
  return [{ role: 'assistant', parts: [...reasoning, ...assistantParts(response.text, response.toolCalls, max)] }]
}

/** `gen_ai.tool.definitions`, without descriptions (not recommended by default). */
export function toToolDefinitions(tools: readonly Tool[], max: number): Part[] {
  return tools.map(t => ({ type: 'function', name: t.name, parameters: limit(t.inputSchema, max) }))
}
