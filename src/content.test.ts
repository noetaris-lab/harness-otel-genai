import { readFileSync } from 'node:fs'
import { describe, it, expect } from 'vitest'
import { Ajv } from 'ajv'
import type { LLMResponse, Message, Tool } from '@noetaris/harness-types'
import { json, limit, toInputMessages, toOutputMessages, toSystemInstructions, toToolDefinitions } from './content.js'

// ---- Semconv schemas at the pinned commit (test/fixtures/semconv/SOURCE.md) ----

function schema(name: string): object {
  return JSON.parse(readFileSync(new URL(`../test/fixtures/semconv/${name}.json`, import.meta.url), 'utf8')) as object
}

const ajv = new Ajv({ strict: false })
const validInput = ajv.compile(schema('gen-ai-input-messages'))
const validOutput = ajv.compile(schema('gen-ai-output-messages'))
const validTools = ajv.compile(schema('gen-ai-tool-definitions'))
const validSystem = ajv.compile(schema('gen-ai-system-instructions'))

const BIG = 8192
const IMAGE = 'iVBORw0KGgo='

const conversation: Message[] = [
  { role: 'user', content: 'What is in this picture?' },
  { role: 'user', content: [{ type: 'text', text: 'Look:' }, { type: 'image', data: IMAGE, mediaType: 'image/png' }] },
  { role: 'assistant', content: 'Let me check.', toolCalls: [{ id: 'tc1', name: 'search', input: { q: 'cat' } }, { id: 'tc2', name: 'zoom', input: { level: 2 } }] },
  { role: 'assistant', toolCalls: [{ id: 'tc3', name: 'search', input: { q: 'dog' } }] },
  { role: 'tool', toolCallId: 'tc1', content: 'a cat' },
]

const tools: Tool[] = [{ name: 'search', description: 'Search the web', inputSchema: { type: 'object', properties: { q: { type: 'string', description: 'query' } } } }]

const toolUse: LLMResponse = {
  text: '',
  toolCalls: [{ id: 'tc9', name: 'search', input: { q: 'x' } }],
  stopReason: 'tool_use',
  usage: { inputTokens: 1, outputTokens: 1 },
}
const ended: LLMResponse = { text: 'Done.', toolCalls: [], stopReason: 'end', usage: { inputTokens: 1, outputTokens: 1 } }

describe('toInputMessages', () => {

  it('maps every harness message kind to its semconv parts', () => {
    expect(toInputMessages(conversation, BIG)).toEqual([
      { role: 'user', parts: [{ type: 'text', content: 'What is in this picture?' }] },
      { role: 'user', parts: [{ type: 'text', content: 'Look:' }, { type: 'blob', modality: 'image', mime_type: 'image/png', content: IMAGE }] },
      { role: 'assistant', parts: [
        { type: 'text', content: 'Let me check.' },
        { type: 'tool_call', id: 'tc1', name: 'search', arguments: { q: 'cat' } },
        { type: 'tool_call', id: 'tc2', name: 'zoom', arguments: { level: 2 } },
      ] },
      { role: 'assistant', parts: [{ type: 'tool_call', id: 'tc3', name: 'search', arguments: { q: 'dog' } }] },
      { role: 'tool', parts: [{ type: 'tool_call_response', id: 'tc1', response: 'a cat' }] },
    ])
  })

  it('validates against the input-messages schema', () => {
    const mapped = toInputMessages(conversation, BIG)

    expect(mapped).toHaveLength(conversation.length)
    expect(validInput(mapped), JSON.stringify(validInput.errors)).toBe(true)
  })

  it('cuts every captured string to the limit and still validates', () => {
    const long: Message[] = [
      { role: 'user', content: 'abcdefgh' },
      { role: 'assistant', content: 'ijklmnop', toolCalls: [{ id: 'tc1', name: 'search', input: { q: 'qrstuvwx', nested: ['yzabcdef'] } }] },
      { role: 'tool', toolCallId: 'tc1', content: 'response!' },
    ]

    const mapped = toInputMessages(long, 5)

    expect(mapped).toEqual([
      { role: 'user', parts: [{ type: 'text', content: 'abcde…' }] },
      { role: 'assistant', parts: [
        { type: 'text', content: 'ijklm…' },
        { type: 'tool_call', id: 'tc1', name: 'search', arguments: { q: 'qrstu…', nested: ['yzabc…'] } },
      ] },
      { role: 'tool', parts: [{ type: 'tool_call_response', id: 'tc1', response: 'respo…' }] },
    ])
    expect(validInput(mapped)).toBe(true)
  })

  it('replaces image data over the limit with … and keeps the part', () => {
    const image = (data: string): Message => ({ role: 'user', content: [{ type: 'image', data, mediaType: 'image/jpeg' }] })

    expect(toInputMessages([image('AAAAAA')], 5)[0]!.parts).toEqual([{ type: 'blob', modality: 'image', mime_type: 'image/jpeg', content: '…' }])
    expect(toInputMessages([image('AAAAA')], 5)[0]!.parts).toEqual([{ type: 'blob', modality: 'image', mime_type: 'image/jpeg', content: 'AAAAA' }])
  })
})

describe('toSystemInstructions', () => {

  it('maps a string and text blocks to text parts that match the schema', () => {
    const fromString = toSystemInstructions('Be brief.', BIG)
    const fromBlocks = toSystemInstructions([{ type: 'text', text: 'a', cachePoint: true }, { type: 'text', text: 'b' }], BIG)

    expect(fromString).toEqual([{ type: 'text', content: 'Be brief.' }])
    expect(fromBlocks).toEqual([{ type: 'text', content: 'a' }, { type: 'text', content: 'b' }])
    expect(validSystem(fromString)).toBe(true)
    expect(validSystem(fromBlocks)).toBe(true)
  })

  it('keeps empty values and cuts long text', () => {
    expect(toSystemInstructions('', BIG)).toEqual([{ type: 'text', content: '' }])
    expect(toSystemInstructions([], BIG)).toEqual([])
    expect(toSystemInstructions('abcdefg', 5)).toEqual([{ type: 'text', content: 'abcde…' }])
  })
})

describe('toOutputMessages', () => {

  it('maps a tool_use response to tool_call parts with no text part and no finish_reason', () => {
    expect(toOutputMessages(toolUse, BIG)).toEqual([
      { role: 'assistant', parts: [{ type: 'tool_call', id: 'tc9', name: 'search', arguments: { q: 'x' } }] },
    ])
  })

  it('maps an ended response to one text part', () => {
    expect(toOutputMessages(ended, BIG)).toEqual([{ role: 'assistant', parts: [{ type: 'text', content: 'Done.' }] }])
  })

  it('puts the reasoning first, as a reasoning part, cut to max', () => {
    const reasoned: LLMResponse = { ...ended, reasoning: 'Think it through.' }

    expect(toOutputMessages(reasoned, BIG)).toEqual([
      { role: 'assistant', parts: [{ type: 'reasoning', content: 'Think it through.' }, { type: 'text', content: 'Done.' }] },
    ])
    expect(toOutputMessages(reasoned, 5)[0]!.parts[0]).toEqual({ type: 'reasoning', content: 'Think…' })
  })

  it('validates against the output-messages schema', () => {
    for (const res of [toolUse, ended, { ...toolUse, reasoning: 'Search first.' }]) {
      const mapped = toOutputMessages(res, BIG)
      expect(mapped).toHaveLength(1)
      expect(validOutput(mapped), JSON.stringify(validOutput.errors)).toBe(true)
    }
  })
})

describe('toToolDefinitions', () => {

  it('maps a tool to a function definition without its description', () => {
    expect(toToolDefinitions(tools, BIG)).toEqual([
      { type: 'function', name: 'search', parameters: { type: 'object', properties: { q: { type: 'string', description: 'query' } } } },
    ])
  })

  it('cuts strings inside the parameters schema and validates', () => {
    const mapped = toToolDefinitions([{ name: 'search', description: 'd', inputSchema: { type: 'object', description: 'a long schema text' } }], 5)

    expect(mapped).toEqual([{ type: 'function', name: 'search', parameters: { type: 'objec…', description: 'a lon…' } }])
    expect(toToolDefinitions(tools, BIG)).toHaveLength(1)
    expect(validTools(toToolDefinitions(tools, BIG))).toBe(true)
  })
})

describe('limit', () => {

  it('cuts strings longer than the limit and keeps everything else', () => {
    const input = { abcdefgh: 'abcdefgh', exact: 'abcde', n: 123456789, ok: true, none: null, list: ['abcdefgh', 1, { deep: 'abcdefgh' }] }

    const out = limit(input, 5)

    expect(out).toEqual({ abcdefgh: 'abcde…', exact: 'abcde', n: 123456789, ok: true, none: null, list: ['abcde…', 1, { deep: 'abcde…' }] })
    expect(input.abcdefgh).toBe('abcdefgh')
    expect(input.list[2]).toEqual({ deep: 'abcdefgh' })
  })

  it('cuts strings inside class instances and toJSON results, as JSON would serialize them', () => {
    class SearchResult { constructor(readonly text: string) {} }
    const withToJSON = { toJSON: () => ({ summary: 'abcdefgh' }) }

    expect(limit({ hit: new SearchResult('abcdefgh'), extra: withToJSON, when: new Date(0) }, 5)).toEqual({
      hit: { text: 'abcde…' },
      extra: { summary: 'abcde…' },
      when: '1970-…',
    })
  })
})

describe('json', () => {

  it('serializes a plain value', () => {
    expect(json({ a: [1, 'b'] })).toBe('{"a":[1,"b"]}')
  })

  it('returns undefined for a value that cannot be serialized', () => {
    const circular: Record<string, unknown> = {}
    circular['self'] = circular

    expect(json(circular)).toBeUndefined()
    expect(json({ n: 1n })).toBeUndefined()
  })
})
