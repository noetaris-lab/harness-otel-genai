# @noetaris/harness-otel-genai

GenAI semantic-conventions extension for
[`@noetaris/harness-otel`](https://github.com/noetaris-lab/harness-otel).

## Overview

`genai()` is an extension for the harness OpenTelemetry bridge. It records LLM calls and tool calls
following the OpenTelemetry **GenAI semantic conventions**: an `invoke_agent` root, `chat` and
`execute_tool` spans, the GenAI client, agent and tool metrics, and — only if you turn it on — the
prompts, completions and tool arguments.

The conventions it follows are those of
[`open-telemetry/semantic-conventions-genai`](https://github.com/open-telemetry/semantic-conventions-genai)
**at commit `b31e9e8ea26ac1c086d3313d474e31d7c3f391ae`** (2026-09-30). That repository has no
release yet, and names may still change there; this package follows that commit until it is
updated on purpose.

## Installation

```sh
pnpm add @noetaris/harness-otel-genai
```

Peer dependencies:

```sh
pnpm add @noetaris/harness @noetaris/harness-otel @opentelemetry/api
```

Requires `@noetaris/harness-otel` 0.7.0 or later and `@opentelemetry/api` 1.7.0 or later (the
metrics pass their bucket boundaries as `advice`). Requires Node.js ≥ 22.

## Usage

```ts
import { createOtelObserver } from '@noetaris/harness-otel'
import { genai } from '@noetaris/harness-otel-genai'
import { trace, metrics } from '@opentelemetry/api'

const observer = createOtelObserver(trace.getTracer('my-agent'), {
  meterProvider: metrics.getMeterProvider(), // omit to record spans only
  extensions: [genai()],
})

// the LLM adapter is provided when the agent is created (createAgent)
await agent.run({ input: 'Hello' }, { observer })
```

LLM adapters report their calls on their own (`"llm.request"`, then `"llm.response"` or
`"llm.error"`); tool calls are reported with `runTool` from
[`@noetaris/harness-types`](https://github.com/noetaris-lab/harness-types). One `genai()` value can be
passed to several observers: each observer gets its own instruments and state.

For which span is active where, and when you need a context manager, see
[Active context](https://github.com/noetaris-lab/harness-otel#active-context) in the bridge's README.

## Spans

| Span | Kind | Attributes |
|---|---|---|
| `invoke_agent {agentId}` — the root span, renamed | INTERNAL | `gen_ai.operation.name` = `invoke_agent`, `gen_ai.agent.name` = the agent id, `gen_ai.conversation.id` = the session id (plus the bridge's `harness.*` attributes) |
| `chat {modelId}` | CLIENT | at start: `gen_ai.operation.name` = `chat`, `gen_ai.provider.name`, `gen_ai.request.model`, `gen_ai.conversation.id`; at the end: `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.reasoning.output_tokens`, `gen_ai.usage.cache_read.input_tokens` and `gen_ai.usage.cache_write.input_tokens` (each of these three only when the adapter reports it), `harness.usage.cache_write.<ttl>.input_tokens` per cache TTL when the adapter reports the split (e.g. `harness.usage.cache_write.5m.input_tokens`), `gen_ai.response.finish_reasons` |
| `execute_tool {toolName}` | INTERNAL | at start: `gen_ai.operation.name` = `execute_tool`, `gen_ai.tool.name`, `gen_ai.agent.name`, `gen_ai.tool.call.id`, `gen_ai.conversation.id` |

- The attributes that matter for sampling are set when the span starts, so a sampler sees them.
- A `chat` span is paired with its response by the call's `callId`, so concurrent calls (e.g. in
  parallel fork branches) never cross.
- `gen_ai.response.finish_reasons` maps the adapter's stop reason: `end` → `stop`, `tool_use` →
  `tool_call`, `max_tokens` → `length`, `refusal` → `content_filter`.
- A call that fails (`"llm.error"`) or a tool that throws ends its span with ERROR status and
  `error.type`: a `DOMException`'s name — `AbortError` for a call cancelled through its `signal`,
  `TimeoutError` for `AbortSignal.timeout()` — else the error's class name, or `_OTHER`. The same
  value goes on the duration metrics. The root's error status comes from the bridge.
- `gen_ai.usage.input_tokens` is the total input, cached tokens included; the two cache attributes
  are parts of it. `gen_ai.usage.reasoning.output_tokens` is a part of
  `gen_ai.usage.output_tokens`. `0` is recorded; a count the adapter does not report is left out.
- The `harness.usage.cache_write.<ttl>.input_tokens` attributes are parts of
  `gen_ai.usage.cache_write.input_tokens`, one per TTL label the adapter reports. A split that is not
  an object of counts, or does not add up to the total, is ignored: only the total is set.
- A call or tool that never reports back is ended with its run.

The adapters report these provider names: `anthropic`, `openai`, `gcp.gemini`, `ollama`; their
mock LLMs report `mock`.

## Metrics

Requires the observer's `meterProvider`. The meter is `@noetaris/harness-otel-genai` with the
package's version; histograms carry the bucket boundaries the conventions recommend.

| Metric | Instrument | Unit | Recorded | Attributes |
|---|---|---|---|---|
| `gen_ai.client.operation.duration` | histogram | `s` | each chat call, ok or failed | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model`, `error.type` on failure |
| `gen_ai.client.inference.usage.input_tokens` / `.output_tokens` | counter | `{token}` | each `"llm.response"` | the three above + `gen_ai.token.modality` = `unknown` |
| `gen_ai.client.inference.usage.cache_read.input_tokens` / `.cache_write.input_tokens` | counter | `{token}` | each `"llm.response"` that carries that count; cache writes once per TTL when the adapter reports the split | same as the input counter; cache writes split by TTL add `harness.cache.ttl` = the TTL label |
| `gen_ai.client.inference.usage.reasoning.output_tokens` | counter | `{token}` | each `"llm.response"` with a reasoning count above `0` | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model` |
| `gen_ai.client.inference.operation.input_tokens` / `.output_tokens` | histogram | `{token}` | each `"llm.response"` | `gen_ai.operation.name`, `gen_ai.provider.name`, `gen_ai.request.model` |
| `gen_ai.invoke_agent.duration` | histogram | `s` | end of each top-level run | `gen_ai.agent.name`, `error.type` when the run failed |
| `gen_ai.invoke_agent.inference_calls` | histogram | `{inference_call}` | end of each top-level run | `gen_ai.agent.name` |
| `gen_ai.invoke_agent.tool_calls` | histogram | `{tool_call}` | end of each top-level run | `gen_ai.agent.name` |
| `gen_ai.execute_tool.duration` | histogram | `s` | each tool call | `gen_ai.tool.name`, `gen_ai.agent.name`, `error.type` on failure |

- The cache counters are parts of the input counter. Which counts an adapter reports: Anthropic
  both; OpenAI read always, write when OpenAI reports it; Gemini read only; Ollama none. A count
  that is not reported adds nothing (it is unknown, not `0`).
- The reasoning counter is a part of the output counter. OpenAI and Gemini report the count;
  Anthropic and Ollama do not. The conventions allow only counts above `0` and no
  `gen_ai.token.modality` on it.
- Cache writes split by TTL: Anthropic reports `5m` and `1h`; OpenAI reports `30m` when it reports
  writes (from `@noetaris/harness-openai` 0.11.0). Summing the cache-write counter over
  `harness.cache.ttl` gives the total. A split that is malformed or does not add up to the total is
  ignored, and the total is added once without the attribute, as for an adapter that reports no
  split. The GenAI conventions define no cache TTL attribute, hence the `harness.*` names.
- The call counts include failed calls, and the calls made in fork branches count toward their run.
- A sub agent is its own run: its calls count toward the sub agent, not the caller.
- Each run segment (a resume is a new run) records once. A run abandoned by a restart records
  nothing.

## Content capture

Prompts, completions, tool arguments and tool results are **not** recorded by default. Content
reaches a span only when **both** the code that produces it and this extension allow it:

| Content | Producer switch (default off) | `genai()` option (default off) | Attribute |
|---|---|---|---|
| request messages and tool definitions | the adapter's `captureIO` option | `captureInputs` | `gen_ai.input.messages`, `gen_ai.tool.definitions` on `chat` |
| system prompt (the `system` option of `invoke`) | the adapter's `captureIO` option | `captureInputs` | `gen_ai.system_instructions` on `chat` |
| response, its reasoning text included (as a `reasoning` part) | the adapter's `captureIO` option | `captureOutputs` | `gen_ai.output.messages` on `chat` |
| tool arguments and result | `runTool`'s `captureIO` option | `captureToolIO` | `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` on `execute_tool` |

```ts
const llm = new Claude('claude-sonnet-4-6', { captureIO: true })
const observer = createOtelObserver(tracer, {
  extensions: [genai({ captureInputs: true, captureOutputs: true, maxContentLength: 4096 })],
})
```

- Values are JSON strings in the shapes of the conventions' schemas (`role` / `parts` messages; tool
  definitions as `{ type: 'function', name, parameters }`, without the description; system
  instructions as an array of `{ type: 'text', content }` parts, one per text block, or one for a
  string).
- `maxContentLength` (default `8192`) limits **each string** inside the value: a longer string keeps
  that many characters plus `…`, and the JSON stays valid. An image longer than the limit keeps its
  part (`type`, `modality`, `mime_type`) but its `content` becomes `…`.
- A value that cannot be turned into JSON (a cycle, a `BigInt`) is skipped.
- A tool's result is recorded only when the tool succeeded. A tool's error is never gated: a failed
  tool always gets ERROR status.

> **Privacy.** Prompts, system instructions, completions, tool arguments and images often contain personal or
> confidential data, and the spans carry them to wherever your traces are stored. Keep capture off
> in production unless that storage is allowed to hold such data and its access is restricted
> accordingly. Truncation limits size, not sensitivity.

## Not implemented

- `invoke_workflow`: the root is always `invoke_agent`, also for a graph of steps.
- Reasoning token metrics and attributes; streaming metrics (time to first chunk, time per output
  chunk).
- Per-modality cache counts (`gen_ai.usage.text.cache_read.input_tokens` and the like): the
  adapters do not split tokens by modality.
- `gen_ai.tool.type`, `gen_ai.tool.description`, `gen_ai.response.model`, `gen_ai.response.id` and
  `server.*`: the harness events do not carry them.

## Related Packages

- [`@noetaris/harness-otel`](https://github.com/noetaris-lab/harness-otel) — the OpenTelemetry bridge this extension plugs into
- [`@noetaris/harness-types`](https://github.com/noetaris-lab/harness-types) — the LLM event contract and `runTool`

## License

MIT
