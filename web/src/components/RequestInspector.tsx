import { useMemo, useState } from 'react'
import {
  AlertCircle,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Eye,
  FileText,
  Loader2,
  RotateCcw,
  Terminal,
  X,
  Zap,
} from 'lucide-react'
import type { PlaygroundResponse, RequestLog, ShadowPair } from '../api/types'
import { CopyButton, DeltaBadge, fmtMs, fmtSec, fmtTokPerSec } from './Badges'

export interface ChatMessageItem {
  role: string
  content: string
}

export interface BurstTestItem {
  index: number
  prompt: string
  maxTokens: number
  temperature: number
  enableThinking: boolean
  logicalModel: string
  status: 'pending' | 'running' | 'completed' | 'error'
  response?: PlaygroundResponse
  error?: string
  completedAt?: string
}

export function extractChatMessages(
  payload?: Record<string, unknown> | null,
): ChatMessageItem[] {
  if (!payload || !Array.isArray(payload.messages)) return []
  const out: ChatMessageItem[] = []
  for (const item of payload.messages) {
    if (!item || typeof item !== 'object') continue
    const obj = item as Record<string, unknown>
    const role = typeof obj.role === 'string' ? obj.role : 'user'
    const rawContent = obj.content
    let content = ''
    if (typeof rawContent === 'string') {
      content = rawContent
    } else if (Array.isArray(rawContent)) {
      content = rawContent
        .map((part) => {
          if (typeof part === 'string') return part
          if (part && typeof part === 'object' && 'text' in part) {
            return String((part as { text: unknown }).text ?? '')
          }
          return JSON.stringify(part)
        })
        .join('\n')
    } else if (rawContent !== undefined && rawContent !== null) {
      content = String(rawContent)
    }
    out.push({ role, content })
  }
  return out
}

export function extractRequestParams(
  payload?: Record<string, unknown> | null,
): { label: string; value: string }[] {
  if (!payload) return []
  const pills: { label: string; value: string }[] = []
  if (typeof payload.max_tokens === 'number') {
    pills.push({ label: 'max_tokens', value: String(payload.max_tokens) })
  }
  if (typeof payload.temperature === 'number') {
    pills.push({ label: 'temp', value: String(payload.temperature) })
  }
  if (typeof payload.top_p === 'number') {
    pills.push({ label: 'top_p', value: String(payload.top_p) })
  }
  if (typeof payload.stream === 'boolean') {
    pills.push({ label: 'stream', value: payload.stream ? 'SSE' : 'JSON' })
  }
  const ctKwargs = payload.chat_template_kwargs
  if (ctKwargs && typeof ctKwargs === 'object' && 'enable_thinking' in ctKwargs) {
    const thinking = Boolean((ctKwargs as Record<string, unknown>).enable_thinking)
    pills.push({ label: 'thinking', value: thinking ? 'on' : 'off' })
  }
  return pills
}

export function FinishReasonBadge({ reason }: { reason?: string | null }) {
  if (!reason) return null
  const cls =
    reason === 'stop'
      ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
      : reason === 'length'
        ? 'border-amber-500/30 bg-amber-500/10 text-amber-300'
        : 'border-zinc-700 bg-zinc-800 text-zinc-300'
  return (
    <span
      title={
        reason === 'length'
          ? 'Generation stopped because max_tokens limit was reached'
          : `Finish reason: ${reason}`
      }
      className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${cls}`}
    >
      finish: {reason}
    </span>
  )
}

export interface NormalizedInspectableRequest {
  traceId: string
  logicalModel: string
  endpointName: string
  endpointId: string
  implId: string
  servedModelId?: string
  role: 'primary' | 'shadow'
  success: boolean
  statusCode: number | null
  finishReason?: string | null
  error: string | null
  stream: boolean
  ttftMs: number | null
  tpotMs: number | null
  latencyS: number
  promptTokens: number
  completionTokens: number
  outputTokPerS: number | null
  promptText: string
  responseText: string
  reasoningText: string
  isLegacyPreviewOnly: boolean
  requestPayload: Record<string, unknown> | null
  createdAt?: string
}

export function normalizeRequestLog(req: RequestLog): NormalizedInspectableRequest {
  const hasFullResponse = Boolean(req.response_content && req.response_content.length > 0)
  const responseText = hasFullResponse ? req.response_content! : req.response_preview || ''
  const derivedTps =
    req.output_tok_per_s ??
    (req.latency_s > 0 && req.completion_tokens > 0
      ? req.completion_tokens / req.latency_s
      : null)

  return {
    traceId: req.trace_id,
    logicalModel: req.logical_model,
    endpointName: req.endpoint_name || req.endpoint_id,
    endpointId: req.endpoint_id,
    implId: req.impl_id,
    servedModelId: req.served_model_id || undefined,
    role: req.role,
    success: req.success,
    statusCode: req.status_code,
    finishReason: req.finish_reason,
    error: req.error,
    stream: req.stream,
    ttftMs: req.ttft_ms,
    tpotMs: req.tpot_ms,
    latencyS: req.latency_s,
    promptTokens: req.prompt_tokens,
    completionTokens: req.completion_tokens,
    outputTokPerS: derivedTps,
    promptText: req.prompt_preview || '',
    responseText,
    reasoningText: req.reasoning_content || '',
    isLegacyPreviewOnly: !hasFullResponse && !req.request_payload && Boolean(req.response_preview),
    requestPayload: req.request_payload ?? null,
    createdAt: req.created_at,
  }
}

export function normalizeBurstItem(item: BurstTestItem): NormalizedInspectableRequest | null {
  if (!item.response && !item.error) return null
  const resp = item.response
  const fallbackPayload: Record<string, unknown> = {
    model: resp?.served_model_id || item.logicalModel,
    messages: [{ role: 'user', content: item.prompt }],
    max_tokens: item.maxTokens,
    temperature: item.temperature,
    stream: true,
    chat_template_kwargs: { enable_thinking: item.enableThinking },
  }
  if (!resp) {
    return {
      traceId: `burst_${item.index + 1}`,
      logicalModel: item.logicalModel,
      endpointName: 'Gateway',
      endpointId: '',
      implId: '',
      role: 'primary',
      success: false,
      statusCode: null,
      error: item.error || 'Request failed',
      stream: true,
      ttftMs: null,
      tpotMs: null,
      latencyS: 0,
      promptTokens: 0,
      completionTokens: 0,
      outputTokPerS: null,
      promptText: item.prompt,
      responseText: '',
      reasoningText: '',
      isLegacyPreviewOnly: false,
      requestPayload: fallbackPayload,
      createdAt: item.completedAt,
    }
  }
  const derivedTps =
    resp.latency_s > 0 && resp.completion_tokens > 0
      ? resp.completion_tokens / resp.latency_s
      : null
  return {
    traceId: resp.trace_id,
    logicalModel: resp.logical_model,
    endpointName: resp.primary_endpoint_name || resp.primary_endpoint_id,
    endpointId: resp.primary_endpoint_id,
    implId: resp.primary_impl_id,
    servedModelId: resp.served_model_id || undefined,
    role: 'primary',
    success: true,
    statusCode: 200,
    finishReason: resp.finish_reason,
    error: null,
    stream: true,
    ttftMs: resp.ttft_ms,
    tpotMs: resp.tpot_ms,
    latencyS: resp.latency_s,
    promptTokens: resp.prompt_tokens,
    completionTokens: resp.completion_tokens,
    outputTokPerS: derivedTps,
    promptText: item.prompt,
    responseText: resp.content,
    reasoningText: resp.reasoning || '',
    isLegacyPreviewOnly: false,
    requestPayload: resp.request_payload ?? fallbackPayload,
    createdAt: item.completedAt,
  }
}

export function RequestDetailPanel({
  item,
  shadowPair,
  onJumpToShadowPair,
}: {
  item: NormalizedInspectableRequest
  shadowPair?: ShadowPair | null
  onJumpToShadowPair?: (traceId: string) => void
}) {
  const [viewMode, setViewMode] = useState<'formatted' | 'json'>('formatted')
  const [showReasoning, setShowReasoning] = useState(false)

  const messages = useMemo(
    () => extractChatMessages(item.requestPayload),
    [item.requestPayload],
  )
  const paramPills = useMemo(
    () => extractRequestParams(item.requestPayload),
    [item.requestPayload],
  )

  const requestCopyText = useMemo(() => {
    if (messages.length > 0) {
      return messages.map((m) => `[${m.role}]\n${m.content}`).join('\n\n')
    }
    return item.promptText
  }, [messages, item.promptText])

  const requestJsonStr = useMemo(() => {
    if (item.requestPayload) {
      return JSON.stringify(item.requestPayload, null, 2)
    }
    return JSON.stringify(
      {
        logical_model: item.logicalModel,
        served_model_id: item.servedModelId || undefined,
        stream: item.stream,
        prompt_preview: item.promptText,
        _note: 'Full request payload was not captured for this earlier request',
      },
      null,
      2,
    )
  }, [item])

  const responseJsonStr = useMemo(() => {
    return JSON.stringify(
      {
        trace_id: item.traceId,
        role: item.role,
        endpoint: {
          id: item.endpointId,
          name: item.endpointName,
          impl_id: item.implId,
          served_model_id: item.servedModelId || undefined,
        },
        status_code: item.statusCode,
        success: item.success,
        finish_reason: item.finishReason ?? undefined,
        error: item.error ?? undefined,
        timings: {
          ttft_ms: item.ttftMs,
          tpot_ms: item.tpotMs,
          latency_s: item.latencyS,
          output_tok_per_s:
            item.outputTokPerS !== null ? Number(item.outputTokPerS.toFixed(2)) : null,
        },
        usage: {
          prompt_tokens: item.promptTokens,
          completion_tokens: item.completionTokens,
          total_tokens: item.promptTokens + item.completionTokens,
        },
        content: item.responseText,
        reasoning: item.reasoningText || undefined,
      },
      null,
      2,
    )
  }, [item])

  return (
    <div className="space-y-3.5">
      {/* Metadata & View Toggle Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 pb-2.5">
        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          <span className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-zinc-300">
            <span className="text-zinc-500">trace:</span>
            <span>{item.traceId}</span>
          </span>
          <CopyButton value={item.traceId} className="px-1.5 py-0.5 text-[10px]" />
          {item.servedModelId ? (
            <span className="rounded border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-zinc-400">
              upstream: <span className="text-zinc-200">{item.servedModelId}</span>
            </span>
          ) : null}
          <span className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
            {item.stream ? 'SSE stream' : 'JSON'}
          </span>
          <FinishReasonBadge reason={item.finishReason} />
          {shadowPair && onJumpToShadowPair ? (
            <button
              type="button"
              onClick={() => onJumpToShadowPair(item.traceId)}
              className="inline-flex items-center gap-1 rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-0.5 text-[10px] font-medium text-cyan-200 transition hover:bg-cyan-500/20"
            >
              <Eye className="h-3 w-3 text-cyan-400" />
              <span>View Shadow Pair</span>
            </button>
          ) : null}
        </div>

        <div className="inline-flex items-center rounded-lg border border-zinc-800 bg-zinc-900 p-0.5">
          <button
            type="button"
            onClick={() => setViewMode('formatted')}
            className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
              viewMode === 'formatted'
                ? 'bg-zinc-800 text-zinc-100'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <FileText className="h-3 w-3" />
            <span>Formatted</span>
          </button>
          <button
            type="button"
            onClick={() => setViewMode('json')}
            className={`inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
              viewMode === 'json'
                ? 'bg-zinc-800 text-zinc-100'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <Code2 className="h-3 w-3" />
            <span>Raw JSON</span>
          </button>
        </div>
      </div>

      {/* Telemetry Strip */}
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
        <div className="rounded-lg border border-zinc-800/90 bg-zinc-900/70 px-3 py-2">
          <div className="text-[10px] uppercase tracking-wider text-zinc-500">TTFT</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-zinc-100">
            {fmtMs(item.ttftMs)}
          </div>
        </div>
        <div className="rounded-lg border border-zinc-800/90 bg-zinc-900/70 px-3 py-2">
          <div className="text-[10px] uppercase tracking-wider text-zinc-500">TPOT</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-cyan-300">
            {fmtMs(item.tpotMs, 2)}
          </div>
        </div>
        <div className="rounded-lg border border-zinc-800/90 bg-zinc-900/70 px-3 py-2">
          <div className="text-[10px] uppercase tracking-wider text-zinc-500">E2E Latency</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-zinc-100">
            {fmtSec(item.latencyS)}
          </div>
        </div>
        <div className="rounded-lg border border-zinc-800/90 bg-zinc-900/70 px-3 py-2">
          <div className="text-[10px] uppercase tracking-wider text-zinc-500">Throughput</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-emerald-300">
            {fmtTokPerSec(item.outputTokPerS)}
          </div>
        </div>
        <div className="rounded-lg border border-zinc-800/90 bg-zinc-900/70 px-3 py-2">
          <div className="text-[10px] uppercase tracking-wider text-zinc-500">Tokens (In → Out)</div>
          <div className="mt-0.5 font-mono text-xs font-semibold text-zinc-200">
            {item.promptTokens} → {item.completionTokens}
            <span className="ml-1 text-[10px] font-normal text-zinc-500">
              ({item.promptTokens + item.completionTokens})
            </span>
          </div>
        </div>
      </div>

      {viewMode === 'formatted' ? (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          {/* Request Panel */}
          <div className="flex flex-col rounded-lg border border-zinc-800 bg-zinc-900/70">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 px-3.5 py-2">
              <div className="flex items-center gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-indigo-300">
                  Request
                </span>
                {paramPills.length > 0 ? (
                  <div className="flex flex-wrap items-center gap-1">
                    {paramPills.map((p) => (
                      <span
                        key={p.label}
                        className="rounded bg-zinc-950 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400 border border-zinc-800"
                      >
                        {p.label}=<span className="text-zinc-200">{p.value}</span>
                      </span>
                    ))}
                  </div>
                ) : null}
              </div>
              {requestCopyText ? (
                <CopyButton
                  value={requestCopyText}
                  label="Copy"
                  className="px-2 py-0.5 text-[10px]"
                />
              ) : null}
            </div>

            <div className="max-h-72 overflow-y-auto p-3.5 space-y-2.5">
              {messages.length > 0 ? (
                messages.map((m, idx) => (
                  <div
                    key={`${m.role}-${idx}`}
                    className="rounded-md border border-zinc-800/80 bg-zinc-950/70 p-2.5"
                  >
                    <div className="mb-1 flex items-center justify-between">
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[9px] font-semibold uppercase ${
                          m.role === 'system'
                            ? 'bg-amber-500/15 text-amber-300'
                            : m.role === 'assistant'
                              ? 'bg-emerald-500/15 text-emerald-300'
                              : 'bg-indigo-500/15 text-indigo-300'
                        }`}
                      >
                        {m.role}
                      </span>
                      <span className="font-mono text-[10px] text-zinc-600">
                        {m.content.length} chars
                      </span>
                    </div>
                    <p className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-200">
                      {m.content || '(empty)'}
                    </p>
                  </div>
                ))
              ) : (
                <p className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-200">
                  {item.promptText || '(no prompt captured)'}
                </p>
              )}
            </div>
          </div>

          {/* Response Panel */}
          <div className="flex flex-col rounded-lg border border-zinc-800 bg-zinc-900/70">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 px-3.5 py-2">
              <div className="flex items-center gap-2">
                <span
                  className={`text-[10px] font-semibold uppercase tracking-wider ${
                    item.role === 'shadow' ? 'text-cyan-300' : 'text-emerald-300'
                  }`}
                >
                  {item.role === 'shadow' ? 'Shadow Response' : 'Response'}
                </span>
                <span className="font-mono text-[10px] text-zinc-500">
                  {item.endpointName} ({item.implId})
                </span>
              </div>
              {item.responseText ? (
                <CopyButton
                  value={item.responseText}
                  label="Copy"
                  className="px-2 py-0.5 text-[10px]"
                />
              ) : null}
            </div>

            <div className="max-h-72 overflow-y-auto p-3.5 space-y-2.5">
              {item.error ? (
                <div className="flex items-start gap-2 rounded-md border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
                  <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
                  <span className="break-all">{item.error}</span>
                </div>
              ) : null}

              {item.reasoningText ? (
                <div className="rounded-md border border-zinc-800 bg-zinc-950/70">
                  <button
                    type="button"
                    onClick={() => setShowReasoning((v) => !v)}
                    className="flex w-full items-center justify-between px-2.5 py-1.5 text-[11px] text-zinc-400 hover:text-zinc-200"
                  >
                    <span className="flex items-center gap-1.5">
                      <Brain className="h-3.5 w-3.5 text-indigo-400" />
                      Reasoning Trace ({item.reasoningText.length} chars)
                    </span>
                    {showReasoning ? (
                      <ChevronDown className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5" />
                    )}
                  </button>
                  {showReasoning ? (
                    <pre className="max-h-40 overflow-auto border-t border-zinc-800 p-2.5 whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-zinc-400">
                      {item.reasoningText}
                    </pre>
                  ) : null}
                </div>
              ) : null}

              {!item.error || item.responseText ? (
                <div className="rounded-md border border-zinc-800/80 bg-zinc-950/70 p-3">
                  <p className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-100">
                    {item.responseText || '(empty completion)'}
                  </p>
                </div>
              ) : null}

              {item.isLegacyPreviewOnly ? (
                <p className="text-[10px] text-zinc-500">
                  Showing stored preview (up to 500 chars) from before full-payload logging was enabled.
                </p>
              ) : null}
            </div>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/70">
            <div className="flex items-center justify-between border-b border-zinc-800/80 px-3.5 py-2">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-indigo-300">
                Request Payload JSON
              </span>
              <CopyButton value={requestJsonStr} label="Copy JSON" className="px-2 py-0.5 text-[10px]" />
            </div>
            <pre className="max-h-72 overflow-auto p-3 font-mono text-[11px] leading-relaxed text-zinc-300">
              {requestJsonStr}
            </pre>
          </div>
          <div className="rounded-lg border border-zinc-800 bg-zinc-900/70">
            <div className="flex items-center justify-between border-b border-zinc-800/80 px-3.5 py-2">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
                Response &amp; Telemetry JSON
              </span>
              <CopyButton value={responseJsonStr} label="Copy JSON" className="px-2 py-0.5 text-[10px]" />
            </div>
            <pre className="max-h-72 overflow-auto p-3 font-mono text-[11px] leading-relaxed text-zinc-300">
              {responseJsonStr}
            </pre>
          </div>
        </div>
      )}
    </div>
  )
}

export function TestBurstPanel({
  items,
  running,
  onRerun,
  onDismiss,
}: {
  items: BurstTestItem[]
  running: boolean
  onRerun: () => void
  onDismiss: () => void
}) {
  const [collapsed, setCollapsed] = useState(false)
  const [selectedIndex, setSelectedIndex] = useState<number | null>(0)

  const stats = useMemo(() => {
    const completed = items.filter((i) => i.status === 'completed' && i.response)
    const failed = items.filter((i) => i.status === 'error')
    const endpointCounts = new Map<string, number>()
    let ttftSum = 0
    let ttftCount = 0
    let tpotSum = 0
    let tpotCount = 0
    let tokSum = 0
    let shadowCount = 0

    for (const it of completed) {
      const r = it.response!
      const epLabel = r.primary_endpoint_name || r.primary_impl_id
      endpointCounts.set(epLabel, (endpointCounts.get(epLabel) ?? 0) + 1)
      if (r.ttft_ms !== null && r.ttft_ms !== undefined) {
        ttftSum += r.ttft_ms
        ttftCount += 1
      }
      if (r.tpot_ms !== null && r.tpot_ms !== undefined) {
        tpotSum += r.tpot_ms
        tpotCount += 1
      }
      tokSum += r.completion_tokens
      if (r.shadow_triggered) shadowCount += 1
    }

    return {
      total: items.length,
      completedCount: completed.length,
      failedCount: failed.length,
      endpointCounts: Array.from(endpointCounts.entries()),
      avgTtft: ttftCount > 0 ? ttftSum / ttftCount : null,
      avgTpot: tpotCount > 0 ? tpotSum / tpotCount : null,
      totalOutTok: tokSum,
      shadowCount,
    }
  }, [items])

  if (items.length === 0) return null

  return (
    <section className="rounded-xl border border-cyan-500/35 bg-zinc-900/80 shadow-lg shadow-cyan-950/20">
      {/* Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-5 py-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => setCollapsed((v) => !v)}
            className="inline-flex items-center gap-1.5 text-sm font-semibold text-zinc-100 hover:text-white"
          >
            {collapsed ? (
              <ChevronRight className="h-4 w-4 text-cyan-400" />
            ) : (
              <ChevronDown className="h-4 w-4 text-cyan-400" />
            )}
            <Terminal className="h-4 w-4 text-cyan-400" />
            <span>Gateway Test Burst Inspector</span>
          </button>

          <span
            className={`rounded-full border px-2 py-0.5 font-mono text-[11px] font-medium ${
              running
                ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200'
                : stats.failedCount > 0
                  ? 'border-amber-500/40 bg-amber-500/15 text-amber-200'
                  : 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
            }`}
          >
            {running
              ? `Running ${stats.completedCount + stats.failedCount}/${stats.total}`
              : stats.failedCount > 0
                ? `${stats.completedCount}/${stats.total} ok · ${stats.failedCount} failed`
                : `${stats.completedCount}/${stats.total} passed`}
          </span>

          {stats.endpointCounts.map(([name, count]) => (
            <span
              key={name}
              className="rounded border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 text-[11px] text-indigo-200"
            >
              {name}: <strong className="font-mono">{count}</strong>
            </span>
          ))}

          {stats.avgTtft !== null ? (
            <span className="hidden font-mono text-[11px] text-zinc-400 md:inline">
              Avg TTFT <span className="text-zinc-200">{fmtMs(stats.avgTtft)}</span> · Avg TPOT{' '}
              <span className="text-cyan-300">{fmtMs(stats.avgTpot, 2)}</span> ·{' '}
              <span className="text-zinc-200">{stats.totalOutTok}</span> out tok
              {stats.shadowCount > 0 ? (
                <>
                  {' '}
                  · <span className="text-cyan-300">{stats.shadowCount} shadowed</span>
                </>
              ) : null}
            </span>
          ) : null}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onRerun}
            disabled={running}
            className="inline-flex items-center gap-1 rounded-md border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[11px] font-medium text-zinc-300 transition hover:border-cyan-500/50 hover:text-white disabled:opacity-40"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Re-run</span>
          </button>
          <button
            type="button"
            onClick={onDismiss}
            disabled={running}
            title="Dismiss burst panel"
            className="rounded-md p-1 text-zinc-500 transition hover:bg-zinc-800 hover:text-zinc-200 disabled:opacity-40"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Expandable 5-Test List */}
      {!collapsed ? (
        <div className="divide-y divide-zinc-800/70">
          {items.map((item) => {
            const isOpen = selectedIndex === item.index
            const normalized = normalizeBurstItem(item)
            const resp = item.response
            const pair = resp?.shadow_pair ?? null
            const shadowTpotDeltaPct =
              pair &&
              pair.primary_tpot_ms &&
              pair.shadow_tpot_ms &&
              pair.primary_tpot_ms > 0
                ? ((pair.shadow_tpot_ms - pair.primary_tpot_ms) / pair.primary_tpot_ms) * 100
                : null

            return (
              <div key={item.index}>
                <button
                  type="button"
                  onClick={() => setSelectedIndex(isOpen ? null : item.index)}
                  className={`flex w-full items-center justify-between gap-3 px-5 py-2.5 text-left text-xs transition ${
                    isOpen ? 'bg-zinc-800/50' : 'hover:bg-zinc-800/30'
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span className="text-zinc-500">
                      {isOpen ? (
                        <ChevronDown className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronRight className="h-3.5 w-3.5" />
                      )}
                    </span>
                    <span className="font-mono text-[11px] text-zinc-500">#{item.index + 1}</span>
                    {item.status === 'running' ? (
                      <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-cyan-400" />
                    ) : item.status === 'completed' ? (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                    ) : item.status === 'error' ? (
                      <AlertCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                    ) : (
                      <span className="h-2 w-2 shrink-0 rounded-full bg-zinc-700" />
                    )}
                    <span className="truncate font-medium text-zinc-200">{item.prompt}</span>
                  </div>

                  <div className="flex shrink-0 items-center gap-3">
                    {resp ? (
                      <>
                        <span className="hidden items-center gap-1 rounded border border-indigo-500/30 bg-indigo-500/10 px-1.5 py-0.5 text-[10px] font-medium text-indigo-200 sm:inline-flex">
                          <Zap className="h-2.5 w-2.5 text-indigo-400" />
                          {resp.primary_endpoint_name}
                        </span>
                        {resp.shadow_triggered ? (
                          <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 text-[10px] text-cyan-300">
                            +shadow
                          </span>
                        ) : null}
                        <span className="font-mono text-[11px] text-zinc-400">
                          TTFT <span className="text-zinc-200">{fmtMs(resp.ttft_ms, 0)}</span>
                        </span>
                        <span className="font-mono text-[11px] text-cyan-300">
                          {fmtMs(resp.tpot_ms, 2)}
                        </span>
                        <span className="hidden font-mono text-[11px] text-zinc-400 md:inline">
                          {fmtSec(resp.latency_s)}
                        </span>
                        <span className="font-mono text-[11px] text-zinc-300">
                          {resp.completion_tokens} tok
                        </span>
                      </>
                    ) : item.status === 'error' ? (
                      <span className="font-mono text-[11px] text-rose-400">Failed</span>
                    ) : item.status === 'running' ? (
                      <span className="font-mono text-[11px] text-cyan-300">In flight...</span>
                    ) : (
                      <span className="font-mono text-[11px] text-zinc-600">Queued</span>
                    )}
                  </div>
                </button>

                {isOpen ? (
                  <div className="border-t border-zinc-800/70 bg-zinc-950/75 px-6 py-4 space-y-4">
                    {normalized ? (
                      <>
                        <RequestDetailPanel item={normalized} />
                        {pair ? (
                          <div className="rounded-lg border border-cyan-500/30 bg-zinc-900/70 p-3.5 space-y-2.5">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="flex items-center gap-1.5 text-xs font-semibold text-cyan-300">
                                <Eye className="h-3.5 w-3.5" />
                                Shadow Mirror: {pair.shadow_endpoint_name || pair.shadow_impl_id}
                              </span>
                              <div className="flex items-center gap-2 font-mono text-[11px] text-zinc-400">
                                <span>TTFT {fmtMs(pair.shadow_ttft_ms)}</span>
                                <span>·</span>
                                <span className="text-emerald-300">
                                  TPOT {fmtMs(pair.shadow_tpot_ms, 2)}
                                </span>
                                <span>·</span>
                                <span>{pair.shadow_tokens} tok</span>
                                <DeltaBadge
                                  pct={shadowTpotDeltaPct}
                                  higherIsBetter={false}
                                  suffix="TPOT"
                                />
                              </div>
                            </div>
                            {pair.shadow_error ? (
                              <p className="font-mono text-xs text-rose-400">{pair.shadow_error}</p>
                            ) : (
                              <p className="whitespace-pre-wrap rounded-md border border-zinc-800 bg-zinc-950/70 p-2.5 text-xs leading-relaxed text-zinc-200">
                                {pair.shadow_preview || '(no shadow output captured)'}
                              </p>
                            )}
                          </div>
                        ) : null}
                      </>
                    ) : (
                      <div className="flex items-center gap-2 text-xs text-zinc-500">
                        {item.status === 'running' ? (
                          <>
                            <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" />
                            <span>Waiting for gateway response for: &ldquo;{item.prompt}&rdquo;</span>
                          </>
                        ) : (
                          <span>Queued prompt: &ldquo;{item.prompt}&rdquo;</span>
                        )}
                      </div>
                    )}
                  </div>
                ) : null}
              </div>
            )
          })}
        </div>
      ) : null}
    </section>
  )
}
