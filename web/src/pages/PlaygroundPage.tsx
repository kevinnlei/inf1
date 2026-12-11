import { useMemo, useState, type FormEvent, type KeyboardEvent } from 'react'
import {
  AlertCircle,
  Brain,
  ChevronDown,
  ChevronRight,
  Clock,
  Eye,
  Loader2,
  Send,
  Sparkles,
  Terminal,
  Zap,
} from 'lucide-react'
import { api } from '../api/client'
import type { Endpoint, LogicalModelOverview, PlaygroundResponse } from '../api/types'
import { DeltaBadge, fmtMs, fmtSec } from '../components/Badges'

interface PlaygroundPageProps {
  models: LogicalModelOverview[]
  endpoints: Endpoint[]
}

interface PlaygroundTurn {
  id: string
  prompt: string
  timestamp: string
  response: PlaygroundResponse
}

const PRESET_PROMPTS: { label: string; prompt: string }[] = [
  {
    label: 'MoE Decode Bottlenecks',
    prompt:
      'Explain why sparse Mixture-of-Experts models like Qwen3.5-35B-A3B are memory-bandwidth bound during batch-1 decode, and how W4A16 GEMV + Multi-Token Prediction improve TPOT.',
  },
  {
    label: 'CUDA Warp Optimization',
    prompt:
      'Give three concrete CUDA kernel optimization techniques for fusing RMSNorm with SiLU gating on NVIDIA A100 SM80.',
  },
  {
    label: 'Gateway Canary Design',
    prompt:
      'Summarize the trade-offs between weighted traffic splitting and asynchronous traffic shadowing when rolling out a custom inference kernel in production.',
  },
  {
    label: 'Quick Sanity Check',
    prompt: 'Respond with a 3-bullet summary of why paged attention reduces KV-cache fragmentation.',
  },
]

export function PlaygroundPage({ models, endpoints }: PlaygroundPageProps) {
  const modelChoices = useMemo(() => {
    const s = new Set<string>(['qwen35_35b_a3b'])
    models.forEach((m) => s.add(m.logical_model))
    endpoints.forEach((e) => s.add(e.logical_model))
    return Array.from(s)
  }, [models, endpoints])

  const [logicalModel, setLogicalModel] = useState<string>(modelChoices[0] ?? 'qwen35_35b_a3b')
  const [prompt, setPrompt] = useState<string>(PRESET_PROMPTS[0].prompt)
  const [systemPrompt, setSystemPrompt] = useState<string>('')
  const [showSystemPrompt, setShowSystemPrompt] = useState(false)
  const [maxTokens, setMaxTokens] = useState<number>(128)
  const [temperature, setTemperature] = useState<number>(0.7)
  const [enableThinking, setEnableThinking] = useState<boolean>(false)
  const [waitForShadowS, setWaitForShadowS] = useState<number>(5.0)

  const [sending, setSending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [history, setHistory] = useState<PlaygroundTurn[]>([])
  const [activeTurnId, setActiveTurnId] = useState<string | null>(null)
  const [showReasoning, setShowReasoning] = useState(false)

  const activeTurn = useMemo(
    () => history.find((h) => h.id === activeTurnId) ?? history[0] ?? null,
    [history, activeTurnId],
  )

  const sendPrompt = async () => {
    if (!prompt.trim() || sending) return
    setSending(true)
    setError(null)
    try {
      const resp = await api.sendPlayground({
        logical_model: logicalModel,
        prompt: prompt.trim(),
        system_prompt: systemPrompt.trim() || null,
        max_tokens: maxTokens,
        temperature,
        enable_thinking: enableThinking,
        wait_for_shadow_s: waitForShadowS,
      })
      const turn: PlaygroundTurn = {
        id: resp.trace_id || `${Date.now()}`,
        prompt: prompt.trim(),
        timestamp: new Date().toLocaleTimeString(),
        response: resp,
      }
      setHistory((prev) => [turn, ...prev].slice(0, 20))
      setActiveTurnId(turn.id)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Playground request failed')
    } finally {
      setSending(false)
    }
  }

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault()
    void sendPrompt()
  }

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault()
      void sendPrompt()
    }
  }

  const activeResp = activeTurn?.response ?? null
  const derivedTokPerSec =
    activeResp && activeResp.latency_s > 0 && activeResp.completion_tokens > 0
      ? activeResp.completion_tokens / activeResp.latency_s
      : null

  const shadowPair = activeResp?.shadow_pair ?? null
  const shadowTpotDeltaPct =
    shadowPair &&
    shadowPair.primary_tpot_ms &&
    shadowPair.shadow_tpot_ms &&
    shadowPair.primary_tpot_ms > 0
      ? ((shadowPair.shadow_tpot_ms - shadowPair.primary_tpot_ms) / shadowPair.primary_tpot_ms) *
        100
      : null

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
      {/* Left: Composer & Controls */}
      <section className="space-y-4 xl:col-span-5">
        <form
          onSubmit={handleSubmit}
          className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-5 space-y-4"
        >
          <div className="flex items-center justify-between border-b border-zinc-800 pb-3">
            <div>
              <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                <Terminal className="h-4 w-4 text-indigo-400" />
                <span>Gateway Playground</span>
              </h2>
              <p className="mt-0.5 text-xs text-zinc-500">
                Routes through live traffic split &amp; dark-launch shadow policy
              </p>
            </div>
          </div>

          {error ? (
            <div className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
              <span>{error}</span>
            </div>
          ) : null}

          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-300">Logical Model</label>
            <select
              value={logicalModel}
              onChange={(e) => setLogicalModel(e.target.value)}
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
            >
              {modelChoices.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>

          {/* Preset Prompt Chips */}
          <div>
            <div className="mb-1.5 text-[11px] font-medium text-zinc-400">Quick Presets</div>
            <div className="flex flex-wrap gap-1.5">
              {PRESET_PROMPTS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  onClick={() => setPrompt(p.prompt)}
                  className="rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-[11px] text-zinc-300 transition hover:border-indigo-500/50 hover:text-white"
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          {/* Collapsible System Prompt */}
          <div>
            <button
              type="button"
              onClick={() => setShowSystemPrompt((v) => !v)}
              className="flex items-center gap-1 text-xs text-zinc-400 hover:text-zinc-200"
            >
              {showSystemPrompt ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
              <span>System Prompt (optional)</span>
            </button>
            {showSystemPrompt ? (
              <textarea
                rows={2}
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                placeholder="You are a concise GPU performance engineer."
                className="mt-2 w-full rounded-lg border border-zinc-800 bg-zinc-950 p-2.5 text-xs text-zinc-100 placeholder-zinc-600 focus:border-indigo-500 focus:outline-none"
              />
            ) : null}
          </div>

          {/* Main Prompt */}
          <div>
            <div className="mb-1 flex items-center justify-between text-xs">
              <label className="font-medium text-zinc-300">Prompt</label>
              <span className="text-[10px] text-zinc-500">⌘/Ctrl + Enter to send</span>
            </div>
            <textarea
              rows={5}
              required
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Enter your prompt..."
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 p-3 text-xs leading-relaxed text-zinc-100 placeholder-zinc-600 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          {/* Generation Controls */}
          <div className="grid grid-cols-2 gap-3">
            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="text-zinc-400">Max Tokens</span>
                <span className="font-mono text-zinc-200">{maxTokens}</span>
              </div>
              <input
                type="range"
                min={16}
                max={1024}
                step={16}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number.parseInt(e.target.value, 10))}
                className="w-full cursor-pointer accent-indigo-500"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-xs">
                <span className="text-zinc-400">Temperature</span>
                <span className="font-mono text-zinc-200">{temperature.toFixed(1)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number.parseFloat(e.target.value))}
                className="w-full cursor-pointer accent-indigo-500"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={enableThinking}
                onChange={(e) => setEnableThinking(e.target.checked)}
                className="h-4 w-4 rounded border-zinc-700 bg-zinc-950 text-indigo-500"
              />
              <Brain className="h-3.5 w-3.5 text-indigo-400" />
              <span>Enable Thinking</span>
            </label>

            <div className="flex items-center gap-1.5 text-xs text-zinc-400">
              <span>Shadow wait:</span>
              <input
                type="number"
                min={0}
                max={30}
                step={1}
                value={waitForShadowS}
                onChange={(e) =>
                  setWaitForShadowS(Math.max(0, Number.parseFloat(e.target.value) || 0))
                }
                className="w-14 rounded border border-zinc-800 bg-zinc-950 px-2 py-1 text-right font-mono text-xs text-zinc-200 focus:border-cyan-500 focus:outline-none"
              />
              <span>s</span>
            </div>
          </div>

          <button
            type="submit"
            disabled={sending || !prompt.trim()}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-500 px-4 py-2.5 text-xs font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {sending ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            <span>{sending ? 'Routing via Gateway...' : 'Send via Gateway'}</span>
          </button>
        </form>

        {/* Session History */}
        {history.length > 0 ? (
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60">
            <div className="border-b border-zinc-800 px-4 py-2.5 text-xs font-semibold text-zinc-300">
              Session Routing History ({history.length})
            </div>
            <div className="max-h-64 divide-y divide-zinc-800/70 overflow-y-auto">
              {history.map((turn) => {
                const selected = activeTurn?.id === turn.id
                return (
                  <button
                    key={turn.id}
                    type="button"
                    onClick={() => setActiveTurnId(turn.id)}
                    className={`w-full px-4 py-2.5 text-left transition ${
                      selected ? 'bg-indigo-500/10' : 'hover:bg-zinc-800/40'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 text-[11px]">
                      <div className="flex items-center gap-1.5">
                        <span className="font-semibold text-indigo-300">
                          {turn.response.primary_endpoint_name}
                        </span>
                        <span className="font-mono text-zinc-500">
                          ({turn.response.primary_impl_id})
                        </span>
                        {turn.response.shadow_triggered ? (
                          <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] text-cyan-300">
                            +shadow
                          </span>
                        ) : null}
                      </div>
                      <span className="font-mono text-zinc-500">{turn.timestamp}</span>
                    </div>
                    <div className="mt-1 truncate text-xs text-zinc-400">{turn.prompt}</div>
                  </button>
                )
              })}
            </div>
          </div>
        ) : null}
      </section>

      {/* Right: Response & Primary vs Shadow Inspector */}
      <section className="space-y-4 xl:col-span-7">
        {!activeResp ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-zinc-800 bg-zinc-900/50 px-6 py-24 text-center">
            <Sparkles className="h-9 w-9 text-zinc-600" />
            <p className="mt-3 text-sm font-medium text-zinc-300">
              Send a prompt through the Gateway
            </p>
            <p className="mt-1 max-w-md text-xs text-zinc-500">
              Inspect exact routing decisions (endpoint, implementation, trace ID), streaming
              latency metrics, and side-by-side Primary vs Shadow outputs when dark launch is
              enabled.
            </p>
          </div>
        ) : (
          <>
            {/* Routing + Telemetry Strip */}
            <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-0.5 text-xs font-semibold text-indigo-200">
                    <Zap className="h-3 w-3 text-indigo-400" />
                    {activeResp.primary_endpoint_name}
                  </span>
                  <span className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 font-mono text-[11px] text-zinc-300">
                    impl: {activeResp.primary_impl_id}
                  </span>
                  {activeResp.shadow_triggered ? (
                    <span className="inline-flex items-center gap-1 rounded-full border border-cyan-500/40 bg-cyan-500/15 px-2.5 py-0.5 text-[11px] font-medium text-cyan-200">
                      <Eye className="h-3 w-3 text-cyan-400" />
                      Shadow Triggered
                    </span>
                  ) : null}
                </div>
                <span className="font-mono text-[11px] text-zinc-500">
                  trace: {activeResp.trace_id}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-zinc-500">TTFT</div>
                  <div className="mt-0.5 font-mono text-sm font-semibold text-zinc-100">
                    {fmtMs(activeResp.ttft_ms)}
                  </div>
                </div>
                <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-zinc-500">TPOT</div>
                  <div className="mt-0.5 font-mono text-sm font-semibold text-cyan-300">
                    {fmtMs(activeResp.tpot_ms, 2)}
                  </div>
                </div>
                <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-zinc-500">E2E</div>
                  <div className="mt-0.5 font-mono text-sm font-semibold text-zinc-100">
                    {fmtSec(activeResp.latency_s)}
                  </div>
                </div>
                <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-zinc-500">Throughput</div>
                  <div className="mt-0.5 font-mono text-sm font-semibold text-emerald-300">
                    {derivedTokPerSec ? `${derivedTokPerSec.toFixed(1)} t/s` : '—'}
                  </div>
                </div>
                <div className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
                  <div className="text-[10px] uppercase tracking-wider text-zinc-500">Tokens</div>
                  <div className="mt-0.5 font-mono text-sm font-semibold text-zinc-200">
                    {activeResp.prompt_tokens} → {activeResp.completion_tokens}
                  </div>
                </div>
              </div>

              {/* Optional Reasoning Block */}
              {activeResp.reasoning ? (
                <div className="rounded-lg border border-zinc-800 bg-zinc-950/70">
                  <button
                    type="button"
                    onClick={() => setShowReasoning((v) => !v)}
                    className="flex w-full items-center justify-between px-3 py-2 text-xs text-zinc-400 hover:text-zinc-200"
                  >
                    <span className="flex items-center gap-1.5">
                      <Brain className="h-3.5 w-3.5 text-indigo-400" />
                      Reasoning Trace ({activeResp.reasoning.length} chars)
                    </span>
                    {showReasoning ? (
                      <ChevronDown className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5" />
                    )}
                  </button>
                  {showReasoning ? (
                    <pre className="max-h-48 overflow-auto border-t border-zinc-800 p-3 whitespace-pre-wrap font-mono text-[11px] text-zinc-400">
                      {activeResp.reasoning}
                    </pre>
                  ) : null}
                </div>
              ) : null}

              {/* Primary Output */}
              <div>
                <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                  Primary Response
                </div>
                <div className="rounded-xl border border-zinc-800 bg-zinc-950 p-4 text-sm leading-relaxed whitespace-pre-wrap text-zinc-100">
                  {activeResp.content || '(empty completion)'}
                </div>
              </div>
            </div>

            {/* Side-by-Side Primary vs Shadow Card */}
            {activeResp.shadow_triggered ? (
              <div className="rounded-xl border border-cyan-500/40 bg-zinc-900/70 p-5 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-3">
                  <div className="flex items-center gap-2">
                    <Eye className="h-4 w-4 text-cyan-400" />
                    <h3 className="text-sm font-semibold text-zinc-100">
                      Primary vs Shadow Side-by-Side
                    </h3>
                  </div>
                  {shadowTpotDeltaPct !== null ? (
                    <DeltaBadge
                      pct={shadowTpotDeltaPct}
                      higherIsBetter={false}
                      suffix="Shadow TPOT"
                    />
                  ) : null}
                </div>

                {!shadowPair ? (
                  <div className="flex items-center gap-2 rounded-lg border border-zinc-800 bg-zinc-950/70 p-3 text-xs text-zinc-400">
                    <Clock className="h-4 w-4 text-cyan-400" />
                    <span>
                      Shadow request was dispatched asynchronously and is still completing (check
                      the Traffic &amp; Shadow page to view it once logged).
                    </span>
                  </div>
                ) : (
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    <div className="rounded-xl border border-indigo-500/30 bg-zinc-950/80 p-4 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-indigo-300">
                          Primary: {shadowPair.primary_endpoint_name || activeResp.primary_endpoint_name}
                        </span>
                        <span className="font-mono text-[11px] text-zinc-500">
                          {shadowPair.primary_impl_id}
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
                        <div className="rounded bg-zinc-900 px-2 py-1">
                          <span className="text-zinc-500">TTFT </span>
                          <span className="text-zinc-200">{fmtMs(shadowPair.primary_ttft_ms, 0)}</span>
                        </div>
                        <div className="rounded bg-zinc-900 px-2 py-1">
                          <span className="text-zinc-500">TPOT </span>
                          <span className="text-zinc-200">{fmtMs(shadowPair.primary_tpot_ms, 2)}</span>
                        </div>
                        <div className="rounded bg-zinc-900 px-2 py-1">
                          <span className="text-zinc-500">E2E </span>
                          <span className="text-zinc-200">{fmtSec(shadowPair.primary_latency_s)}</span>
                        </div>
                      </div>
                      <p className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-300">
                        {shadowPair.primary_preview || activeResp.content}
                      </p>
                    </div>

                    <div className="rounded-xl border border-cyan-500/30 bg-zinc-950/80 p-4 space-y-2.5">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-semibold text-cyan-300">
                          Shadow: {shadowPair.shadow_endpoint_name || shadowPair.shadow_endpoint_id}
                        </span>
                        <span className="font-mono text-[11px] text-zinc-500">
                          {shadowPair.shadow_impl_id}
                        </span>
                      </div>
                      <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
                        <div className="rounded bg-zinc-900 px-2 py-1">
                          <span className="text-zinc-500">TTFT </span>
                          <span className="text-cyan-200">{fmtMs(shadowPair.shadow_ttft_ms, 0)}</span>
                        </div>
                        <div className="rounded bg-zinc-900 px-2 py-1">
                          <span className="text-zinc-500">TPOT </span>
                          <span className="text-emerald-300">
                            {fmtMs(shadowPair.shadow_tpot_ms, 2)}
                          </span>
                        </div>
                        <div className="rounded bg-zinc-900 px-2 py-1">
                          <span className="text-zinc-500">E2E </span>
                          <span className="text-cyan-200">{fmtSec(shadowPair.shadow_latency_s)}</span>
                        </div>
                      </div>
                      {shadowPair.shadow_error ? (
                        <p className="font-mono text-xs text-rose-400">{shadowPair.shadow_error}</p>
                      ) : (
                        <p className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-300">
                          {shadowPair.shadow_preview || '(no preview captured)'}
                        </p>
                      )}
                    </div>
                  </div>
                )}
              </div>
            ) : null}
          </>
        )}
      </section>
    </div>
  )
}
