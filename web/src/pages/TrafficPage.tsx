import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Eye,
  FileText,
  GitFork,
  Loader2,
  Save,
  Send,
  ShieldCheck,
  Sliders,
  Sparkles,
  Zap,
} from 'lucide-react'
import { api } from '../api/client'
import type {
  Endpoint,
  LogicalModelOverview,
  RequestLog,
  RoutePolicy,
  RouteSplitTarget,
  ShadowAggregateStats,
  ShadowConfig,
  ShadowPair,
} from '../api/types'
import {
  CopyButton,
  DeltaBadge,
  EndpointStatusBadge,
  fmtMs,
  fmtPct,
  fmtSec,
  fmtTokPerSec,
  formatRelativeTime,
} from '../components/Badges'
import {
  FinishReasonBadge,
  RequestDetailPanel,
  TestBurstPanel,
  normalizeRequestLog,
  type BurstTestItem,
} from '../components/RequestInspector'

interface TrafficPageProps {
  models: LogicalModelOverview[]
  endpoints: Endpoint[]
  eventTick: number
  onRefresh: () => Promise<void>
}

const SPLIT_COLORS = [
  { bg: 'bg-indigo-500', text: 'text-indigo-300', dot: 'bg-indigo-400', ring: 'accent-indigo-500' },
  { bg: 'bg-cyan-500', text: 'text-cyan-300', dot: 'bg-cyan-400', ring: 'accent-cyan-500' },
  { bg: 'bg-emerald-500', text: 'text-emerald-300', dot: 'bg-emerald-400', ring: 'accent-emerald-500' },
  { bg: 'bg-amber-500', text: 'text-amber-300', dot: 'bg-amber-400', ring: 'accent-amber-500' },
  { bg: 'bg-violet-500', text: 'text-violet-300', dot: 'bg-violet-400', ring: 'accent-violet-500' },
]

const BURST_PROMPTS = [
  'Explain why Mixture-of-Experts models reduce active FLOPs per decode token in 2 sentences.',
  'Compare paged attention KV-cache blocks against contiguous pre-allocated caches.',
  'What makes speculative decoding / MTP faster at low batch sizes?',
  'Summarize W4A16 quantized GEMV memory bandwidth benefits on an A100 GPU.',
  'Why does traffic shadowing require bounded async concurrency in an inference gateway?',
]

function normalizeWeights(weights: Record<string, number>, ids: string[]): Record<string, number> {
  if (ids.length === 0) return {}
  const rawSum = ids.reduce((acc, id) => acc + Math.max(0, weights[id] ?? 0), 0)
  const out: Record<string, number> = {}
  if (rawSum <= 0) {
    const each = Math.floor((1000 / ids.length)) / 10
    let rem = 100
    ids.forEach((id, idx) => {
      if (idx === ids.length - 1) {
        out[id] = Math.round(rem * 10) / 10
      } else {
        out[id] = each
        rem -= each
      }
    })
    return out
  }

  let running = 0
  ids.forEach((id, idx) => {
    if (idx === ids.length - 1) {
      out[id] = Math.max(0, Math.round((100 - running) * 10) / 10)
    } else {
      const scaled = Math.round(((Math.max(0, weights[id] ?? 0) / rawSum) * 100) * 10) / 10
      out[id] = scaled
      running += scaled
    }
  })
  return out
}

export function TrafficPage({ models, endpoints, eventTick, onRefresh }: TrafficPageProps) {
  const modelNames = useMemo(() => {
    const set = new Set<string>(['qwen35_35b_a3b'])
    models.forEach((m) => set.add(m.logical_model))
    endpoints.forEach((e) => set.add(e.logical_model))
    return Array.from(set)
  }, [models, endpoints])

  const [selectedModel, setSelectedModel] = useState<string>('qwen35_35b_a3b')
  const [policy, setPolicy] = useState<RoutePolicy | null>(null)
  const [draftWeights, setDraftWeights] = useState<Record<string, number>>({})
  const [draftShadow, setDraftShadow] = useState<ShadowConfig>({
    enabled: false,
    target_endpoint_id: null,
    sample_pct: 100,
    timeout_s: 30,
    max_in_flight: 16,
  })
  const [splitDirty, setSplitDirty] = useState(false)
  const [shadowDirty, setShadowDirty] = useState(false)
  const [savingSplit, setSavingSplit] = useState(false)
  const [savingShadow, setSavingShadow] = useState(false)
  const [saveMessage, setSaveMessage] = useState<string | null>(null)
  const [errorMessage, setErrorMessage] = useState<string | null>(null)

  // Live telemetry
  const [shadowStats, setShadowStats] = useState<ShadowAggregateStats | null>(null)
  const [shadowPairs, setShadowPairs] = useState<ShadowPair[]>([])
  const [requestLogs, setRequestLogs] = useState<RequestLog[]>([])
  const [inspectorTab, setInspectorTab] = useState<'pairs' | 'requests'>('pairs')
  const [expandedTraceId, setExpandedTraceId] = useState<string | null>(null)
  const [expandedRequestId, setExpandedRequestId] = useState<string | null>(null)

  // Burst sender
  const [burstRunning, setBurstRunning] = useState(false)
  const [burstProgress, setBurstProgress] = useState(0)
  const [burstMaxTokens, setBurstMaxTokens] = useState<number>(128)
  const [burstItems, setBurstItems] = useState<BurstTestItem[]>([])

  const modelEndpoints = useMemo(
    () => endpoints.filter((e) => e.logical_model === selectedModel),
    [endpoints, selectedModel],
  )

  const endpointIds = useMemo(() => modelEndpoints.map((e) => e.id), [modelEndpoints])

  const fetchTrafficData = useCallback(async () => {
    try {
      const [routeRes, statsRes, pairsRes, reqsRes] = await Promise.all([
        api.getRoute(selectedModel).catch(() => null),
        api.getShadowStats(selectedModel).catch(() => null),
        api.listShadowPairs(selectedModel, 50).catch(() => []),
        api.listRequests(selectedModel, 50).catch(() => []),
      ])
      if (routeRes) {
        setPolicy(routeRes)
      }
      setShadowStats(statsRes)
      setShadowPairs(pairsRes)
      setRequestLogs(reqsRes)
    } catch {
      // Keep existing state on transient error
    }
  }, [selectedModel])

  useEffect(() => {
    void fetchTrafficData()
  }, [fetchTrafficData, eventTick])

  // Sync policy -> draft state whenever not dirty (or when model changes)
  useEffect(() => {
    setSplitDirty(false)
    setShadowDirty(false)
  }, [selectedModel])

  useEffect(() => {
    if (!policy) return
    if (!splitDirty) {
      const map: Record<string, number> = {}
      endpointIds.forEach((id) => {
        map[id] = 0
      })
      policy.splits.forEach((s) => {
        map[s.endpoint_id] = s.weight_pct
      })
      // If policy has no splits yet but endpoints exist, default first endpoint to 100%
      if (policy.splits.length === 0 && endpointIds.length > 0) {
        map[endpointIds[0]] = 100
      }
      setDraftWeights(map)
    }
    if (!shadowDirty) {
      setDraftShadow({
        enabled: policy.shadow.enabled,
        target_endpoint_id:
          policy.shadow.target_endpoint_id ??
          (endpointIds.length > 1 ? endpointIds[1] : endpointIds[0] ?? null),
        sample_pct: policy.shadow.sample_pct || 100,
        timeout_s: policy.shadow.timeout_s,
        max_in_flight: policy.shadow.max_in_flight,
      })
    }
  }, [policy, endpointIds, splitDirty, shadowDirty])

  const totalWeight = useMemo(
    () => endpointIds.reduce((sum, id) => sum + (draftWeights[id] ?? 0), 0),
    [endpointIds, draftWeights],
  )
  const weightValid = endpointIds.length === 0 || Math.abs(totalWeight - 100) <= 0.5

  const handleSliderChange = (changedId: string, rawValue: number) => {
    const val = Math.max(0, Math.min(100, Math.round(rawValue * 10) / 10))
    setSplitDirty(true)
    setSaveMessage(null)

    if (endpointIds.length === 2) {
      const otherId = endpointIds.find((id) => id !== changedId)!
      setDraftWeights({
        [changedId]: val,
        [otherId]: Math.round((100 - val) * 10) / 10,
      })
    } else {
      setDraftWeights((prev) => ({
        ...prev,
        [changedId]: val,
      }))
    }
  }

  const applyPreset = (firstPct: number) => {
    if (endpointIds.length === 0) return
    setSplitDirty(true)
    setSaveMessage(null)
    const next: Record<string, number> = {}
    if (endpointIds.length === 1) {
      next[endpointIds[0]] = 100
    } else {
      const secondPct = Math.round((100 - firstPct) * 10) / 10
      endpointIds.forEach((id, idx) => {
        if (idx === 0) next[id] = firstPct
        else if (idx === 1) next[id] = secondPct
        else next[id] = 0
      })
    }
    setDraftWeights(next)
  }

  const handleNormalize = () => {
    setSplitDirty(true)
    setDraftWeights((prev) => normalizeWeights(prev, endpointIds))
  }

  const buildSplitsPayload = (): RouteSplitTarget[] => {
    return endpointIds
      .map((id) => ({
        endpoint_id: id,
        weight_pct: Math.round((draftWeights[id] ?? 0) * 10) / 10,
      }))
      .filter((s) => s.weight_pct > 0 || endpointIds.length <= 2)
  }

  const handleSaveSplit = async () => {
    if (!weightValid) {
      setErrorMessage(`Split weights must sum to 100% (currently ${totalWeight.toFixed(1)}%).`)
      return
    }
    setSavingSplit(true)
    setErrorMessage(null)
    setSaveMessage(null)
    try {
      const splits = buildSplitsPayload()
      const shadowPayload: ShadowConfig = policy?.shadow ?? draftShadow
      const updated = await api.updateRoute(selectedModel, {
        splits,
        shadow: shadowPayload,
      })
      setPolicy(updated)
      setSplitDirty(false)
      setSaveMessage('Traffic split policy applied live to gateway.')
      await onRefresh()
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to update traffic split')
    } finally {
      setSavingSplit(false)
    }
  }

  const handleSaveShadow = async () => {
    if (draftShadow.enabled && !draftShadow.target_endpoint_id) {
      setErrorMessage('Select a target shadow endpoint before enabling shadowing.')
      return
    }
    setSavingShadow(true)
    setErrorMessage(null)
    setSaveMessage(null)
    try {
      // Preserve saved splits if valid, else use normalized draft splits
      const splits =
        policy && policy.splits.length > 0 && !splitDirty
          ? policy.splits
          : buildSplitsPayload()
      const updated = await api.updateRoute(selectedModel, {
        splits,
        shadow: draftShadow,
      })
      setPolicy(updated)
      setShadowDirty(false)
      setSaveMessage(
        draftShadow.enabled
          ? `Shadowing enabled (${draftShadow.sample_pct}% sampled asynchronously).`
          : 'Shadowing disabled.',
      )
      await onRefresh()
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : 'Failed to update shadow policy')
    } finally {
      setSavingShadow(false)
    }
  }

  const handleSendBurst = async () => {
    setBurstRunning(true)
    setBurstProgress(0)
    setErrorMessage(null)

    const initialItems: BurstTestItem[] = BURST_PROMPTS.map((prompt, index) => ({
      index,
      prompt,
      maxTokens: burstMaxTokens,
      temperature: 0.7,
      enableThinking: false,
      logicalModel: selectedModel,
      status: index === 0 ? 'running' : 'pending',
    }))
    setBurstItems(initialItems)

    // Switch bottom table to All Gateway Requests when shadowing is off so live rows are visible
    if (!policy?.shadow.enabled && shadowPairs.length === 0) {
      setInspectorTab('requests')
    }

    let failureCount = 0
    try {
      for (let i = 0; i < BURST_PROMPTS.length; i += 1) {
        setBurstItems((prev) =>
          prev.map((it) => (it.index === i ? { ...it, status: 'running' } : it)),
        )
        try {
          const resp = await api.sendPlayground({
            logical_model: selectedModel,
            prompt: BURST_PROMPTS[i],
            max_tokens: burstMaxTokens,
            temperature: 0.7,
            enable_thinking: false,
            wait_for_shadow_s: 3.0,
          })
          setBurstItems((prev) =>
            prev.map((it) =>
              it.index === i
                ? {
                    ...it,
                    status: 'completed',
                    response: resp,
                    completedAt: new Date().toISOString(),
                  }
                : it,
            ),
          )
        } catch (err) {
          failureCount += 1
          const msg = err instanceof Error ? err.message : 'Test burst request failed'
          setBurstItems((prev) =>
            prev.map((it) =>
              it.index === i
                ? {
                    ...it,
                    status: 'error',
                    error: msg,
                    completedAt: new Date().toISOString(),
                  }
                : it,
            ),
          )
        }
        setBurstProgress(i + 1)
        void fetchTrafficData()
      }
      if (failureCount > 0) {
        setErrorMessage(
          `${failureCount} of ${BURST_PROMPTS.length} test requests failed — expand rows in the Test Burst Inspector below for details.`,
        )
      }
      await Promise.all([fetchTrafficData(), onRefresh()])
    } finally {
      setBurstRunning(false)
    }
  }

  const endpointById = useMemo(() => {
    const map = new Map<string, Endpoint>()
    endpoints.forEach((e) => map.set(e.id, e))
    return map
  }, [endpoints])

  const shadowPairByTrace = useMemo(() => {
    const map = new Map<string, ShadowPair>()
    shadowPairs.forEach((p) => map.set(p.trace_id, p))
    return map
  }, [shadowPairs])

  const requestLogsByTrace = useMemo(() => {
    const map = new Map<string, { primary?: RequestLog; shadow?: RequestLog }>()
    for (const r of requestLogs) {
      const entry = map.get(r.trace_id) ?? {}
      if (r.role === 'shadow') entry.shadow = r
      else entry.primary = r
      map.set(r.trace_id, entry)
    }
    return map
  }, [requestLogs])

  const handleJumpToShadowPair = useCallback((traceId: string) => {
    setInspectorTab('pairs')
    setExpandedTraceId(traceId)
  }, [])

  return (
    <div className="space-y-6">
      {/* Header Controls */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-zinc-800 bg-zinc-900/70 px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2">
            <GitFork className="h-4 w-4 text-indigo-400" />
            <span className="text-sm font-semibold text-zinc-100">Traffic Routing &amp; Shadowing</span>
          </div>
          <span className="text-zinc-700">|</span>
          <div className="flex items-center gap-2">
            <label htmlFor="traffic-model-select" className="text-xs text-zinc-400">
              Logical Model
            </label>
            <select
              id="traffic-model-select"
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
            >
              {modelNames.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
          {policy?.updated_at ? (
            <span className="text-[11px] text-zinc-500">
              Updated {formatRelativeTime(policy.updated_at)}
            </span>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div
            className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2 py-1 text-[11px] text-zinc-400"
            title="Max completion tokens for each of the 5 test requests"
          >
            <span>Max tok:</span>
            <select
              aria-label="Test burst max tokens"
              value={burstMaxTokens}
              onChange={(e) => setBurstMaxTokens(Number.parseInt(e.target.value, 10))}
              disabled={burstRunning}
              className="bg-transparent font-mono text-zinc-200 focus:outline-none disabled:opacity-50"
            >
              <option value={48} className="bg-zinc-900">
                48
              </option>
              <option value={128} className="bg-zinc-900">
                128
              </option>
              <option value={256} className="bg-zinc-900">
                256
              </option>
            </select>
          </div>
          <button
            type="button"
            onClick={handleSendBurst}
            disabled={burstRunning || modelEndpoints.length === 0}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-500/15 px-3.5 py-1.5 text-xs font-semibold text-cyan-200 border border-cyan-500/40 transition hover:bg-cyan-500/25 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {burstRunning ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-300" />
            ) : (
              <Send className="h-3.5 w-3.5 text-cyan-300" />
            )}
            <span>
              {burstRunning
                ? `Sending ${burstProgress}/${BURST_PROMPTS.length} via Gateway...`
                : 'Send 5 Test Requests Through Gateway'}
            </span>
          </button>
        </div>
      </div>

      {/* Feedback Alerts */}
      {errorMessage ? (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorMessage}</span>
        </div>
      ) : null}
      {saveMessage ? (
        <div className="flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          <span>{saveMessage}</span>
        </div>
      ) : null}

      {/* Live 5-Test Burst Inspector */}
      {burstItems.length > 0 ? (
        <TestBurstPanel
          items={burstItems}
          running={burstRunning}
          onRerun={handleSendBurst}
          onDismiss={() => setBurstItems([])}
        />
      ) : null}

      {/* Top 2-Column Policy Cards */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Traffic Split Card */}
        <section className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-900/70 p-5 lg:col-span-7">
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                  <Sliders className="h-4 w-4 text-indigo-400" />
                  <span>Weighted Traffic Split</span>
                  {splitDirty ? (
                    <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-300 border border-amber-500/30">
                      Unsaved
                    </span>
                  ) : (
                    <span className="rounded bg-emerald-500/10 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300 border border-emerald-500/30">
                      Synced
                    </span>
                  )}
                </h2>
                <p className="mt-0.5 text-xs text-zinc-500">
                  Gradual canary rollout across endpoints serving{' '}
                  <code className="font-mono text-zinc-300">{selectedModel}</code>
                </p>
              </div>

              {/* Quick Presets */}
              {modelEndpoints.length >= 2 ? (
                <div className="flex flex-wrap items-center gap-1">
                  {[
                    { label: '100/0', v: 100 },
                    { label: '90/10', v: 90 },
                    { label: '50/50', v: 50 },
                    { label: '0/100', v: 0 },
                  ].map((p) => (
                    <button
                      key={p.label}
                      type="button"
                      onClick={() => applyPreset(p.v)}
                      className="rounded-md border border-zinc-800 bg-zinc-950 px-2 py-1 font-mono text-[11px] text-zinc-300 transition hover:border-indigo-500/50 hover:text-white"
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              ) : null}
            </div>

            {modelEndpoints.length === 0 ? (
              <div className="rounded-lg border border-dashed border-zinc-800 p-8 text-center text-xs text-zinc-500">
                No endpoints registered for <code className="font-mono">{selectedModel}</code>.
                Deploy or boot simulators on the Fleet page first.
              </div>
            ) : (
              <>
                {/* Visual Stacked Percentage Bar */}
                <div className="space-y-1.5">
                  <div className="flex h-4 w-full overflow-hidden rounded-full bg-zinc-950 p-0.5 ring-1 ring-zinc-800">
                    {modelEndpoints.map((ep, idx) => {
                      const pct = Math.max(0, draftWeights[ep.id] ?? 0)
                      if (pct <= 0) return null
                      const color = SPLIT_COLORS[idx % SPLIT_COLORS.length]
                      const widthPct = totalWeight > 0 ? (pct / Math.max(100, totalWeight)) * 100 : 0
                      return (
                        <div
                          key={ep.id}
                          style={{ width: `${widthPct}%` }}
                          title={`${ep.name}: ${pct.toFixed(1)}%`}
                          className={`h-full transition-all duration-150 first:rounded-l-full last:rounded-r-full ${color.bg}`}
                        />
                      )
                    })}
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                    <div className="flex flex-wrap items-center gap-3">
                      {modelEndpoints.map((ep, idx) => {
                        const color = SPLIT_COLORS[idx % SPLIT_COLORS.length]
                        return (
                          <span key={ep.id} className="inline-flex items-center gap-1.5 text-zinc-400">
                            <span className={`h-2 w-2 rounded-full ${color.dot}`} />
                            <span>{ep.name}</span>
                            <span className="font-mono text-zinc-200">
                              {(draftWeights[ep.id] ?? 0).toFixed(0)}%
                            </span>
                          </span>
                        )
                      })}
                    </div>
                    <span
                      className={`font-mono font-semibold ${
                        weightValid ? 'text-emerald-400' : 'text-amber-400'
                      }`}
                    >
                      Total: {totalWeight.toFixed(1)}%
                    </span>
                  </div>
                </div>

                {/* Per-endpoint Sliders */}
                <div className="space-y-3">
                  {modelEndpoints.map((ep, idx) => {
                    const color = SPLIT_COLORS[idx % SPLIT_COLORS.length]
                    const weight = draftWeights[ep.id] ?? 0
                    return (
                      <div
                        key={ep.id}
                        className="rounded-lg border border-zinc-800/90 bg-zinc-950/70 p-3"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className={`h-2.5 w-2.5 rounded-full ${color.dot}`} />
                            <span className="text-xs font-semibold text-zinc-100">{ep.name}</span>
                            <span className="font-mono text-[11px] text-zinc-500">
                              {ep.impl_id}
                            </span>
                            <EndpointStatusBadge status={ep.status} />
                          </div>
                          <div className="flex items-center gap-1.5">
                            <input
                              type="number"
                              min={0}
                              max={100}
                              step={1}
                              value={weight}
                              onChange={(e) =>
                                handleSliderChange(ep.id, Number.parseFloat(e.target.value) || 0)
                              }
                              className="w-16 rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 text-right font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                            />
                            <span className="font-mono text-xs text-zinc-500">%</span>
                          </div>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={100}
                          step={1}
                          value={weight}
                          onChange={(e) =>
                            handleSliderChange(ep.id, Number.parseFloat(e.target.value))
                          }
                          className={`mt-2.5 w-full cursor-pointer ${color.ring}`}
                        />
                      </div>
                    )
                  })}
                </div>
              </>
            )}
          </div>

          <div className="mt-5 flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800 pt-4">
            <button
              type="button"
              onClick={handleNormalize}
              disabled={modelEndpoints.length === 0}
              className="rounded-lg border border-zinc-700 bg-zinc-950 px-3 py-1.5 text-xs font-medium text-zinc-300 transition hover:border-zinc-600 hover:text-zinc-100 disabled:opacity-40"
            >
              Normalize to 100%
            </button>
            <button
              type="button"
              onClick={handleSaveSplit}
              disabled={savingSplit || !weightValid || modelEndpoints.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500 px-4 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {savingSplit ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Save className="h-3.5 w-3.5" />
              )}
              <span>Apply Split</span>
            </button>
          </div>
        </section>

        {/* Traffic Shadowing Card */}
        <section className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-900/70 p-5 lg:col-span-5">
          <div className="space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
                  <Eye className="h-4 w-4 text-cyan-400" />
                  <span>Traffic Shadowing (Dark Launch)</span>
                </h2>
                <p className="mt-0.5 text-xs text-zinc-500">
                  Mirror live production prompts to a candidate implementation
                </p>
              </div>

              <button
                type="button"
                role="switch"
                aria-checked={draftShadow.enabled}
                onClick={() => {
                  setShadowDirty(true)
                  setDraftShadow((prev) => ({
                    ...prev,
                    enabled: !prev.enabled,
                    target_endpoint_id:
                      prev.target_endpoint_id ??
                      (endpointIds.length > 1 ? endpointIds[1] : endpointIds[0] ?? null),
                  }))
                }}
                className={`relative inline-flex h-6 w-11 shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors ${
                  draftShadow.enabled ? 'bg-cyan-500' : 'bg-zinc-700'
                }`}
              >
                <span
                  className={`pointer-events-none inline-block h-5 w-5 transform rounded-full bg-white shadow transition ${
                    draftShadow.enabled ? 'translate-x-5' : 'translate-x-0'
                  }`}
                />
              </button>
            </div>

            <div className="flex items-start gap-2.5 rounded-lg border border-cyan-500/20 bg-cyan-500/5 p-3 text-[11px] leading-relaxed text-cyan-200/90">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-cyan-400" />
              <span>
                Shadow requests fire <strong>asynchronously</strong> in the background with bounded
                in-flight concurrency and hard timeouts. Primary client responses and p99 latency
                are never blocked or degraded by shadow execution.
              </span>
            </div>

            <div className="space-y-3">
              <div>
                <label className="mb-1 block text-xs font-medium text-zinc-300">
                  Target Shadow Endpoint
                </label>
                <select
                  value={draftShadow.target_endpoint_id ?? ''}
                  onChange={(e) => {
                    setShadowDirty(true)
                    setDraftShadow((prev) => ({
                      ...prev,
                      target_endpoint_id: e.target.value || null,
                    }))
                  }}
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 focus:border-cyan-500 focus:outline-none"
                >
                  <option value="">— Select target endpoint —</option>
                  {modelEndpoints.map((ep) => (
                    <option key={ep.id} value={ep.id}>
                      {ep.name} ({ep.impl_id}) — {ep.status}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className="font-medium text-zinc-300">Shadow Sample Rate</span>
                  <span className="font-mono font-semibold text-cyan-300">
                    {draftShadow.sample_pct}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={draftShadow.sample_pct}
                  onChange={(e) => {
                    setShadowDirty(true)
                    setDraftShadow((prev) => ({
                      ...prev,
                      sample_pct: Number.parseFloat(e.target.value),
                    }))
                  }}
                  className="w-full cursor-pointer accent-cyan-400"
                />
                <div className="mt-1.5 flex items-center gap-1.5">
                  {[10, 25, 50, 100].map((v) => (
                    <button
                      key={v}
                      type="button"
                      onClick={() => {
                        setShadowDirty(true)
                        setDraftShadow((prev) => ({ ...prev, sample_pct: v }))
                      }}
                      className={`rounded border px-2 py-0.5 font-mono text-[10px] transition ${
                        draftShadow.sample_pct === v
                          ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-200'
                          : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
                      }`}
                    >
                      {v}%
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-xs font-medium text-zinc-300">
                    Shadow Timeout (s)
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={300}
                    step={1}
                    value={draftShadow.timeout_s}
                    onChange={(e) => {
                      setShadowDirty(true)
                      setDraftShadow((prev) => ({
                        ...prev,
                        timeout_s: Math.max(1, Number.parseFloat(e.target.value) || 30),
                      }))
                    }}
                    className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-cyan-500 focus:outline-none"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-xs font-medium text-zinc-300">
                    Max In-Flight Cap
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={256}
                    step={1}
                    value={draftShadow.max_in_flight}
                    onChange={(e) => {
                      setShadowDirty(true)
                      setDraftShadow((prev) => ({
                        ...prev,
                        max_in_flight: Math.max(1, Number.parseInt(e.target.value, 10) || 16),
                      }))
                    }}
                    className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-cyan-500 focus:outline-none"
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="mt-5 flex items-center justify-between border-t border-zinc-800 pt-4">
            <span className="text-[11px] text-zinc-500">
              {shadowDirty ? 'Pending shadow changes' : draftShadow.enabled ? 'Shadow active' : 'Shadow off'}
            </span>
            <button
              type="button"
              onClick={handleSaveShadow}
              disabled={savingShadow}
              className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-600 px-4 py-1.5 text-xs font-semibold text-white transition hover:bg-cyan-500 disabled:opacity-50"
            >
              {savingShadow ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Save className="h-3.5 w-3.5" />
              )}
              <span>Save Shadow Policy</span>
            </button>
          </div>
        </section>
      </div>

      {/* Live Shadow Comparison KPIs */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <Sparkles className="h-4 w-4 text-emerald-400" />
            <span>Live Shadow Comparison KPIs</span>
          </h2>
          {shadowStats?.tpot_speedup_pct !== null && shadowStats?.tpot_speedup_pct !== undefined ? (
            <div className="flex items-center gap-2">
              <span className="text-xs text-zinc-400">Shadow TPOT Speedup:</span>
              <DeltaBadge pct={shadowStats.tpot_speedup_pct} higherIsBetter={true} suffix="faster" />
            </div>
          ) : null}
        </div>

        <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3.5">
            <div className="text-[11px] text-zinc-500">Paired Requests</div>
            <div className="mt-1.5 font-mono text-xl font-semibold text-zinc-100">
              {shadowStats?.total_pairs ?? 0}
            </div>
            <div className="mt-1 text-[11px] text-zinc-500">matched by trace_id</div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3.5">
            <div className="text-[11px] text-zinc-500">TTFT p50 (Pri vs Shd)</div>
            <div className="mt-1.5 font-mono text-sm font-semibold text-zinc-100">
              <span>{fmtMs(shadowStats?.primary_ttft_p50_ms)}</span>
              <span className="mx-1.5 text-zinc-600">→</span>
              <span className="text-cyan-300">{fmtMs(shadowStats?.shadow_ttft_p50_ms)}</span>
            </div>
            <div className="mt-1">
              <DeltaBadge pct={shadowStats?.ttft_delta_pct} higherIsBetter={false} />
            </div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3.5">
            <div className="text-[11px] text-zinc-500">TPOT Mean (Pri vs Shd)</div>
            <div className="mt-1.5 font-mono text-sm font-semibold text-zinc-100">
              <span>{fmtMs(shadowStats?.primary_tpot_mean_ms, 2)}</span>
              <span className="mx-1.5 text-zinc-600">→</span>
              <span className="text-emerald-300">{fmtMs(shadowStats?.shadow_tpot_mean_ms, 2)}</span>
            </div>
            <div className="mt-1">
              {shadowStats?.tpot_speedup_pct !== null &&
              shadowStats?.tpot_speedup_pct !== undefined ? (
                <DeltaBadge
                  pct={shadowStats.tpot_speedup_pct}
                  higherIsBetter={true}
                  suffix="speedup"
                />
              ) : (
                <span className="font-mono text-xs text-zinc-500">—</span>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3.5">
            <div className="text-[11px] text-zinc-500">E2E Latency p50</div>
            <div className="mt-1.5 font-mono text-sm font-semibold text-zinc-100">
              <span>{fmtSec(shadowStats?.primary_latency_p50_s)}</span>
              <span className="mx-1.5 text-zinc-600">→</span>
              <span className="text-cyan-300">{fmtSec(shadowStats?.shadow_latency_p50_s)}</span>
            </div>
            <div className="mt-1 text-[11px] text-zinc-500">primary vs shadow</div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-3.5">
            <div className="text-[11px] text-zinc-500">Error Rate (Pri / Shd)</div>
            <div className="mt-1.5 font-mono text-sm font-semibold">
              <span
                className={
                  (shadowStats?.primary_error_rate_pct ?? 0) > 0
                    ? 'text-rose-400'
                    : 'text-emerald-400'
                }
              >
                {fmtPct(shadowStats?.primary_error_rate_pct ?? 0)}
              </span>
              <span className="mx-1.5 text-zinc-600">/</span>
              <span
                className={
                  (shadowStats?.shadow_error_rate_pct ?? 0) > 0
                    ? 'text-rose-400'
                    : 'text-emerald-400'
                }
              >
                {fmtPct(shadowStats?.shadow_error_rate_pct ?? 0)}
              </span>
            </div>
            <div className="mt-1 text-[11px] text-zinc-500">reliability parity</div>
          </div>
        </div>
      </section>

      {/* Paired Request & Recent Gateway Log Inspector */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-5 py-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setInspectorTab('pairs')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                inspectorTab === 'pairs'
                  ? 'bg-zinc-800 text-zinc-100 ring-1 ring-zinc-700'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <Zap className="h-3.5 w-3.5 text-cyan-400" />
              <span>Shadow Pairs</span>
              <span className="rounded-full bg-zinc-950 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                {shadowPairs.length}
              </span>
            </button>
            <button
              type="button"
              onClick={() => setInspectorTab('requests')}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                inspectorTab === 'requests'
                  ? 'bg-zinc-800 text-zinc-100 ring-1 ring-zinc-700'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <span>All Gateway Requests</span>
              <span className="rounded-full bg-zinc-950 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                {requestLogs.length}
              </span>
            </button>
          </div>
          <span className="text-[11px] text-zinc-500">
            {inspectorTab === 'pairs'
              ? 'Click any shadow pair row to inspect prompt, side-by-side outputs & raw JSON'
              : 'Click any request row to inspect full prompt, response, parameters & raw JSON'}
          </span>
        </div>

        {inspectorTab === 'pairs' ? (
          shadowPairs.length === 0 ? (
            <div className="px-6 py-10 text-center text-xs text-zinc-500">
              No shadow pairs recorded yet. Enable shadowing above and click{' '}
              <strong className="text-zinc-300">Send 5 Test Requests Through Gateway</strong> to see
              live paired comparisons stream in.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-zinc-800/80 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                    <th className="w-8 px-4 py-2.5" />
                    <th className="px-3 py-2.5">Trace</th>
                    <th className="px-3 py-2.5">Primary → Shadow</th>
                    <th className="px-3 py-2.5 text-right">TTFT (ms)</th>
                    <th className="px-3 py-2.5 text-right">TPOT (ms)</th>
                    <th className="px-3 py-2.5 text-right">TPOT Delta</th>
                    <th className="px-3 py-2.5 text-right">Latency</th>
                    <th className="px-3 py-2.5 text-right">Tokens</th>
                    <th className="px-4 py-2.5 text-right">When</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/70">
                  {shadowPairs.map((pair) => {
                    const isExpanded = expandedTraceId === pair.trace_id
                    const tpotDeltaPct =
                      pair.primary_tpot_ms &&
                      pair.shadow_tpot_ms &&
                      pair.primary_tpot_ms > 0
                        ? ((pair.shadow_tpot_ms - pair.primary_tpot_ms) / pair.primary_tpot_ms) *
                          100
                        : null
                    const priName =
                      pair.primary_endpoint_name ||
                      endpointById.get(pair.primary_endpoint_id)?.name ||
                      pair.primary_impl_id
                    const shdName =
                      pair.shadow_endpoint_name ||
                      endpointById.get(pair.shadow_endpoint_id)?.name ||
                      pair.shadow_impl_id
                    const matchedLogs = requestLogsByTrace.get(pair.trace_id)

                    return (
                      <PairRow
                        key={pair.trace_id}
                        pair={pair}
                        priName={priName}
                        shdName={shdName}
                        tpotDeltaPct={tpotDeltaPct}
                        primaryLog={matchedLogs?.primary}
                        shadowLog={matchedLogs?.shadow}
                        expanded={isExpanded}
                        onToggle={() =>
                          setExpandedTraceId(isExpanded ? null : pair.trace_id)
                        }
                      />
                    )
                  })}
                </tbody>
              </table>
            </div>
          )
        ) : requestLogs.length === 0 ? (
          <div className="px-6 py-10 text-center text-xs text-zinc-500">
            No gateway requests logged yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-800/80 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                  <th className="w-8 px-4 py-2.5" />
                  <th className="px-3 py-2.5">Trace</th>
                  <th className="px-3 py-2.5">Role</th>
                  <th className="px-3 py-2.5">Endpoint</th>
                  <th className="px-3 py-2.5">Prompt</th>
                  <th className="px-3 py-2.5">Status</th>
                  <th className="px-3 py-2.5 text-right">TTFT</th>
                  <th className="px-3 py-2.5 text-right">TPOT</th>
                  <th className="px-3 py-2.5 text-right">Tok/s</th>
                  <th className="px-3 py-2.5 text-right">Latency</th>
                  <th className="px-3 py-2.5 text-right">Tokens</th>
                  <th className="px-4 py-2.5 text-right">When</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70">
                {requestLogs.map((req) => {
                  const isExpanded = expandedRequestId === req.id
                  const pairedShadow = shadowPairByTrace.get(req.trace_id) ?? null
                  const tps =
                    req.output_tok_per_s ??
                    (req.latency_s > 0 && req.completion_tokens > 0
                      ? req.completion_tokens / req.latency_s
                      : null)

                  return (
                    <RequestLogRow
                      key={req.id}
                      req={req}
                      tps={tps}
                      pairedShadow={pairedShadow}
                      expanded={isExpanded}
                      onToggle={() => setExpandedRequestId(isExpanded ? null : req.id)}
                      onJumpToShadowPair={handleJumpToShadowPair}
                    />
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  )
}

function RequestLogRow({
  req,
  tps,
  pairedShadow,
  expanded,
  onToggle,
  onJumpToShadowPair,
}: {
  req: RequestLog
  tps: number | null
  pairedShadow: ShadowPair | null
  expanded: boolean
  onToggle: () => void
  onJumpToShadowPair: (traceId: string) => void
}) {
  const normalized = useMemo(() => normalizeRequestLog(req), [req])

  return (
    <>
      <tr
        onClick={onToggle}
        className={`cursor-pointer transition ${
          expanded ? 'bg-zinc-800/50' : 'hover:bg-zinc-800/35'
        }`}
      >
        <td className="px-4 py-2.5 text-zinc-500">
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5 text-indigo-400" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" />
          )}
        </td>
        <td className="px-3 py-2.5 font-mono text-[11px] text-zinc-400">
          <div className="flex items-center gap-1.5">
            <span>{req.trace_id.slice(0, 12)}</span>
            {pairedShadow ? (
              <span
                title="Has paired shadow comparison"
                className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1 py-0.2 text-[9px] text-cyan-300"
              >
                paired
              </span>
            ) : null}
          </div>
        </td>
        <td className="px-3 py-2.5">
          <span
            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase ${
              req.role === 'shadow'
                ? 'border-cyan-500/30 bg-cyan-500/10 text-cyan-300'
                : 'border-indigo-500/30 bg-indigo-500/10 text-indigo-300'
            }`}
          >
            {req.role}
          </span>
        </td>
        <td className="px-3 py-2.5 whitespace-nowrap">
          <span className="font-medium text-zinc-200">{req.endpoint_name || req.endpoint_id}</span>
          <span className="ml-1.5 font-mono text-[11px] text-zinc-500">{req.impl_id}</span>
        </td>
        <td className="max-w-[240px] px-3 py-2.5">
          <div className="truncate text-zinc-300" title={req.prompt_preview}>
            {req.prompt_preview || <span className="text-zinc-600">—</span>}
          </div>
        </td>
        <td className="px-3 py-2.5 whitespace-nowrap">
          <div className="flex items-center gap-1.5">
            <span
              className={`font-mono text-[11px] ${
                req.success ? 'text-emerald-400' : 'text-rose-400'
              }`}
            >
              {req.success ? req.status_code ?? 200 : req.status_code ?? 'ERR'}
            </span>
            {req.finish_reason === 'length' ? (
              <span
                title="Reached max_tokens limit"
                className="rounded border border-amber-500/30 bg-amber-500/10 px-1 py-0.2 font-mono text-[9px] text-amber-300"
              >
                max_tok
              </span>
            ) : null}
          </div>
        </td>
        <td className="px-3 py-2.5 text-right font-mono text-zinc-300">
          {fmtMs(req.ttft_ms)}
        </td>
        <td className="px-3 py-2.5 text-right font-mono text-cyan-300">
          {fmtMs(req.tpot_ms, 2)}
        </td>
        <td className="px-3 py-2.5 text-right font-mono text-emerald-300">
          {tps !== null ? `${tps.toFixed(1)}` : '—'}
        </td>
        <td className="px-3 py-2.5 text-right font-mono text-zinc-300">
          {fmtSec(req.latency_s)}
        </td>
        <td className="px-3 py-2.5 text-right font-mono text-zinc-300">
          <span className="text-zinc-500">{req.prompt_tokens}→</span>
          <span>{req.completion_tokens}</span>
        </td>
        <td className="px-4 py-2.5 text-right text-[11px] text-zinc-500 whitespace-nowrap">
          {formatRelativeTime(req.created_at)}
        </td>
      </tr>
      {expanded ? (
        <tr className="bg-zinc-950/85">
          <td colSpan={12} className="border-t border-zinc-800/80 px-6 py-4">
            <RequestDetailPanel
              item={normalized}
              shadowPair={pairedShadow}
              onJumpToShadowPair={onJumpToShadowPair}
            />
          </td>
        </tr>
      ) : null}
    </>
  )
}

function PairRow({
  pair,
  priName,
  shdName,
  tpotDeltaPct,
  primaryLog,
  shadowLog,
  expanded,
  onToggle,
}: {
  pair: ShadowPair
  priName: string
  shdName: string
  tpotDeltaPct: number | null
  primaryLog?: RequestLog
  shadowLog?: RequestLog
  expanded: boolean
  onToggle: () => void
}) {
  const [viewMode, setViewMode] = useState<'formatted' | 'json'>('formatted')

  const primaryFullText =
    (primaryLog?.response_content && primaryLog.response_content.length > 0
      ? primaryLog.response_content
      : pair.primary_preview) || ''
  const shadowFullText =
    (shadowLog?.response_content && shadowLog.response_content.length > 0
      ? shadowLog.response_content
      : pair.shadow_preview) || ''
  const requestPayload = primaryLog?.request_payload ?? shadowLog?.request_payload ?? null
  const rawPairJson = useMemo(
    () =>
      JSON.stringify(
        {
          trace_id: pair.trace_id,
          logical_model: pair.logical_model,
          request_payload: requestPayload ?? { prompt_preview: pair.prompt_preview },
          primary: {
            endpoint: priName,
            impl_id: pair.primary_impl_id,
            success: pair.primary_success,
            finish_reason: primaryLog?.finish_reason ?? undefined,
            ttft_ms: pair.primary_ttft_ms,
            tpot_ms: pair.primary_tpot_ms,
            latency_s: pair.primary_latency_s,
            completion_tokens: pair.primary_tokens,
            error: pair.primary_error,
            content: primaryFullText,
            reasoning: primaryLog?.reasoning_content || undefined,
          },
          shadow: {
            endpoint: shdName,
            impl_id: pair.shadow_impl_id,
            success: pair.shadow_success,
            finish_reason: shadowLog?.finish_reason ?? undefined,
            ttft_ms: pair.shadow_ttft_ms,
            tpot_ms: pair.shadow_tpot_ms,
            latency_s: pair.shadow_latency_s,
            completion_tokens: pair.shadow_tokens,
            error: pair.shadow_error,
            content: shadowFullText,
            reasoning: shadowLog?.reasoning_content || undefined,
          },
          deltas: {
            ttft_delta_ms: pair.ttft_delta_ms,
            tpot_delta_ms: pair.tpot_delta_ms,
            latency_delta_s: pair.latency_delta_s,
            token_ratio: pair.token_ratio,
          },
        },
        null,
        2,
      ),
    [pair, priName, shdName, primaryLog, shadowLog, requestPayload, primaryFullText, shadowFullText],
  )

  return (
    <>
      <tr
        onClick={onToggle}
        className={`cursor-pointer transition ${
          expanded ? 'bg-zinc-800/50' : 'hover:bg-zinc-800/40'
        }`}
      >
        <td className="px-4 py-3 text-zinc-500">
          {expanded ? (
            <ChevronDown className="h-3.5 w-3.5 text-cyan-400" />
          ) : (
            <ChevronRight className="h-3.5 w-3.5" />
          )}
        </td>
        <td className="px-3 py-3 font-mono text-[11px] text-zinc-400">
          {pair.trace_id.slice(0, 12)}
        </td>
        <td className="px-3 py-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-medium text-indigo-300">{priName}</span>
            <span className="text-zinc-600">vs</span>
            <span className="font-medium text-cyan-300">{shdName}</span>
            {!pair.primary_success || !pair.shadow_success ? (
              <span className="rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] text-rose-300">
                err
              </span>
            ) : null}
          </div>
        </td>
        <td className="px-3 py-3 text-right font-mono text-zinc-300">
          <span>{fmtMs(pair.primary_ttft_ms, 0)}</span>
          <span className="mx-1 text-zinc-600">/</span>
          <span className="text-cyan-300">{fmtMs(pair.shadow_ttft_ms, 0)}</span>
        </td>
        <td className="px-3 py-3 text-right font-mono text-zinc-300">
          <span>{fmtMs(pair.primary_tpot_ms, 2)}</span>
          <span className="mx-1 text-zinc-600">/</span>
          <span className="text-emerald-300">{fmtMs(pair.shadow_tpot_ms, 2)}</span>
        </td>
        <td className="px-3 py-3 text-right">
          <DeltaBadge pct={tpotDeltaPct} higherIsBetter={false} suffix="TPOT" />
        </td>
        <td className="px-3 py-3 text-right font-mono text-zinc-300">
          <span>{fmtSec(pair.primary_latency_s)}</span>
          <span className="mx-1 text-zinc-600">/</span>
          <span className="text-cyan-300">{fmtSec(pair.shadow_latency_s)}</span>
        </td>
        <td className="px-3 py-3 text-right font-mono text-zinc-400">
          {pair.primary_tokens} / {pair.shadow_tokens}
        </td>
        <td className="px-4 py-3 text-right text-[11px] text-zinc-500">
          {formatRelativeTime(pair.created_at)}
        </td>
      </tr>
      {expanded ? (
        <tr className="bg-zinc-950/85">
          <td colSpan={9} className="border-t border-zinc-800/80 px-6 py-4">
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800/80 pb-2.5">
                <div className="flex flex-wrap items-center gap-2 text-[11px]">
                  <span className="rounded border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-zinc-300">
                    trace: {pair.trace_id}
                  </span>
                  <CopyButton value={pair.trace_id} className="px-1.5 py-0.5 text-[10px]" />
                  {pair.token_ratio !== null ? (
                    <span className="rounded border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-zinc-400">
                      token ratio: <span className="text-zinc-200">{pair.token_ratio.toFixed(2)}x</span>
                    </span>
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
                    <span>Side-by-Side</span>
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

              {viewMode === 'formatted' ? (
                <>
                  <div className="rounded-lg border border-zinc-800 bg-zinc-900/80 p-3">
                    <div className="mb-1 flex items-center justify-between">
                      <span className="text-[10px] font-semibold uppercase tracking-wider text-zinc-500">
                        Request Prompt
                      </span>
                      {pair.prompt_preview ? (
                        <CopyButton
                          value={pair.prompt_preview}
                          label="Copy"
                          className="px-2 py-0.5 text-[10px]"
                        />
                      ) : null}
                    </div>
                    <p className="whitespace-pre-wrap text-xs leading-relaxed text-zinc-200">
                      {pair.prompt_preview || '(no prompt preview captured)'}
                    </p>
                  </div>
                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    <div className="rounded-lg border border-indigo-500/30 bg-zinc-900/70 p-3.5 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <div className="flex items-center gap-1.5">
                          <span className="font-semibold text-indigo-300">
                            Primary: {priName} ({pair.primary_impl_id})
                          </span>
                          <FinishReasonBadge reason={primaryLog?.finish_reason} />
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-zinc-400">
                            TTFT {fmtMs(pair.primary_ttft_ms)} · TPOT {fmtMs(pair.primary_tpot_ms, 2)} ·{' '}
                            {fmtTokPerSec(primaryLog?.output_tok_per_s)} · {pair.primary_tokens} tok
                          </span>
                          {primaryFullText ? (
                            <CopyButton value={primaryFullText} className="px-1.5 py-0.5 text-[10px]" />
                          ) : null}
                        </div>
                      </div>
                      {pair.primary_error ? (
                        <p className="font-mono text-xs text-rose-400">{pair.primary_error}</p>
                      ) : (
                        <p className="max-h-72 overflow-y-auto whitespace-pre-wrap rounded-md border border-zinc-800/80 bg-zinc-950/70 p-3 text-xs leading-relaxed text-zinc-200">
                          {primaryFullText || '(no response captured)'}
                        </p>
                      )}
                    </div>

                    <div className="rounded-lg border border-cyan-500/30 bg-zinc-900/70 p-3.5 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <div className="flex items-center gap-1.5">
                          <span className="font-semibold text-cyan-300">
                            Shadow: {shdName} ({pair.shadow_impl_id})
                          </span>
                          <FinishReasonBadge reason={shadowLog?.finish_reason} />
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-zinc-400">
                            TTFT {fmtMs(pair.shadow_ttft_ms)} · TPOT {fmtMs(pair.shadow_tpot_ms, 2)} ·{' '}
                            {fmtTokPerSec(shadowLog?.output_tok_per_s)} · {pair.shadow_tokens} tok
                          </span>
                          {shadowFullText ? (
                            <CopyButton value={shadowFullText} className="px-1.5 py-0.5 text-[10px]" />
                          ) : null}
                        </div>
                      </div>
                      {pair.shadow_error ? (
                        <p className="font-mono text-xs text-rose-400">{pair.shadow_error}</p>
                      ) : (
                        <p className="max-h-72 overflow-y-auto whitespace-pre-wrap rounded-md border border-zinc-800/80 bg-zinc-950/70 p-3 text-xs leading-relaxed text-zinc-200">
                          {shadowFullText || '(no response captured)'}
                        </p>
                      )}
                    </div>
                  </div>
                </>
              ) : (
                <div className="rounded-lg border border-zinc-800 bg-zinc-900/70">
                  <div className="flex items-center justify-between border-b border-zinc-800/80 px-3.5 py-2">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                      Shadow Pair JSON
                    </span>
                    <CopyButton value={rawPairJson} label="Copy JSON" className="px-2 py-0.5 text-[10px]" />
                  </div>
                  <pre className="max-h-80 overflow-auto p-3 font-mono text-[11px] leading-relaxed text-zinc-300">
                    {rawPairJson}
                  </pre>
                </div>
              )}
            </div>
          </td>
        </tr>
      ) : null}
    </>
  )
}
