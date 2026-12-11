import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react'
import {
  AlertCircle,
  ArrowLeftRight,
  BarChart3,
  Clock,
  Flame,
  Gauge,
  GitCompare,
  History,
  Loader2,
  Play,
  Sparkles,
  Trash2,
  Trophy,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api/client'
import type {
  ComparisonOverall,
  ComparisonRow,
  ConcurrencySummary,
  Endpoint,
  GatewayRoutingSummary,
  LoadTestComparison,
  LoadTestMode,
  LoadTestRun,
  LogicalModelOverview,
  ShadowAggregateStats,
} from '../api/types'
import {
  DeltaBadge,
  LoadTestModeBadge,
  LoadTestStatusBadge,
  fmtMs,
  fmtNum,
  fmtPct,
  fmtSec,
  formatRelativeTime,
} from '../components/Badges'
import {
  ComparisonCostEstimationCard,
  SingleCostEstimationCard,
} from '../components/CostEstimationCard'

interface LoadTestsPageProps {
  endpoints: Endpoint[]
  models: LogicalModelOverview[]
  eventTick: number
}

const CONCURRENCY_PRESETS = [1, 2, 4, 8, 16]
const PROMPT_PROFILES = [
  'mixed',
  'short',
  'medium',
  'long',
  'xlarge',
  'multiturn',
  'shared_prefix',
]

function extractSummaries(report: unknown): ConcurrencySummary[] {
  if (!report || typeof report !== 'object') return []
  const obj = report as Record<string, unknown>
  const out: ConcurrencySummary[] = []

  if (Array.isArray(obj.runs)) {
    for (const item of obj.runs) {
      if (item && typeof item === 'object' && 'summary' in item) {
        const s = (item as { summary: unknown }).summary
        if (s && typeof s === 'object' && 'concurrency' in s) {
          out.push(s as ConcurrencySummary)
        }
      }
    }
  } else if (Array.isArray(obj.summaries)) {
    for (const s of obj.summaries) {
      if (s && typeof s === 'object' && 'concurrency' in s) {
        out.push(s as ConcurrencySummary)
      }
    }
  }

  return out.sort((a, b) => a.concurrency - b.concurrency)
}

function getRunSlotSummaries(run: LoadTestRun, slot: 'a' | 'b' = 'a'): ConcurrencySummary[] {
  const results = run.results
  if (!results || typeof results !== 'object') return []
  if (slot in results) {
    const extracted = extractSummaries(results[slot])
    if (extracted.length > 0) return extracted
  }
  if (slot === 'a') {
    for (const key of ['single', 'gateway']) {
      if (key in results) {
        const extracted = extractSummaries(results[key])
        if (extracted.length > 0) return extracted
      }
    }
    return extractSummaries(results)
  }
  return []
}

function extractGatewayRouting(run: LoadTestRun): GatewayRoutingSummary | null {
  const results = run.results
  if (!results || typeof results !== 'object') return null
  const gr = results.gateway_routing
  if (gr && typeof gr === 'object') {
    const obj = gr as Record<string, unknown>
    return {
      routed_counts: (obj.routed_counts as Record<string, number>) ?? {},
      routed_impl_counts: (obj.routed_impl_counts as Record<string, number>) ?? {},
      shadow_triggered: typeof obj.shadow_triggered === 'number' ? obj.shadow_triggered : 0,
    }
  }
  return null
}

function extractGatewayShadowStats(run: LoadTestRun): ShadowAggregateStats | null {
  const results = run.results
  if (!results || typeof results !== 'object') return null
  const ss = results.shadow_stats
  if (ss && typeof ss === 'object' && 'total_pairs' in ss) {
    return ss as ShadowAggregateStats
  }
  return null
}

function asComparison(raw: Record<string, unknown> | null | undefined): LoadTestComparison | null {
  if (!raw || typeof raw !== 'object') return null
  if (!Array.isArray(raw.rows)) return null
  return {
    baseline_id: String(raw.baseline_id ?? 'a'),
    baseline_label: String(raw.baseline_label ?? 'Endpoint A'),
    candidate_id: String(raw.candidate_id ?? 'b'),
    candidate_label: String(raw.candidate_label ?? 'Endpoint B'),
    rows: raw.rows as ComparisonRow[],
    overall: (raw.overall as ComparisonOverall) ?? {},
  }
}

interface TooltipPayloadEntry {
  name?: string
  value?: number | string
  color?: string
}

function DarkChartTooltip({
  active,
  payload,
  label,
  unit,
  digits = 1,
}: {
  active?: boolean
  payload?: TooltipPayloadEntry[]
  label?: string | number
  unit: string
  digits?: number
}) {
  if (!active || !payload || payload.length === 0) return null
  return (
    <div className="rounded-lg border border-zinc-700 bg-zinc-950/95 px-3 py-2 text-xs shadow-xl backdrop-blur">
      <div className="mb-1 font-mono text-[11px] font-semibold text-zinc-300">
        Concurrency: {label}
      </div>
      <div className="space-y-1">
        {payload.map((entry, idx) => {
          const numVal = typeof entry.value === 'number' ? entry.value : Number(entry.value)
          return (
            <div key={`${entry.name ?? idx}`} className="flex items-center justify-between gap-4">
              <span className="flex items-center gap-1.5 text-zinc-300">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: entry.color ?? '#818cf8' }}
                />
                <span className="max-w-[180px] truncate">{entry.name}</span>
              </span>
              <span className="font-mono font-semibold text-zinc-100">
                {Number.isFinite(numVal) ? `${numVal.toFixed(digits)} ${unit}` : '—'}
              </span>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export function LoadTestsPage({ endpoints, models, eventTick }: LoadTestsPageProps) {
  const [runs, setRuns] = useState<LoadTestRun[]>([])
  const [loadingRuns, setLoadingRuns] = useState(true)
  const [error, setError] = useState<string | null>(null)

  // Launch form state
  const [mode, setMode] = useState<LoadTestMode>('ab')
  const [runName, setRunName] = useState('')
  const [logicalModel, setLogicalModel] = useState<string>(
    models[0]?.logical_model ?? 'qwen35_35b_a3b',
  )
  const [endpointAId, setEndpointAId] = useState<string>('')
  const [endpointBId, setEndpointBId] = useState<string>('')
  const [selectedConcurrencies, setSelectedConcurrencies] = useState<number[]>([1, 4, 8])
  const [requestsPerLevel, setRequestsPerLevel] = useState<number>(8)
  const [maxTokens, setMaxTokens] = useState<number>(96)
  const [promptProfile, setPromptProfile] = useState<string>('mixed')
  const [thinking, setThinking] = useState<boolean>(false)
  const [launching, setLaunching] = useState<boolean>(false)

  // View state: either a selected LoadTestRun or an ad-hoc comparison
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const [adhocComparison, setAdhocComparison] = useState<LoadTestComparison | null>(null)

  // Ad-hoc compare bar selectors
  const [compareBaselineId, setCompareBaselineId] = useState<string>('')
  const [compareCandidateId, setCompareCandidateId] = useState<string>('')
  const [comparing, setComparing] = useState<boolean>(false)

  const endpointById = useMemo(() => {
    const map = new Map<string, Endpoint>()
    endpoints.forEach((e) => map.set(e.id, e))
    return map
  }, [endpoints])

  // Auto-select sensible default endpoints for A and B
  useEffect(() => {
    if (endpoints.length > 0 && !endpointAId) {
      const stock = endpoints.find((e) => e.impl_id.includes('stock')) ?? endpoints[0]
      setEndpointAId(stock.id)
    }
    if (endpoints.length > 1 && !endpointBId) {
      const custom =
        endpoints.find((e) => e.impl_id.includes('custom') && e.id !== endpointAId) ??
        endpoints.find((e) => e.id !== (endpointAId || endpoints[0]?.id)) ??
        endpoints[1]
      if (custom) setEndpointBId(custom.id)
    }
  }, [endpoints, endpointAId, endpointBId])

  const fetchRuns = useCallback(async () => {
    try {
      const list = await api.listLoadTests()
      setRuns(list)
      setLoadingRuns(false)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load benchmark runs')
      setLoadingRuns(false)
    }
  }, [])

  useEffect(() => {
    void fetchRuns()
  }, [fetchRuns, eventTick])

  const activeRunningTests = useMemo(
    () => runs.filter((r) => r.status === 'running' || r.status === 'queued'),
    [runs],
  )

  // Polling fallback while any test is actively running
  useEffect(() => {
    if (activeRunningTests.length === 0) return
    const timer = window.setInterval(() => {
      void fetchRuns()
    }, 2000)
    return () => window.clearInterval(timer)
  }, [activeRunningTests.length, fetchRuns])

  // Detect historical A100 Stock + Custom A pair for one-click comparison
  const historicalPair = useMemo(() => {
    const completed = runs.filter((r) => r.status === 'completed')
    const stock = completed.find(
      (r) =>
        r.name.toLowerCase().includes('exp00') &&
        r.name.toLowerCase().includes('stock') &&
        r.name.toLowerCase().includes('warm'),
    ) ?? completed.find((r) => r.name.toLowerCase().includes('exp00'))
    const custom = completed.find(
      (r) =>
        r.name.toLowerCase().includes('exp01') &&
        r.name.toLowerCase().includes('apples'),
    ) ?? completed.find((r) => r.name.toLowerCase().includes('exp01'))
    if (stock && custom && stock.id !== custom.id) {
      return { stock, custom }
    }
    return null
  }, [runs])

  // Pre-populate compare selectors once runs arrive
  useEffect(() => {
    const completed = runs.filter((r) => r.status === 'completed')
    if (completed.length >= 2 && !compareBaselineId && !compareCandidateId) {
      if (historicalPair) {
        setCompareBaselineId(historicalPair.stock.id)
        setCompareCandidateId(historicalPair.custom.id)
      } else {
        setCompareBaselineId(completed[0].id)
        setCompareCandidateId(completed[1].id)
      }
    }
    if (!selectedRunId && !adhocComparison && runs.length > 0) {
      setSelectedRunId(runs[0].id)
    }
  }, [runs, historicalPair, compareBaselineId, compareCandidateId, selectedRunId, adhocComparison])

  const toggleConcurrency = (c: number) => {
    setSelectedConcurrencies((prev) => {
      const exists = prev.includes(c)
      const next = exists ? prev.filter((x) => x !== c) : [...prev, c]
      return next.sort((a, b) => a - b)
    })
  }

  const handleLaunchTest = async (e: FormEvent) => {
    e.preventDefault()
    if (selectedConcurrencies.length === 0) {
      setError('Select at least one concurrency level.')
      return
    }
    if (mode === 'ab' && (!endpointAId || !endpointBId)) {
      setError('Select both Endpoint A and Endpoint B for A/B comparison.')
      return
    }
    if (mode === 'single' && !endpointAId) {
      setError('Select an endpoint for Single Endpoint load testing.')
      return
    }

    setLaunching(true)
    setError(null)
    try {
      const created = await api.startLoadTest({
        name: runName.trim() || undefined,
        mode,
        logical_model: logicalModel,
        endpoint_a_id: mode === 'gateway' ? null : endpointAId || null,
        endpoint_b_id: mode === 'ab' ? endpointBId || null : null,
        concurrency_levels: selectedConcurrencies,
        requests_per_level: requestsPerLevel,
        max_tokens: maxTokens,
        prompt_profile: promptProfile,
        thinking,
      })
      setRunName('')
      setAdhocComparison(null)
      setSelectedRunId(created.id)
      await fetchRuns()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start load test')
    } finally {
      setLaunching(false)
    }
  }

  const handleCompareRuns = async (baseId = compareBaselineId, candId = compareCandidateId) => {
    if (!baseId || !candId) {
      setError('Choose both a Baseline and Candidate run to compare.')
      return
    }
    setComparing(true)
    setError(null)
    try {
      const res = await api.compareLoadTests({
        baseline_id: baseId,
        candidate_id: candId,
      })
      setCompareBaselineId(baseId)
      setCompareCandidateId(candId)
      setAdhocComparison(res)
      setSelectedRunId(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Comparison failed')
    } finally {
      setComparing(false)
    }
  }

  const handleDeleteRun = async (runId: string) => {
    try {
      await api.deleteLoadTest(runId)
      if (selectedRunId === runId) {
        setSelectedRunId(null)
      }
      await fetchRuns()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete load test')
    }
  }

  const selectedRun = useMemo(
    () => runs.find((r) => r.id === selectedRunId) ?? null,
    [runs, selectedRunId],
  )

  const activeComparison = useMemo<LoadTestComparison | null>(() => {
    if (adhocComparison) return adhocComparison
    if (selectedRun?.mode === 'ab') {
      return asComparison(selectedRun.comparison)
    }
    return null
  }, [adhocComparison, selectedRun])

  const completedRuns = useMemo(
    () => runs.filter((r) => r.status === 'completed'),
    [runs],
  )

  const modelChoices = useMemo(() => {
    const s = new Set<string>(['qwen35_35b_a3b'])
    models.forEach((m) => s.add(m.logical_model))
    endpoints.forEach((e) => s.add(e.logical_model))
    return Array.from(s)
  }, [models, endpoints])

  return (
    <div className="space-y-6">
      {error ? (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{error}</span>
        </div>
      ) : null}

      {/* Live Progress Banners */}
      {activeRunningTests.map((run) => (
        <div
          key={run.id}
          className="rounded-xl border border-cyan-500/40 bg-cyan-950/20 p-4 shadow-lg"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <Loader2 className="h-4 w-4 animate-spin text-cyan-400" />
              <span className="text-sm font-semibold text-zinc-100">{run.name}</span>
              <LoadTestModeBadge mode={run.mode} />
              <LoadTestStatusBadge status={run.status} />
            </div>
            <span className="font-mono text-sm font-semibold text-cyan-300">
              {run.progress_pct.toFixed(0)}%
            </span>
          </div>
          <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-zinc-900">
            <div
              className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all duration-300"
              style={{ width: `${Math.max(4, Math.min(100, run.progress_pct))}%` }}
            />
          </div>
          <div className="mt-2 flex items-center justify-between text-xs text-zinc-400">
            <span>{run.progress_message || 'Executing concurrency sweep...'}</span>
            <span className="font-mono text-[11px] text-zinc-500">
              conc: [{run.config.concurrency_levels.join(', ')}] · {run.config.requests_per_level}{' '}
              req/lvl
            </span>
          </div>
        </div>
      ))}

      {/* Launch Load Test Panel */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 pb-4">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <Gauge className="h-4 w-4 text-indigo-400" />
              <span>Launch Load Test</span>
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Deterministic same-seed concurrency sweeps across endpoints or live gateway routes
            </p>
          </div>

          {/* Mode Tabs */}
          <div className="flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 p-1">
            {(
              [
                { id: 'ab', label: 'A vs B Head-to-Head' },
                { id: 'single', label: 'Single Endpoint' },
                { id: 'gateway', label: 'Gateway Route (Split + Shadow)' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setMode(tab.id)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
                  mode === tab.id
                    ? 'bg-indigo-500 text-white shadow'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <form onSubmit={handleLaunchTest} className="mt-4 space-y-4">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
            {mode === 'ab' ? (
              <>
                <div className="md:col-span-4">
                  <label className="mb-1 block text-xs font-medium text-zinc-300">
                    Endpoint A (Baseline)
                  </label>
                  <select
                    value={endpointAId}
                    onChange={(e) => setEndpointAId(e.target.value)}
                    className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                  >
                    <option value="">— Select Endpoint A —</option>
                    {endpoints.map((ep) => (
                      <option key={ep.id} value={ep.id}>
                        {ep.name} ({ep.impl_id}) [{ep.status}]
                      </option>
                    ))}
                  </select>
                </div>
                <div className="md:col-span-4">
                  <label className="mb-1 block text-xs font-medium text-zinc-300">
                    Endpoint B (Candidate)
                  </label>
                  <select
                    value={endpointBId}
                    onChange={(e) => setEndpointBId(e.target.value)}
                    className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 focus:border-cyan-500 focus:outline-none"
                  >
                    <option value="">— Select Endpoint B —</option>
                    {endpoints.map((ep) => (
                      <option key={ep.id} value={ep.id}>
                        {ep.name} ({ep.impl_id}) [{ep.status}]
                      </option>
                    ))}
                  </select>
                </div>
              </>
            ) : mode === 'single' ? (
              <div className="md:col-span-8">
                <label className="mb-1 block text-xs font-medium text-zinc-300">
                  Target Endpoint
                </label>
                <select
                  value={endpointAId}
                  onChange={(e) => setEndpointAId(e.target.value)}
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
                >
                  <option value="">— Select Endpoint —</option>
                  {endpoints.map((ep) => (
                    <option key={ep.id} value={ep.id}>
                      {ep.name} ({ep.impl_key}) [{ep.status}]
                    </option>
                  ))}
                </select>
              </div>
            ) : (
              <div className="md:col-span-8">
                <label className="mb-1 block text-xs font-medium text-zinc-300">
                  Gateway Logical Model (exercises live Traffic Split + Shadow policy)
                </label>
                <select
                  value={logicalModel}
                  onChange={(e) => setLogicalModel(e.target.value)}
                  className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-cyan-500 focus:outline-none"
                >
                  {modelChoices.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>
            )}

            <div className="md:col-span-4">
              <label className="mb-1 block text-xs font-medium text-zinc-300">
                Run Name (optional)
              </label>
              <input
                type="text"
                value={runName}
                onChange={(e) => setRunName(e.target.value)}
                placeholder="Auto-generated if empty"
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-12">
            {/* Concurrency Level Checkboxes */}
            <div className="lg:col-span-4">
              <label className="mb-1.5 block text-xs font-medium text-zinc-300">
                Concurrency Levels
              </label>
              <div className="flex flex-wrap items-center gap-1.5">
                {CONCURRENCY_PRESETS.map((c) => {
                  const active = selectedConcurrencies.includes(c)
                  return (
                    <button
                      key={c}
                      type="button"
                      onClick={() => toggleConcurrency(c)}
                      className={`rounded-md border px-2.5 py-1.5 font-mono text-xs font-medium transition ${
                        active
                          ? 'border-indigo-500 bg-indigo-500/20 text-indigo-200'
                          : 'border-zinc-800 bg-zinc-950 text-zinc-500 hover:text-zinc-300'
                      }`}
                    >
                      c={c}
                    </button>
                  )
                })}
              </div>
            </div>

            <div className="lg:col-span-2">
              <label className="mb-1 block text-xs font-medium text-zinc-300">Req / Level</label>
              <input
                type="number"
                min={2}
                max={200}
                value={requestsPerLevel}
                onChange={(e) =>
                  setRequestsPerLevel(Math.max(2, Number.parseInt(e.target.value, 10) || 8))
                }
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="lg:col-span-2">
              <label className="mb-1 block text-xs font-medium text-zinc-300">Max Tokens</label>
              <input
                type="number"
                min={16}
                max={4096}
                step={16}
                value={maxTokens}
                onChange={(e) =>
                  setMaxTokens(Math.max(16, Number.parseInt(e.target.value, 10) || 96))
                }
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="lg:col-span-2">
              <label className="mb-1 block text-xs font-medium text-zinc-300">Prompt Profile</label>
              <select
                value={promptProfile}
                onChange={(e) => setPromptProfile(e.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-1.5 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              >
                {PROMPT_PROFILES.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex items-end justify-between gap-2 lg:col-span-2">
              <label className="flex cursor-pointer items-center gap-2 pb-2 text-xs text-zinc-300">
                <input
                  type="checkbox"
                  checked={thinking}
                  onChange={(e) => setThinking(e.target.checked)}
                  className="h-4 w-4 rounded border-zinc-700 bg-zinc-950 text-indigo-500"
                />
                <span>Thinking</span>
              </label>

              <button
                type="submit"
                disabled={launching}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500 px-4 py-2 text-xs font-semibold text-white shadow-lg shadow-indigo-500/20 transition hover:bg-indigo-400 disabled:opacity-50"
              >
                {launching ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Play className="h-3.5 w-3.5" />
                )}
                <span>Run Load Test</span>
              </button>
            </div>
          </div>
        </form>
      </section>

      {/* Compare Any Two Runs Bar */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-2">
            <GitCompare className="h-4 w-4 text-emerald-400" />
            <span className="text-xs font-semibold text-zinc-100">Compare Any Two Runs</span>
            {historicalPair ? (
              <button
                type="button"
                onClick={() =>
                  void handleCompareRuns(historicalPair.stock.id, historicalPair.custom.id)
                }
                disabled={comparing}
                className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-0.5 text-[11px] font-medium text-emerald-300 transition hover:bg-emerald-500/20"
              >
                <Sparkles className="h-3 w-3" />
                <span>1-Click: Real A100 Stock vs Custom A</span>
              </button>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={compareBaselineId}
              onChange={(e) => setCompareBaselineId(e.target.value)}
              className="max-w-[260px] rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200 focus:border-indigo-500 focus:outline-none"
            >
              <option value="">Baseline Run...</option>
              {completedRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </select>

            <ArrowLeftRight className="h-3.5 w-3.5 text-zinc-500" />

            <select
              value={compareCandidateId}
              onChange={(e) => setCompareCandidateId(e.target.value)}
              className="max-w-[260px] rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-200 focus:border-cyan-500 focus:outline-none"
            >
              <option value="">Candidate Run...</option>
              {completedRuns.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => void handleCompareRuns()}
              disabled={comparing || !compareBaselineId || !compareCandidateId}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-emerald-500 disabled:opacity-50"
            >
              {comparing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
              <span>Compare</span>
            </button>
          </div>
        </div>
      </section>

      {/* Main Split: History Sidebar + Interactive Charts & Results */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Run History Sidebar */}
        <aside className="rounded-xl border border-zinc-800 bg-zinc-900/60 xl:col-span-4">
          <div className="flex items-center justify-between border-b border-zinc-800 px-4 py-3">
            <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-zinc-300">
              <History className="h-3.5 w-3.5 text-zinc-400" />
              <span>Run History ({runs.length})</span>
            </h3>
          </div>

          {loadingRuns ? (
            <div className="flex items-center justify-center py-10 text-xs text-zinc-500">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              Loading runs...
            </div>
          ) : runs.length === 0 ? (
            <div className="px-5 py-10 text-center text-xs text-zinc-500">
              No load tests recorded yet. Launch an A/B or Single Endpoint sweep above.
            </div>
          ) : (
            <div className="max-h-[680px] divide-y divide-zinc-800/70 overflow-y-auto">
              {runs.map((run) => {
                const isSelected = !adhocComparison && selectedRunId === run.id
                const comp = run.mode === 'ab' ? asComparison(run.comparison) : null
                return (
                  <div
                    key={run.id}
                    onClick={() => {
                      setAdhocComparison(null)
                      setSelectedRunId(run.id)
                    }}
                    className={`group cursor-pointer px-4 py-3 transition ${
                      isSelected
                        ? 'bg-indigo-500/10 ring-1 ring-inset ring-indigo-500/40'
                        : 'hover:bg-zinc-800/40'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="truncate text-xs font-semibold text-zinc-100">
                          {run.name}
                        </div>
                        <div className="mt-1 flex flex-wrap items-center gap-1.5">
                          <LoadTestModeBadge mode={run.mode} />
                          <LoadTestStatusBadge status={run.status} />
                          {run.source === 'imported' ? (
                            <span className="rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 text-[10px] font-medium text-amber-300">
                              A100 Historical
                            </span>
                          ) : null}
                        </div>
                      </div>
                      <button
                        type="button"
                        title="Delete run"
                        onClick={(e) => {
                          e.stopPropagation()
                          void handleDeleteRun(run.id)
                        }}
                        className="rounded p-1 text-zinc-600 opacity-0 transition hover:bg-rose-500/10 hover:text-rose-400 group-hover:opacity-100"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    <div className="mt-2 flex items-center justify-between text-[11px] text-zinc-500">
                      <span className="font-mono">
                        c=[{run.config.concurrency_levels.join(',')}] · {run.config.prompt_profile}
                      </span>
                      <span className="flex items-center gap-1">
                        <Clock className="h-3 w-3" />
                        {formatRelativeTime(run.created_at)}
                      </span>
                    </div>

                    {comp?.overall?.mean_out_tps_delta_pct !== undefined &&
                    comp.overall.mean_out_tps_delta_pct !== null ? (
                      <div className="mt-2 flex items-center gap-2">
                        <DeltaBadge
                          pct={comp.overall.mean_out_tps_delta_pct}
                          higherIsBetter={true}
                          suffix="tok/s"
                        />
                        {comp.overall.mean_tpot_speedup_x ? (
                          <span className="font-mono text-[11px] text-emerald-300">
                            {comp.overall.mean_tpot_speedup_x.toFixed(2)}× TPOT
                          </span>
                        ) : null}
                      </div>
                    ) : null}
                  </div>
                )
              })}
            </div>
          )}
        </aside>

        {/* Results & Charts Panel */}
        <div className="space-y-5 xl:col-span-8">
          {activeComparison ? (
            <ComparisonView comparison={activeComparison} />
          ) : selectedRun ? (
            <SingleOrGatewayView run={selectedRun} endpointById={endpointById} />
          ) : (
            <div className="flex flex-col items-center justify-center rounded-xl border border-zinc-800 bg-zinc-900/50 px-6 py-20 text-center">
              <BarChart3 className="h-9 w-9 text-zinc-600" />
              <p className="mt-3 text-sm font-medium text-zinc-300">
                Select a run or compare two runs to visualize telemetry
              </p>
              <p className="mt-1 text-xs text-zinc-500">
                Click any historical A100 run or live A/B test on the left, or use the Compare bar
                above.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function ComparisonView({ comparison }: { comparison: LoadTestComparison }) {
  const { baseline_label, candidate_label, rows, overall } = comparison

  const chartData = useMemo(
    () =>
      rows.map((r) => ({
        conc: `c=${r.concurrency}`,
        concurrency: r.concurrency,
        baseOutTps: r.base_out_tps,
        candOutTps: r.cand_out_tps,
        baseTpot: r.base_tpot_ms,
        candTpot: r.cand_tpot_ms,
        baseTtft: r.base_ttft_p50_ms,
        candTtft: r.cand_ttft_p50_ms,
        baseLat: r.base_latency_p50_s,
        candLat: r.cand_latency_p50_s,
      })),
    [rows],
  )

  return (
    <div className="space-y-5">
      {/* Verdict Banner */}
      <div className="rounded-xl border border-emerald-500/30 bg-gradient-to-r from-emerald-950/40 via-zinc-900/90 to-indigo-950/30 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-300">
              <Trophy className="h-3.5 w-3.5" />
              <span>Head-to-Head Comparison</span>
            </div>
            <h3 className="text-base font-semibold text-zinc-100">
              {overall.verdict || `${candidate_label} vs ${baseline_label}`}
            </h3>
            <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-400">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-indigo-400" />
                Baseline: <strong className="text-zinc-200">{baseline_label}</strong>
              </span>
              <span className="text-zinc-600">vs</span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-emerald-400" />
                Candidate: <strong className="text-zinc-200">{candidate_label}</strong>
              </span>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {overall.mean_out_tps_speedup_x ? (
              <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-center">
                <div className="text-[10px] uppercase tracking-wider text-emerald-300">
                  Throughput
                </div>
                <div className="font-mono text-lg font-bold text-emerald-200">
                  {overall.mean_out_tps_speedup_x.toFixed(2)}×
                </div>
              </div>
            ) : null}
            {overall.mean_tpot_speedup_x ? (
              <div className="rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-1.5 text-center">
                <div className="text-[10px] uppercase tracking-wider text-cyan-300">
                  Decode TPOT
                </div>
                <div className="font-mono text-lg font-bold text-cyan-200">
                  {overall.mean_tpot_speedup_x.toFixed(2)}×
                </div>
              </div>
            ) : null}
            {overall.peak_cand_out_tps ? (
              <div className="rounded-lg border border-zinc-700 bg-zinc-900/90 px-3 py-1.5 text-center">
                <div className="text-[10px] uppercase tracking-wider text-zinc-400">
                  Peak tok/s
                </div>
                <div className="font-mono text-lg font-bold text-zinc-100">
                  {overall.peak_cand_out_tps.toFixed(0)}
                </div>
              </div>
            ) : null}
          </div>
        </div>
      </div>

      {/* 2x2 Recharts Grid */}
      {chartData.length > 0 ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {/* 1. Output Throughput */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-xs font-semibold text-zinc-200">
                Output Throughput (tok/s) vs Concurrency
              </h4>
              <span className="text-[10px] text-emerald-400">higher is better</span>
            </div>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 5, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                  <XAxis dataKey="conc" stroke="#a1a1aa" fontSize={11} />
                  <YAxis stroke="#a1a1aa" fontSize={11} />
                  <Tooltip content={<DarkChartTooltip unit="tok/s" digits={1} />} />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Bar
                    dataKey="baseOutTps"
                    name={baseline_label}
                    fill="#818cf8"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="candOutTps"
                    name={candidate_label}
                    fill="#34d399"
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* 2. Decode TPOT */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-xs font-semibold text-zinc-200">
                Decode TPOT (ms) vs Concurrency
              </h4>
              <span className="text-[10px] text-cyan-400">lower is better</span>
            </div>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 5, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                  <XAxis dataKey="conc" stroke="#a1a1aa" fontSize={11} />
                  <YAxis stroke="#a1a1aa" fontSize={11} />
                  <Tooltip content={<DarkChartTooltip unit="ms" digits={2} />} />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Line
                    type="monotone"
                    dataKey="baseTpot"
                    name={baseline_label}
                    stroke="#818cf8"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="candTpot"
                    name={candidate_label}
                    stroke="#22d3ee"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* 3. TTFT p50 */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-xs font-semibold text-zinc-200">
                TTFT p50 (ms) vs Concurrency
              </h4>
              <span className="text-[10px] text-cyan-400">lower is better</span>
            </div>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 5, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                  <XAxis dataKey="conc" stroke="#a1a1aa" fontSize={11} />
                  <YAxis stroke="#a1a1aa" fontSize={11} />
                  <Tooltip content={<DarkChartTooltip unit="ms" digits={1} />} />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Line
                    type="monotone"
                    dataKey="baseTtft"
                    name={baseline_label}
                    stroke="#818cf8"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="candTtft"
                    name={candidate_label}
                    stroke="#34d399"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* 4. E2E Latency p50 */}
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <div className="mb-3 flex items-center justify-between">
              <h4 className="text-xs font-semibold text-zinc-200">
                E2E Latency p50 (s) vs Concurrency
              </h4>
              <span className="text-[10px] text-cyan-400">lower is better</span>
            </div>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 5, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                  <XAxis dataKey="conc" stroke="#a1a1aa" fontSize={11} />
                  <YAxis stroke="#a1a1aa" fontSize={11} />
                  <Tooltip content={<DarkChartTooltip unit="s" digits={2} />} />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Bar
                    dataKey="baseLat"
                    name={baseline_label}
                    fill="#818cf8"
                    radius={[4, 4, 0, 0]}
                  />
                  <Bar
                    dataKey="candLat"
                    name={candidate_label}
                    fill="#22d3ee"
                    radius={[4, 4, 0, 0]}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      ) : null}

      {/* Per-Concurrency Delta Table */}
      <div className="overflow-x-auto rounded-xl border border-zinc-800 bg-zinc-900/60">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-zinc-800 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              <th className="px-4 py-3">Conc</th>
              <th className="px-3 py-3 text-right">Out tok/s (A → B)</th>
              <th className="px-3 py-3 text-right">Speedup</th>
              <th className="px-3 py-3 text-right">TPOT ms (A → B)</th>
              <th className="px-3 py-3 text-right">TPOT Δ</th>
              <th className="px-3 py-3 text-right">TTFT p50 ms</th>
              <th className="px-3 py-3 text-right">E2E p50 s</th>
              <th className="px-4 py-3 text-right">Err %</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/70 font-mono">
            {rows.map((r) => (
              <tr key={r.concurrency} className="hover:bg-zinc-800/30">
                <td className="px-4 py-3 font-semibold text-zinc-100">c={r.concurrency}</td>
                <td className="px-3 py-3 text-right text-zinc-300">
                  <span className="text-indigo-300">{fmtNum(r.base_out_tps, 1)}</span>
                  <span className="mx-1 text-zinc-600">→</span>
                  <span className="text-emerald-300">{fmtNum(r.cand_out_tps, 1)}</span>
                </td>
                <td className="px-3 py-3 text-right">
                  <div className="inline-flex items-center gap-1">
                    <DeltaBadge pct={r.out_tps_delta_pct} higherIsBetter={true} />
                    {r.out_tps_speedup_x ? (
                      <span className="text-[11px] text-zinc-400">
                        ({r.out_tps_speedup_x.toFixed(2)}×)
                      </span>
                    ) : null}
                  </div>
                </td>
                <td className="px-3 py-3 text-right text-zinc-300">
                  <span className="text-indigo-300">{fmtNum(r.base_tpot_ms, 2)}</span>
                  <span className="mx-1 text-zinc-600">→</span>
                  <span className="text-cyan-300">{fmtNum(r.cand_tpot_ms, 2)}</span>
                </td>
                <td className="px-3 py-3 text-right">
                  <DeltaBadge pct={r.tpot_delta_pct} higherIsBetter={false} />
                </td>
                <td className="px-3 py-3 text-right text-zinc-300">
                  <span>{fmtNum(r.base_ttft_p50_ms, 0)}</span>
                  <span className="mx-1 text-zinc-600">→</span>
                  <span>{fmtNum(r.cand_ttft_p50_ms, 0)}</span>
                </td>
                <td className="px-3 py-3 text-right text-zinc-300">
                  <span>{fmtNum(r.base_latency_p50_s, 2)}</span>
                  <span className="mx-1 text-zinc-600">→</span>
                  <span>{fmtNum(r.cand_latency_p50_s, 2)}</span>
                </td>
                <td className="px-4 py-3 text-right text-zinc-400">
                  {fmtPct(r.base_error_rate_pct, 0)} / {fmtPct(r.cand_error_rate_pct, 0)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Estimated Token Economics & Fleet Savings */}
      <ComparisonCostEstimationCard
        rows={rows}
        baselineLabel={baseline_label}
        candidateLabel={candidate_label}
        hardwareHint={`${baseline_label} ${candidate_label}`}
      />
    </div>
  )
}

function SingleOrGatewayView({
  run,
  endpointById,
}: {
  run: LoadTestRun
  endpointById: Map<string, Endpoint>
}) {
  const summaries = useMemo(() => getRunSlotSummaries(run, 'a'), [run])
  const gatewayRouting = useMemo(
    () => (run.mode === 'gateway' ? extractGatewayRouting(run) : null),
    [run],
  )
  const gatewayShadowStats = useMemo(
    () => (run.mode === 'gateway' ? extractGatewayShadowStats(run) : null),
    [run],
  )

  const chartData = useMemo(
    () =>
      summaries.map((s) => ({
        conc: `c=${s.concurrency}`,
        outTps: s.output_tok_per_s,
        tpot: s.tpot_mean_ms,
        ttft: s.ttft_p50_ms,
        lat: s.latency_p50_s,
      })),
    [summaries],
  )

  const routedEntries = useMemo(() => {
    if (!gatewayRouting) return []
    const counts = gatewayRouting.routed_counts
    const total = Object.values(counts).reduce((a, b) => a + b, 0)
    return Object.entries(counts)
      .sort((a, b) => b[1] - a[1])
      .map(([epId, count]) => ({
        epId,
        label: endpointById.get(epId)?.name ?? epId,
        implId: endpointById.get(epId)?.impl_id ?? '',
        count,
        pct: total > 0 ? (count / total) * 100 : 0,
      }))
  }, [gatewayRouting, endpointById])

  const barPalette = ['bg-indigo-500', 'bg-cyan-500', 'bg-emerald-500', 'bg-amber-500']

  return (
    <div className="space-y-5">
      {/* Header Card */}
      <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-base font-semibold text-zinc-100">{run.name}</h3>
              <LoadTestModeBadge mode={run.mode} />
              <LoadTestStatusBadge status={run.status} />
            </div>
            <p className="mt-1 font-mono text-xs text-zinc-400">
              {run.endpoint_a_label ?? run.logical_model} · profile: {run.config.prompt_profile} ·
              max_tokens: {run.config.max_tokens} · req/level: {run.config.requests_per_level}
            </p>
          </div>
          {run.error ? (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs text-rose-300">
              {run.error}
            </div>
          ) : null}
        </div>
      </div>

      {/* Gateway Mode: Observed Traffic Split Distribution & Shadow Summary */}
      {run.mode === 'gateway' && gatewayRouting ? (
        <div className="rounded-xl border border-cyan-500/30 bg-zinc-900/70 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-cyan-300">
              <Flame className="h-3.5 w-3.5" />
              <span>Observed Gateway Traffic Split &amp; Shadow Summary</span>
            </h4>
            <span className="font-mono text-xs text-cyan-200">
              Shadow triggered: {gatewayRouting.shadow_triggered} requests
            </span>
          </div>

          {routedEntries.length > 0 ? (
            <div className="space-y-2.5">
              <div className="flex h-4 w-full overflow-hidden rounded-full bg-zinc-950 p-0.5 ring-1 ring-zinc-800">
                {routedEntries.map((entry, idx) => (
                  <div
                    key={entry.epId}
                    style={{ width: `${entry.pct}%` }}
                    title={`${entry.label}: ${entry.count} (${entry.pct.toFixed(1)}%)`}
                    className={`h-full first:rounded-l-full last:rounded-r-full ${barPalette[idx % barPalette.length]}`}
                  />
                ))}
              </div>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                {routedEntries.map((entry, idx) => (
                  <div
                    key={entry.epId}
                    className="flex items-center justify-between rounded-lg border border-zinc-800 bg-zinc-950/70 px-3 py-2 text-xs"
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className={`h-2.5 w-2.5 rounded-full ${barPalette[idx % barPalette.length]}`}
                      />
                      <span className="font-medium text-zinc-200">{entry.label}</span>
                      {entry.implId ? (
                        <span className="font-mono text-[11px] text-zinc-500">
                          ({entry.implId})
                        </span>
                      ) : null}
                    </div>
                    <div className="font-mono text-zinc-200">
                      {entry.count} req{' '}
                      <span className="text-cyan-300">({entry.pct.toFixed(1)}%)</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <p className="text-xs text-zinc-500">No per-endpoint routing headers recorded.</p>
          )}

          {gatewayShadowStats && gatewayShadowStats.total_pairs > 0 ? (
            <div className="grid grid-cols-2 gap-3 border-t border-zinc-800 pt-3 sm:grid-cols-4">
              <div>
                <div className="text-[11px] text-zinc-500">Total Shadow Pairs</div>
                <div className="font-mono text-sm font-semibold text-zinc-100">
                  {gatewayShadowStats.total_pairs}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-zinc-500">TPOT (Pri → Shd)</div>
                <div className="font-mono text-sm font-semibold text-zinc-100">
                  {fmtMs(gatewayShadowStats.primary_tpot_mean_ms, 2)} →{' '}
                  <span className="text-emerald-300">
                    {fmtMs(gatewayShadowStats.shadow_tpot_mean_ms, 2)}
                  </span>
                </div>
              </div>
              <div>
                <div className="text-[11px] text-zinc-500">TPOT Speedup</div>
                <div className="mt-0.5">
                  <DeltaBadge
                    pct={gatewayShadowStats.tpot_speedup_pct}
                    higherIsBetter={true}
                    suffix="faster"
                  />
                </div>
              </div>
              <div>
                <div className="text-[11px] text-zinc-500">TTFT p50 (Pri → Shd)</div>
                <div className="font-mono text-sm font-semibold text-zinc-100">
                  {fmtMs(gatewayShadowStats.primary_ttft_p50_ms, 0)} →{' '}
                  {fmtMs(gatewayShadowStats.shadow_ttft_p50_ms, 0)}
                </div>
              </div>
            </div>
          ) : null}
        </div>
      ) : null}

      {/* Charts */}
      {chartData.length > 0 ? (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <h4 className="mb-3 text-xs font-semibold text-zinc-200">
              Output Throughput (tok/s) vs Concurrency
            </h4>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                  <XAxis dataKey="conc" stroke="#a1a1aa" fontSize={11} />
                  <YAxis stroke="#a1a1aa" fontSize={11} />
                  <Tooltip content={<DarkChartTooltip unit="tok/s" digits={1} />} />
                  <Bar dataKey="outTps" name="Output tok/s" fill="#34d399" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <h4 className="mb-3 text-xs font-semibold text-zinc-200">
              Decode TPOT (ms) vs Concurrency
            </h4>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                  <XAxis dataKey="conc" stroke="#a1a1aa" fontSize={11} />
                  <YAxis stroke="#a1a1aa" fontSize={11} />
                  <Tooltip content={<DarkChartTooltip unit="ms" digits={2} />} />
                  <Line
                    type="monotone"
                    dataKey="tpot"
                    name="TPOT (ms)"
                    stroke="#22d3ee"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <h4 className="mb-3 text-xs font-semibold text-zinc-200">
              TTFT p50 (ms) vs Concurrency
            </h4>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                  <XAxis dataKey="conc" stroke="#a1a1aa" fontSize={11} />
                  <YAxis stroke="#a1a1aa" fontSize={11} />
                  <Tooltip content={<DarkChartTooltip unit="ms" digits={1} />} />
                  <Line
                    type="monotone"
                    dataKey="ttft"
                    name="TTFT p50 (ms)"
                    stroke="#818cf8"
                    strokeWidth={2.5}
                    dot={{ r: 4 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
            <h4 className="mb-3 text-xs font-semibold text-zinc-200">
              E2E Latency p50 (s) vs Concurrency
            </h4>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                  <XAxis dataKey="conc" stroke="#a1a1aa" fontSize={11} />
                  <YAxis stroke="#a1a1aa" fontSize={11} />
                  <Tooltip content={<DarkChartTooltip unit="s" digits={2} />} />
                  <Bar dataKey="lat" name="E2E p50 (s)" fill="#818cf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      ) : (
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-8 text-center text-xs text-zinc-500">
          {run.status === 'running' || run.status === 'queued'
            ? 'Waiting for first concurrency level to complete...'
            : 'No concurrency summary records found for this run.'}
        </div>
      )}

      {/* Summary Table */}
      {summaries.length > 0 ? (
        <div className="overflow-x-auto rounded-xl border border-zinc-800 bg-zinc-900/60">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-zinc-800 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                <th className="px-4 py-3">Conc</th>
                <th className="px-3 py-3 text-right">Completed</th>
                <th className="px-3 py-3 text-right">Out tok/s</th>
                <th className="px-3 py-3 text-right">Total tok/s</th>
                <th className="px-3 py-3 text-right">TTFT p50</th>
                <th className="px-3 py-3 text-right">TPOT mean</th>
                <th className="px-3 py-3 text-right">E2E p50</th>
                <th className="px-4 py-3 text-right">Req/s</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/70 font-mono">
              {summaries.map((s) => (
                <tr key={s.concurrency} className="hover:bg-zinc-800/30">
                  <td className="px-4 py-2.5 font-semibold text-zinc-100">c={s.concurrency}</td>
                  <td className="px-3 py-2.5 text-right text-zinc-300">
                    {s.completed}/{s.total_requests}
                    {s.failed > 0 ? <span className="ml-1 text-rose-400">({s.failed} err)</span> : null}
                  </td>
                  <td className="px-3 py-2.5 text-right text-emerald-300">
                    {fmtNum(s.output_tok_per_s, 1)}
                  </td>
                  <td className="px-3 py-2.5 text-right text-zinc-300">
                    {fmtNum(s.total_tok_per_s, 1)}
                  </td>
                  <td className="px-3 py-2.5 text-right text-zinc-300">
                    {fmtMs(s.ttft_p50_ms, 1)}
                  </td>
                  <td className="px-3 py-2.5 text-right text-cyan-300">
                    {fmtMs(s.tpot_mean_ms, 2)}
                  </td>
                  <td className="px-3 py-2.5 text-right text-zinc-300">
                    {fmtSec(s.latency_p50_s, 2)}
                  </td>
                  <td className="px-4 py-2.5 text-right text-zinc-400">
                    {fmtNum(s.req_per_s, 2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}

      {/* Estimated Token Economics ($ / 1M Tokens) */}
      {summaries.length > 0 ? (
        <SingleCostEstimationCard
          summaries={summaries}
          hardwareHint={`${run.name} ${run.endpoint_a_label ?? ''} ${
            run.config.endpoint_a_id ? endpointById.get(run.config.endpoint_a_id)?.hardware_target ?? '' : ''
          }`}
        />
      ) : null}
    </div>
  )
}
