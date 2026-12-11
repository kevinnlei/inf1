import { useEffect, useMemo, useState } from 'react'
import { Cpu, DollarSign, Info, Sparkles } from 'lucide-react'
import type { ComparisonRow, ConcurrencySummary } from '../api/types'
import { DeltaBadge } from './Badges'

export interface GpuCostPreset {
  id: string
  label: string
  shortLabel: string
  hourlyUsd: number
  notes: string
}

export const GPU_COST_PRESETS: GpuCostPreset[] = [
  {
    id: 'a100_40gb',
    label: 'A100 40GB (Cloud / Colab)',
    shortLabel: 'A100 40GB',
    hourlyUsd: 1.29,
    notes: 'Typical on-demand cloud / Colab Pro+ compute-unit equivalent',
  },
  {
    id: 'a100_80gb',
    label: 'A100 80GB SXM4 (Cloud)',
    shortLabel: 'A100 80GB',
    hourlyUsd: 1.79,
    notes: 'Typical cloud 1x A100-80GB SXM4 on-demand rate',
  },
  {
    id: 'h100_80gb',
    label: 'H100 80GB SXM5 (Cloud)',
    shortLabel: 'H100 80GB',
    hourlyUsd: 2.99,
    notes: 'Typical cloud 1x H100-80GB SXM5 on-demand rate',
  },
  {
    id: 'l40s_48gb',
    label: 'L40S 48GB (Cloud)',
    shortLabel: 'L40S 48GB',
    hourlyUsd: 1.14,
    notes: 'Typical cloud 1x L40S-48GB on-demand rate',
  },
  {
    id: 'l4_24gb',
    label: 'L4 24GB (Cloud)',
    shortLabel: 'L4 24GB',
    hourlyUsd: 0.7,
    notes: 'Typical cloud 1x L4-24GB on-demand rate',
  },
]

const UTILIZATION_OPTIONS = [
  { value: 0.5, label: '50%' },
  { value: 0.7, label: '70%' },
  { value: 1.0, label: '100%' },
]

// Standard industry output-to-input token price ratio (decode is ~4x more expensive than prefill)
const OUTPUT_TO_INPUT_WEIGHT = 4.0

export function inferGpuPresetId(hint?: string | null): string {
  const s = (hint ?? '').toLowerCase()
  if (s.includes('h100')) return 'h100_80gb'
  if (s.includes('l40s') || s.includes('l40')) return 'l40s_48gb'
  if (/\bl4\b/.test(s) || s.includes('l4_24') || s.includes('l4-24')) return 'l4_24gb'
  if (s.includes('80gb') || s.includes('high_ram') || s.includes('high-ram')) return 'a100_80gb'
  return 'a100_40gb'
}

export function fmtUsdPerM(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—'
  if (val >= 100) return `$${val.toFixed(1)}`
  if (val >= 10) return `$${val.toFixed(2)}`
  if (val >= 0.1) return `$${val.toFixed(3)}`
  return `$${val.toFixed(4)}`
}

export function fmtUsd(val: number | null | undefined): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—'
  if (Math.abs(val) >= 1000) {
    return `$${val.toLocaleString('en-US', { maximumFractionDigits: 0 })}`
  }
  if (Math.abs(val) >= 10) return `$${val.toFixed(1)}`
  return `$${val.toFixed(2)}`
}

function calcCostPerMillion(tps: number | null | undefined, hourlyUsd: number, utilization: number): number | null {
  if (!tps || tps <= 0 || hourlyUsd <= 0 || utilization <= 0) return null
  const effectiveTokensPerHour = tps * utilization * 3600
  return (hourlyUsd / effectiveTokensPerHour) * 1_000_000
}

function calcSplitInputOutputCosts(
  summary: ConcurrencySummary,
  hourlyUsd: number,
  utilization: number,
): { inPerM: number | null; outPerM: number | null } {
  const blended = calcCostPerMillion(summary.total_tok_per_s, hourlyUsd, utilization)
  if (blended === null) return { inPerM: null, outPerM: null }
  const inTok = Math.max(0, summary.total_input_tokens || 0)
  const outTok = Math.max(0, summary.total_output_tokens || 0)
  if (inTok + outTok <= 0) return { inPerM: null, outPerM: null }
  const denom = inTok + OUTPUT_TO_INPUT_WEIGHT * outTok
  if (denom <= 0) return { inPerM: null, outPerM: null }
  const inPerM = (blended * (inTok + outTok)) / denom
  return {
    inPerM,
    outPerM: inPerM * OUTPUT_TO_INPUT_WEIGHT,
  }
}

function HardwareCostControls({
  presetId,
  hourlyUsd,
  gpuCount,
  utilization,
  onSelectPreset,
  onChangeHourlyUsd,
  onChangeGpuCount,
  onChangeUtilization,
}: {
  presetId: string
  hourlyUsd: number
  gpuCount: number
  utilization: number
  onSelectPreset: (id: string) => void
  onChangeHourlyUsd: (v: number) => void
  onChangeGpuCount: (v: number) => void
  onChangeUtilization: (v: number) => void
}) {
  return (
    <div className="flex flex-wrap items-center gap-2 text-[11px]">
      <div className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1">
        <Cpu className="h-3.5 w-3.5 text-amber-400" />
        <select
          aria-label="GPU hardware cost preset"
          value={presetId}
          onChange={(e) => onSelectPreset(e.target.value)}
          className="bg-transparent text-zinc-200 focus:outline-none"
        >
          {GPU_COST_PRESETS.map((p) => (
            <option key={p.id} value={p.id} className="bg-zinc-900">
              {p.shortLabel} (${p.hourlyUsd.toFixed(2)}/hr)
            </option>
          ))}
          <option value="custom" className="bg-zinc-900">
            Custom GPU
          </option>
        </select>
      </div>

      <label className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2 py-1 text-zinc-400">
        <span>$</span>
        <input
          type="number"
          min={0.05}
          max={100}
          step={0.05}
          value={hourlyUsd}
          onChange={(e) => {
            const parsed = Number.parseFloat(e.target.value)
            if (Number.isFinite(parsed) && parsed > 0) {
              onChangeHourlyUsd(parsed)
            }
          }}
          className="w-14 bg-transparent font-mono text-zinc-100 focus:outline-none"
        />
        <span>/hr</span>
      </label>

      <label
        className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2 py-1 text-zinc-400"
        title="Number of GPUs per replica (e.g. tensor-parallel size)"
      >
        <span>GPUs:</span>
        <input
          type="number"
          min={1}
          max={16}
          step={1}
          value={gpuCount}
          onChange={(e) => {
            const parsed = Number.parseInt(e.target.value, 10)
            if (Number.isFinite(parsed) && parsed >= 1) {
              onChangeGpuCount(Math.min(16, parsed))
            }
          }}
          className="w-9 bg-transparent font-mono text-zinc-100 focus:outline-none"
        />
      </label>

      <div
        className="inline-flex items-center rounded-lg border border-zinc-800 bg-zinc-950 p-0.5"
        title="Sustained production GPU utilization factor"
      >
        <span className="px-1.5 text-[10px] text-zinc-500">Util</span>
        {UTILIZATION_OPTIONS.map((opt) => (
          <button
            key={opt.value}
            type="button"
            onClick={() => onChangeUtilization(opt.value)}
            className={`rounded-md px-1.5 py-0.5 font-mono text-[10px] transition ${
              utilization === opt.value
                ? 'bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/40'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {opt.label}
          </button>
        ))}
      </div>
    </div>
  )
}

export function SingleCostEstimationCard({
  summaries,
  hardwareHint,
}: {
  summaries: ConcurrencySummary[]
  hardwareHint?: string | null
}) {
  const defaultPresetId = useMemo(() => inferGpuPresetId(hardwareHint), [hardwareHint])
  const [presetId, setPresetId] = useState<string>(defaultPresetId)
  const [hourlyUsd, setHourlyUsd] = useState<number>(
    () => GPU_COST_PRESETS.find((p) => p.id === defaultPresetId)?.hourlyUsd ?? 1.29,
  )
  const [gpuCount, setGpuCount] = useState<number>(1)
  const [utilization, setUtilization] = useState<number>(0.7)

  useEffect(() => {
    setPresetId(defaultPresetId)
    const found = GPU_COST_PRESETS.find((p) => p.id === defaultPresetId)
    if (found) setHourlyUsd(found.hourlyUsd)
  }, [defaultPresetId])

  const effectiveHourlyUsd = hourlyUsd * gpuCount

  const rows = useMemo(() => {
    return summaries.map((s) => {
      const outAllIn = calcCostPerMillion(s.output_tok_per_s, effectiveHourlyUsd, utilization)
      const blended = calcCostPerMillion(s.total_tok_per_s, effectiveHourlyUsd, utilization)
      const split = calcSplitInputOutputCosts(s, effectiveHourlyUsd, utilization)
      const costPer1kReq =
        s.req_per_s > 0
          ? (effectiveHourlyUsd / (s.req_per_s * utilization * 3600)) * 1000
          : null
      const monthlyOutMTok = (s.output_tok_per_s * utilization * 86400 * 30) / 1_000_000
      return {
        summary: s,
        effOutTps: s.output_tok_per_s * utilization,
        outAllIn,
        blended,
        splitIn: split.inPerM,
        splitOut: split.outPerM,
        costPer1kReq,
        monthlyOutMTok,
      }
    })
  }, [summaries, effectiveHourlyUsd, utilization])

  const bestRow = useMemo(() => {
    let best: (typeof rows)[number] | null = null
    for (const r of rows) {
      if (r.outAllIn !== null && (best === null || r.outAllIn < (best.outAllIn ?? Infinity))) {
        best = r
      }
    }
    return best
  }, [rows])

  if (rows.length === 0) return null

  const monthlyGpuCost = effectiveHourlyUsd * 730

  return (
    <section className="rounded-xl border border-zinc-800 bg-zinc-900/60">
      {/* Header & Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-5 py-3.5">
        <div>
          <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-300">
            <DollarSign className="h-3.5 w-3.5" />
            <span>Estimated Token Economics ($ / 1M Tokens)</span>
          </h4>
          <p className="mt-0.5 text-[11px] text-zinc-500">
            Heuristic unit-cost projection from measured sweep throughput &amp; cloud GPU hourly rate
          </p>
        </div>

        <HardwareCostControls
          presetId={presetId}
          hourlyUsd={hourlyUsd}
          gpuCount={gpuCount}
          utilization={utilization}
          onSelectPreset={(id) => {
            setPresetId(id)
            const preset = GPU_COST_PRESETS.find((p) => p.id === id)
            if (preset) setHourlyUsd(preset.hourlyUsd)
          }}
          onChangeHourlyUsd={(v) => {
            setPresetId('custom')
            setHourlyUsd(v)
          }}
          onChangeGpuCount={setGpuCount}
          onChangeUtilization={setUtilization}
        />
      </div>

      {/* Headline KPIs */}
      {bestRow ? (
        <div className="grid grid-cols-2 gap-3 border-b border-zinc-800/80 px-5 py-3.5 lg:grid-cols-4">
          <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/5 px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-emerald-300/90">
              Best Output Cost (All-In)
            </div>
            <div className="mt-0.5 font-mono text-base font-bold text-emerald-300">
              {fmtUsdPerM(bestRow.outAllIn)}
              <span className="ml-1 text-[10px] font-normal text-zinc-400">/ 1M out</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
              at c={bestRow.summary.concurrency} ({Math.round(utilization * 100)}% util)
            </div>
          </div>

          <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-zinc-500">
              Best Blended (In+Out)
            </div>
            <div className="mt-0.5 font-mono text-base font-bold text-zinc-100">
              {fmtUsdPerM(bestRow.blended)}
              <span className="ml-1 text-[10px] font-normal text-zinc-400">/ 1M tok</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
              {fmtUsdPerM(bestRow.splitIn)} in · {fmtUsdPerM(bestRow.splitOut)} out (1:4)
            </div>
          </div>

          <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-zinc-500">
              Est. Cost / 1K Req
            </div>
            <div className="mt-0.5 font-mono text-base font-bold text-cyan-300">
              {fmtUsd(bestRow.costPer1kReq)}
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
              at {(bestRow.summary.req_per_s * utilization).toFixed(2)} eff req/s
            </div>
          </div>

          <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-zinc-500">
              Monthly Capacity ({gpuCount}× GPU)
            </div>
            <div className="mt-0.5 font-mono text-base font-bold text-zinc-100">
              {bestRow.monthlyOutMTok.toFixed(0)}M
              <span className="ml-1 text-[10px] font-normal text-zinc-400">out tok/mo</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
              ~{fmtUsd(monthlyGpuCost)}/mo hardware
            </div>
          </div>
        </div>
      ) : null}

      {/* Per-Concurrency Economics Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-zinc-800/80 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              <th className="px-4 py-2.5">Conc</th>
              <th className="px-3 py-2.5 text-right">Eff Out tok/s</th>
              <th className="px-3 py-2.5 text-right">$/1M Out (All-In)</th>
              <th className="px-3 py-2.5 text-right">$/1M Blended</th>
              <th className="px-3 py-2.5 text-right">Est. $/1M In / Out (1:4)</th>
              <th className="px-3 py-2.5 text-right">$/1K Req</th>
              <th className="px-4 py-2.5 text-right">Out Cap / Mo</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/70 font-mono">
            {rows.map((r) => {
              const isBest = bestRow?.summary.concurrency === r.summary.concurrency
              return (
                <tr
                  key={r.summary.concurrency}
                  className={isBest ? 'bg-emerald-500/5 hover:bg-emerald-500/10' : 'hover:bg-zinc-800/30'}
                >
                  <td className="px-4 py-2.5 font-semibold text-zinc-100">
                    <div className="flex items-center gap-1.5">
                      <span>c={r.summary.concurrency}</span>
                      {isBest ? (
                        <span className="inline-flex items-center gap-0.5 rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.2 font-sans text-[9px] font-semibold uppercase text-emerald-300">
                          <Sparkles className="h-2.5 w-2.5" />
                          best $/tok
                        </span>
                      ) : null}
                    </div>
                  </td>
                  <td className="px-3 py-2.5 text-right text-zinc-300">
                    {r.effOutTps.toFixed(1)}
                  </td>
                  <td className="px-3 py-2.5 text-right font-semibold text-emerald-300">
                    {fmtUsdPerM(r.outAllIn)}
                  </td>
                  <td className="px-3 py-2.5 text-right text-zinc-200">
                    {fmtUsdPerM(r.blended)}
                  </td>
                  <td className="px-3 py-2.5 text-right text-zinc-400">
                    <span className="text-zinc-300">{fmtUsdPerM(r.splitIn)}</span>
                    <span className="mx-1 text-zinc-600">/</span>
                    <span className="text-cyan-300">{fmtUsdPerM(r.splitOut)}</span>
                  </td>
                  <td className="px-3 py-2.5 text-right text-zinc-300">
                    {fmtUsd(r.costPer1kReq)}
                  </td>
                  <td className="px-4 py-2.5 text-right text-zinc-400">
                    {r.monthlyOutMTok.toFixed(0)}M tok
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* Assumptions Footnote */}
      <div className="flex items-start gap-2 border-t border-zinc-800/80 px-5 py-2.5 text-[11px] leading-relaxed text-zinc-500">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-zinc-500" />
        <span>
          Formula: <code className="font-mono text-zinc-400">$/1M = ($/hr × GPUs) / (tok/s × util × 3,600) × 10⁶</code>.
          &ldquo;All-In&rdquo; allocates 100% of GPU cost to output tokens; &ldquo;1:4 Split&rdquo; allocates the same GPU cost across this run&apos;s measured input/output token ratio assuming 4× output-to-input decode weight. Excludes networking/egress and idle autoscaling overhead.
        </span>
      </div>
    </section>
  )
}

export function ComparisonCostEstimationCard({
  rows,
  baselineLabel,
  candidateLabel,
  hardwareHint,
}: {
  rows: ComparisonRow[]
  baselineLabel: string
  candidateLabel: string
  hardwareHint?: string | null
}) {
  const defaultPresetId = useMemo(() => inferGpuPresetId(hardwareHint), [hardwareHint])
  const [presetId, setPresetId] = useState<string>(defaultPresetId)
  const [hourlyUsd, setHourlyUsd] = useState<number>(
    () => GPU_COST_PRESETS.find((p) => p.id === defaultPresetId)?.hourlyUsd ?? 1.29,
  )
  const [gpuCount, setGpuCount] = useState<number>(1)
  const [utilization, setUtilization] = useState<number>(0.7)

  useEffect(() => {
    setPresetId(defaultPresetId)
    const found = GPU_COST_PRESETS.find((p) => p.id === defaultPresetId)
    if (found) setHourlyUsd(found.hourlyUsd)
  }, [defaultPresetId])

  const effectiveHourlyUsd = hourlyUsd * gpuCount

  const costRows = useMemo(() => {
    return rows.map((r) => {
      const baseOut = calcCostPerMillion(r.base_out_tps, effectiveHourlyUsd, utilization)
      const candOut = calcCostPerMillion(r.cand_out_tps, effectiveHourlyUsd, utilization)
      const baseTot = calcCostPerMillion(r.base_tot_tps, effectiveHourlyUsd, utilization)
      const candTot = calcCostPerMillion(r.cand_tot_tps, effectiveHourlyUsd, utilization)

      const outCostDeltaPct =
        baseOut && candOut && baseOut > 0 ? ((candOut - baseOut) / baseOut) * 100 : null
      const savingsPer1BOut =
        baseOut !== null && candOut !== null ? (baseOut - candOut) * 1000 : null

      // Fleet sizing to sustain 10,000 output tok/s
      const targetTps = 10_000
      const baseGpus =
        r.base_out_tps && r.base_out_tps > 0
          ? Math.ceil(targetTps / (r.base_out_tps * utilization)) * gpuCount
          : null
      const candGpus =
        r.cand_out_tps && r.cand_out_tps > 0
          ? Math.ceil(targetTps / (r.cand_out_tps * utilization)) * gpuCount
          : null

      return {
        concurrency: r.concurrency,
        baseOut,
        candOut,
        baseTot,
        candTot,
        outCostDeltaPct,
        savingsPer1BOut,
        baseGpus,
        candGpus,
      }
    })
  }, [rows, effectiveHourlyUsd, utilization, gpuCount])

  const peakRow = useMemo(() => {
    let best: (typeof costRows)[number] | null = null
    for (const r of costRows) {
      if (r.candOut !== null && (best === null || r.candOut < (best.candOut ?? Infinity))) {
        best = r
      }
    }
    return best
  }, [costRows])

  if (costRows.length === 0) return null

  return (
    <section className="rounded-xl border border-zinc-800 bg-zinc-900/60">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-5 py-3.5">
        <div>
          <h4 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-emerald-300">
            <DollarSign className="h-3.5 w-3.5" />
            <span>Estimated Token Cost &amp; Fleet Savings ($ / 1M Tokens)</span>
          </h4>
          <p className="mt-0.5 text-[11px] text-zinc-500">
            Comparing <span className="text-indigo-300">{baselineLabel}</span> vs{' '}
            <span className="text-emerald-300">{candidateLabel}</span> on identical GPU hardware cost
          </p>
        </div>

        <HardwareCostControls
          presetId={presetId}
          hourlyUsd={hourlyUsd}
          gpuCount={gpuCount}
          utilization={utilization}
          onSelectPreset={(id) => {
            setPresetId(id)
            const preset = GPU_COST_PRESETS.find((p) => p.id === id)
            if (preset) setHourlyUsd(preset.hourlyUsd)
          }}
          onChangeHourlyUsd={(v) => {
            setPresetId('custom')
            setHourlyUsd(v)
          }}
          onChangeGpuCount={setGpuCount}
          onChangeUtilization={setUtilization}
        />
      </div>

      {peakRow ? (
        <div className="grid grid-cols-2 gap-3 border-b border-zinc-800/80 px-5 py-3.5 lg:grid-cols-4">
          <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/5 px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-emerald-300/90">
              Candidate Best $/1M Out
            </div>
            <div className="mt-0.5 font-mono text-base font-bold text-emerald-300">
              {fmtUsdPerM(peakRow.candOut)}
              <span className="ml-1.5 text-xs font-normal text-zinc-500 line-through">
                {fmtUsdPerM(peakRow.baseOut)}
              </span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
              at c={peakRow.concurrency} ({Math.round(utilization * 100)}% util)
            </div>
          </div>

          <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-zinc-500">
              Unit Cost Delta
            </div>
            <div className="mt-1">
              <DeltaBadge pct={peakRow.outCostDeltaPct} higherIsBetter={false} suffix="$/tok" />
            </div>
            <div className="mt-1 font-mono text-[10px] text-zinc-500">lower is cheaper</div>
          </div>

          <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-zinc-500">
              Savings / 1B Out Tok
            </div>
            <div
              className={`mt-0.5 font-mono text-base font-bold ${
                (peakRow.savingsPer1BOut ?? 0) >= 0 ? 'text-emerald-300' : 'text-rose-300'
              }`}
            >
              {peakRow.savingsPer1BOut !== null
                ? `${peakRow.savingsPer1BOut >= 0 ? '+' : ''}${fmtUsd(peakRow.savingsPer1BOut)}`
                : '—'}
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
              at peak efficiency (c={peakRow.concurrency})
            </div>
          </div>

          <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 px-3 py-2">
            <div className="text-[10px] uppercase tracking-wider text-zinc-500">
              GPUs for 10K Out tok/s
            </div>
            <div className="mt-0.5 font-mono text-base font-bold text-zinc-100">
              <span className="text-indigo-300">{peakRow.baseGpus ?? '—'}</span>
              <span className="mx-1.5 text-zinc-600">→</span>
              <span className="text-emerald-300">{peakRow.candGpus ?? '—'}</span>
            </div>
            <div className="mt-0.5 font-mono text-[10px] text-zinc-500">
              replica fleet sizing
            </div>
          </div>
        </div>
      ) : null}

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-zinc-800/80 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              <th className="px-4 py-2.5">Conc</th>
              <th className="px-3 py-2.5 text-right">$/1M Out (A → B)</th>
              <th className="px-3 py-2.5 text-right">Cost Δ</th>
              <th className="px-3 py-2.5 text-right">$/1M Blended (A → B)</th>
              <th className="px-3 py-2.5 text-right">Savings / 1B Out</th>
              <th className="px-4 py-2.5 text-right">GPUs @ 10K tok/s</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/70 font-mono">
            {costRows.map((r) => (
              <tr key={r.concurrency} className="hover:bg-zinc-800/30">
                <td className="px-4 py-2.5 font-semibold text-zinc-100">c={r.concurrency}</td>
                <td className="px-3 py-2.5 text-right">
                  <span className="text-indigo-300">{fmtUsdPerM(r.baseOut)}</span>
                  <span className="mx-1 text-zinc-600">→</span>
                  <span className="font-semibold text-emerald-300">{fmtUsdPerM(r.candOut)}</span>
                </td>
                <td className="px-3 py-2.5 text-right">
                  <DeltaBadge pct={r.outCostDeltaPct} higherIsBetter={false} />
                </td>
                <td className="px-3 py-2.5 text-right text-zinc-300">
                  <span className="text-indigo-300">{fmtUsdPerM(r.baseTot)}</span>
                  <span className="mx-1 text-zinc-600">→</span>
                  <span className="text-cyan-300">{fmtUsdPerM(r.candTot)}</span>
                </td>
                <td
                  className={`px-3 py-2.5 text-right font-semibold ${
                    (r.savingsPer1BOut ?? 0) >= 0 ? 'text-emerald-300' : 'text-rose-300'
                  }`}
                >
                  {r.savingsPer1BOut !== null
                    ? `${r.savingsPer1BOut >= 0 ? '+' : ''}${fmtUsd(r.savingsPer1BOut)}`
                    : '—'}
                </td>
                <td className="px-4 py-2.5 text-right text-zinc-300">
                  <span className="text-indigo-300">{r.baseGpus ?? '—'}</span>
                  <span className="mx-1 text-zinc-600">→</span>
                  <span className="text-emerald-300">{r.candGpus ?? '—'}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="flex items-start gap-2 border-t border-zinc-800/80 px-5 py-2.5 text-[11px] leading-relaxed text-zinc-500">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-zinc-500" />
        <span>
          Assumes identical {gpuCount}× GPU pricing (${effectiveHourlyUsd.toFixed(2)}/hr total) at{' '}
          {Math.round(utilization * 100)}% sustained utilization for both runs. All-In $/1M Out
          attributes 100% of GPU cost to generated output tokens.
        </span>
      </div>
    </section>
  )
}
