import { useState } from 'react'
import { Check, Copy, Loader2 } from 'lucide-react'
import type {
  DeployJobStatus,
  DeployMode,
  EndpointStatus,
  ImplStatus,
  LoadTestMode,
  LoadTestStatus,
} from '../api/types'

export function fmtNum(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return val.toFixed(digits)
}

export function fmtMs(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return `${val.toFixed(digits)} ms`
}

export function fmtSec(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return `${val.toFixed(digits)} s`
}

export function fmtTokPerSec(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return `${val.toFixed(digits)} tok/s`
}

export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return `${val.toFixed(digits)}%`
}

export function formatRelativeTime(iso: string | null | undefined): string {
  if (!iso) return '—'
  const ts = Date.parse(iso)
  if (Number.isNaN(ts)) return iso
  const diffSec = Math.max(0, Math.floor((Date.now() - ts) / 1000))
  if (diffSec < 5) return 'just now'
  if (diffSec < 60) return `${diffSec}s ago`
  const diffMin = Math.floor(diffSec / 60)
  if (diffMin < 60) return `${diffMin}m ago`
  const diffHr = Math.floor(diffMin / 60)
  if (diffHr < 24) return `${diffHr}h ago`
  const diffDay = Math.floor(diffHr / 24)
  return `${diffDay}d ago`
}

export function EndpointStatusBadge({ status }: { status: EndpointStatus }) {
  const styles: Record<EndpointStatus, { pill: string; dot: string; label: string }> = {
    healthy: {
      pill: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
      dot: 'bg-emerald-400',
      label: 'healthy',
    },
    degraded: {
      pill: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
      dot: 'bg-amber-400',
      label: 'degraded',
    },
    starting: {
      pill: 'bg-cyan-500/15 text-cyan-200 border-cyan-500/40',
      dot: 'bg-cyan-400 animate-pulse',
      label: 'deploying...',
    },
    unreachable: {
      pill: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
      dot: 'bg-rose-400',
      label: 'unreachable',
    },
    stopped: {
      pill: 'bg-zinc-800 text-zinc-400 border-zinc-700',
      dot: 'bg-zinc-500',
      label: 'stopped',
    },
  }
  const s = styles[status] ?? styles.stopped
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[11px] font-medium ${s.pill}`}
    >
      {status === 'starting' ? (
        <Loader2 className="h-3 w-3 animate-spin text-cyan-300" />
      ) : (
        <span className={`h-1.5 w-1.5 rounded-full ${s.dot}`} />
      )}
      {s.label}
    </span>
  )
}

export function ImplStatusBadge({ status }: { status: ImplStatus }) {
  const map: Record<ImplStatus, string> = {
    production: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
    baseline: 'bg-zinc-800/90 text-zinc-300 border-zinc-700',
    experimental: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30',
  }
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium ${map[status] ?? map.experimental}`}
    >
      {status}
    </span>
  )
}

export function DeployModeBadge({ mode }: { mode: DeployMode }) {
  const map: Record<DeployMode, { cls: string; label: string }> = {
    simulator: {
      cls: 'bg-amber-500/15 text-amber-300 border-amber-500/40',
      label: 'MOCK SIM',
    },
    colab: {
      cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
      label: 'COLAB GPU',
    },
    external: {
      cls: 'bg-zinc-800/90 text-zinc-300 border-zinc-700',
      label: 'EXTERNAL',
    },
  }
  const item = map[mode] ?? map.external
  return (
    <span
      className={`inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider ${item.cls}`}
    >
      {item.label}
    </span>
  )
}

export function LoadTestModeBadge({ mode }: { mode: LoadTestMode }) {
  const map: Record<LoadTestMode, { cls: string; label: string }> = {
    ab: { cls: 'bg-indigo-500/15 text-indigo-300 border-indigo-500/30', label: 'A/B' },
    single: { cls: 'bg-zinc-800 text-zinc-300 border-zinc-700', label: 'Single' },
    gateway: { cls: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30', label: 'Gateway' },
  }
  const m = map[mode] ?? map.single
  return (
    <span
      className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${m.cls}`}
    >
      {m.label}
    </span>
  )
}

export function LoadTestStatusBadge({ status }: { status: LoadTestStatus }) {
  const map: Record<LoadTestStatus, string> = {
    completed: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
    running: 'bg-cyan-500/10 text-cyan-300 border-cyan-500/30',
    queued: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
    failed: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
    cancelled: 'bg-zinc-800 text-zinc-400 border-zinc-700',
  }
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${map[status] ?? map.queued}`}
    >
      {status === 'running' && <Loader2 className="h-3 w-3 animate-spin" />}
      {status}
    </span>
  )
}

export function DeployJobStatusBadge({ status }: { status: DeployJobStatus }) {
  const map: Record<DeployJobStatus, string> = {
    succeeded: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
    running: 'bg-cyan-500/10 text-cyan-300 border-cyan-500/30',
    queued: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
    failed: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
  }
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${map[status] ?? map.queued}`}
    >
      {status === 'running' && <Loader2 className="h-3 w-3 animate-spin" />}
      {status}
    </span>
  )
}

export function DeltaBadge({
  pct,
  higherIsBetter = true,
  suffix = '',
  digits = 1,
}: {
  pct: number | null | undefined
  higherIsBetter?: boolean
  suffix?: string
  digits?: number
}) {
  if (pct === null || pct === undefined || Number.isNaN(pct)) {
    return <span className="font-mono text-xs text-zinc-500">—</span>
  }
  const isNeutral = Math.abs(pct) < 0.5
  const isGood = higherIsBetter ? pct > 0 : pct < 0
  const cls = isNeutral
    ? 'bg-zinc-800 text-zinc-300 border-zinc-700'
    : isGood
      ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
      : 'bg-rose-500/15 text-rose-300 border-rose-500/30'
  const sign = pct > 0 ? '+' : ''
  return (
    <span
      className={`inline-flex items-center rounded border px-1.5 py-0.5 font-mono text-[11px] font-medium ${cls}`}
    >
      {sign}
      {pct.toFixed(digits)}%{suffix ? ` ${suffix}` : ''}
    </span>
  )
}

export function CopyButton({
  value,
  label,
  className = '',
}: {
  value: string
  label?: string
  className?: string
}) {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(value)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    } catch {
      // Fallback for non-HTTPS contexts
      const el = document.createElement('textarea')
      el.value = value
      document.body.appendChild(el)
      el.select()
      document.execCommand('copy')
      document.body.removeChild(el)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 1600)
    }
  }

  return (
    <button
      type="button"
      onClick={handleCopy}
      title={`Copy ${value}`}
      className={`inline-flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900/80 px-2 py-1 text-xs text-zinc-300 transition hover:border-zinc-700 hover:bg-zinc-800 hover:text-zinc-100 ${className}`}
    >
      {copied ? (
        <Check className="h-3.5 w-3.5 text-emerald-400" />
      ) : (
        <Copy className="h-3.5 w-3.5 text-zinc-400" />
      )}
      {label ? <span>{copied ? 'Copied' : label}</span> : null}
    </button>
  )
}
