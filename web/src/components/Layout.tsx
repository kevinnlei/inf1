import type { ReactNode } from 'react'
import {
  Activity,
  Cpu,
  Gauge,
  GitFork,
  RefreshCw,
  Terminal,
  Wifi,
  WifiOff,
} from 'lucide-react'
import type { HealthResponse } from '../api/types'
import { CopyButton } from './Badges'

export type NavTab = 'fleet' | 'traffic' | 'load-tests' | 'playground'

interface LayoutProps {
  activeTab: NavTab
  onSelectTab: (tab: NavTab) => void
  health: HealthResponse | null
  sseConnected: boolean
  refreshing: boolean
  onRefresh: () => void
  healthyEndpointsCount: number
  totalEndpointsCount: number
  gatewayUrl: string
  children: ReactNode
}

const NAV_ITEMS: { id: NavTab; label: string; icon: typeof Cpu }[] = [
  { id: 'fleet', label: 'Fleet & Deploy', icon: Cpu },
  { id: 'traffic', label: 'Traffic & Shadow', icon: GitFork },
  { id: 'load-tests', label: 'Load Tests', icon: Gauge },
  { id: 'playground', label: 'Playground', icon: Terminal },
]

export function Layout({
  activeTab,
  onSelectTab,
  health,
  sseConnected,
  refreshing,
  onRefresh,
  healthyEndpointsCount,
  totalEndpointsCount,
  gatewayUrl,
  children,
}: LayoutProps) {
  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="sticky top-0 z-30 border-b border-zinc-800/90 bg-zinc-950/90 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6">
          {/* Brand + Nav */}
          <div className="flex items-center gap-6">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-indigo-500/40 bg-indigo-500/15 text-indigo-400">
                <Activity className="h-4 w-4" />
              </div>
              <div className="leading-tight">
                <div className="flex items-center gap-1.5 text-sm font-semibold tracking-tight text-zinc-100">
                  <span>Custom Infer</span>
                  {health?.version ? (
                    <span className="rounded bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400 border border-zinc-800">
                      v{health.version}
                    </span>
                  ) : null}
                </div>
                <div className="text-[11px] text-zinc-500">Inference Control Plane</div>
              </div>
            </div>

            <nav className="flex items-center gap-1" aria-label="Primary navigation">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon
                const active = activeTab === item.id
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onSelectTab(item.id)}
                    className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                      active
                        ? 'bg-zinc-800/90 text-zinc-100 shadow-inner ring-1 ring-zinc-700/80'
                        : 'text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200'
                    }`}
                  >
                    <Icon
                      className={`h-3.5 w-3.5 ${active ? 'text-indigo-400' : 'text-zinc-500'}`}
                    />
                    <span>{item.label}</span>
                  </button>
                )
              })}
            </nav>
          </div>

          {/* Right status strip */}
          <div className="hidden items-center gap-2.5 lg:flex">
            <div className="flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900/70 px-2.5 py-1 text-xs">
              <span className="text-zinc-500">Gateway</span>
              <code className="font-mono text-[11px] text-cyan-300">{gatewayUrl}</code>
              <CopyButton value={gatewayUrl} className="border-0 bg-transparent px-1 py-0" />
            </div>

            <div className="flex items-center gap-1.5 rounded-md border border-zinc-800 bg-zinc-900/70 px-2.5 py-1 text-xs">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  healthyEndpointsCount > 0 ? 'bg-emerald-400' : 'bg-zinc-500'
                }`}
              />
              <span className="font-mono text-[11px] text-zinc-200">
                {healthyEndpointsCount}/{totalEndpointsCount}
              </span>
              <span className="text-zinc-500">ep</span>
            </div>

            <div
              title={sseConnected ? 'Live SSE event stream connected' : 'Reconnecting SSE stream...'}
              className={`flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium ${
                sseConnected
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : 'border-amber-500/30 bg-amber-500/10 text-amber-300'
              }`}
            >
              {sseConnected ? (
                <Wifi className="h-3 w-3 text-emerald-400" />
              ) : (
                <WifiOff className="h-3 w-3 text-amber-400" />
              )}
              <span>{sseConnected ? 'Live' : 'Reconnecting'}</span>
            </div>

            <button
              type="button"
              onClick={onRefresh}
              title="Refresh control plane state"
              className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-zinc-800 bg-zinc-900 text-zinc-400 transition hover:border-zinc-700 hover:text-zinc-100"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin text-indigo-400' : ''}`} />
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6">{children}</main>
    </div>
  )
}
