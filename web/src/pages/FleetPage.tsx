import { useEffect, useMemo, useState, type FormEvent } from 'react'
import {
  Activity,
  AlertCircle,
  Box,
  CheckCircle2,
  Cloud,
  Cpu,
  ExternalLink,
  FlaskConical,
  FolderCode,
  Globe,
  HardDrive,
  HeartPulse,
  Layers,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Rocket,
  Server,
  Terminal,
  Trash2,
  X,
} from 'lucide-react'
import { api } from '../api/client'
import type {
  ColabStatusResponse,
  DeployJob,
  Endpoint,
  LogicalModelOverview,
  ManagedDeployMode,
  ModelImplInfo,
} from '../api/types'
import {
  CopyButton,
  DeployJobStatusBadge,
  DeployModeBadge,
  EndpointStatusBadge,
  ImplStatusBadge,
  fmtMs,
  fmtPct,
  fmtTokPerSec,
  formatRelativeTime,
} from '../components/Badges'

interface FleetPageProps {
  endpoints: Endpoint[]
  implementations: ModelImplInfo[]
  models: LogicalModelOverview[]
  deployJobs: DeployJob[]
  colabStatus: ColabStatusResponse | null
  refreshingColab: boolean
  onRefreshColab: () => Promise<void>
  gatewayUrl: string
  onRefresh: () => Promise<void>
}

export function FleetPage({
  endpoints,
  implementations,
  models,
  deployJobs,
  colabStatus,
  refreshingColab,
  onRefreshColab,
  gatewayUrl,
  onRefresh,
}: FleetPageProps) {
  const [bootingPair, setBootingPair] = useState(false)
  const [clearingFailed, setClearingFailed] = useState(false)
  const [checkingId, setCheckingId] = useState<string | null>(null)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [bannerError, setBannerError] = useState<string | null>(null)
  const [bannerSuccess, setBannerSuccess] = useState<string | null>(null)

  // Modals
  const [deployTargetImpl, setDeployTargetImpl] = useState<ModelImplInfo | null>(null)
  const [presetColabEndpoint, setPresetColabEndpoint] = useState<string | null>(null)
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [viewingLogsJobId, setViewingLogsJobId] = useState<string | null>(null)
  const [showRegisterModal, setShowRegisterModal] = useState(false)
  const [showScaffoldModal, setShowScaffoldModal] = useState(false)
  const [expandedJobId, setExpandedJobId] = useState<string | null>(null)

  const realEndpoints = useMemo(
    () => endpoints.filter((e) => e.deploy_mode !== 'simulator'),
    [endpoints],
  )
  const simEndpoints = useMemo(
    () => endpoints.filter((e) => e.deploy_mode === 'simulator'),
    [endpoints],
  )
  const realHealthyCount = useMemo(
    () => realEndpoints.filter((e) => e.status === 'healthy').length,
    [realEndpoints],
  )
  const deployingCount = useMemo(
    () => endpoints.filter((e) => e.status === 'starting').length,
    [endpoints],
  )
  const failedCount = useMemo(
    () => endpoints.filter((e) => e.status === 'unreachable' || e.status === 'stopped').length,
    [endpoints],
  )

  // Gentle fallback poll every 6s only while a deploy is actively running
  useEffect(() => {
    if (deployingCount === 0) return
    const timer = window.setInterval(() => {
      void onRefresh()
      void onRefreshColab()
    }, 6000)
    return () => window.clearInterval(timer)
  }, [deployingCount, onRefresh, onRefreshColab])

  const handleBootSimPair = async () => {
    setBootingPair(true)
    setBannerError(null)
    setBannerSuccess(null)
    try {
      const res = await api.deploySimPair()
      setBannerSuccess(
        `Booted ${res.endpoints.length} simulator endpoints (${res.endpoints
          .map((e) => e.name)
          .join(', ')}).`,
      )
      await onRefresh()
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to boot simulator pair')
    } finally {
      setBootingPair(false)
    }
  }

  const handleHealthCheck = async (ep: Endpoint) => {
    setCheckingId(ep.id)
    setBannerError(null)
    try {
      await api.checkEndpointHealth(ep.id)
      await onRefresh()
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : `Health check failed for ${ep.name}`)
    } finally {
      setCheckingId(null)
    }
  }

  const handleDeleteEndpoint = async (ep: Endpoint) => {
    setDeletingId(ep.id)
    setBannerError(null)
    try {
      await api.deleteEndpoint(ep.id)
      await onRefresh()
      void onRefreshColab()
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : `Failed to remove ${ep.name}`)
    } finally {
      setDeletingId(null)
    }
  }

  const handleClearFailed = async () => {
    setClearingFailed(true)
    setBannerError(null)
    try {
      const res = await api.clearFailedEndpoints()
      setBannerSuccess(`Cleared ${res.cleared} failed/stopped endpoint(s).`)
      await onRefresh()
      void onRefreshColab()
    } catch (err) {
      setBannerError(err instanceof Error ? err.message : 'Failed to clear failed endpoints')
    } finally {
      setClearingFailed(false)
    }
  }

  const viewingLogsJob = useMemo(
    () => deployJobs.find((j) => j.id === viewingLogsJobId) ?? null,
    [deployJobs, viewingLogsJobId],
  )

  const colabRuntimes = colabStatus?.active_runtimes ?? []

  return (
    <div className="space-y-6">
      {/* Alerts */}
      {bannerError ? (
        <div className="flex items-center justify-between rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{bannerError}</span>
          </div>
          <button
            type="button"
            onClick={() => setBannerError(null)}
            className="text-rose-300 hover:text-rose-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      ) : null}

      {bannerSuccess ? (
        <div className="flex items-center justify-between rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2.5 text-sm text-emerald-200">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>{bannerSuccess}</span>
          </div>
          <button
            type="button"
            onClick={() => setBannerSuccess(null)}
            className="text-emerald-300 hover:text-emerald-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      ) : null}

      {/* Top KPI Strip */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span>Real GPU Endpoints</span>
            <Server className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-zinc-100">
              {realHealthyCount}
              <span className="text-base font-normal text-zinc-500">/{realEndpoints.length}</span>
            </span>
            <span className="text-xs text-emerald-400">healthy</span>
            {deployingCount > 0 ? (
              <span className="text-xs text-cyan-300">({deployingCount} deploying)</span>
            ) : null}
          </div>
          <p className="mt-1 text-[11px] text-zinc-500">
            {simEndpoints.length > 0
              ? `+ ${simEndpoints.length} local mock simulator(s) active`
              : 'Colab & external GPU servers registered'}
          </p>
        </div>

        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span>Google Colab Account GPUs</span>
            <Cloud className="h-4 w-4 text-violet-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-zinc-100">
              {colabRuntimes.length}
            </span>
            <span
              className={`text-xs ${
                colabRuntimes.length > 0 ? 'text-emerald-400' : 'text-zinc-500'
              }`}
            >
              {colabRuntimes.length === 1 ? 'active runtime' : 'active runtimes'}
            </span>
          </div>
          <p className="mt-1 text-[11px] text-zinc-500">
            {colabStatus === null
              ? 'Checking Google Colab CLI...'
              : colabStatus.authenticated
                ? 'Live query via google-colab-cli'
                : colabStatus.error ?? 'Not authenticated'}
          </p>
        </div>

        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span>Namespaced Implementations</span>
            <FolderCode className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="font-mono text-2xl font-semibold text-zinc-100">
              {implementations.length}
            </span>
            <span className="text-xs text-cyan-400">
              {implementations.filter((i) => i.has_custom_kernels).length} custom CUDA
            </span>
          </div>
          <p className="mt-1 font-mono text-[11px] text-zinc-500">src/custom_infer/models/</p>
        </div>

        <div className="rounded-xl border border-zinc-800 bg-zinc-900/70 p-4">
          <div className="flex items-center justify-between text-xs text-zinc-400">
            <span>Unified Gateway URL</span>
            <Globe className="h-4 w-4 text-indigo-400" />
          </div>
          <div className="mt-2 flex items-center justify-between gap-2">
            <code className="truncate rounded bg-zinc-950 px-2 py-1 font-mono text-xs text-cyan-300 border border-zinc-800">
              {gatewayUrl}
            </code>
            <CopyButton value={gatewayUrl} label="Copy" />
          </div>
          <p className="mt-1 text-[11px] text-zinc-500">
            Point any OpenAI SDK client here with logical model ID
          </p>
        </div>
      </div>

      {/* Live Google Colab GPU Runtimes Panel */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <Cloud className="h-4 w-4 text-violet-400" />
              <span>Live Google Colab GPU Runtimes</span>
              <span
                className={`rounded-full px-2 py-0.5 font-mono text-[11px] ${
                  colabRuntimes.length > 0
                    ? 'bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
                    : 'bg-zinc-800 text-zinc-400'
                }`}
              >
                {colabRuntimes.length} active
              </span>
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Direct live check of GPU runtimes currently allocated on your Google Colab account
            </p>
          </div>

          <div className="flex items-center gap-2">
            <a
              href="https://colab.research.google.com/"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-violet-500/50 hover:text-white"
            >
              <span>Open Google Colab</span>
              <ExternalLink className="h-3 w-3 text-zinc-400" />
            </a>
            <button
              type="button"
              onClick={() => void onRefreshColab()}
              disabled={refreshingColab}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800/80 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-zinc-600 hover:text-white disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${refreshingColab ? 'animate-spin' : ''}`} />
              <span>Refresh Colab</span>
            </button>
          </div>
        </div>

        {colabRuntimes.length === 0 ? (
          <div className="mt-4 rounded-lg border border-zinc-800/90 bg-zinc-950/70 p-4 text-xs text-zinc-400">
            <div className="font-medium text-zinc-200">
              No active Google Colab GPU runtimes are currently running on your account.
            </div>
            <p className="mt-1 leading-relaxed text-zinc-400">
              To deploy a real A100 or H100 endpoint: (1) open{' '}
              <a
                href="https://colab.research.google.com/"
                target="_blank"
                rel="noreferrer"
                className="text-indigo-300 underline hover:text-indigo-200"
              >
                colab.research.google.com
              </a>{' '}
              and click <strong>Connect</strong> on an A100/H100 runtime (or two notebooks for A/B
              testing), (2) click <strong>Refresh Colab</strong> above to see it appear here, then
              (3) click <strong>Deploy</strong> on an implementation below.
            </p>
            {colabStatus?.error ? (
              <div className="mt-2 font-mono text-[11px] text-amber-300">
                CLI note: {colabStatus.error}
              </div>
            ) : null}
          </div>
        ) : (
          <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
            {colabRuntimes.map((rt) => {
              const ownerEp = endpoints.find(
                (e) =>
                  e.status !== 'stopped' &&
                  e.status !== 'unreachable' &&
                  (e.id === rt.assigned_endpoint_id ||
                    e.metadata?.colab_runtime_endpoint === rt.endpoint),
              )
              const isTaken = Boolean(rt.assigned_endpoint_id || ownerEp)
              const isSmallVram = ['L4', 'T4', 'G4'].includes(rt.accelerator.toUpperCase())
              const ownerLabel =
                rt.assigned_endpoint_name ?? ownerEp?.name ?? rt.bound_sessions[0] ?? 'endpoint'
              const ownerStatus = rt.assigned_endpoint_status ?? ownerEp?.status ?? 'active'

              return (
                <div
                  key={rt.endpoint}
                  className={`flex flex-wrap items-center justify-between gap-3 rounded-lg border px-4 py-3 ${
                    isTaken
                      ? 'border-indigo-500/35 bg-indigo-500/5'
                      : isSmallVram
                        ? 'border-amber-500/30 bg-amber-500/5'
                        : 'border-emerald-500/30 bg-emerald-500/5'
                  }`}
                >
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`h-2 w-2 rounded-full ${
                          isTaken
                            ? 'bg-indigo-400'
                            : isSmallVram
                              ? 'bg-amber-400'
                              : 'bg-emerald-400'
                        }`}
                      />
                      <span className="font-mono text-xs font-semibold text-zinc-100">
                        {rt.accelerator} ({rt.machine_shape || rt.variant}
                        {rt.accelerator.toUpperCase() === 'A100'
                          ? rt.machine_shape.toUpperCase() === 'HIGH_RAM'
                            ? ' · 80GB'
                            : ' · 40GB'
                          : ''}
                        )
                      </span>
                      {isTaken ? (
                        <span className="rounded-full border border-indigo-500/40 bg-indigo-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-indigo-200">
                          TAKEN • {ownerLabel} ({ownerStatus})
                        </span>
                      ) : isSmallVram ? (
                        <span className="rounded-full border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-200">
                          24GB VRAM (too small for 35B)
                        </span>
                      ) : (
                        <span className="rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-emerald-200">
                          AVAILABLE
                        </span>
                      )}
                    </div>
                    <div className="mt-1 font-mono text-[11px] text-zinc-400">
                      runtime: {rt.endpoint}
                    </div>
                  </div>

                  {isTaken ? (
                    <span className="text-[11px] text-zinc-400">
                      1 model per GPU — stop endpoint below to free
                    </span>
                  ) : isSmallVram ? (
                    <span className="text-[11px] text-amber-300/80">
                      Requires A100 / H100 for 35B
                    </span>
                  ) : (
                    <div className="flex items-center gap-1.5">
                      {implementations.map((impl) => (
                        <button
                          key={impl.key}
                          type="button"
                          onClick={() => {
                            setActiveJobId(null)
                            setPresetColabEndpoint(rt.endpoint)
                            setDeployTargetImpl(impl)
                          }}
                          className="inline-flex items-center gap-1 rounded-md border border-indigo-500/40 bg-indigo-500/15 px-2.5 py-1 text-[11px] font-medium text-indigo-200 transition hover:bg-indigo-500/25"
                        >
                          <Play className="h-2.5 w-2.5" />
                          <span>Deploy {impl.impl_id}</span>
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        )}
      </section>

      {/* Deployed Endpoints Section */}
      <section className="rounded-xl border border-zinc-800 bg-zinc-900/60">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 px-5 py-3.5">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <Activity className="h-4 w-4 text-emerald-400" />
              <span>Deployed Endpoints</span>
              <span className="rounded-full bg-zinc-800 px-2 py-0.5 font-mono text-[11px] text-zinc-300">
                {endpoints.length}
              </span>
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Live fleet inventory (shows in-progress deployments, healthy servers, and 5-minute
              telemetry)
            </p>
          </div>

          <div className="flex items-center gap-2">
            {failedCount > 0 ? (
              <button
                type="button"
                onClick={() => void handleClearFailed()}
                disabled={clearingFailed}
                className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-50"
              >
                {clearingFailed ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Trash2 className="h-3.5 w-3.5 text-rose-400" />
                )}
                <span>Clear Failed ({failedCount})</span>
              </button>
            ) : null}
            <button
              type="button"
              onClick={handleBootSimPair}
              disabled={bootingPair}
              title="Launch two local CPU mock servers to test traffic splitting & shadowing without a GPU"
              className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-1.5 text-xs font-medium text-amber-200 transition hover:border-amber-400/60 hover:bg-amber-500/20 disabled:opacity-50"
            >
              {bootingPair ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <FlaskConical className="h-3.5 w-3.5 text-amber-400" />
              )}
              <span>Launch Local Mock Sim Pair</span>
            </button>
            <button
              type="button"
              onClick={() => setShowRegisterModal(true)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-100 px-3 py-1.5 text-xs font-semibold text-zinc-950 transition hover:bg-white"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>Register External Endpoint</span>
            </button>
          </div>
        </div>

        {endpoints.length === 0 ? (
          <div className="px-6 py-12 text-center">
            <Server className="mx-auto h-8 w-8 text-zinc-600" />
            <p className="mt-3 text-sm font-medium text-zinc-300">
              0 endpoints currently deployed
            </p>
            <p className="mt-1 text-xs text-zinc-500">
              Click <strong>Deploy</strong> on an implementation below to provision on Google Colab,
              register an existing OpenAI-compatible URL, or launch the Local Mock Sim Pair above to
              test routing offline.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-800/80 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
                  <th className="px-5 py-3">Endpoint</th>
                  <th className="px-4 py-3">Implementation</th>
                  <th className="px-4 py-3">Target / Mode</th>
                  <th className="px-4 py-3 text-right">Requests</th>
                  <th className="px-4 py-3 text-right">Out tok/s</th>
                  <th className="px-4 py-3 text-right">TTFT p50</th>
                  <th className="px-4 py-3 text-right">TPOT</th>
                  <th className="px-4 py-3 text-right">Error %</th>
                  <th className="px-5 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70">
                {endpoints.map((ep) => {
                  const jobId =
                    typeof ep.metadata?.deploy_job_id === 'string'
                      ? ep.metadata.deploy_job_id
                      : null
                  const progressStage =
                    typeof ep.metadata?.progress_stage === 'string'
                      ? ep.metadata.progress_stage
                      : null
                  return (
                    <tr key={ep.id} className="transition hover:bg-zinc-800/30">
                      <td className="px-5 py-3.5">
                        <div className="flex items-center gap-2.5">
                          <EndpointStatusBadge status={ep.status} />
                          <div className="min-w-0">
                            <div className="font-medium text-zinc-100">{ep.name}</div>
                            <div className="mt-0.5 flex items-center gap-2 font-mono text-[11px] text-zinc-500">
                              <span className="truncate max-w-[220px]" title={ep.base_url}>
                                {ep.base_url}
                              </span>
                              {ep.last_health_latency_ms !== null ? (
                                <span className="text-zinc-600">
                                  ({ep.last_health_latency_ms.toFixed(0)}ms)
                                </span>
                              ) : null}
                            </div>
                            {ep.status === 'starting' && progressStage ? (
                              <div
                                className="mt-1 max-w-[340px] truncate font-mono text-[11px] text-cyan-300"
                                title={progressStage}
                              >
                                ↳ {progressStage}
                              </div>
                            ) : null}
                            {ep.last_error ? (
                              <div
                                className="mt-0.5 max-w-[340px] truncate text-[11px] text-rose-400"
                                title={ep.last_error}
                              >
                                {ep.last_error}
                              </div>
                            ) : null}
                          </div>
                        </div>
                      </td>
                      <td className="px-4 py-3.5">
                        <div className="font-mono text-xs text-indigo-300">{ep.impl_key}</div>
                        <div className="mt-0.5 font-mono text-[11px] text-zinc-500">
                          model: {ep.logical_model}
                        </div>
                      </td>
                      <td className="px-4 py-3.5">
                        <div className="flex items-center gap-1.5">
                          <span className="inline-flex items-center gap-1 rounded border border-zinc-700 bg-zinc-800/80 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                            <HardDrive className="h-2.5 w-2.5 text-zinc-400" />
                            {ep.hardware_target}
                          </span>
                          <DeployModeBadge mode={ep.deploy_mode} />
                        </div>
                        <div className="mt-1 truncate max-w-[180px] font-mono text-[10px] text-zinc-500">
                          {ep.served_model_id}
                        </div>
                      </td>
                      <td className="px-4 py-3.5 text-right font-mono text-zinc-200">
                        {ep.metrics.request_count}
                        {ep.metrics.shadow_count > 0 ? (
                          <div className="text-[10px] text-cyan-400">
                            +{ep.metrics.shadow_count} shadow
                          </div>
                        ) : null}
                      </td>
                      <td className="px-4 py-3.5 text-right font-mono text-emerald-300">
                        {fmtTokPerSec(ep.metrics.avg_output_tok_per_s)}
                      </td>
                      <td className="px-4 py-3.5 text-right font-mono text-zinc-200">
                        {fmtMs(ep.metrics.ttft_p50_ms)}
                      </td>
                      <td className="px-4 py-3.5 text-right font-mono text-cyan-300">
                        {fmtMs(ep.metrics.tpot_mean_ms, 2)}
                      </td>
                      <td className="px-4 py-3.5 text-right font-mono">
                        <span
                          className={
                            ep.metrics.error_rate_pct > 0 ? 'text-rose-400' : 'text-zinc-400'
                          }
                        >
                          {fmtPct(ep.metrics.error_rate_pct)}
                        </span>
                      </td>
                      <td className="px-5 py-3.5 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          {jobId ? (
                            <button
                              type="button"
                              onClick={() => setViewingLogsJobId(jobId)}
                              title="View deployment logs"
                              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition ${
                                ep.status === 'starting'
                                  ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-200 hover:bg-cyan-500/25'
                                  : 'border-zinc-700/90 bg-zinc-800/80 text-zinc-200 hover:border-indigo-500/40 hover:text-indigo-200'
                              }`}
                            >
                              <Terminal className="h-3 w-3" />
                              <span>{ep.status === 'starting' ? 'Live Logs' : 'Logs'}</span>
                            </button>
                          ) : null}
                          <button
                            type="button"
                            onClick={() => handleHealthCheck(ep)}
                            disabled={checkingId === ep.id || ep.status === 'starting'}
                            title={
                              ep.status === 'starting'
                                ? 'Wait until deployment completes'
                                : 'Run health check'
                            }
                            className="inline-flex items-center gap-1 rounded-md border border-zinc-700/90 bg-zinc-800/80 px-2 py-1 text-[11px] font-medium text-zinc-200 transition hover:border-emerald-500/40 hover:text-emerald-300 disabled:opacity-40"
                          >
                            {checkingId === ep.id ? (
                              <Loader2 className="h-3 w-3 animate-spin" />
                            ) : (
                              <HeartPulse className="h-3 w-3" />
                            )}
                            <span>Probe</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDeleteEndpoint(ep)}
                            disabled={deletingId === ep.id}
                            title={
                              ep.status === 'starting'
                                ? 'Cancel deployment & remove'
                                : ep.managed
                                  ? 'Stop & remove endpoint'
                                  : 'Remove endpoint'
                            }
                            className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 text-[11px] font-medium text-zinc-400 transition hover:border-rose-500/40 hover:bg-rose-500/10 hover:text-rose-300 disabled:opacity-50"
                          >
                            {deletingId === ep.id ? (
                              <Loader2 className="h-3 w-3 animate-spin" />
                            ) : (
                              <Trash2 className="h-3 w-3" />
                            )}
                            <span>
                              {ep.status === 'starting' ? 'Cancel' : ep.managed ? 'Stop' : 'Delete'}
                            </span>
                          </button>
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Namespaced Implementation Catalog */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <Box className="h-4 w-4 text-indigo-400" />
              <span>Namespaced Implementation Catalog</span>
              <code className="rounded bg-zinc-900 px-1.5 py-0.5 font-mono text-[11px] text-zinc-400 border border-zinc-800">
                src/custom_infer/models/
              </code>
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              Auto-discovered model implementations with CUDA kernels, serving profiles, and
              one-click deployment
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowScaffoldModal(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-indigo-500/50 hover:text-white"
          >
            <Plus className="h-3.5 w-3.5 text-indigo-400" />
            <span>Scaffold Implementation</span>
          </button>
        </div>

        {implementations.length === 0 ? (
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-8 text-center text-xs text-zinc-500">
            No model implementations discovered under <code>src/custom_infer/models/</code>.
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {implementations.map((impl) => {
              const activeCount = endpoints.filter(
                (e) => e.impl_key === impl.key && e.status === 'healthy',
              ).length
              return (
                <div
                  key={impl.key}
                  className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-900/70 p-5 transition hover:border-zinc-700"
                >
                  <div className="space-y-3">
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <h3 className="text-sm font-semibold text-zinc-100">
                            {impl.display_name}
                          </h3>
                          <ImplStatusBadge status={impl.status} />
                          {activeCount > 0 ? (
                            <span className="rounded-full bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-300 border border-emerald-500/30">
                              {activeCount} running
                            </span>
                          ) : null}
                        </div>
                        <div className="mt-1 flex items-center gap-2 font-mono text-xs text-indigo-300">
                          <span>{impl.key}</span>
                          <span className="text-zinc-600">•</span>
                          <span className="text-zinc-400">engine: {impl.engine}</span>
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          setActiveJobId(null)
                          setPresetColabEndpoint(null)
                          setDeployTargetImpl(impl)
                        }}
                        className="inline-flex shrink-0 items-center gap-1.5 rounded-lg bg-indigo-500 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-400"
                      >
                        <Play className="h-3 w-3" />
                        <span>Deploy</span>
                      </button>
                    </div>

                    {impl.description ? (
                      <p className="text-xs leading-relaxed text-zinc-400">{impl.description}</p>
                    ) : null}

                    {/* Hardware & Profiles */}
                    <div className="flex flex-wrap items-center gap-1.5">
                      {impl.supported_hardware.map((hw) => (
                        <span
                          key={hw}
                          className="inline-flex items-center gap-1 rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 font-mono text-[10px] text-zinc-300"
                        >
                          <Cpu className="h-2.5 w-2.5 text-cyan-400" />
                          {hw}
                        </span>
                      ))}
                      {impl.profiles.map((prof) => (
                        <span
                          key={prof}
                          className="rounded border border-zinc-800 bg-zinc-950/70 px-2 py-0.5 font-mono text-[10px] text-zinc-400"
                        >
                          profile:{prof}
                        </span>
                      ))}
                    </div>

                    {/* CUDA Kernels */}
                    {impl.kernel_files.length > 0 ? (
                      <div className="rounded-lg border border-zinc-800/80 bg-zinc-950/70 p-2.5">
                        <div className="mb-1.5 flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-cyan-400">
                          <span>Custom CUDA Kernels ({impl.kernel_files.length})</span>
                          <span className="font-mono text-zinc-500">csrc/</span>
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {impl.kernel_files.map((kf) => (
                            <code
                              key={kf}
                              className="rounded bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[11px] text-cyan-200 border border-cyan-500/20"
                            >
                              {kf}
                            </code>
                          ))}
                        </div>
                      </div>
                    ) : null}
                  </div>

                  <div className="mt-4 flex items-center justify-between border-t border-zinc-800/70 pt-3 font-mono text-[11px] text-zinc-500">
                    <span className="truncate" title={impl.default_served_model}>
                      {impl.default_served_model}
                    </span>
                    {impl.sim_profile.tpot_ms ? (
                      <span className="shrink-0 text-zinc-400">
                        ref A100 TPOT: {impl.sim_profile.tpot_ms.toFixed(2)}ms
                      </span>
                    ) : null}
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </section>

      {/* Recent Deploy Jobs */}
      {deployJobs.length > 0 ? (
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/60">
          <div className="border-b border-zinc-800 px-5 py-3">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
              <Terminal className="h-4 w-4 text-cyan-400" />
              <span>Deployment Jobs</span>
              <span className="rounded-full bg-zinc-800 px-2 py-0.5 font-mono text-[11px] text-zinc-400">
                {deployJobs.length}
              </span>
            </h2>
          </div>
          <div className="divide-y divide-zinc-800/70">
            {deployJobs.slice(0, 8).map((job) => {
              const expanded = expandedJobId === job.id
              return (
                <div key={job.id} className="px-5 py-3">
                  <button
                    type="button"
                    onClick={() => setExpandedJobId(expanded ? null : job.id)}
                    className="flex w-full items-center justify-between gap-3 text-left text-xs"
                  >
                    <div className="flex flex-wrap items-center gap-2.5">
                      <DeployJobStatusBadge status={job.status} />
                      <span className="font-mono text-indigo-300">{job.impl_key}</span>
                      <DeployModeBadge mode={job.deploy_mode} />
                      <span className="font-mono text-[11px] text-zinc-400">
                        {job.hardware_target}
                      </span>
                      {job.error ? (
                        <span className="truncate max-w-md text-rose-400">{job.error}</span>
                      ) : null}
                    </div>
                    <div className="flex items-center gap-3 text-[11px] text-zinc-500">
                      <span className="font-mono">{job.logs.length} lines</span>
                      <span>{formatRelativeTime(job.created_at)}</span>
                    </div>
                  </button>
                  {expanded ? (
                    <pre className="mt-2.5 max-h-48 overflow-auto rounded-lg border border-zinc-800 bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-zinc-300">
                      {job.logs.length > 0 ? job.logs.join('\n') : 'No log lines yet...'}
                    </pre>
                  ) : null}
                </div>
              )
            })}
          </div>
        </section>
      ) : null}

      {/* Deploy Modal */}
      {deployTargetImpl ? (
        <DeployModal
          impl={deployTargetImpl}
          existingEndpointNames={endpoints.map((e) => e.name)}
          colabStatus={colabStatus}
          presetColabEndpoint={presetColabEndpoint}
          onClose={() => {
            setDeployTargetImpl(null)
            setPresetColabEndpoint(null)
            setActiveJobId(null)
          }}
          onJobCreated={async (job) => {
            // Immediately close modal so user can deploy multiple endpoints in parallel without blocking!
            setDeployTargetImpl(null)
            setPresetColabEndpoint(null)
            setActiveJobId(null)
            setBannerSuccess(
              `Started deploying ${job.impl_key} in the background (${job.id}). You can launch additional deployments in parallel — click "Live Logs" on any row to watch progress.`,
            )
            await onRefresh()
            void onRefreshColab()
          }}
        />
      ) : null}

      {/* Endpoint Live Logs Modal */}
      {viewingLogsJob ? (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
          <div className="w-full max-w-2xl rounded-2xl border border-zinc-800 bg-zinc-900 shadow-2xl">
            <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
              <div className="flex items-center gap-2.5">
                <Terminal className="h-4 w-4 text-cyan-400" />
                <div>
                  <h3 className="text-sm font-semibold text-zinc-100">
                    Deployment Logs — {viewingLogsJob.impl_key}
                  </h3>
                  <p className="font-mono text-[11px] text-zinc-400">
                    Job {viewingLogsJob.id} • {viewingLogsJob.deploy_mode} •{' '}
                    {viewingLogsJob.hardware_target}
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-2">
                <DeployJobStatusBadge status={viewingLogsJob.status} />
                <button
                  type="button"
                  onClick={() => setViewingLogsJobId(null)}
                  className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>
            <div className="p-5 space-y-3">
              <pre className="max-h-96 overflow-auto rounded-xl border border-zinc-800 bg-zinc-950 p-3.5 font-mono text-[11px] leading-relaxed text-zinc-300">
                {viewingLogsJob.logs.length > 0
                  ? viewingLogsJob.logs.join('\n')
                  : 'Waiting for deployment log output...'}
              </pre>
              {viewingLogsJob.error ? (
                <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                  {viewingLogsJob.error}
                </div>
              ) : null}
            </div>
          </div>
        </div>
      ) : null}

      {/* Register External Endpoint Modal */}
      {showRegisterModal ? (
        <RegisterEndpointModal
          implementations={implementations}
          models={models}
          onClose={() => setShowRegisterModal(false)}
          onCreated={async () => {
            setShowRegisterModal(false)
            await onRefresh()
          }}
        />
      ) : null}

      {/* Scaffold Implementation Modal */}
      {showScaffoldModal ? (
        <ScaffoldImplModal
          implementations={implementations}
          onClose={() => setShowScaffoldModal(false)}
          onCreated={async (info) => {
            setShowScaffoldModal(false)
            setBannerSuccess(`Scaffolded new implementation ${info.key}.`)
            await onRefresh()
          }}
        />
      ) : null}
    </div>
  )
}

function buildUniqueEndpointName(base: string, existingNames: string[]): string {
  const taken = new Set(existingNames.map((n) => n.toLowerCase()))
  if (!taken.has(base.toLowerCase())) return base
  let idx = 2
  while (taken.has(`${base}-${idx}`.toLowerCase())) {
    idx += 1
  }
  return `${base}-${idx}`
}

function inferProfileForColabRuntime(
  rt: ColabStatusResponse['active_runtimes'][number] | undefined,
  choices: string[],
  fallback: string,
): string {
  if (!rt) return fallback
  const accel = rt.accelerator.toUpperCase()
  const shape = (rt.machine_shape || rt.variant || '').toUpperCase()
  if (accel === 'H100' && choices.includes('h100_80gb')) return 'h100_80gb'
  if (accel === 'A100') {
    if (shape.includes('HIGH_RAM') && choices.includes('a100_80gb')) return 'a100_80gb'
    if (choices.includes('a100_40gb')) return 'a100_40gb'
  }
  return fallback
}

function DeployModal({
  impl,
  existingEndpointNames,
  colabStatus,
  presetColabEndpoint,
  onClose,
  onJobCreated,
}: {
  impl: ModelImplInfo
  existingEndpointNames: string[]
  colabStatus: ColabStatusResponse | null
  presetColabEndpoint: string | null
  onClose: () => void
  onJobCreated: (job: DeployJob) => Promise<void>
}) {
  const hardwareChoices =
    impl.supported_hardware.length > 0
      ? impl.supported_hardware
      : ['a100_40gb', 'a100_80gb', 'h100_80gb', 'l4_24gb']
  const activeColabRuntimes = colabStatus?.active_runtimes ?? []
  const availableCompatRuntimes = activeColabRuntimes.filter(
    (rt) =>
      !rt.assigned_endpoint_id &&
      !['L4', 'T4', 'G4'].includes(rt.accelerator.toUpperCase()),
  )

  const [deployMode, setDeployMode] = useState<ManagedDeployMode>('colab')
  const [colabRuntimeEndpoint, setColabRuntimeEndpoint] = useState<string>(
    presetColabEndpoint ?? '',
  )
  const [hardwareTarget, setHardwareTarget] = useState<string>(() => {
    const fallback = impl.supported_hardware[0] ?? 'a100_40gb'
    const presetRt = presetColabEndpoint
      ? activeColabRuntimes.find((r) => r.endpoint === presetColabEndpoint)
      : availableCompatRuntimes.find((r) =>
          impl.has_custom_kernels
            ? r.machine_shape.toUpperCase() === 'HIGH_RAM'
            : r.machine_shape.toUpperCase() !== 'HIGH_RAM',
        ) ?? availableCompatRuntimes[0]
    return inferProfileForColabRuntime(presetRt, hardwareChoices, fallback)
  })
  const [name, setName] = useState<string>(() =>
    buildUniqueEndpointName(`${impl.impl_id}-colab`, existingEndpointNames),
  )
  const [port, setPort] = useState<string>('')
  const [buildCuda, setBuildCuda] = useState<boolean>(impl.has_custom_kernels)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleModeChange = (mode: ManagedDeployMode) => {
    setDeployMode(mode)
    const base = mode === 'simulator' ? `[MOCK SIM] ${impl.impl_id}` : `${impl.impl_id}-colab`
    setName(buildUniqueEndpointName(base, existingEndpointNames))
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    setSubmitting(true)
    setError(null)
    try {
      const parsedPort = port.trim() ? Number.parseInt(port.trim(), 10) : null
      const job = await api.deploy({
        impl_key: impl.key,
        hardware_target: hardwareTarget,
        deploy_mode: deployMode,
        name: name.trim() || null,
        port: parsedPort && !Number.isNaN(parsedPort) ? parsedPort : null,
        colab_runtime_endpoint:
          deployMode === 'colab' && colabRuntimeEndpoint.trim()
            ? colabRuntimeEndpoint.trim()
            : null,
        build_cuda: buildCuda,
      })
      await onJobCreated(job)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Deploy request failed')
    } finally {
      setSubmitting(false)
    }
  }

  const colabBlocked = deployMode === 'colab' && availableCompatRuntimes.length === 0

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-xl rounded-2xl border border-zinc-800 bg-zinc-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">Deploy {impl.display_name}</h3>
            <p className="font-mono text-xs text-indigo-300">{impl.key}</p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 p-5">
          {error ? (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {error}
            </div>
          ) : null}

          <div>
            <label className="mb-1.5 block text-xs font-medium text-zinc-300">Deploy Target</label>
            <div className="grid grid-cols-2 gap-2">
              {(['colab', 'simulator'] as const).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  onClick={() => handleModeChange(mode)}
                  className={`rounded-lg border p-3 text-left transition ${
                    deployMode === mode
                      ? mode === 'colab'
                        ? 'border-emerald-500 bg-emerald-500/10 text-zinc-100'
                        : 'border-amber-500 bg-amber-500/10 text-zinc-100'
                      : 'border-zinc-800 bg-zinc-950/60 text-zinc-400 hover:border-zinc-700'
                  }`}
                >
                  <div className="text-xs font-semibold">
                    {mode === 'colab'
                      ? 'Google Colab GPU (Real)'
                      : 'Local Mock Simulator (No GPU)'}
                  </div>
                  <div className="mt-0.5 text-[11px] text-zinc-500">
                    {mode === 'colab'
                      ? 'Deploy & compile kernels on live remote Colab A100/H100'
                      : 'Local CPU mock server simulating calibrated A100 timings'}
                  </div>
                </button>
              ))}
            </div>
          </div>

          {deployMode === 'colab' ? (
            <div className="space-y-2">
              <label className="block text-xs font-medium text-zinc-300">
                Target Colab GPU Runtime (1 model per GPU)
              </label>
              <select
                value={colabRuntimeEndpoint}
                onChange={(e) => {
                  const nextEp = e.target.value
                  setColabRuntimeEndpoint(nextEp)
                  const fallback = impl.supported_hardware[0] ?? 'a100_40gb'
                  const selectedRt = nextEp
                    ? activeColabRuntimes.find((r) => r.endpoint === nextEp)
                    : availableCompatRuntimes[0]
                  setHardwareTarget(
                    inferProfileForColabRuntime(selectedRt, hardwareChoices, fallback),
                  )
                }}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              >
                <option value="">
                  Auto-select available A100 / H100 GPU ({availableCompatRuntimes.length} available)
                </option>
                {activeColabRuntimes.map((rt) => {
                  const isTaken = Boolean(rt.assigned_endpoint_id)
                  const isSmall = ['L4', 'T4', 'G4'].includes(rt.accelerator.toUpperCase())
                  const disabled = isTaken || isSmall
                  const statusNote = isTaken
                    ? ` [TAKEN by ${rt.assigned_endpoint_name ?? 'endpoint'}]`
                    : isSmall
                      ? ' [24GB VRAM — incompatible with 35B]'
                      : ' [AVAILABLE]'
                  return (
                    <option key={rt.endpoint} value={rt.endpoint} disabled={disabled}>
                      {rt.accelerator} ({rt.machine_shape || rt.variant}) — {rt.endpoint}
                      {statusNote}
                    </option>
                  )
                })}
              </select>
              {availableCompatRuntimes.length === 0 ? (
                <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-200">
                  {activeColabRuntimes.length === 0 ? (
                    <>
                      <strong>No active Colab GPUs detected.</strong> Open{' '}
                      <a
                        href="https://colab.research.google.com/"
                        target="_blank"
                        rel="noreferrer"
                        className="underline text-amber-100"
                      >
                        colab.research.google.com
                      </a>
                      , connect an <strong>A100</strong> or <strong>H100</strong> runtime, click{' '}
                      <strong>Refresh Colab</strong>, then deploy.
                    </>
                  ) : (
                    <>
                      <strong>No available A100/H100 GPUs free.</strong> Every connected A100/H100
                      is already assigned (1 model per GPU) or is a 24GB L4. Stop an active endpoint
                      first or connect another A100/H100 runtime in Colab.
                    </>
                  )}
                </div>
              ) : null}
            </div>
          ) : null}

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-zinc-300">
                Hardware Profile
              </label>
              <select
                value={hardwareTarget}
                onChange={(e) => setHardwareTarget(e.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              >
                {hardwareChoices.map((hw) => (
                  <option key={hw} value={hw}>
                    {hw}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-zinc-300">
                Endpoint Name (optional)
              </label>
              <input
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder={`${impl.impl_id}-${deployMode}`}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-zinc-300">
                Port (optional, auto-assigned)
              </label>
              <input
                type="number"
                value={port}
                onChange={(e) => setPort(e.target.value)}
                placeholder="e.g. 8101"
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder-zinc-600 focus:border-indigo-500 focus:outline-none"
              />
            </div>

            {deployMode === 'colab' && impl.has_custom_kernels ? (
              <div className="flex items-end pb-1.5">
                <label className="flex cursor-pointer items-center gap-2 text-xs text-zinc-300">
                  <input
                    type="checkbox"
                    checked={buildCuda}
                    onChange={(e) => setBuildCuda(e.target.checked)}
                    className="h-4 w-4 rounded border-zinc-700 bg-zinc-950 text-indigo-500"
                  />
                  <span>Build custom CUDA kernels</span>
                </label>
              </div>
            ) : null}
          </div>

          <div className="rounded-lg border border-zinc-800/80 bg-zinc-950/60 px-3 py-2 text-[11px] text-zinc-400">
            Launches asynchronously in the background — the modal closes immediately so you can
            deploy multiple endpoints in parallel while watching live progress in the Fleet table.
          </div>

          <div className="flex items-center justify-end gap-2 border-t border-zinc-800 pt-4">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-zinc-700 px-3.5 py-2 text-xs font-medium text-zinc-300 hover:bg-zinc-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting || colabBlocked}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Rocket className="h-3.5 w-3.5" />
              )}
              <span>Launch in Background</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}

function RegisterEndpointModal({
  implementations,
  models,
  onClose,
  onCreated,
}: {
  implementations: ModelImplInfo[]
  models: LogicalModelOverview[]
  onClose: () => void
  onCreated: () => Promise<void>
}) {
  const defaultModel = models[0]?.logical_model ?? 'qwen35_35b_a3b'
  const defaultImpl = implementations[0]?.key ?? 'qwen35_35b_a3b/vllm_stock'

  const [name, setName] = useState('')
  const [logicalModel, setLogicalModel] = useState(defaultModel)
  const [implKey, setImplKey] = useState(defaultImpl)
  const [servedModelId, setServedModelId] = useState(
    implementations[0]?.default_served_model ?? 'Qwen/Qwen3.5-35B-A3B-GPTQ-Int4',
  )
  const [hardwareTarget, setHardwareTarget] = useState('a100_40gb')
  const [baseUrl, setBaseUrl] = useState('http://127.0.0.1:8000/v1')
  const [apiKey, setApiKey] = useState('EMPTY')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    if (!name.trim() || !baseUrl.trim()) {
      setError('Name and Base URL are required.')
      return
    }
    setSubmitting(true)
    setError(null)
    try {
      await api.createEndpoint({
        name: name.trim(),
        logical_model: logicalModel.trim(),
        impl_key: implKey.trim(),
        served_model_id: servedModelId.trim(),
        hardware_target: hardwareTarget.trim(),
        base_url: baseUrl.trim(),
        api_key: apiKey.trim() || 'EMPTY',
        deploy_mode: 'external',
        backend_type: 'external',
      })
      await onCreated()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to register endpoint')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl border border-zinc-800 bg-zinc-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">Register External Endpoint</h3>
            <p className="text-xs text-zinc-500">
              Connect any OpenAI-compatible vLLM, SGLang, llama.cpp, or Colab tunnel URL
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3.5 p-5">
          {error ? (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {error}
            </div>
          ) : null}

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-zinc-300">Endpoint Name</label>
              <input
                type="text"
                required
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. colab-a100-custom-a"
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-100 placeholder-zinc-600 focus:border-indigo-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-zinc-300">Logical Model</label>
              <input
                type="text"
                required
                value={logicalModel}
                onChange={(e) => setLogicalModel(e.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-300">
              OpenAI Base URL
            </label>
            <input
              type="url"
              required
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              placeholder="http://127.0.0.1:8000/v1"
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder-zinc-600 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-zinc-300">
                Implementation Key
              </label>
              <input
                type="text"
                list="impl-key-options"
                value={implKey}
                onChange={(e) => setImplKey(e.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              />
              <datalist id="impl-key-options">
                {implementations.map((i) => (
                  <option key={i.key} value={i.key} />
                ))}
              </datalist>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-zinc-300">
                Hardware Target
              </label>
              <input
                type="text"
                value={hardwareTarget}
                onChange={(e) => setHardwareTarget(e.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-medium text-zinc-300">
                Upstream Served Model ID
              </label>
              <input
                type="text"
                value={servedModelId}
                onChange={(e) => setServedModelId(e.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-zinc-300">API Key</label>
              <input
                type="text"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="flex items-center justify-end gap-2 border-t border-zinc-800 pt-4">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-zinc-700 px-3.5 py-2 text-xs font-medium text-zinc-300 hover:bg-zinc-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
              <span>Register Endpoint</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}

function ScaffoldImplModal({
  implementations,
  onClose,
  onCreated,
}: {
  implementations: ModelImplInfo[]
  onClose: () => void
  onCreated: (info: ModelImplInfo) => Promise<void>
}) {
  const [modelId, setModelId] = useState(implementations[0]?.model_id ?? 'qwen35_35b_a3b')
  const [implId, setImplId] = useState('custom_b')
  const [fromImplId, setFromImplId] = useState(implementations[0]?.impl_id ?? 'custom_a')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault()
    setSubmitting(true)
    setError(null)
    try {
      const info = await api.scaffoldImplementation({
        model_id: modelId.trim(),
        impl_id: implId.trim(),
        from_impl_id: fromImplId.trim() || undefined,
      })
      await onCreated(info)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to scaffold implementation')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-md rounded-2xl border border-zinc-800 bg-zinc-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">Scaffold New Implementation</h3>
            <p className="text-xs text-zinc-500">
              Creates a new namespaced package under src/custom_infer/models/
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3.5 p-5">
          {error ? (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {error}
            </div>
          ) : null}

          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-300">Logical Model ID</label>
            <input
              type="text"
              required
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-300">
              New Implementation ID
            </label>
            <input
              type="text"
              required
              value={implId}
              onChange={(e) => setImplId(e.target.value)}
              placeholder="e.g. custom_b"
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-zinc-300">
              Clone Template From
            </label>
            <input
              type="text"
              value={fromImplId}
              onChange={(e) => setFromImplId(e.target.value)}
              placeholder="custom_a"
              className="w-full rounded-lg border border-zinc-800 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div className="flex items-center justify-end gap-2 border-t border-zinc-800 pt-4">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-zinc-700 px-3.5 py-2 text-xs font-medium text-zinc-300 hover:bg-zinc-800"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-500 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-400 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : null}
              <span>Create Namespace</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
