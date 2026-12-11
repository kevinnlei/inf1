import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, FlaskConical, Loader2, Trash2 } from 'lucide-react'
import { api, subscribeControlPlaneEvents } from './api/client'
import type {
  ColabStatusResponse,
  ControlPlaneEvent,
  DeployJob,
  Endpoint,
  HealthResponse,
  LogicalModelOverview,
  ModelImplInfo,
} from './api/types'
import { Layout, type NavTab } from './components/Layout'
import { FleetPage } from './pages/FleetPage'
import { LoadTestsPage } from './pages/LoadTestsPage'
import { PlaygroundPage } from './pages/PlaygroundPage'
import { TrafficPage } from './pages/TrafficPage'

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('fleet')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [colabStatus, setColabStatus] = useState<ColabStatusResponse | null>(null)
  const [refreshingColab, setRefreshingColab] = useState(false)
  const [stoppingSims, setStoppingSims] = useState(false)
  const [endpoints, setEndpoints] = useState<Endpoint[]>([])
  const [implementations, setImplementations] = useState<ModelImplInfo[]>([])
  const [models, setModels] = useState<LogicalModelOverview[]>([])
  const [deployJobs, setDeployJobs] = useState<DeployJob[]>([])
  const [sseConnected, setSseConnected] = useState(false)
  const [refreshing, setRefreshing] = useState(false)
  const [connectionError, setConnectionError] = useState<string | null>(null)

  const [trafficEventTick, setTrafficEventTick] = useState(0)
  const [loadTestEventTick, setLoadTestEventTick] = useState(0)

  const refreshTimerRef = useRef<number | null>(null)
  const inFlightRef = useRef(false)
  const pendingRefreshRef = useRef(false)

  const gatewayUrl = useMemo(() => {
    if (typeof window === 'undefined') return 'http://127.0.0.1:8080/v1'
    if (window.location.port === '5173') return 'http://127.0.0.1:8080/v1'
    return `${window.location.origin}/v1`
  }, [])

  const refreshColab = useCallback(async () => {
    setRefreshingColab(true)
    try {
      const cs = await api.getColabStatus()
      setColabStatus(cs)
    } catch {
      // Ignore transient Colab CLI check errors
    } finally {
      setRefreshingColab(false)
    }
  }, [])

  const refreshCore = useCallback(async () => {
    if (inFlightRef.current) {
      pendingRefreshRef.current = true
      return
    }
    inFlightRef.current = true
    setRefreshing(true)
    try {
      const [h, eps, impls, mdls, jobs] = await Promise.all([
        api.getHealth(),
        api.listEndpoints(),
        api.listImplementations(),
        api.listModels(),
        api.listDeployJobs().catch(() => [] as DeployJob[]),
      ])
      setHealth(h)
      setEndpoints(eps)
      setImplementations(impls)
      setModels(mdls)
      setDeployJobs(jobs)
      setConnectionError(null)
    } catch (err) {
      setConnectionError(
        err instanceof Error
          ? `Control plane API unreachable: ${err.message}`
          : 'Control plane API unreachable',
      )
    } finally {
      inFlightRef.current = false
      setRefreshing(false)
      if (pendingRefreshRef.current) {
        pendingRefreshRef.current = false
        window.setTimeout(() => void refreshCore(), 400)
      }
    }
  }, [])

  const scheduleCoreRefresh = useCallback(() => {
    if (refreshTimerRef.current !== null) return
    refreshTimerRef.current = window.setTimeout(() => {
      refreshTimerRef.current = null
      void refreshCore()
    }, 850)
  }, [refreshCore])

  useEffect(() => {
    void refreshCore()
    void refreshColab()
  }, [refreshCore, refreshColab])

  // Subscribe to single shared Control Plane SSE stream
  useEffect(() => {
    const handleEvent = (ev: ControlPlaneEvent) => {
      switch (ev.event) {
        case 'endpoint_updated':
        case 'deploy_updated':
        case 'implementation_created':
          scheduleCoreRefresh()
          break
        case 'route_updated':
          scheduleCoreRefresh()
          setTrafficEventTick((t) => t + 1)
          break
        case 'request_logged':
        case 'shadow_pair':
          scheduleCoreRefresh()
          setTrafficEventTick((t) => t + 1)
          break
        case 'load_test_progress':
        case 'load_test_completed':
        case 'load_test_failed':
          setLoadTestEventTick((t) => t + 1)
          break
        default:
          break
      }
    }

    const unsubscribe = subscribeControlPlaneEvents(handleEvent, setSseConnected)
    return () => {
      unsubscribe()
      if (refreshTimerRef.current !== null) {
        window.clearTimeout(refreshTimerRef.current)
      }
    }
  }, [scheduleCoreRefresh])

  const healthyEndpointsCount = useMemo(
    () => endpoints.filter((e) => e.status === 'healthy').length,
    [endpoints],
  )

  const simulatorEndpoints = useMemo(
    () => endpoints.filter((e) => e.deploy_mode === 'simulator'),
    [endpoints],
  )

  const handleStopSimulators = async () => {
    setStoppingSims(true)
    try {
      await api.stopSimulators()
      await refreshCore()
      setTrafficEventTick((t) => t + 1)
    } finally {
      setStoppingSims(false)
    }
  }

  return (
    <Layout
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      health={health}
      sseConnected={sseConnected}
      refreshing={refreshing}
      onRefresh={() => {
        void refreshCore()
        void refreshColab()
      }}
      healthyEndpointsCount={healthyEndpointsCount}
      totalEndpointsCount={endpoints.length}
      gatewayUrl={gatewayUrl}
    >
      {simulatorEndpoints.length > 0 ? (
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-100">
          <div className="flex items-center gap-2.5">
            <FlaskConical className="h-4 w-4 shrink-0 text-amber-400" />
            <div>
              <span className="font-semibold text-amber-200">
                LOCAL MOCK SIMULATORS ACTIVE ({simulatorEndpoints.length})
              </span>
              <span className="ml-2 text-amber-200/80">
                These are local CPU mock servers simulating A100 latency profiles — NOT real Google
                Colab GPUs.
              </span>
            </div>
          </div>
          <button
            type="button"
            onClick={() => void handleStopSimulators()}
            disabled={stoppingSims}
            className="inline-flex items-center gap-1.5 rounded-lg border border-amber-400/40 bg-amber-500/20 px-3 py-1.5 text-xs font-semibold text-amber-100 transition hover:bg-amber-500/30 disabled:opacity-50"
          >
            {stoppingSims ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Trash2 className="h-3.5 w-3.5" />
            )}
            <span>Purge Mock Simulators</span>
          </button>
        </div>
      ) : null}

      {connectionError ? (
        <div className="mb-5 flex items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
            <span>{connectionError}</span>
          </div>
          <button
            type="button"
            onClick={() => void refreshCore()}
            className="rounded-md border border-amber-500/40 bg-amber-500/15 px-2.5 py-1 font-medium text-amber-100 hover:bg-amber-500/25"
          >
            Retry
          </button>
        </div>
      ) : null}

      {activeTab === 'fleet' ? (
        <FleetPage
          endpoints={endpoints}
          implementations={implementations}
          models={models}
          deployJobs={deployJobs}
          colabStatus={colabStatus}
          refreshingColab={refreshingColab}
          onRefreshColab={refreshColab}
          gatewayUrl={gatewayUrl}
          onRefresh={refreshCore}
        />
      ) : null}

      {activeTab === 'traffic' ? (
        <TrafficPage
          models={models}
          endpoints={endpoints}
          eventTick={trafficEventTick}
          onRefresh={refreshCore}
        />
      ) : null}

      {activeTab === 'load-tests' ? (
        <LoadTestsPage
          endpoints={endpoints}
          models={models}
          eventTick={loadTestEventTick}
        />
      ) : null}

      {activeTab === 'playground' ? (
        <PlaygroundPage models={models} endpoints={endpoints} />
      ) : null}
    </Layout>
  )
}

export default App
