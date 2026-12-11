import type {
  ColabStatusResponse,
  CompareRunsRequest,
  ControlPlaneEvent,
  DeployJob,
  DeployRequest,
  Endpoint,
  EndpointCreate,
  EndpointUpdate,
  HealthResponse,
  LoadTestComparison,
  LoadTestConfig,
  LoadTestRun,
  LogicalModelOverview,
  ModelImplInfo,
  PlaygroundRequest,
  PlaygroundResponse,
  RequestLog,
  RoutePolicy,
  RoutePolicyUpdate,
  ScaffoldImplRequest,
  ShadowAggregateStats,
  ShadowPair,
  SimPairResponse,
} from './types'

export class ApiError extends Error {
  readonly status: number
  readonly detail: unknown

  constructor(status: number, message: string, detail?: unknown) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.detail = detail
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: HeadersInit = {
    Accept: 'application/json',
    ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
    ...(init?.headers ?? {}),
  }

  const resp = await fetch(path, { ...init, headers })
  const text = await resp.text()
  let parsed: unknown = null
  if (text) {
    try {
      parsed = JSON.parse(text)
    } catch {
      parsed = text
    }
  }

  if (!resp.ok) {
    let message = `HTTP ${resp.status}`
    if (parsed && typeof parsed === 'object' && 'detail' in parsed) {
      const detail = (parsed as { detail: unknown }).detail
      if (typeof detail === 'string') {
        message = detail
      } else if (Array.isArray(detail)) {
        message = detail
          .map((item) => {
            if (item && typeof item === 'object' && 'msg' in item) {
              const loc =
                'loc' in item && Array.isArray((item as { loc: unknown }).loc)
                  ? `${((item as { loc: unknown[] }).loc).join('.')}: `
                  : ''
              return `${loc}${String((item as { msg: unknown }).msg)}`
            }
            return JSON.stringify(item)
          })
          .join('; ')
      } else {
        message = JSON.stringify(detail)
      }
    } else if (typeof parsed === 'string' && parsed.trim()) {
      message = parsed.trim().slice(0, 240)
    }
    throw new ApiError(resp.status, message, parsed)
  }

  return parsed as T
}

function qs(params: Record<string, string | number | undefined | null>): string {
  const sp = new URLSearchParams()
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') {
      sp.set(k, String(v))
    }
  }
  const s = sp.toString()
  return s ? `?${s}` : ''
}

export const api = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>('/api/health')
  },

  getColabStatus(): Promise<ColabStatusResponse> {
    return requestJson<ColabStatusResponse>('/api/colab/status')
  },

  listImplementations(): Promise<ModelImplInfo[]> {
    return requestJson<ModelImplInfo[]>('/api/implementations')
  },

  scaffoldImplementation(body: ScaffoldImplRequest): Promise<ModelImplInfo> {
    return requestJson<ModelImplInfo>('/api/implementations/scaffold', {
      method: 'POST',
      body: JSON.stringify(body),
    })
  },

  listModels(): Promise<LogicalModelOverview[]> {
    return requestJson<LogicalModelOverview[]>('/api/models')
  },

  listEndpoints(): Promise<Endpoint[]> {
    return requestJson<Endpoint[]>('/api/endpoints')
  },

  createEndpoint(body: EndpointCreate): Promise<Endpoint> {
    return requestJson<Endpoint>('/api/endpoints', {
      method: 'POST',
      body: JSON.stringify(body),
    })
  },

  updateEndpoint(id: string, body: EndpointUpdate): Promise<Endpoint> {
    return requestJson<Endpoint>(`/api/endpoints/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(body),
    })
  },

  deleteEndpoint(id: string): Promise<{ deleted: boolean }> {
    return requestJson<{ deleted: boolean }>(`/api/endpoints/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    })
  },

  clearFailedEndpoints(): Promise<{ cleared: number }> {
    return requestJson<{ cleared: number }>('/api/endpoints/clear-failed', {
      method: 'POST',
    })
  },

  checkEndpointHealth(id: string): Promise<Endpoint> {
    return requestJson<Endpoint>(`/api/endpoints/${encodeURIComponent(id)}/health`, {
      method: 'POST',
    })
  },

  getRoute(logicalModel: string): Promise<RoutePolicy> {
    return requestJson<RoutePolicy>(`/api/routes/${encodeURIComponent(logicalModel)}`)
  },

  updateRoute(logicalModel: string, body: RoutePolicyUpdate): Promise<RoutePolicy> {
    return requestJson<RoutePolicy>(`/api/routes/${encodeURIComponent(logicalModel)}`, {
      method: 'PUT',
      body: JSON.stringify(body),
    })
  },

  listRequests(logicalModel?: string, limit = 50): Promise<RequestLog[]> {
    return requestJson<RequestLog[]>(`/api/requests${qs({ logical_model: logicalModel, limit })}`)
  },

  listShadowPairs(logicalModel?: string, limit = 50): Promise<ShadowPair[]> {
    return requestJson<ShadowPair[]>(
      `/api/shadow-pairs${qs({ logical_model: logicalModel, limit })}`,
    )
  },

  getShadowStats(logicalModel: string): Promise<ShadowAggregateStats> {
    return requestJson<ShadowAggregateStats>(
      `/api/shadow-stats/${encodeURIComponent(logicalModel)}`,
    )
  },

  listLoadTests(): Promise<LoadTestRun[]> {
    return requestJson<LoadTestRun[]>('/api/load-tests')
  },

  startLoadTest(config: LoadTestConfig): Promise<LoadTestRun> {
    return requestJson<LoadTestRun>('/api/load-tests', {
      method: 'POST',
      body: JSON.stringify(config),
    })
  },

  getLoadTest(id: string): Promise<LoadTestRun> {
    return requestJson<LoadTestRun>(`/api/load-tests/${encodeURIComponent(id)}`)
  },

  deleteLoadTest(id: string): Promise<{ deleted: boolean }> {
    return requestJson<{ deleted: boolean }>(`/api/load-tests/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    })
  },

  compareLoadTests(body: CompareRunsRequest): Promise<LoadTestComparison> {
    return requestJson<LoadTestComparison>('/api/load-tests/compare', {
      method: 'POST',
      body: JSON.stringify(body),
    })
  },

  deploy(body: DeployRequest): Promise<DeployJob> {
    return requestJson<DeployJob>('/api/deploy', {
      method: 'POST',
      body: JSON.stringify(body),
    })
  },

  listDeployJobs(): Promise<DeployJob[]> {
    return requestJson<DeployJob[]>('/api/deploy/jobs')
  },

  deploySimPair(): Promise<SimPairResponse> {
    return requestJson<SimPairResponse>('/api/deploy/sim-pair', {
      method: 'POST',
    })
  },

  stopSimulators(): Promise<{ purged: number }> {
    return requestJson<{ purged: number }>('/api/deploy/stop-sims', {
      method: 'POST',
    })
  },

  sendPlayground(body: PlaygroundRequest): Promise<PlaygroundResponse> {
    return requestJson<PlaygroundResponse>('/api/playground', {
      method: 'POST',
      body: JSON.stringify(body),
    })
  },
}

const KNOWN_SSE_EVENTS = [
  'endpoint_updated',
  'route_updated',
  'request_logged',
  'shadow_pair',
  'load_test_progress',
  'load_test_completed',
  'load_test_failed',
  'deploy_updated',
  'implementation_created',
] as const

export function subscribeControlPlaneEvents(
  onEvent: (event: ControlPlaneEvent) => void,
  onConnectionChange?: (connected: boolean) => void,
): () => void {
  let closed = false
  let es: EventSource | null = null
  let retryTimer: number | null = null

  const parsePayload = (eventName: string, raw: string): ControlPlaneEvent => {
    try {
      const parsed: unknown = JSON.parse(raw)
      if (parsed && typeof parsed === 'object') {
        const obj = parsed as Record<string, unknown>
        if ('event' in obj && 'data' in obj && typeof obj.data === 'object' && obj.data !== null) {
          return {
            event: String(obj.event),
            data: obj.data as Record<string, unknown>,
            timestamp: typeof obj.timestamp === 'string' ? obj.timestamp : undefined,
          }
        }
        return { event: eventName, data: obj }
      }
    } catch {
      // Ignore malformed payloads
    }
    return { event: eventName, data: {} }
  }

  const connect = () => {
    if (closed) return
    es = new EventSource('/api/events')

    es.onopen = () => {
      onConnectionChange?.(true)
    }

    es.onerror = () => {
      onConnectionChange?.(false)
      es?.close()
      es = null
      if (!closed) {
        retryTimer = window.setTimeout(connect, 3000)
      }
    }

    es.onmessage = (msg) => {
      if (!msg.data) return
      const ev = parsePayload('message', String(msg.data))
      if (ev.event !== 'heartbeat' && ev.event !== 'ping') {
        onEvent(ev)
      }
    }

    for (const evtName of KNOWN_SSE_EVENTS) {
      es.addEventListener(evtName, (rawEvt) => {
        const msg = rawEvt as MessageEvent
        if (!msg.data) return
        onEvent(parsePayload(evtName, String(msg.data)))
      })
    }
  }

  connect()

  return () => {
    closed = true
    if (retryTimer !== null) {
      window.clearTimeout(retryTimer)
    }
    es?.close()
    onConnectionChange?.(false)
  }
}
