// Exact TypeScript contracts mirroring src/custom_infer/core/schemas.py and the REST/SSE API.

export type ImplStatus = 'baseline' | 'production' | 'experimental'
export type EndpointStatus = 'healthy' | 'degraded' | 'starting' | 'stopped' | 'unreachable'
export type DeployMode = 'colab' | 'simulator' | 'external'
export type ManagedDeployMode = 'colab' | 'simulator'
export type LoadTestMode = 'single' | 'ab' | 'gateway'
export type LoadTestStatus = 'queued' | 'running' | 'completed' | 'failed' | 'cancelled'
export type DeployJobStatus = 'queued' | 'running' | 'succeeded' | 'failed'

export interface HealthResponse {
  status: string
  version: string
  sim_mode: boolean
  endpoints_count: number
  real_endpoints_count?: number
  simulator_endpoints_count?: number
}

export interface ColabRuntimeInfo {
  endpoint: string
  accelerator: string
  machine_shape: string
  variant: string
  bound_sessions: string[]
  assigned_endpoint_id?: string | null
  assigned_endpoint_name?: string | null
  assigned_endpoint_status?: string | null
}

export interface ColabStatusResponse {
  cli_installed: boolean
  authenticated: boolean
  active_runtimes: ColabRuntimeInfo[]
  error: string | null
}

export interface ModelImplInfo {
  key: string
  model_id: string
  impl_id: string
  display_name: string
  description: string
  engine: string
  status: ImplStatus
  supported_hardware: string[]
  default_served_model: string
  has_custom_kernels: boolean
  kernel_files: string[]
  profiles: string[]
  package_path: string
  sim_profile: Record<string, number>
}

export interface ScaffoldImplRequest {
  model_id: string
  impl_id: string
  from_impl_id?: string
}

export interface EndpointMetrics {
  window_seconds: number
  request_count: number
  error_count: number
  error_rate_pct: number
  rps: number
  avg_output_tok_per_s: number | null
  ttft_p50_ms: number | null
  ttft_p95_ms: number | null
  tpot_mean_ms: number | null
  latency_p50_s: number | null
  shadow_count: number
}

export interface Endpoint {
  id: string
  name: string
  logical_model: string
  impl_key: string
  impl_id: string
  served_model_id: string
  backend_type: string
  hardware_target: string
  base_url: string
  api_key: string
  status: EndpointStatus
  managed: boolean
  deploy_mode: DeployMode
  last_health_check: string | null
  last_health_latency_ms: number | null
  last_error: string | null
  metadata: Record<string, unknown>
  created_at: string
  updated_at: string
  metrics: EndpointMetrics
}

export interface EndpointCreate {
  id?: string | null
  name: string
  logical_model: string
  impl_key: string
  impl_id?: string | null
  served_model_id: string
  backend_type?: string
  hardware_target: string
  base_url: string
  api_key?: string
  status?: EndpointStatus
  managed?: boolean
  deploy_mode?: DeployMode
  metadata?: Record<string, unknown>
}

export interface EndpointUpdate {
  name?: string | null
  served_model_id?: string | null
  hardware_target?: string | null
  base_url?: string | null
  api_key?: string | null
  status?: EndpointStatus | null
  metadata?: Record<string, unknown> | null
}

export interface RouteSplitTarget {
  endpoint_id: string
  weight_pct: number
}

export interface ShadowConfig {
  enabled: boolean
  target_endpoint_id: string | null
  sample_pct: number
  timeout_s: number
  max_in_flight: number
}

export interface RoutePolicy {
  logical_model: string
  splits: RouteSplitTarget[]
  shadow: ShadowConfig
  updated_at: string
}

export interface RoutePolicyUpdate {
  splits: RouteSplitTarget[]
  shadow: ShadowConfig
}

export interface LogicalModelOverview {
  logical_model: string
  implementations: ModelImplInfo[]
  endpoints: Endpoint[]
  policy: RoutePolicy
}

export interface RequestLog {
  id: string
  trace_id: string
  logical_model: string
  endpoint_id: string
  endpoint_name: string
  impl_id: string
  served_model_id?: string
  role: 'primary' | 'shadow'
  success: boolean
  status_code: number | null
  finish_reason?: string | null
  error: string | null
  stream: boolean
  ttft_ms: number | null
  tpot_ms: number | null
  latency_s: number
  prompt_tokens: number
  completion_tokens: number
  output_tok_per_s: number | null
  prompt_preview: string
  response_preview: string
  request_payload?: Record<string, unknown> | null
  response_content?: string
  reasoning_content?: string
  created_at: string
}

export interface ShadowPair {
  trace_id: string
  logical_model: string
  primary_endpoint_id: string
  primary_endpoint_name: string
  primary_impl_id: string
  shadow_endpoint_id: string
  shadow_endpoint_name: string
  shadow_impl_id: string
  primary_success: boolean
  shadow_success: boolean
  primary_error: string | null
  shadow_error: string | null
  primary_ttft_ms: number | null
  shadow_ttft_ms: number | null
  primary_tpot_ms: number | null
  shadow_tpot_ms: number | null
  primary_latency_s: number
  shadow_latency_s: number
  primary_tokens: number
  shadow_tokens: number
  ttft_delta_ms: number | null
  tpot_delta_ms: number | null
  latency_delta_s: number | null
  token_ratio: number | null
  prompt_preview: string
  primary_preview: string
  shadow_preview: string
  created_at: string
}

export interface ShadowAggregateStats {
  logical_model: string
  total_pairs: number
  primary_error_rate_pct: number
  shadow_error_rate_pct: number
  primary_ttft_p50_ms: number | null
  shadow_ttft_p50_ms: number | null
  primary_tpot_mean_ms: number | null
  shadow_tpot_mean_ms: number | null
  primary_latency_p50_s: number | null
  shadow_latency_p50_s: number | null
  tpot_speedup_pct: number | null
  ttft_delta_pct: number | null
}

export interface ConcurrencySummary {
  concurrency: number
  total_requests: number
  completed: number
  failed: number
  wall_time_s: number
  req_per_s: number
  output_tok_per_s: number
  total_tok_per_s: number
  per_req_output_tok_per_s_mean: number
  total_input_tokens: number
  total_output_tokens: number
  ttft_p50_ms: number | null
  ttft_p95_ms: number | null
  ttft_p99_ms: number | null
  ttft_mean_ms: number | null
  tpot_mean_ms: number | null
  itl_mean_ms: number | null
  latency_p50_s: number | null
  latency_p95_s: number | null
  latency_p99_s: number | null
  latency_mean_s: number | null
  error_counts?: Record<string, number>
}

export interface LoadTestConfig {
  name?: string
  mode: LoadTestMode
  logical_model: string
  endpoint_a_id?: string | null
  endpoint_b_id?: string | null
  concurrency_levels: number[]
  requests_per_level: number
  max_tokens: number
  prompt_profile: string
  domain?: string | null
  thinking: boolean
  temperature?: number
  seed?: number
  warmup?: number
  timeout_s?: number
}

export interface LoadTestRun {
  id: string
  name: string
  mode: LoadTestMode
  status: LoadTestStatus
  logical_model: string
  config: LoadTestConfig
  endpoint_a_label: string | null
  endpoint_b_label: string | null
  progress_pct: number
  progress_message: string
  results: Record<string, unknown>
  comparison: Record<string, unknown> | null
  error: string | null
  source: 'live' | 'imported'
  created_at: string
  started_at: string | null
  completed_at: string | null
}

export interface ComparisonRow {
  concurrency: number
  base_out_tps: number | null
  cand_out_tps: number | null
  out_tps_delta_pct: number | null
  out_tps_speedup_x: number | null
  base_tot_tps: number | null
  cand_tot_tps: number | null
  tot_tps_delta_pct: number | null
  base_ttft_p50_ms: number | null
  cand_ttft_p50_ms: number | null
  ttft_delta_pct: number | null
  base_tpot_ms: number | null
  cand_tpot_ms: number | null
  tpot_delta_pct: number | null
  tpot_speedup_x: number | null
  base_latency_p50_s: number | null
  cand_latency_p50_s: number | null
  latency_delta_pct: number | null
  base_error_rate_pct: number
  cand_error_rate_pct: number
}

export interface ComparisonOverall {
  overlapping_levels?: number
  mean_out_tps_delta_pct?: number | null
  mean_out_tps_speedup_x?: number | null
  mean_tpot_speedup_x?: number | null
  mean_tpot_delta_pct?: number | null
  mean_ttft_delta_pct?: number | null
  mean_latency_delta_pct?: number | null
  peak_base_out_tps?: number | null
  peak_cand_out_tps?: number | null
  peak_out_tps_delta_pct?: number | null
  verdict?: string
}

export interface GatewayRoutingSummary {
  routed_counts: Record<string, number>
  routed_impl_counts: Record<string, number>
  shadow_triggered: number
}

export interface LoadTestComparison {
  baseline_id: string
  baseline_label: string
  candidate_id: string
  candidate_label: string
  rows: ComparisonRow[]
  overall: ComparisonOverall
}

export interface CompareRunsRequest {
  baseline_id: string
  candidate_id: string
}

export interface DeployRequest {
  impl_key: string
  hardware_target: string
  deploy_mode: ManagedDeployMode
  name?: string | null
  port?: number | null
  instance_name?: string | null
  colab_runtime_endpoint?: string | null
  build_cuda?: boolean
}

export interface DeployJob {
  id: string
  impl_key: string
  hardware_target: string
  deploy_mode: ManagedDeployMode
  status: DeployJobStatus
  endpoint_id: string | null
  logs: string[]
  error: string | null
  created_at: string
  completed_at: string | null
}

export interface SimPairResponse {
  endpoints: Endpoint[]
}

export interface PlaygroundRequest {
  logical_model: string
  prompt: string
  system_prompt?: string | null
  max_tokens: number
  temperature: number
  enable_thinking: boolean
  wait_for_shadow_s?: number
}

export interface PlaygroundResponse {
  trace_id: string
  logical_model: string
  primary_endpoint_id: string
  primary_endpoint_name: string
  primary_impl_id: string
  served_model_id?: string
  finish_reason?: string | null
  request_payload?: Record<string, unknown> | null
  content: string
  reasoning: string
  ttft_ms: number | null
  tpot_ms: number | null
  latency_s: number
  prompt_tokens: number
  completion_tokens: number
  shadow_triggered: boolean
  shadow_pair: ShadowPair | null
}

export type ControlPlaneEventType =
  | 'endpoint_updated'
  | 'route_updated'
  | 'request_logged'
  | 'shadow_pair'
  | 'load_test_progress'
  | 'load_test_completed'
  | 'deploy_updated'

export interface ControlPlaneEvent {
  event: ControlPlaneEventType | string
  data: Record<string, unknown>
  timestamp?: string
}
