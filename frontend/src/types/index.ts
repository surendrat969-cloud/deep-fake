export interface HealthResponse {
  status: 'ok';
  service: string;
  version: string;
  environment: string;
  timestamp: string;
}

export interface ReadinessCheckItem {
  status: 'ok' | 'unavailable' | 'not_configured';
  detail: string;
}

export interface ReadinessResponse {
  status: 'ready' | 'degraded';
  checks: Record<string, ReadinessCheckItem>;
  timestamp: string;
}

export interface ComputeDeviceInfo {
  pytorch_installed: boolean;
  cuda_available: boolean;
  active_device: string;
  device_name: string | null;
  note: string;
}

export interface SystemInfoResponse {
  app_name: string;
  version: string;
  environment: string;
  database_backend: string;
  active_image_model: string;
  active_video_frame_model: string;
  compute: ComputeDeviceInfo;
  trained_weights_found: string[];
  implemented_phase: string;
}

export interface User {
  id: number;
  full_name: string;
  email: string;
  organization: string | null;
  bio: string | null;
  role: 'user' | 'admin' | string;
  is_active: boolean;
  is_verified: boolean;
  retention_days?: number | null;
  last_login_at: string | null;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in_minutes: number;
  user: User;
}

export interface ModelInfo {
  id: number;
  name: string;
  architecture: string;
  version: string;
  description: string | null;
  weights_path: string | null;
  dataset_name: string | null;
  training_status: 'not_trained' | 'training' | 'trained' | 'archived' | string;
  is_active: boolean;
  supports_gradcam: boolean;
  supports_shap: boolean;
  supports_attention: boolean;
  metrics_json: Record<string, unknown> | null;
  trained_at: string | null;
  created_at: string;
}

export interface GradCamExplanation {
  id: number;
  method: string;
  target_layer: string;
  heatmap_url: string;
  overlay_url: string;
  caveat_note: string;
  created_at: string;
}

export interface ShapContribution {
  region: string;
  row: number;
  col: number;
  contribution: number;
  direction: 'toward_fake' | 'toward_real' | string;
}

export interface ShapExplanation {
  id: number;
  method: string;
  plot_url: string | null;
  feature_contributions: ShapContribution[] | null;
  base_value: number | null;
  caveat_note: string;
  created_at: string;
}

export interface FrameAnalysis {
  id: number;
  frame_index: number;
  timestamp_ms: number;
  frame_url: string;
  faces_detected: number;
  prediction_label: string | null;
  confidence_score: number | null;
  fake_probability: number | null;
  is_suspicious: boolean;
  gradcam_url: string | null;
}

export interface ReportItem {
  id: number;
  detection_id: number;
  report_filename: string;
  file_size_bytes: number;
  download_url: string;
  generated_at: string;
}

export interface ExifMetadata {
  status: 'available' | 'unavailable_or_stripped' | string;
  format: string;
  color_mode: string;
  width: number;
  height: number;
  file_size_bytes: number;
  camera_make: string | null;
  camera_model: string | null;
  software: string | null;
  editing_software_detected: boolean;
  editing_software_match: string | null;
  datetime_original: string | null;
  datetime_modified: string | null;
  datetime_digitized: string | null;
  orientation: string | null;
  color_space: string | null;
  dpi: string | null;
  gps_tag_present: boolean;
  info_text_keys: string[];
  exif_fields_found: number;
  missing_fields: string[];
  raw_summary: Record<string, string>;
  disclaimer: string;
}

export interface ForensicElaInfo {
  ela_filename: string;
  jpeg_quality_reference: number;
  ela_mean: number;
  ela_std: number;
  ela_max: number;
}

export interface ForensicMetrics {
  sharpness_laplacian_var: number;
  noise_residual_mad: number;
  edge_density: number;
  faces_detected: number;
  face_boxes: { index: number; x: number; y: number; w: number; h: number }[];
  face_boxes_filename: string | null;
  face_bg_sharpness_ratio: number | null;
  ela: ForensicElaInfo;
  observations: string[];
  disclaimer: string;
}

export interface ImageForensicsResponse {
  image_id: number;
  original_filename: string;
  mime_type: string;
  file_size_bytes: number;
  sha256_hash: string;
  width: number | null;
  height: number | null;
  faces_detected: number;
  exif_metadata: ExifMetadata;
  forensic_metrics: ForensicMetrics;
  ela_url: string | null;
  face_boxes_url: string | null;
}

export interface AudioFeatures {
  duration_seconds: number;
  original_sample_rate: number;
  analysis_sample_rate: number;
  channels: number;
  peak_amplitude: number;
  rms_energy_mean: number;
  dynamic_range_db: number;
  silence_ratio: number;
  zero_crossing_rate_mean: number;
  spectral_centroid_hz_mean: number;
  spectral_rolloff_hz_mean: number;
  spectral_bandwidth_hz_mean: number;
  spectral_flatness_mean: number;
  mfcc_means: number[];
  mfcc_stds: number[];
  observations: string[];
  disclaimer: string;
}

export interface AudioSegmentResult {
  segment_index: number;
  start_seconds: number;
  end_seconds: number;
  fake_probability: number;
  real_probability: number;
  prediction_label: 'real' | 'fake';
  is_suspicious: boolean;
}

export interface DetectionResult {
  id: number;
  media_type: 'image' | 'video' | 'audio';
  image_id: number | null;
  video_id: number | null;
  audio_id?: number | null;
  original_filename: string | null;
  media_url: string | null;
  model_name: string;
  model_version: string;
  status: 'pending' | 'processing' | 'completed' | 'failed' | 'model_not_trained' | string;
  progress_percent: number;
  prediction_label: 'real' | 'fake' | null;
  verdict_text: string | null;
  confidence_score: number | null;
  fake_probability: number | null;
  real_probability: number | null;
  faces_detected: number | null;
  frames_extracted: number;
  frames_analyzed: number;
  suspicious_frames_count: number;
  sample_interval_seconds: number | null;
  summary: string | null;
  limitations_note: string | null;
  error_message: string | null;
  inference_device: string | null;
  inference_time_ms: number | null;
  analyzed_at: string | null;
  created_at: string;
  gradcam_explanations: GradCamExplanation[];
  shap_explanations: ShapExplanation[];
  frames: FrameAnalysis[];
  reports: ReportItem[];
  exif_metadata?: ExifMetadata | null;
  forensic_metrics?: ForensicMetrics | null;
  ela_url?: string | null;
  face_boxes_url?: string | null;
  audio_features?: AudioFeatures | null;
  waveform_url?: string | null;
  spectrogram_url?: string | null;
  duration_seconds?: number | null;
  sample_rate?: number | null;
  channels?: number | null;
  segment_results?: AudioSegmentResult[] | null;
}

export interface DetectionListResponse {
  items: DetectionResult[];
  total: number;
  page: number;
  page_size: number;
}

export interface PublicStats {
  total_registered_users: number;
  total_analyses_completed: number;
  total_images_uploaded: number;
  total_videos_uploaded: number;
  total_audio_uploaded?: number;
  models_registered: number;
  models_trained: number;
}

export interface MonthlyTrendPoint {
  month: string;
  total: number;
  authentic: number;
  manipulated: number;
  other: number;
}

export interface RecentActivityItem {
  id: number;
  media_type: string;
  original_filename: string;
  status: string;
  prediction_label: string | null;
  verdict_text: string | null;
  confidence_score: number | null;
  created_at: string;
}

export interface UserDashboardStats {
  total_analyses: number;
  image_analyses: number;
  video_analyses: number;
  audio_analyses?: number;
  authentic_predictions: number;
  manipulated_predictions: number;
  pending_or_untrained: number;
  total_reports: number;
  monthly_trends: MonthlyTrendPoint[];
  recent_activity: RecentActivityItem[];
}

export interface ModelComparisonItem {
  model_name: string;
  architecture: string;
  version: string;
  status: 'completed' | 'model_not_trained' | 'failed' | string;
  prediction_label: 'real' | 'fake' | null;
  verdict_text: string;
  confidence_score: number | null;
  real_probability: number | null;
  fake_probability: number | null;
  inference_time_ms: number | null;
  inference_device: string | null;
}

export interface ModelComparisonResponse {
  image_id: number;
  original_filename: string;
  models_completed: number;
  agreement: 'unanimous' | 'disagreement' | 'single_or_none' | string;
  results: ModelComparisonItem[];
}

export interface AssistantReply {
  question: string;
  answer: string;
  answer_type: string;
  model_findings: Record<string, unknown>;
  disclaimer: string;
}

export interface AdminAnalytics {
  total_users: number;
  active_users: number;
  total_image_analyses: number;
  total_video_analyses: number;
  authentic_count: number;
  manipulated_count: number;
  untrained_or_pending_count: number;
  processing_failures: number;
  total_reports: number;
  model_breakdown: { model: string; count: number }[];
  monthly_trends: { month: string; total: number; authentic: number; manipulated: number; failed: number }[];
  daily_trends?: { day: string; total: number; authentic: number; manipulated: number; failed: number }[];
  recent_analyses?: {
    id: number;
    owner_email: string;
    media_type: string;
    model_name: string;
    status: string;
    prediction_label: string | null;
    confidence_score: number | null;
    created_at: string | null;
  }[];
  recent_failures: { id: number; media_type: string; model_name: string; error_message: string | null; created_at: string | null }[];
}

export interface AuditLogItem {
  id: number;
  actor_email: string | null;
  action: string;
  resource_type: string | null;
  resource_id: string | null;
  status: string;
  ip_address: string | null;
  details_json: Record<string, unknown> | null;
  created_at: string;
}
