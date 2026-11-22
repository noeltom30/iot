export type Side = 'left' | 'right';
export type Point = [number | null, number | null];
export type Metric = { model: string; mae: number; rmse: number; participant_balanced_mae: number; fold_mae_std: number; samples: number; participants: number };
export type Overview = {
  metrics: Metric[]; fold_metrics: (Metric & { fold: number })[];
  side_metrics: (Metric & { arm_side: Side })[];
  experiments: (Metric & { experiment: string; common_samples: number })[];
  importance: { feature: string; mean: number; std: number }[];
  recordings: { video_id: number; participant_id: number; timepoint: string }[];
  audit: { eligible_arm_samples: number; eligible_recordings: number; eligible_participants: number; coordinate_files: number; quality_exclusions: Record<string, number> };
  final_model: string; artifact_count: number; outer_folds: number; inner_folds: number;
  versions: Record<string, string>; config_sha256: string; features: string[];
  evaluation_available: boolean;
};
export type Prediction = {
  arm_side: Side; predicted_score: number | null; clinician_score: number | null;
  original_coverage: number; processed_coverage: number; eligible: boolean;
  quality_reason: string; tracking_confidence_percent: number; n_frames: number;
  duration_seconds: number; valid_speed_pairs: number; scale_pixels: number | null;
};
export type Sample = { seconds: number; elbow_angle_degrees: number | null; wrist_speed: number | null; wrist_x: number | null; wrist_y: number | null; original_valid: number };
export type Analysis = {
  source: string; held_out: boolean; video_id: number | null; model: string; confidence_cutoff: number;
  participant_id: number | null; timepoint: string | null; features: Record<Side, Record<string, number | null>>;
  predictions: Prediction[]; fps: number; skeleton: Record<Side, Point[][]>; series: Record<Side, Sample[]>;
};
export const modelNames: Record<string, string> = { dummy: 'Mean-score baseline', ridge: 'Ridge regression', random_forest: 'Random Forest' };
export const formatScore = (n: number | null | undefined, digits = 2) => n == null ? 'Unavailable' : n.toFixed(digits);
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || `Request failed (${response.status})`);
  return value as T;
}
