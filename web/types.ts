export type Side = 'left' | 'right';
export type Point = [number | null, number | null];
export type Metric = { model: string; mae: number; rmse: number; participant_balanced_mae: number; fold_mae_std?: number; r2?: number | null; cv_mae?: number; selected_by_cv?: boolean; samples: number; participants: number };
export type StudyMetric = Metric & { split: string; validation: string; cv_mae: number; selected_by_cv: boolean };
export type Study = {
  name: string; primary_split: string; primary_validation: string; selected_model: string;
  selected_parameters: Record<string, unknown>; comparison: StudyMetric[]; selected_models: StudyMetric[];
  splits: { split: string; train_participants: number; test_participants: number; train_arms: number; test_arms: number }[];
  explanations: { split: string; validation: string; model: string; shap_top_features: string; lime_top_features: string; lime_mean_local_r2: number | null; explained_samples: number; all_test_samples_explained: boolean }[];
  shap_importance: { feature: string; mean_absolute_shap: number }[];
  lime_importance: { feature: string; mean_absolute_local_weight: number }[];
  reports: Record<string, string>;
};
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
  study?: Study;
  demo?: { available: boolean; model: string; recordings: Overview['recordings'] };
};
export type Prediction = {
  arm_side: Side; predicted_score: number | null; clinician_score: number | null;
  original_coverage: number; processed_coverage: number; eligible: boolean;
  quality_reason: string; tracking_confidence_percent: number; n_frames: number;
  prediction_unavailable_reason?: string;
  duration_seconds: number; valid_speed_pairs: number; scale_pixels: number | null;
};
export type Sample = { seconds: number; elbow_angle_degrees: number | null; wrist_speed: number | null; wrist_x: number | null; wrist_y: number | null; original_valid: number };
export type Analysis = {
  evaluation_status?: 'held_out_participant' | 'known_training_participant' | 'unverified_upload';
  prediction_notice?: string;
  source: string; held_out: boolean; video_id: number | null; model: string; confidence_cutoff: number;
  participant_id: number | null; timepoint: string | null; features: Record<Side, Record<string, number | null>>;
  predictions: Prediction[]; fps: number; skeleton: Record<Side, Point[][]>; series: Record<Side, Sample[]>;
};
export const modelNames: Record<string, string> = {
  dummy: 'Mean-score baseline', mean_baseline: 'Mean-score baseline', median_baseline: 'Median-score baseline',
  ridge: 'Ridge regression', elastic_net: 'Elastic Net', svr: 'Support Vector Regression', knn: 'K-nearest neighbors',
  decision_tree: 'Decision Tree', random_forest: 'Random Forest', extra_trees: 'Extra Trees', gradient_boosting: 'Gradient Boosting',
};
export const formatScore = (n: number | null | undefined, digits = 2) => n == null ? 'Unavailable' : n.toFixed(digits);
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (init?.signal?.aborted || (error instanceof Error && error.name === 'AbortError')) throw error;
    throw new Error('Could not reach the local analysis service on this computer. Restart bun run dev, then retry. This request does not download data from the internet.');
  }
  let value;
  try {
    value = await response.json();
  } catch {
    throw new Error(`The local analysis service returned an unreadable response (HTTP ${response.status}). Check the terminal running bun run dev.`);
  }
  if (!response.ok) throw new Error(value.error || `Request failed (${response.status})`);
  return value as T;
}
