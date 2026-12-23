export interface HealthStatus {
  status: 'healthy' | 'degraded';
  model_loaded: boolean;
  model_name: string;
  model_type: string;
  device: string;
  task_prefix: string;
  max_input_chars: number;
  max_new_tokens?: number;
  inference_mode?: 'local' | 'remote';
  architecture?: 'seq2seq' | 'causal_lm' | string;
  use_lexicon_postprocess?: boolean;
  remote_model_url?: string | null;
  load_error?: string | null;
}

export interface SafetyCheckItem {
  name: string;
  status: 'passed' | 'warning' | 'info' | 'error';
  message: string;
  details: string;
  original_found: string[];
  simplified_found: string[];
}

export interface SafetyCheckResult {
  overall_status: string;
  has_warnings: boolean;
  copy_similarity?: number;
  is_exact_copy?: boolean;
  checks: SafetyCheckItem[];
  disclaimer: string;
}

export interface SimplifyResponse {
  original_text: string;
  simplified_text: string;
  original_word_count: int;
  simplified_word_count: int;
  original_flesch_reading_ease: number;
  simplified_flesch_reading_ease: number;
  original_fk_grade: number;
  simplified_fk_grade: number;
  readability_delta: number;
  fk_grade_delta: number;
  reading_ease_status: 'improved' | 'worsened' | 'unchanged';
  grade_level_status: 'improved' | 'worsened' | 'unchanged';
  reading_ease_label: string;
  grade_level_label: string;
  is_improved: boolean;
  is_short_text: boolean;
  human_ref_fre?: number;
  human_ref_fk_grade?: number;
  fre_distance_from_ref?: number;
  fk_distance_from_ref?: number;
  readability_note: string;
  safety_checks: SafetyCheckResult;
  model_name: string;
  model_type: string;
  inference_mode?: 'local' | 'remote';
  architecture?: string;
  use_lexicon_postprocess?: boolean;
}

export type int = number;

export interface SimplifyRequest {
  text: string;
}
