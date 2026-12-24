export type Digit = 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9;

export type DigitProbabilities = Record<`${Digit}`, number>;

export interface HealthResponse {
  status: "ok" | "unavailable";
  model_loaded: boolean;
}

export interface ModelInfoResponse {
  model_name: string;
  experiment_name: string;
  device: string;
  input_shape: [number, number, number];
  num_classes: number;
  class_labels: Digit[];
  total_parameters: number;
}

export interface PredictionResponse {
  digit: Digit;
  confidence: number;
  probabilities: DigitProbabilities;
}

export interface ValidationErrorDetail {
  loc: (string | number)[];
  msg: string;
  type: string;
}

export interface ApiErrorResponse {
  detail: string | ValidationErrorDetail[];
}
