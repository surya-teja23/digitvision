import axios from "axios";

import type {
  ApiErrorResponse,
  HealthResponse,
  ModelInfoResponse,
  PredictionResponse,
} from "@/types/prediction";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://localhost:8000",
  timeout: 120000,
});

function isRetryableColdStartError(error: unknown): boolean {
  if (!axios.isAxiosError(error)) return false;

  // Render can briefly return 502/503/504 or drop the connection during cold start
  const status = error.response?.status;
  if (status === 502 || status === 503 || status === 504) return true;

  // Network error (no response) that wasn't a manual abort
  return !error.response && error.code !== "ERR_CANCELED";
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new DOMException("Aborted", "AbortError"));
      },
      { once: true },
    );
  });
}

export function getApiErrorMessage(error: unknown): string {
  if (axios.isAxiosError<ApiErrorResponse>(error)) {
    const detail = error.response?.data?.detail;

    if (typeof detail === "string") {
      return detail;
    }

    if (Array.isArray(detail)) {
      return detail.map((item) => item.msg).join("; ");
    }

    if (error.code === "ECONNABORTED") {
      return "The request timed out. Please try again.";
    }

    if (!error.response) {
      return "Unable to connect to the DigitVision API.";
    }

    return error.message;
  }

  if (error instanceof Error) {
    return error.message;
  }

  return "An unexpected error occurred.";
}

export async function getHealth(signal?: AbortSignal, retries = 2): Promise<HealthResponse> {
  let lastError: unknown;

  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const response = await api.get<HealthResponse>("/health", { signal });
      return response.data;
    } catch (error: unknown) {
      lastError = error;

      if (signal?.aborted || !isRetryableColdStartError(error) || attempt === retries) {
        throw error;
      }

      await delay(3000 * (attempt + 1), signal);
    }
  }

  throw lastError;
}

export async function getModelInfo(signal?: AbortSignal): Promise<ModelInfoResponse> {
  const response = await api.get<ModelInfoResponse>("/api/v1/model", {
    signal,
  });

  return response.data;
}

export async function predictDigit(file: File, signal?: AbortSignal): Promise<PredictionResponse> {
  const formData = new FormData();

  formData.append("file", file);

  const response = await api.post<PredictionResponse>("/api/v1/predict", formData, { signal });

  return response.data;
}
