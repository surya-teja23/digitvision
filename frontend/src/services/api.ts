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

export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await api.get<HealthResponse>("/health", {
    signal,
  });

  return response.data;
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
