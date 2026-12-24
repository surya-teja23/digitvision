import { useCallback, useEffect, useRef, useState } from "react";

import { getApiErrorMessage, predictDigit } from "@/services/api";
import type { PredictionResponse } from "@/types/prediction";

export function usePrediction() {
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const controllerRef = useRef<AbortController | null>(null);

  const predict = useCallback(async (file: File): Promise<void> => {
    controllerRef.current?.abort();

    const controller = new AbortController();
    controllerRef.current = controller;

    setIsLoading(true);
    setError(null);
    setPrediction(null);

    try {
      const result = await predictDigit(file, controller.signal);

      if (!controller.signal.aborted) {
        setPrediction(result);
      }
    } catch (error: unknown) {
      if (!controller.signal.aborted) {
        setError(getApiErrorMessage(error));
      }
    } finally {
      if (controllerRef.current === controller) {
        controllerRef.current = null;
        setIsLoading(false);
      }
    }
  }, []);

  const cancel = useCallback(() => {
    controllerRef.current?.abort();
    controllerRef.current = null;

    setIsLoading(false);
  }, []);

  const reset = useCallback(() => {
    cancel();

    setPrediction(null);
    setError(null);
  }, [cancel]);

  useEffect(() => {
    return () => {
      controllerRef.current?.abort();
      controllerRef.current = null;
    };
  }, []);

  return {
    prediction,
    isLoading,
    error,
    predict,
    cancel,
    reset,
  };
}
