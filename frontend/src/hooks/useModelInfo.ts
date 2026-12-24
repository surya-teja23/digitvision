import { useCallback, useEffect, useState } from "react";

import { getApiErrorMessage, getHealth, getModelInfo } from "@/services/api";
import type { HealthResponse, ModelInfoResponse } from "@/types/prediction";

interface ModelInfoState {
  health: HealthResponse | null;
  modelInfo: ModelInfoResponse | null;
  isLoading: boolean;
  error: string | null;
}

const INITIAL_STATE: ModelInfoState = {
  health: null,
  modelInfo: null,
  isLoading: true,
  error: null,
};

async function fetchModelInfo(signal: AbortSignal): Promise<ModelInfoState> {
  const health = await getHealth(signal);

  if (health.status !== "ok" || !health.model_loaded) {
    return {
      health,
      modelInfo: null,
      isLoading: false,
      error: "The prediction model is unavailable.",
    };
  }

  const modelInfo = await getModelInfo(signal);

  return {
    health,
    modelInfo,
    isLoading: false,
    error: null,
  };
}

export function useModelInfo() {
  const [state, setState] = useState<ModelInfoState>(INITIAL_STATE);
  const [requestId, setRequestId] = useState(0);

  const refresh = useCallback(() => {
    setState(INITIAL_STATE);
    setRequestId((previous) => previous + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();

    fetchModelInfo(controller.signal)
      .then((result) => {
        if (!controller.signal.aborted) {
          setState(result);
        }
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setState({
            health: null,
            modelInfo: null,
            isLoading: false,
            error: getApiErrorMessage(error),
          });
        }
      });

    return () => {
      controller.abort();
    };
  }, [requestId]);

  const isAvailable = state.health?.status === "ok" && state.health.model_loaded;

  return {
    ...state,
    isAvailable,
    refresh,
  };
}
