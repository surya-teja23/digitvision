import { Cpu, RefreshCw } from "lucide-react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import type { ModelInfoResponse } from "@/types/prediction";

interface ModelInfoProps {
  modelInfo: ModelInfoResponse | null;
  isLoading: boolean;
  isAvailable: boolean;
  error: string | null;
  onRefresh: () => void;
}

export function ModelInfo({ modelInfo, isLoading, isAvailable, error, onRefresh }: ModelInfoProps) {
  const details = modelInfo
    ? [
        {
          label: "Architecture",
          value: modelInfo.model_name,
        },
        {
          label: "Experiment",
          value: modelInfo.experiment_name,
        },
        {
          label: "Inference device",
          value: modelInfo.device.toUpperCase(),
        },
        {
          label: "Input shape (C × H × W)",
          value: modelInfo.input_shape.join(" × "),
        },
        {
          label: "Output classes",
          value: modelInfo.num_classes.toString(),
        },
        {
          label: "Total parameters",
          value: modelInfo.total_parameters.toLocaleString("en-US"),
        },
      ]
    : [];

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between gap-4">
          <CardTitle className="flex items-center gap-2">
            <Cpu className="size-5" />
            Model information
          </CardTitle>

          <Button
            variant="ghost"
            size="icon"
            onClick={onRefresh}
            disabled={isLoading}
            aria-label="Refresh model information"
          >
            <RefreshCw className={isLoading ? "animate-spin" : ""} />
          </Button>
        </div>

        <CardDescription>Model architecture and inference environment.</CardDescription>
      </CardHeader>

      <CardContent className="space-y-4">
        <div className="flex items-center justify-between">
          <span className="text-sm font-medium">Backend status</span>

          <Badge variant={isLoading ? "secondary" : isAvailable ? "outline" : "destructive"}>
            {isLoading ? "Checking..." : isAvailable ? "Available" : "Unavailable"}
          </Badge>
        </div>

        {isLoading ? (
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {Array.from({ length: 6 }, (_, index) => (
              <div key={index} className="space-y-2">
                <Skeleton className="h-4 w-24" />
                <Skeleton className="h-5 w-32" />
              </div>
            ))}
          </div>
        ) : error ? (
          <Alert variant="destructive">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        ) : modelInfo ? (
          <dl className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {details.map(({ label, value }) => (
              <div key={label} className="rounded-lg bg-muted/50 p-3">
                <dt className="text-xs text-muted-foreground">{label}</dt>

                <dd className="mt-1 text-sm font-medium break-all">{value}</dd>
              </div>
            ))}
          </dl>
        ) : null}
      </CardContent>
    </Card>
  );
}
