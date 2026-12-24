import { CircleAlert, ScanLine } from "lucide-react";

import { ProbabilityChart } from "@/components/ProbabilityChart";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
import type { PredictionResponse } from "@/types/prediction";

interface PredictionResultProps {
  prediction: PredictionResponse | null;
  isLoading: boolean;
  error: string | null;
}

export function PredictionResult({ prediction, isLoading, error }: PredictionResultProps) {
  return (
    <Card>
      <CardHeader>
        <CardTitle>Prediction result</CardTitle>
        <CardDescription>Model prediction and class probability distribution.</CardDescription>
      </CardHeader>

      <CardContent>
        {isLoading ? (
          <div role="status" aria-label="Generating prediction" className="space-y-6">
            <div className="flex flex-col items-center gap-3">
              <Skeleton className="size-28 rounded-xl" />
              <Skeleton className="h-6 w-36" />
            </div>

            <Separator />

            <Skeleton className="h-5 w-36" />

            <div className="space-y-3">
              {Array.from({ length: 10 }, (_, index) => (
                <div key={index} className="flex items-center gap-3">
                  <Skeleton className="size-5" />
                  <Skeleton className="h-2 flex-1" />
                  <Skeleton className="h-4 w-16" />
                </div>
              ))}
            </div>
          </div>
        ) : error ? (
          <Alert variant="destructive">
            <CircleAlert />
            <AlertTitle>Prediction failed</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        ) : prediction ? (
          <div className="space-y-6" aria-live="polite">
            <div className="flex flex-col items-center gap-3">
              <p className="text-sm text-muted-foreground">Predicted digit</p>

              <div className="flex size-28 items-center justify-center rounded-xl bg-muted">
                <span className="text-7xl font-bold tabular-nums">{prediction.digit}</span>
              </div>

              <Badge variant="secondary">
                {(prediction.confidence * 100).toFixed(2)}% confidence
              </Badge>
            </div>

            <Separator />

            <ProbabilityChart
              probabilities={prediction.probabilities}
              predictedDigit={prediction.digit}
            />

            <p className="text-center text-xs text-muted-foreground">
              Confidence represents the model's estimated probability for the predicted digit, not a
              guarantee of correctness.
            </p>
          </div>
        ) : (
          <div className="flex min-h-96 flex-col items-center justify-center gap-4 text-center">
            <div className="rounded-full bg-muted p-4">
              <ScanLine className="size-8 text-muted-foreground" />
            </div>

            <div className="space-y-1">
              <p className="font-medium">No prediction yet</p>

              <p className="max-w-64 text-sm text-muted-foreground">
                Draw or upload a handwritten digit to see the model's prediction here.
              </p>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
