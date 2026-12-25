import { useState } from "react";
import { Loader2, Pencil, Upload } from "lucide-react";

import { DigitCanvas } from "@/components/DigitCanvas";
import { Header } from "@/components/Header";
import { ImageUpload } from "@/components/ImageUpload";
import { ModelInfo } from "@/components/ModelInfo";
import { PredictionResult } from "@/components/PredictionResult";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useModelInfo } from "@/hooks/useModelInfo";
import { usePrediction } from "@/hooks/usePrediction";

function App() {
  const [activeTab, setActiveTab] = useState("draw");

  const {
    prediction,
    isLoading: isPredicting,
    error: predictionError,
    predict,
    reset,
  } = usePrediction();

  const {
    modelInfo,
    isLoading: isModelLoading,
    isWaking,
    isAvailable,
    error: modelError,
    refresh,
  } = useModelInfo();

  return (
    <div className="flex min-h-screen flex-col bg-background">
      <Header />

      <main className="mx-auto w-full max-w-7xl flex-1 space-y-8 px-4 py-8 sm:px-6 lg:px-8">
        <section className="space-y-2">
          <h2 className="text-3xl font-bold tracking-tight">Handwritten digit recognition</h2>

          <p className="max-w-2xl text-muted-foreground">
            Draw or upload a handwritten digit and let our convolutional neural network recognize it
            in real time.
          </p>

          {isModelLoading && isWaking && (
            <div className="inline-flex items-center gap-2 rounded-md border bg-muted/50 px-3 py-2 text-sm text-muted-foreground">
              <Loader2 className="size-4 animate-spin" />
              <span>
                Waking up the prediction server — free-tier cold starts typically take about a
                minute.
              </span>
            </div>
          )}
        </section>

        <section className="grid items-start gap-6 lg:grid-cols-2">
          <Tabs
            value={activeTab}
            onValueChange={(value) => {
              if (value === "draw" || value === "upload") {
                setActiveTab(value);
                reset();
              }
            }}
            className="w-full"
          >
            <TabsList className="grid w-full grid-cols-2">
              <TabsTrigger value="draw" disabled={isPredicting}>
                <Pencil className="size-4" />
                Draw
              </TabsTrigger>

              <TabsTrigger value="upload" disabled={isPredicting}>
                <Upload className="size-4" />
                Upload
              </TabsTrigger>
            </TabsList>

            <TabsContent value="draw">
              <DigitCanvas onPredict={predict} onReset={reset} isLoading={isPredicting} />
            </TabsContent>

            <TabsContent value="upload">
              <ImageUpload onPredict={predict} onReset={reset} isLoading={isPredicting} />
            </TabsContent>
          </Tabs>

          <PredictionResult
            prediction={prediction}
            isLoading={isPredicting}
            error={predictionError}
          />
        </section>

        <ModelInfo
          modelInfo={modelInfo}
          isLoading={isModelLoading}
          isAvailable={isAvailable}
          error={modelError}
          onRefresh={refresh}
        />
      </main>

      <footer className="border-t">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-2 px-4 py-5 text-xs text-muted-foreground sm:flex-row sm:px-6 lg:px-8">
          <p>DigitVision — Handwritten Digit Recognition</p>

          <p>Built with PyTorch, FastAPI and React.</p>
        </div>
      </footer>
    </div>
  );
}

export default App;
