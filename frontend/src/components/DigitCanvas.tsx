import { useState } from "react";
import { Loader2, ScanLine, Trash2, Undo2 } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Slider } from "@/components/ui/slider";
import { useCanvas } from "@/hooks/useCanvas";

interface DigitCanvasProps {
  onPredict: (file: File) => Promise<void>;
  onReset: () => void;
  isLoading: boolean;
}

export function DigitCanvas({ onPredict, onReset, isLoading }: DigitCanvasProps) {
  const [brushSize, setBrushSize] = useState(18);
  const [exportError, setExportError] = useState<string | null>(null);

  const {
    canvasRef,
    size,
    isDrawing,
    hasDrawing,
    canUndo,
    startDrawing,
    draw,
    stopDrawing,
    clear,
    undo,
    exportImage,
  } = useCanvas({ brushSize });

  async function handlePredict() {
    setExportError(null);

    try {
      const file = await exportImage();

      if (file) {
        await onPredict(file);
      }
    } catch {
      setExportError("Unable to export the drawing. Please try again.");
    }
  }

  function handleClear() {
    clear();
    setExportError(null);
    onReset();
  }

  function handleUndo() {
    undo();
    setExportError(null);
    onReset();
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Draw a digit</CardTitle>
        <CardDescription>Draw a single handwritten digit from 0 to 9.</CardDescription>
      </CardHeader>

      <CardContent className="space-y-6">
        <div className="mx-auto w-full max-w-80">
          <canvas
            ref={canvasRef}
            width={size}
            height={size}
            onPointerDown={(event) => {
              if (isLoading) return;

              startDrawing(event);
              onReset();
            }}
            onPointerMove={draw}
            onPointerUp={stopDrawing}
            onPointerCancel={stopDrawing}
            onLostPointerCapture={stopDrawing}
            aria-label="Handwritten digit drawing canvas"
            className="aspect-square w-full cursor-crosshair touch-none rounded-lg bg-black"
          />
        </div>

        <div className="space-y-3">
          <div className="flex items-center justify-between text-sm">
            <span className="font-medium">Brush size</span>
            <span className="text-muted-foreground">{brushSize} px</span>
          </div>

          <Slider
            aria-label="Brush size"
            value={[brushSize]}
            min={8}
            max={32}
            step={2}
            disabled={isLoading || isDrawing}
            onValueChange={(value) => {
              const nextValue = Array.isArray(value) ? value[0] : value;

              if (typeof nextValue === "number") {
                setBrushSize(nextValue);
              }
            }}
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <Button
            variant="outline"
            onClick={handleUndo}
            disabled={!canUndo || isLoading || isDrawing}
          >
            <Undo2 />
            Undo
          </Button>

          <Button
            variant="outline"
            onClick={handleClear}
            disabled={!hasDrawing || isLoading || isDrawing}
          >
            <Trash2 />
            Clear
          </Button>
        </div>

        {exportError && (
          <p role="alert" className="text-sm text-destructive">
            {exportError}
          </p>
        )}

        <Button
          className="w-full"
          onClick={handlePredict}
          disabled={!hasDrawing || isLoading || isDrawing}
        >
          {isLoading ? (
            <>
              <Loader2 className="animate-spin" />
              Predicting...
            </>
          ) : (
            <>
              <ScanLine />
              Predict digit
            </>
          )}
        </Button>
      </CardContent>
    </Card>
  );
}
