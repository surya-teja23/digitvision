import { useCallback, useEffect, useRef, useState } from "react";
import type { PointerEvent } from "react";

interface CanvasOptions {
  size?: number;
  brushSize?: number;
  brushColor?: string;
  backgroundColor?: string;
}

export function useCanvas({
  size = 280,
  brushSize = 18,
  brushColor = "#ffffff",
  backgroundColor = "#000000",
}: CanvasOptions = {}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const activePointerRef = useRef<number | null>(null);
  const historyRef = useRef<ImageData[]>([]);

  const [isDrawing, setIsDrawing] = useState(false);
  const [hasDrawing, setHasDrawing] = useState(false);
  const [canUndo, setCanUndo] = useState(false);

  const getContext = useCallback(() => {
    return canvasRef.current?.getContext("2d") ?? null;
  }, []);

  const clear = useCallback(() => {
    const canvas = canvasRef.current;
    const context = getContext();

    if (!canvas || !context) return;

    context.fillStyle = backgroundColor;
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.beginPath();

    historyRef.current = [];
    activePointerRef.current = null;

    setIsDrawing(false);
    setHasDrawing(false);
    setCanUndo(false);
  }, [backgroundColor, getContext]);

  useEffect(() => {
    clear();
  }, [clear, size]);

  const getCoordinates = (event: PointerEvent<HTMLCanvasElement>) => {
    const canvas = event.currentTarget;
    const rect = canvas.getBoundingClientRect();

    return {
      x: (event.clientX - rect.left) * (canvas.width / rect.width),
      y: (event.clientY - rect.top) * (canvas.height / rect.height),
    };
  };

  const startDrawing = (event: PointerEvent<HTMLCanvasElement>) => {
    if (event.button !== 0 || activePointerRef.current !== null) {
      return;
    }

    const canvas = canvasRef.current;
    const context = getContext();

    if (!canvas || !context) return;

    event.preventDefault();

    historyRef.current.push(context.getImageData(0, 0, canvas.width, canvas.height));

    activePointerRef.current = event.pointerId;
    canvas.setPointerCapture(event.pointerId);

    const { x, y } = getCoordinates(event);

    context.strokeStyle = brushColor;
    context.fillStyle = brushColor;
    context.lineWidth = brushSize;
    context.lineCap = "round";
    context.lineJoin = "round";

    // Draw a dot so that a single click also produces a mark.
    context.beginPath();
    context.arc(x, y, brushSize / 2, 0, Math.PI * 2);
    context.fill();

    context.beginPath();
    context.moveTo(x, y);

    setIsDrawing(true);
    setHasDrawing(true);
    setCanUndo(true);
  };

  const draw = (event: PointerEvent<HTMLCanvasElement>) => {
    if (activePointerRef.current !== event.pointerId) return;

    const context = getContext();

    if (!context) return;

    const { x, y } = getCoordinates(event);

    context.lineTo(x, y);
    context.stroke();

    context.beginPath();
    context.moveTo(x, y);
  };

  const stopDrawing = (event: PointerEvent<HTMLCanvasElement>) => {
    if (activePointerRef.current !== event.pointerId) return;

    activePointerRef.current = null;

    const canvas = event.currentTarget;

    if (canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }

    getContext()?.beginPath();

    setIsDrawing(false);
  };

  const undo = useCallback(() => {
    if (activePointerRef.current !== null) return;

    const context = getContext();

    if (!context) return;

    const previousImage = historyRef.current.pop();

    if (!previousImage) return;

    context.putImageData(previousImage, 0, 0);
    context.beginPath();

    const hasHistory = historyRef.current.length > 0;

    setCanUndo(hasHistory);
    setHasDrawing(hasHistory);
  }, [getContext]);

  const exportImage = useCallback(async (): Promise<File | null> => {
    const canvas = canvasRef.current;

    if (!canvas || !hasDrawing) return null;

    return new Promise((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (!blob) {
          reject(new Error("Failed to export canvas image."));
          return;
        }

        resolve(
          new File([blob], "digit.png", {
            type: "image/png",
          }),
        );
      }, "image/png");
    });
  }, [hasDrawing]);

  return {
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
  };
}
