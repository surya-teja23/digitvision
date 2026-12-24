import { useEffect, useMemo, useRef, useState } from "react";
import type { DragEvent } from "react";
import { ImagePlus, Loader2, ScanLine, Trash2, Upload } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

const MAX_FILE_SIZE = 5 * 1024 * 1024;

const ALLOWED_IMAGE_TYPES = ["image/png", "image/jpeg", "image/webp"];

interface ImageUploadProps {
  onPredict: (file: File) => Promise<void>;
  onReset: () => void;
  isLoading: boolean;
}

export function ImageUpload({ onPredict, onReset, isLoading }: ImageUploadProps) {
  const inputRef = useRef<HTMLInputElement>(null);

  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const previewUrl = useMemo(() => {
    if (!file) return null;
    return URL.createObjectURL(file);
  }, [file]);

  useEffect(() => {
    if (!previewUrl) return;

    return () => {
      URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function handleFile(selectedFile: File) {
    setError(null);

    if (!ALLOWED_IMAGE_TYPES.includes(selectedFile.type)) {
      setError("Please select a PNG, JPEG or WEBP image.");
      return;
    }

    if (selectedFile.size === 0) {
      setError("The selected file is empty.");
      return;
    }

    if (selectedFile.size > MAX_FILE_SIZE) {
      setError("Image size must not exceed 5 MiB.");
      return;
    }

    setFile(selectedFile);
    onReset();
  }

  function handleDragOver(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();

    if (!isLoading) {
      setIsDragging(true);
    }
  }

  function handleDragLeave(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);

    if (isLoading) return;

    if (event.dataTransfer.files.length !== 1) {
      setError("Please upload one image at a time.");
      return;
    }

    const selectedFile = event.dataTransfer.files[0];

    if (selectedFile) {
      handleFile(selectedFile);
    }
  }

  function handleRemove() {
    setFile(null);
    setError(null);

    if (inputRef.current) {
      inputRef.current.value = "";
    }

    onReset();
  }

  async function handlePredict() {
    if (!file) return;

    await onPredict(file);
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Upload a digit</CardTitle>
        <CardDescription>Upload an image containing a single handwritten digit.</CardDescription>
      </CardHeader>

      <CardContent className="space-y-6">
        <input
          ref={inputRef}
          type="file"
          accept={ALLOWED_IMAGE_TYPES.join(",")}
          aria-label="Upload digit image"
          className="hidden"
          disabled={isLoading}
          onChange={(event) => {
            const selectedFile = event.target.files?.[0];

            if (selectedFile) {
              handleFile(selectedFile);
            }

            event.target.value = "";
          }}
        />

        <div
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          className={`flex min-h-72 flex-col items-center justify-center gap-4 rounded-lg border-2 border-dashed p-6 transition-colors ${
            isDragging ? "border-primary bg-primary/5" : "border-border bg-muted/30"
          }`}
        >
          {file && previewUrl ? (
            <>
              <img
                src={previewUrl}
                alt="Selected handwritten digit"
                className="max-h-64 max-w-full rounded-md object-contain"
                onError={() => {
                  setError("Unable to display the selected image.");
                }}
              />

              <div className="w-full text-center">
                <p className="truncate text-sm font-medium">{file.name}</p>

                <p className="text-xs text-muted-foreground">{(file.size / 1024).toFixed(1)} KiB</p>
              </div>
            </>
          ) : (
            <>
              <ImagePlus className="size-12 text-muted-foreground" />

              <div className="space-y-1 text-center">
                <p className="text-sm font-medium">Drag and drop your image here</p>

                <p className="text-xs text-muted-foreground">PNG, JPEG or WEBP · Maximum 5 MiB</p>
              </div>
            </>
          )}

          <Button variant="outline" disabled={isLoading} onClick={() => inputRef.current?.click()}>
            <Upload />
            {file ? "Replace image" : "Choose image"}
          </Button>
        </div>

        {error && (
          <p role="alert" className="text-sm text-destructive">
            {error}
          </p>
        )}

        {file && (
          <Button variant="outline" className="w-full" onClick={handleRemove} disabled={isLoading}>
            <Trash2 />
            Remove image
          </Button>
        )}

        <Button className="w-full" onClick={handlePredict} disabled={!file || isLoading || !!error}>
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
