import { ScanLine } from "lucide-react";

import { ThemeToggle } from "@/components/ThemeToggle";

export function Header() {
  return (
    <header className="border-b bg-background">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3">
          <div className="flex size-10 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <ScanLine className="size-6" />
          </div>

          <div>
            <h1 className="text-lg font-bold tracking-tight">DigitVision</h1>

            <p className="text-xs text-muted-foreground">Handwritten digit recognition</p>
          </div>
        </div>

        <ThemeToggle />
      </div>
    </header>
  );
}
