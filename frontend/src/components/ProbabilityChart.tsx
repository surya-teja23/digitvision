import { Progress } from "@/components/ui/progress";
import type { Digit, DigitProbabilities } from "@/types/prediction";

interface ProbabilityChartProps {
  probabilities: DigitProbabilities;
  predictedDigit: Digit;
}

const DIGITS: Digit[] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

export function ProbabilityChart({ probabilities, predictedDigit }: ProbabilityChartProps) {
  return (
    <div className="space-y-4">
      <h3 className="text-sm font-semibold">Class probabilities</h3>

      <div className="space-y-3">
        {DIGITS.map((digit) => {
          const probability = probabilities[`${digit}`] * 100;
          const isPredicted = digit === predictedDigit;

          return (
            <div key={digit} className="flex items-center gap-3">
              <span
                className={`w-5 text-center text-sm tabular-nums ${
                  isPredicted ? "font-bold text-primary" : "text-muted-foreground"
                }`}
              >
                {digit}
              </span>

              <Progress
                value={probability}
                max={100}
                aria-label={`Probability of digit ${digit}`}
                className={`h-2 flex-1 ${isPredicted ? "" : "opacity-50"}`}
              />

              <span
                className={`w-16 text-right text-xs tabular-nums ${
                  isPredicted ? "font-semibold text-primary" : "text-muted-foreground"
                }`}
              >
                {probability.toFixed(2)}%
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
