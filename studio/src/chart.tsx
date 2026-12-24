/** A line chart over training steps. All charts share one position: the step that is being watched. */

import { useEffect, useRef, useState } from "react";

export interface Line {
  label: string;
  color: string;
  steps: number[];
  values: (number | null)[];
}

const LEFT = 44;
const BOTTOM = 18;
const TOP = 6;
const RIGHT = 8;

export const short = (value: number): string => {
  const size = Math.abs(value);
  if (size >= 1e6) return `${+(value / 1e6).toFixed(1)}M`;
  if (size >= 1e4) return `${+(value / 1e3).toFixed(0)}k`;
  if (size >= 100 || Number.isInteger(value)) return (value + 0).toLocaleString("en", { maximumFractionDigits: 0 });
  return size >= 1 ? value.toFixed(2) : `${+value.toPrecision(2)}`;
};

/** Three to five round numbers that cover the range. */
function ticks(low: number, high: number): number[] {
  const rough = (high - low) / 3 || 1;
  const unit = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((n) => n * unit).find((s) => s >= rough)!;
  const found: number[] = [];
  for (let v = Math.ceil(low / step) * step; v <= high + step * 1e-6; v += step) found.push(v);
  return found;
}

function nearest(steps: number[], step: number): number {
  let low = 0;
  let high = steps.length - 1;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (steps[middle]! < step) low = middle + 1;
    else high = middle;
  }
  return low > 0 && step - steps[low - 1]! < steps[low]! - step ? low - 1 : low;
}

interface Props {
  title: string;
  lines: Line[];
  end: number;
  step: number | null;
  zero?: boolean;
  onStep: (step: number) => void;
}

export function Chart({ title, lines, end, step, zero, onStep }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const [size, setSize] = useState([0, 0]);

  useEffect(() => {
    const watcher = new ResizeObserver(([entry]) => {
      const box = entry!.contentRect;
      setSize([box.width, box.height]);
    });
    watcher.observe(canvas.current!);
    return () => watcher.disconnect();
  }, []);

  const [width = 0, height = 0] = size;
  const toX = (s: number) => LEFT + (s / end) * (width - LEFT - RIGHT);
  const toStep = (x: number) => Math.max(0, Math.min(end, ((x - LEFT) / (width - LEFT - RIGHT)) * end));

  useEffect(() => {
    const scale = devicePixelRatio;
    const element = canvas.current!;
    element.width = Math.round(width * scale);
    element.height = Math.round(height * scale);
    const g = element.getContext("2d")!;
    g.scale(scale, scale);
    g.font = "11px 'Inter Variable', 'Segoe UI', sans-serif";
    let low = zero ? 0 : Infinity;
    let high = -Infinity;
    for (const { values } of lines)
      for (const v of values)
        if (v !== null) {
          low = Math.min(low, v);
          high = Math.max(high, v);
        }
    if (high === -Infinity) {
      g.fillStyle = "#827876";
      g.fillText("Nothing recorded yet", LEFT, height / 2);
      return;
    }
    if (low === high) high = low + (Math.abs(low) || 1);
    const pad = (high - low) * 0.05;
    high += pad;
    if (!zero) low -= pad;
    const toY = (v: number) => height - BOTTOM - ((v - low) / (high - low)) * (height - BOTTOM - TOP);

    g.strokeStyle = "#2d2829";
    g.fillStyle = "#827876";
    g.lineWidth = 1;
    g.textAlign = "right";
    for (const v of ticks(low, high)) {
      const y = Math.round(toY(v)) + 0.5;
      g.beginPath();
      g.moveTo(LEFT, y);
      g.lineTo(width - RIGHT, y);
      g.stroke();
      g.fillText(short(v), LEFT - 6, y + 4);
    }
    g.textAlign = "center";
    for (const s of ticks(0, end)) if (toX(s) < width - 20) g.fillText(short(s), toX(s), height - 5);

    if (step !== null) {
      g.strokeStyle = "#d9a441";
      g.beginPath();
      g.moveTo(Math.round(toX(step)) + 0.5, TOP);
      g.lineTo(Math.round(toX(step)) + 0.5, height - BOTTOM);
      g.stroke();
    }
    g.lineWidth = 1.6;
    g.lineJoin = "round";
    for (const { steps, values, color } of lines) {
      g.strokeStyle = g.fillStyle = color;
      g.beginPath();
      let count = 0;
      values.forEach((v, i) => {
        if (v === null) return; // nothing was measured there, so join the points around it
        g[count++ ? "lineTo" : "moveTo"](toX(steps[i]!), toY(v));
      });
      g.stroke();
      if (count === 1) {
        const i = values.findIndex((v) => v !== null);
        g.fillRect(toX(steps[i]!) - 2, toY(values[i]!) - 2, 4, 4);
      }
    }
    if (hover !== null) {
      g.strokeStyle = "#827876";
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(Math.round(toX(hover)) + 0.5, TOP);
      g.lineTo(Math.round(toX(hover)) + 0.5, height - BOTTOM);
      g.stroke();
    }
  });

  return (
    <figure className="chart">
      <figcaption>
        <span>{title}</span>
        {hover !== null &&
          lines.map((line) => {
            const kept = line.steps.map((_, i) => i).filter((i) => line.values[i] !== null);
            const i = kept.length ? kept[nearest(kept.map((k) => line.steps[k]!), hover)]! : -1;
            return (
              i >= 0 && (
                <span key={line.label} title={line.label}>
                  <i style={{ background: line.color }} /> {short(line.values[i]!)} at {short(line.steps[i]!)}
                </span>
              )
            );
          })}
      </figcaption>
      <canvas
        ref={canvas}
        role="img"
        aria-label={`${title} over training steps`}
        onPointerMove={(e) => setHover(toStep(e.nativeEvent.offsetX))}
        onPointerLeave={() => setHover(null)}
        onClick={(e) => onStep(toStep(e.nativeEvent.offsetX))}
      />
    </figure>
  );
}
