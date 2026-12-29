import { useRef, useState } from 'react';
import { buildHomography, worldToImage } from '../engine/homography';
import type { HomographyCalibration, Point2D } from '../engine/types';

interface CalibrationOverlayProps {
  calibration: HomographyCalibration;
  onChange: (next: HomographyCalibration) => void;
  onDone: () => void;
}

const CORNER_LABELS = ['TL (0,0)', 'TR (W,0)', 'BR (W,H)', 'BL (0,H)'];

export function CalibrationOverlay({
  calibration,
  onChange,
  onDone,
}: CalibrationOverlayProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);

  const updateCorner = (idx: number, clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const nx = Math.max(0.01, Math.min(0.99, (clientX - rect.left) / rect.width));
    const ny = Math.max(0.01, Math.min(0.99, (clientY - rect.top) / rect.height));

    const nextPts: [Point2D, Point2D, Point2D, Point2D] = [
      ...calibration.imagePoints,
    ] as [Point2D, Point2D, Point2D, Point2D];
    nextPts[idx] = { x: nx, y: ny };
    onChange({ ...calibration, imagePoints: nextPts });
  };

  // Generate perspective metric grid lines every 2 meters
  let gridLines: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
  try {
    const H = buildHomography(calibration);
    const step = 2;
    for (let x = step; x < calibration.widthMeters; x += step) {
      const a = worldToImage(H, { x, y: 0 });
      const b = worldToImage(H, { x, y: calibration.heightMeters });
      gridLines.push({ x1: a.x * 100, y1: a.y * 100, x2: b.x * 100, y2: b.y * 100 });
    }
    for (let y = step; y < calibration.heightMeters; y += step) {
      const a = worldToImage(H, { x: 0, y });
      const b = worldToImage(H, { x: calibration.widthMeters, y });
      gridLines.push({ x1: a.x * 100, y1: a.y * 100, x2: b.x * 100, y2: b.y * 100 });
    }
  } catch {
    gridLines = [];
  }

  const ptsStr = calibration.imagePoints
    .map((p) => `${p.x * 100},${p.y * 100}`)
    .join(' ');

  return (
    <div className="absolute inset-0 z-30">
      <svg
        ref={svgRef}
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        className="h-full w-full cursor-crosshair select-none"
        onPointerMove={(e) => {
          if (draggingIdx !== null) {
            updateCorner(draggingIdx, e.clientX, e.clientY);
          }
        }}
        onPointerUp={() => setDraggingIdx(null)}
        onPointerLeave={() => setDraggingIdx(null)}
      >
        <polygon
          points={ptsStr}
          fill="rgba(56, 189, 248, 0.08)"
          stroke="rgba(56, 189, 248, 0.85)"
          strokeWidth="0.25"
          vectorEffect="non-scaling-stroke"
        />
        {gridLines.map((l, i) => (
          <line
            key={i}
            x1={l.x1}
            y1={l.y1}
            x2={l.x2}
            y2={l.y2}
            stroke="rgba(56, 189, 248, 0.32)"
            strokeWidth="0.16"
            strokeDasharray="0.8 0.6"
            vectorEffect="non-scaling-stroke"
          />
        ))}
      </svg>

      {/* Draggable Corner Handles */}
      {calibration.imagePoints.map((pt, idx) => (
        <button
          key={idx}
          type="button"
          onPointerDown={(e) => {
            e.stopPropagation();
            setDraggingIdx(idx);
          }}
          style={{ left: `${pt.x * 100}%`, top: `${pt.y * 100}%` }}
          className="absolute -translate-x-1/2 -translate-y-1/2 flex flex-col items-center group focus:outline-none"
        >
          <span className="h-4 w-4 rounded-full border-2 border-sky-300 bg-sky-500/80 shadow-lg shadow-sky-500/40 transition-transform group-hover:scale-125" />
          <span className="mt-1 rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] text-sky-300 border border-sky-500/40 whitespace-nowrap">
            {CORNER_LABELS[idx]}
          </span>
        </button>
      ))}

      {/* Top-Center Calibration Banner */}
      <div className="absolute top-4 left-1/2 -translate-x-1/2 flex items-center gap-3 rounded-lg border border-sky-500/40 bg-zinc-950/90 px-4 py-2 font-mono text-xs text-sky-200 shadow-xl backdrop-blur-md">
        <span>
          Drag 4 corners to align ground plane ({calibration.widthMeters}m ×{' '}
          {calibration.heightMeters}m)
        </span>
        <button
          type="button"
          onClick={onDone}
          className="rounded bg-sky-500 px-2.5 py-1 text-[11px] font-semibold text-zinc-950 hover:bg-sky-400 transition-colors"
        >
          Done
        </button>
      </div>
    </div>
  );
}
