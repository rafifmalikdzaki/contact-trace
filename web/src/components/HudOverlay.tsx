import type { CrowdTelemetry, VoronoiCellData } from '../engine/types';

interface HudOverlayProps {
  telemetry: CrowdTelemetry;
  selectedCell: VoronoiCellData | null;
}

export function HudOverlay({ telemetry, selectedCell }: HudOverlayProps) {
  const focusTag = selectedCell ? selectedCell.tag : '#----';
  const focusArea = selectedCell
    ? `${selectedCell.areaSqM.toFixed(2)}m²`
    : '--.--m²';
  const focusRadius = selectedCell
    ? `${selectedCell.effectiveRadiusM.toFixed(2)}m`
    : `${telemetry.medianRadiusM.toFixed(2)}m`;
  const focusZone = selectedCell ? selectedCell.zone : telemetry.dominantZone;

  return (
    <div className="pointer-events-none absolute top-2.5 left-2.5 sm:top-4 sm:left-4 z-20 select-none rounded-lg border border-white/10 bg-black/60 px-2.5 py-2 sm:px-3.5 sm:py-2.5 font-mono tracking-tight backdrop-blur-sm">
      <div
        className="text-lg sm:text-2xl font-semibold leading-none text-[#e85a4f]"
        style={{ textShadow: '0 1px 10px rgba(0,0,0,0.85)' }}
      >
        {focusTag} <span className="font-normal">{focusArea}</span>
      </div>

      <div
        className="mt-1.5 space-y-0.5 text-[11px] sm:text-xs text-zinc-200/90"
        style={{ textShadow: '0 1px 8px rgba(0,0,0,0.9)' }}
      >
        <div className="flex items-center gap-3">
          <span>
            N <span className="text-white font-medium">{telemetry.population}</span>
          </span>
          <span>
            AVG{' '}
            <span className="text-white font-medium">
              {telemetry.avgAreaSqM.toFixed(2)}m²
            </span>
          </span>
        </div>

        <div className="flex items-center gap-3">
          <span>
            R <span className="text-white font-medium">{focusRadius}</span>
          </span>
          <span
            className={
              focusZone === 'INTIMATE'
                ? 'text-red-400 font-semibold'
                : focusZone === 'PERSONAL'
                  ? 'text-amber-400 font-semibold'
                  : focusZone === 'SOCIAL'
                    ? 'text-zinc-200'
                    : 'text-emerald-400'
            }
          >
            {focusZone}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <span>
            BAR{' '}
            <span className="text-white font-medium">
              {telemetry.barIndex.toFixed(1).padStart(4, '0')}
            </span>
          </span>
          <span className="inline-block h-1.5 w-14 sm:w-16 overflow-hidden rounded-full bg-white/15">
            <span
              className="block h-full bg-[#e85a4f] transition-all duration-150"
              style={{ width: `${Math.min(100, telemetry.barIndex * 10)}%` }}
            />
          </span>
        </div>
      </div>
    </div>
  );
}

interface StatusFooterBarProps {
  telemetry: CrowdTelemetry;
  engineBadge: string;
  inferenceMs: number | null;
  engineMs: number;
}

export function StatusFooterBar({
  telemetry,
  engineBadge,
  inferenceMs,
  engineMs,
}: StatusFooterBarProps) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800/80 bg-[#090a0d] px-3 py-1.5 font-mono text-[10px] sm:text-[11px] text-zinc-300">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="rounded border border-white/15 bg-zinc-900 px-2 py-0.5 text-zinc-200">
          {engineBadge}
        </span>
        <span className="rounded border border-emerald-500/30 bg-emerald-950/40 px-2 py-0.5 text-emerald-300">
          {Math.round(telemetry.fps)} FPS
        </span>
        <span className="rounded border border-white/15 bg-zinc-900 px-2 py-0.5 text-zinc-300">
          ENG {engineMs.toFixed(1)}ms
        </span>
        {inferenceMs !== null && inferenceMs > 0 && (
          <span className="rounded border border-sky-500/30 bg-sky-950/40 px-2 py-0.5 text-sky-300">
            STREAM {Math.round(inferenceMs)}ms
          </span>
        )}
        <span className="rounded border border-amber-500/30 bg-amber-950/50 px-2 py-0.5 text-amber-300">
          ACTIVE CONTACTS: {telemetry.activeContacts}
        </span>
      </div>
      <span className="hidden md:inline text-zinc-500">
        Click any pedestrian to trace 1st &amp; 2nd-degree exposure chain
      </span>
    </div>
  );
}
