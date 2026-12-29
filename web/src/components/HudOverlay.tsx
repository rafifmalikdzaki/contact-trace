import type { CrowdTelemetry, VoronoiCellData } from '../engine/types';

interface HudOverlayProps {
  telemetry: CrowdTelemetry;
  selectedCell: VoronoiCellData | null;
  engineBadge: string;
  inferenceMs: number | null;
}

export function HudOverlay({
  telemetry,
  selectedCell,
  engineBadge,
  inferenceMs,
}: HudOverlayProps) {
  const focusTag = selectedCell ? selectedCell.tag : '#----';
  const focusArea = selectedCell ? `${selectedCell.areaSqM.toFixed(2)}m²` : '--.--m²';
  const focusRadius = selectedCell
    ? `${selectedCell.effectiveRadiusM.toFixed(2)}m`
    : `${telemetry.medianRadiusM.toFixed(2)}m`;
  const focusZone = selectedCell ? selectedCell.zone : telemetry.dominantZone;

  return (
    <>
      {/* Top-Left Tactical Telemetry HUD (faithful to reference overlay with adaptive contrast) */}
      <div className="pointer-events-none absolute top-4 left-4 z-20 select-none rounded-lg border border-white/10 bg-black/55 px-3.5 py-2.5 font-mono tracking-tight backdrop-blur-sm">
        <div
          className="text-2xl sm:text-3xl font-semibold leading-none text-[#e85a4f]"
          style={{ textShadow: '0 1px 10px rgba(0,0,0,0.85)' }}
        >
          {focusTag} <span className="font-normal">{focusArea}</span>
        </div>

        <div
          className="mt-2 space-y-0.5 text-xs sm:text-sm text-zinc-200/90"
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
            <span className="inline-block h-1.5 w-16 overflow-hidden rounded-full bg-white/15">
              <span
                className="block h-full bg-[#e85a4f] transition-all duration-150"
                style={{ width: `${Math.min(100, telemetry.barIndex * 10)}%` }}
              />
            </span>
          </div>
        </div>
      </div>

      {/* Bottom-Left Engine & Performance Strip */}
      <div className="pointer-events-none absolute bottom-3 left-4 z-20 flex flex-wrap items-center gap-2 font-mono text-[11px] text-zinc-300/90">
        <span className="rounded border border-white/15 bg-black/65 px-2 py-0.5 backdrop-blur-sm">
          {engineBadge}
        </span>
        <span className="rounded border border-white/15 bg-black/65 px-2 py-0.5 backdrop-blur-sm">
          {Math.round(telemetry.fps)} FPS
        </span>
        {inferenceMs !== null && inferenceMs > 0 && (
          <span className="rounded border border-white/15 bg-black/65 px-2 py-0.5 backdrop-blur-sm">
            INF {Math.round(inferenceMs)}ms
          </span>
        )}
        <span className="rounded border border-amber-500/30 bg-amber-950/50 px-2 py-0.5 text-amber-300 backdrop-blur-sm">
          ACTIVE CONTACTS: {telemetry.activeContacts}
        </span>
        <span className="hidden sm:inline rounded border border-white/10 bg-black/55 px-2 py-0.5 text-zinc-400 backdrop-blur-sm">
          Click any pedestrian to trace exposure chain
        </span>
      </div>
    </>
  );
}
