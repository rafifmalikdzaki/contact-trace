import { Download, Network } from 'lucide-react';
import { formatTrackTag } from '../engine/tracker';
import type { IndexTraceResult } from '../engine/types';

interface ContactGraphPanelProps {
  trace: IndexTraceResult | null;
  onSelectTrack: (trackId: number) => void;
  onExportJSON: () => void;
  onExportCSV: () => void;
}

export function ContactGraphPanel({
  trace,
  onSelectTrack,
  onExportJSON,
  onExportCSV,
}: ContactGraphPanelProps) {
  if (!trace) {
    return (
      <div className="rounded-lg border border-zinc-800 bg-zinc-900/60 p-3 text-xs text-zinc-400 font-mono">
        Select a pedestrian in the viewport to inspect their 1st- and 2nd-degree
        exposure chain.
      </div>
    );
  }

  const firstList = Array.from(trace.firstDegreeIds).slice(0, 12);
  const secondList = Array.from(trace.secondDegreeIds).slice(0, 14);

  const cx = 140;
  const cy = 96;
  const r1 = 46;
  const r2 = 80;

  const nodePos = new Map<number, { x: number; y: number; tier: 0 | 1 | 2 }>();
  nodePos.set(trace.indexId, { x: cx, y: cy, tier: 0 });

  firstList.forEach((id, i) => {
    const angle = (2 * Math.PI * i) / Math.max(1, firstList.length) - Math.PI / 2;
    nodePos.set(id, {
      x: cx + r1 * Math.cos(angle),
      y: cy + r1 * Math.sin(angle),
      tier: 1,
    });
  });

  secondList.forEach((id, i) => {
    const angle =
      (2 * Math.PI * i) / Math.max(1, secondList.length) - Math.PI / 2 + 0.25;
    nodePos.set(id, {
      x: cx + r2 * Math.cos(angle),
      y: cy + r2 * Math.sin(angle),
      tier: 2,
    });
  });

  return (
    <div className="space-y-2.5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-zinc-300">
          <Network className="h-3.5 w-3.5 text-[#e85a4f]" />
          <span>Index Trace {formatTrackTag(trace.indexId)}</span>
        </div>
        <div className="flex items-center gap-1.5 font-mono text-[10px]">
          <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-300 border border-amber-500/30">
            1°: {trace.firstDegreeIds.size}
          </span>
          <span className="rounded bg-yellow-500/10 px-1.5 py-0.5 text-yellow-400/90 border border-yellow-600/30">
            2°: {trace.secondDegreeIds.size}
          </span>
        </div>
      </div>

      {/* Radial Exposure Network Graph */}
      <div className="rounded-lg border border-zinc-800 bg-[#0b0c0f] p-1">
        <svg viewBox="0 0 280 192" className="h-44 w-full">
          {/* Concentric guide rings */}
          <circle
            cx={cx}
            cy={cy}
            r={r1}
            fill="none"
            stroke="rgba(245,158,11,0.16)"
            strokeDasharray="2 3"
          />
          <circle
            cx={cx}
            cy={cy}
            r={r2}
            fill="none"
            stroke="rgba(202,138,4,0.12)"
            strokeDasharray="2 3"
          />

          {/* Contact Edges */}
          {trace.edges.map((e) => {
            const pA = nodePos.get(e.aId);
            const pB = nodePos.get(e.bId);
            if (!pA || !pB) return null;
            const isDirect = pA.tier === 0 || pB.tier === 0;
            return (
              <line
                key={`${e.aId}-${e.bId}`}
                x1={pA.x}
                y1={pA.y}
                x2={pB.x}
                y2={pB.y}
                stroke={
                  e.active
                    ? isDirect
                      ? 'rgba(239, 68, 68, 0.85)'
                      : 'rgba(245, 158, 11, 0.55)'
                    : 'rgba(161, 161, 170, 0.28)'
                }
                strokeWidth={Math.min(3, 0.8 + e.exposureScore * 0.25)}
              />
            );
          })}

          {/* Nodes */}
          {Array.from(nodePos.entries()).map(([id, pos]) => {
            const fill =
              pos.tier === 0
                ? '#e85a4f'
                : pos.tier === 1
                  ? '#f59e0b'
                  : '#a16207';
            const radius = pos.tier === 0 ? 10 : pos.tier === 1 ? 6.5 : 4.8;
            return (
              <g
                key={id}
                className="cursor-pointer"
                onClick={() => onSelectTrack(id)}
              >
                <circle
                  cx={pos.x}
                  cy={pos.y}
                  r={radius}
                  fill={fill}
                  stroke="#090a0c"
                  strokeWidth="1.5"
                />
                {pos.tier <= 1 && (
                  <text
                    x={pos.x}
                    y={pos.y + radius + 9}
                    textAnchor="middle"
                    className="fill-zinc-300 font-mono text-[7.5px]"
                  >
                    {formatTrackTag(id)}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      {/* Top Contact Pairs Table */}
      <div className="max-h-36 overflow-y-auto rounded-lg border border-zinc-800 bg-zinc-950/80">
        <table className="w-full text-left font-mono text-[10px]">
          <thead className="sticky top-0 bg-zinc-900 text-zinc-400">
            <tr>
              <th className="px-2 py-1">PAIR</th>
              <th className="px-2 py-1 text-right">MIN d</th>
              <th className="px-2 py-1 text-right">DUR</th>
              <th className="px-2 py-1 text-right">RISK</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/70">
            {trace.edges.length === 0 ? (
              <tr>
                <td colSpan={4} className="px-2 py-3 text-center text-zinc-500">
                  No close contacts recorded yet
                </td>
              </tr>
            ) : (
              trace.edges.slice(0, 12).map((e) => (
                <tr
                  key={`${e.aId}:${e.bId}`}
                  onClick={() =>
                    onSelectTrack(e.aId === trace.indexId ? e.bId : e.aId)
                  }
                  className="cursor-pointer hover:bg-zinc-800/50 transition-colors"
                >
                  <td className="px-2 py-1 text-zinc-200">
                    <span
                      className={`mr-1 inline-block h-1.5 w-1.5 rounded-full ${
                        e.active ? 'bg-red-400 animate-pulse' : 'bg-zinc-600'
                      }`}
                    />
                    {e.aTag}↔{e.bTag}
                  </td>
                  <td className="px-2 py-1 text-right text-zinc-300">
                    {e.minDistM.toFixed(2)}m
                  </td>
                  <td className="px-2 py-1 text-right text-zinc-300">
                    {e.durationSec.toFixed(1)}s
                  </td>
                  <td className="px-2 py-1 text-right font-semibold text-amber-400">
                    {e.exposureScore.toFixed(2)}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {/* Export Controls */}
      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          onClick={onExportJSON}
          className="flex items-center justify-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 font-mono text-[11px] text-zinc-200 hover:bg-zinc-800 transition-colors"
        >
          <Download className="h-3 w-3" />
          JSON Report
        </button>
        <button
          type="button"
          onClick={onExportCSV}
          className="flex items-center justify-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 font-mono text-[11px] text-zinc-200 hover:bg-zinc-800 transition-colors"
        >
          <Download className="h-3 w-3" />
          CSV Pairs
        </button>
      </div>
    </div>
  );
}
