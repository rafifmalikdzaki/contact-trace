export interface TimelinePoint {
  contacts: number;
  barIndex: number;
}

interface ExposureTimelineProps {
  history: TimelinePoint[];
}

export function ExposureTimeline({ history }: ExposureTimelineProps) {
  const w = 280;
  const h = 44;

  if (history.length < 2) {
    return (
      <div className="flex h-11 items-center justify-center rounded-md border border-zinc-800/80 bg-[#0a0b0e] font-mono text-[10px] text-zinc-500">
        Collecting exposure telemetry...
      </div>
    );
  }

  const maxContacts = Math.max(4, ...history.map((p) => p.contacts));
  const stepX = w / Math.max(1, history.length - 1);

  const contactPts = history.map((p, i) => {
    const x = i * stepX;
    const y = h - 4 - (p.contacts / maxContacts) * (h - 10);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const barPts = history.map((p, i) => {
    const x = i * stepX;
    const y = h - 4 - (Math.min(10, p.barIndex) / 10) * (h - 10);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const areaPath = `M 0,${h} L ${contactPts.join(' L ')} L ${w},${h} Z`;
  const latest = history[history.length - 1];

  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between font-mono text-[10px]">
        <span className="text-zinc-400 uppercase tracking-wider">
          Exposure Timeline
        </span>
        <span className="flex items-center gap-2">
          <span className="text-amber-400">{latest.contacts} pairs</span>
          <span className="text-[#e85a4f]">BAR {latest.barIndex.toFixed(1)}</span>
        </span>
      </div>
      <div className="overflow-hidden rounded-md border border-zinc-800/80 bg-[#0a0b0e]">
        <svg viewBox={`0 0 ${w} ${h}`} className="h-11 w-full block">
          <defs>
            <linearGradient id="ctAreaGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#f59e0b" stopOpacity="0.35" />
              <stop offset="100%" stopColor="#f59e0b" stopOpacity="0.02" />
            </linearGradient>
          </defs>
          <path d={areaPath} fill="url(#ctAreaGrad)" />
          <polyline
            fill="none"
            stroke="#f59e0b"
            strokeWidth="1.2"
            points={contactPts.join(' ')}
          />
          <polyline
            fill="none"
            stroke="#e85a4f"
            strokeWidth="1.4"
            points={barPts.join(' ')}
          />
        </svg>
      </div>
    </div>
  );
}
