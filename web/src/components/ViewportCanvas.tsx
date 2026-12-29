import { useEffect, useRef } from 'react';
import { buildHomography } from '../engine/homography';
import { computeMetricVoronoi, classifyProxemicZone } from '../engine/voronoi';
import { ContactGraphEngine } from '../engine/contactGraph';
import { MultiObjectTracker } from '../engine/tracker';
import { CrossingSimulator } from '../engine/simulator';
import type {
  ContactTraceConfig,
  CrowdTelemetry,
  Detection,
  HomographyCalibration,
  IndexTraceResult,
  TrackedPerson,
  VoronoiCellData,
} from '../engine/types';
import type { BrowserVisionClient } from '../vision/visionClient';
import type { SpaceVideoAnalysisResponse } from '../vision/spaceClient';
import type {
  InferenceBackend,
  InputSourceMode,
  OverlayOptions,
} from './ControlSidebar';

interface ViewportCanvasProps {
  sourceMode: InputSourceMode;
  inferenceBackend: InferenceBackend;
  videoEl: HTMLVideoElement | null;
  imageEl: HTMLImageElement | null;
  visionClient: BrowserVisionClient;
  latestDetectionsRef: React.MutableRefObject<Detection[]>;
  spaceAnalysis: SpaceVideoAnalysisResponse | null;
  calibration: HomographyCalibration;
  config: ContactTraceConfig;
  confidence: number;
  overlays: OverlayOptions;
  paused: boolean;
  simCount: number;
  resetCounter: number;
  selectedTrackId: number | null;
  onSelectTrack: (trackId: number) => void;
  onMediaAspectChange?: (aspect: number) => void;
  contactGraphRef: React.MutableRefObject<ContactGraphEngine>;
  onFrameSnapshot: (snapshot: {
    telemetry: CrowdTelemetry;
    selectedCell: VoronoiCellData | null;
    trace: IndexTraceResult | null;
  }) => void;
}

function pointInPolygon(
  px: number,
  py: number,
  poly: Array<{ x: number; y: number }>
): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const yi = poly[i].y;
    const xj = poly[j].x;
    const yj = poly[j].y;
    const intersect =
      yi > py !== yj > py &&
      px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function ViewportCanvas({
  sourceMode,
  inferenceBackend,
  videoEl,
  imageEl,
  visionClient,
  latestDetectionsRef,
  spaceAnalysis,
  calibration,
  config,
  confidence,
  overlays,
  paused,
  simCount,
  resetCounter,
  selectedTrackId,
  onSelectTrack,
  onMediaAspectChange,
  contactGraphRef,
  onFrameSnapshot,
}: ViewportCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastReportedAspectRef = useRef<number>(0);
  const simulatorRef = useRef<CrossingSimulator>(
    new CrossingSimulator(calibration.widthMeters, calibration.heightMeters, simCount)
  );
  const trackerRef = useRef<MultiObjectTracker>(new MultiObjectTracker({}, 101));
  const lastCellsRef = useRef<VoronoiCellData[]>([]);
  const lastTracksRef = useRef<TrackedPerson[]>([]);

  const propsRef = useRef({
    sourceMode,
    inferenceBackend,
    videoEl,
    imageEl,
    spaceAnalysis,
    calibration,
    config,
    confidence,
    overlays,
    paused,
    selectedTrackId,
    onSelectTrack,
    onMediaAspectChange,
    onFrameSnapshot,
  });
  propsRef.current = {
    sourceMode,
    inferenceBackend,
    videoEl,
    imageEl,
    spaceAnalysis,
    calibration,
    config,
    confidence,
    overlays,
    paused,
    selectedTrackId,
    onSelectTrack,
    onMediaAspectChange,
    onFrameSnapshot,
  };

  useEffect(() => {
    simulatorRef.current.setTargetCount(simCount);
  }, [simCount]);

  useEffect(() => {
    contactGraphRef.current.setConfig(config);
  }, [config, contactGraphRef]);

  useEffect(() => {
    simulatorRef.current.reset();
    trackerRef.current.reset(101);
    contactGraphRef.current.reset();
    latestDetectionsRef.current = [];
  }, [resetCounter, contactGraphRef, latestDetectionsRef]);

  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();
    let lastSnapshotTime = 0;
    let smoothedFps = 60;

    const render = (now: number) => {
      rafId = requestAnimationFrame(render);
      const dtMs = Math.max(1, now - lastTime);
      lastTime = now;
      const dtSec = Math.min(0.1, dtMs / 1000);
      smoothedFps = smoothedFps * 0.9 + (1000 / dtMs) * 0.1;

      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.max(320, Math.round(rect.width * dpr));
      const targetH = Math.max(240, Math.round(rect.height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const p = propsRef.current;
      const width = canvas.width;
      const height = canvas.height;

      let H;
      try {
        H = buildHomography(p.calibration);
      } catch {
        return;
      }

      let tracks: TrackedPerson[] = lastTracksRef.current;
      trackerRef.current.setConfidenceThresholds(p.confidence);

      const reportAspect = (aspect: number) => {
        if (
          aspect > 0.2 &&
          aspect < 5 &&
          Math.abs(aspect - lastReportedAspectRef.current) > 0.015
        ) {
          lastReportedAspectRef.current = aspect;
          p.onMediaAspectChange?.(aspect);
        }
      };

      if (p.sourceMode === 'simulation') {
        reportAspect(16 / 9);
        if (!p.paused || tracks.length === 0) {
          tracks = simulatorRef.current.step(p.paused ? 0.0001 : dtSec, H);
          contactGraphRef.current.step(tracks, p.paused ? 0 : dtSec);
        }
        simulatorRef.current.renderScene(ctx, width, height, H);
      } else if (p.sourceMode === 'video' && p.imageEl) {
        if (p.imageEl.naturalWidth > 0 && p.imageEl.naturalHeight > 0) {
          reportAspect(p.imageEl.naturalWidth / p.imageEl.naturalHeight);
        }
        // Static CCTV / street photo inspection mode
        ctx.fillStyle = '#090a0c';
        ctx.fillRect(0, 0, width, height);
        ctx.drawImage(p.imageEl, 0, 0, width, height);
        const dets = latestDetectionsRef.current.filter(
          (d) => d.score >= p.confidence
        );
        tracks = trackerRef.current.update(dets, H, dtSec);
        contactGraphRef.current.step(tracks, 0.05);
      } else {
        ctx.fillStyle = '#090a0c';
        ctx.fillRect(0, 0, width, height);

        const vid = p.videoEl;
        if (vid && vid.readyState >= 2) {
          if (vid.videoWidth > 0 && vid.videoHeight > 0) {
            reportAspect(vid.videoWidth / vid.videoHeight);
          }
          ctx.drawImage(vid, 0, 0, width, height);

          if (!p.paused) {
            if (p.inferenceBackend === 'hf-space' && p.spaceAnalysis) {
              const tSec = vid.currentTime;
              const frames = p.spaceAnalysis.frames;
              if (frames.length > 0) {
                let best = frames[0];
                let bestDiff = Math.abs(best.timeSec - tSec);
                for (let i = 1; i < frames.length; i++) {
                  const d = Math.abs(frames[i].timeSec - tSec);
                  if (d < bestDiff) {
                    bestDiff = d;
                    best = frames[i];
                  }
                }
                const filtered = best.detections.filter(
                  (d) => d.score >= p.confidence
                );
                tracks = trackerRef.current.update(filtered, H, dtSec);
              }
            } else if (p.inferenceBackend === 'browser') {
              visionClient.submitVideoFrame(vid, p.confidence, 512);
              tracks = trackerRef.current.update(
                latestDetectionsRef.current,
                H,
                dtSec
              );
            }
            contactGraphRef.current.step(tracks, dtSec);
          }
        } else {
          ctx.fillStyle = '#71717a';
          ctx.font = `${Math.round(14 * dpr)}px "JetBrains Mono", monospace`;
          ctx.textAlign = 'center';
          ctx.fillText(
            p.sourceMode === 'video'
              ? 'Loading CCTV stream or select a video/photo in the right panel...'
              : 'Waiting for webcam permission...',
            width * 0.5,
            height * 0.5
          );
          tracks = [];
        }
      }

      lastTracksRef.current = tracks;

      const cells = computeMetricVoronoi(
        tracks,
        H,
        {
          minX: 0,
          minY: 0,
          maxX: p.calibration.widthMeters,
          maxY: p.calibration.heightMeters,
        },
        p.config.maxVoronoiRadiusM
      );
      lastCellsRef.current = cells;

      let activeId = p.selectedTrackId;
      if (activeId === null || !tracks.some((t) => t.id === activeId)) {
        const hero = tracks.find((t) => t.id === 143) ?? tracks[0] ?? null;
        activeId = hero ? hero.id : null;
      }

      const trace =
        activeId !== null
          ? contactGraphRef.current.traceIndexCase(activeId)
          : null;

      // Render Voronoi polygons
      if (p.overlays.showVoronoi) {
        ctx.save();
        for (const cell of cells) {
          if (cell.imagePolygon.length < 3) continue;
          const isFocus = cell.trackId === activeId;
          const isFirst = trace?.firstDegreeIds.has(cell.trackId) ?? false;
          const isSecond = trace?.secondDegreeIds.has(cell.trackId) ?? false;

          ctx.beginPath();
          const firstPt = cell.imagePolygon[0];
          ctx.moveTo(firstPt.x * width, firstPt.y * height);
          for (let k = 1; k < cell.imagePolygon.length; k++) {
            ctx.lineTo(
              cell.imagePolygon[k].x * width,
              cell.imagePolygon[k].y * height
            );
          }
          ctx.closePath();

          if (isFocus) {
            ctx.fillStyle = 'rgba(232, 85, 72, 0.28)';
            ctx.fill();
            ctx.strokeStyle = 'rgba(239, 98, 86, 0.95)';
            ctx.lineWidth = 1.7 * dpr;
          } else if (isFirst) {
            ctx.fillStyle = 'rgba(245, 158, 11, 0.16)';
            ctx.fill();
            ctx.strokeStyle = 'rgba(245, 158, 11, 0.72)';
            ctx.lineWidth = 1.2 * dpr;
          } else if (isSecond) {
            ctx.fillStyle = 'rgba(202, 138, 4, 0.08)';
            ctx.fill();
            ctx.strokeStyle = 'rgba(234, 179, 8, 0.42)';
            ctx.lineWidth = 1.0 * dpr;
          } else {
            ctx.strokeStyle = 'rgba(240, 242, 245, 0.48)';
            ctx.lineWidth = 0.95 * dpr;
          }
          ctx.stroke();
        }
        ctx.restore();
      }

      // Render active proximity vectors
      if (p.overlays.showContactVectors) {
        const trackMap = new Map<number, TrackedPerson>();
        for (const t of tracks) trackMap.set(t.id, t);

        const activeEdges = contactGraphRef.current.getActiveEdges();
        ctx.save();
        ctx.font = `${Math.round(9.5 * dpr)}px "JetBrains Mono", monospace`;
        ctx.textAlign = 'center';

        for (const edge of activeEdges) {
          const a = trackMap.get(edge.aId);
          const b = trackMap.get(edge.bId);
          if (!a || !b) continue;
          const involvesFocus = edge.aId === activeId || edge.bId === activeId;

          const ax = a.footImage.x * width;
          const ay = a.footImage.y * height;
          const bx = b.footImage.x * width;
          const by = b.footImage.y * height;

          ctx.strokeStyle = involvesFocus
            ? 'rgba(239, 68, 68, 0.92)'
            : 'rgba(245, 158, 11, 0.45)';
          ctx.lineWidth = (involvesFocus ? 1.8 : 1.0) * dpr;
          ctx.setLineDash([4 * dpr, 3 * dpr]);
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();

          if (involvesFocus) {
            const mx = (ax + bx) * 0.5;
            const my = (ay + by) * 0.5 - 4 * dpr;
            ctx.setLineDash([]);
            ctx.fillStyle = 'rgba(9, 10, 12, 0.82)';
            ctx.fillRect(mx - 20 * dpr, my - 9 * dpr, 40 * dpr, 12 * dpr);
            ctx.fillStyle = '#fca5a5';
            ctx.fillText(`${edge.currentDistM.toFixed(2)}m`, mx, my);
          }
        }
        ctx.restore();
      }

      // Optional detection boxes
      if (p.overlays.showBoxes) {
        ctx.save();
        ctx.lineWidth = 1.1 * dpr;
        for (const t of tracks) {
          const x = t.bbox.xmin * width;
          const y = t.bbox.ymin * height;
          const w = (t.bbox.xmax - t.bbox.xmin) * width;
          const h = (t.bbox.ymax - t.bbox.ymin) * height;
          ctx.strokeStyle =
            t.id === activeId
              ? 'rgba(232, 90, 79, 0.95)'
              : 'rgba(148, 163, 184, 0.55)';
          ctx.strokeRect(x, y, w, h);
        }
        ctx.restore();
      }

      // Cell labels (#0143 / 3.77m²) — scale down gracefully in ultra-dense scrambles (N > 35)
      if (p.overlays.showLabels) {
        ctx.save();
        const basePx = cells.length > 50 ? 8.2 : cells.length > 30 ? 9.2 : 10.5;
        const fontSize = Math.max(8, Math.round(basePx * dpr));
        ctx.font = `500 ${fontSize}px "JetBrains Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';

        for (const cell of cells) {
          const lx = cell.labelImagePos.x * width;
          const ly = cell.labelImagePos.y * height;
          if (lx < 10 || lx > width - 10 || ly < 10 || ly > height - 10) continue;

          const isFocus = cell.trackId === activeId;
          const isFirst = trace?.firstDegreeIds.has(cell.trackId) ?? false;

          ctx.shadowColor = 'rgba(0, 0, 0, 0.95)';
          ctx.shadowBlur = 4 * dpr;
          ctx.fillStyle = isFocus
            ? '#f06558'
            : isFirst
              ? '#fbbf24'
              : 'rgba(242, 245, 248, 0.92)';

          ctx.fillText(cell.tag, lx, ly - fontSize * 0.58);
          ctx.fillText(`${cell.areaSqM.toFixed(2)}m²`, lx, ly + fontSize * 0.58);
        }
        ctx.restore();
      }

      // Throttled React HUD snapshot (~10 Hz)
      if (now - lastSnapshotTime > 100) {
        lastSnapshotTime = now;
        const n = cells.length;
        const avgArea =
          n > 0 ? cells.reduce((s, c) => s + c.areaSqM, 0) / n : 0;
        const sortedR = cells.map((c) => c.effectiveRadiusM).sort((a, b) => a - b);
        const medianR = n > 0 ? sortedR[Math.floor(n / 2)] : 0;
        const activeContacts = contactGraphRef.current.getActiveEdges().length;
        const confirmedExposures =
          contactGraphRef.current.getConfirmedEdges().length;
        const densityRatio =
          n > 0
            ? Math.min(
                10,
                (activeContacts / Math.max(1, n)) * 2.2 +
                  Math.max(0, (4.2 - avgArea) * 0.65)
              )
            : 0;

        const selectedCell = cells.find((c) => c.trackId === activeId) ?? null;

        p.onFrameSnapshot({
          telemetry: {
            population: n,
            avgAreaSqM: avgArea,
            medianRadiusM: medianR,
            dominantZone: classifyProxemicZone(medianR * 2),
            barIndex: Math.max(0, densityRatio),
            activeContacts,
            confirmedExposures,
            fps: smoothedFps,
          },
          selectedCell,
          trace,
        });
      }
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, [contactGraphRef, latestDetectionsRef, visionClient]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const nx = (e.clientX - rect.left) / rect.width;
    const ny = (e.clientY - rect.top) / rect.height;

    for (const cell of lastCellsRef.current) {
      if (cell.imagePolygon.length >= 3 && pointInPolygon(nx, ny, cell.imagePolygon)) {
        onSelectTrack(cell.trackId);
        return;
      }
    }

    let bestId: number | null = null;
    let bestDist = 0.08;
    for (const t of lastTracksRef.current) {
      const d = Math.hypot(t.footImage.x - nx, t.footImage.y - ny);
      if (d < bestDist) {
        bestDist = d;
        bestId = t.id;
      }
    }
    if (bestId !== null) {
      onSelectTrack(bestId);
    }
  };

  return (
    <canvas
      ref={canvasRef}
      onClick={handleCanvasClick}
      className="h-full w-full cursor-crosshair block"
    />
  );
}
