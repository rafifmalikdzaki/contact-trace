import { useEffect, useRef } from 'react';
import { buildHomography } from '../engine/homography';
import { computeMetricVoronoi, classifyProxemicZone } from '../engine/voronoi';
import { ContactGraphEngine } from '../engine/contactGraph';
import { KeyframeInterpolator } from '../engine/interpolator';
import { MultiObjectTracker } from '../engine/tracker';
import { CrossingSimulator } from '../engine/simulator';
import type {
  ContactTraceConfig,
  CrowdTelemetry,
  Detection,
  HomographyCalibration,
  HomographyMatrix,
  IndexTraceResult,
  TrackedPerson,
  VoronoiCellData,
} from '../engine/types';
import type { BrowserVisionClient } from '../vision/visionClient';
import type { SpaceWebSocketClient } from '../vision/streamClient';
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
  wsClient: SpaceWebSocketClient;
  wsLiveStreaming: boolean;
  latestDetectionsRef: React.MutableRefObject<Detection[]>;
  detectionSeqRef: React.MutableRefObject<number>;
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
    engineMs: number;
  }) => void;
}

const TARGET_MIN_FRAME_MS = 1000 / 60; // Cap at 60Hz so 144Hz+ laptop displays stay cool
const MAX_BG_CONTACT_VECTORS = 120; // Always draw 100% of focus vectors; cap ambient background clutter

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
  wsClient,
  wsLiveStreaming,
  latestDetectionsRef,
  detectionSeqRef,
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
  const canvasSizeRef = useRef<{ w: number; h: number; dpr: number }>({
    w: 960,
    h: 540,
    dpr: 1,
  });
  const homographyRef = useRef<HomographyMatrix | null>(null);
  const lastReportedAspectRef = useRef<number>(0);
  const lastVideoTimeRef = useRef<number>(0);
  const lastAssimilatedSeqRef = useRef<number>(0);
  const lastAssimilatedTimeRef = useRef<number>(0);
  const lastTraceRef = useRef<IndexTraceResult | null>(null);
  const lastActiveIdRef = useRef<number | null>(null);
  const dirtyRef = useRef<boolean>(true);
  const photoStepDoneSeqRef = useRef<number>(-1);

  const interpolatorRef = useRef<KeyframeInterpolator>(new KeyframeInterpolator());
  const simulatorRef = useRef<CrossingSimulator>(
    new CrossingSimulator(calibration.widthMeters, calibration.heightMeters, simCount)
  );
  const trackerRef = useRef<MultiObjectTracker>(new MultiObjectTracker({}, 101));
  const lastCellsRef = useRef<VoronoiCellData[]>([]);
  const lastTracksRef = useRef<TrackedPerson[]>([]);

  const propsRef = useRef({
    sourceMode,
    inferenceBackend,
    wsLiveStreaming,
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
    wsLiveStreaming,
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

  // Memoize 3x3 homography (recompute only when calibration changes, not every frame)
  useEffect(() => {
    try {
      homographyRef.current = buildHomography(calibration);
    } catch {
      homographyRef.current = null;
    }
    dirtyRef.current = true;
    photoStepDoneSeqRef.current = -1;
  }, [calibration]);

  // Mark dirty whenever visual/filter state changes so paused/static modes repaint once cleanly
  useEffect(() => {
    dirtyRef.current = true;
    photoStepDoneSeqRef.current = -1;
  }, [
    sourceMode,
    inferenceBackend,
    wsLiveStreaming,
    videoEl,
    imageEl,
    spaceAnalysis,
    config,
    confidence,
    overlays,
    paused,
    selectedTrackId,
    simCount,
  ]);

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
    interpolatorRef.current.reset();
    latestDetectionsRef.current = [];
    lastVideoTimeRef.current = 0;
    lastAssimilatedSeqRef.current = 0;
    lastTraceRef.current = null;
    photoStepDoneSeqRef.current = -1;
    dirtyRef.current = true;
  }, [resetCounter, contactGraphRef, latestDetectionsRef]);

  // Track canvas CSS size via ResizeObserver (avoids forced layout reflow in rAF)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const updateSize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(320, Math.round(canvas.clientWidth * dpr));
      const h = Math.max(240, Math.round(canvas.clientHeight * dpr));
      canvasSizeRef.current = { w, h, dpr };
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      dirtyRef.current = true;
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    let rafId = 0;
    let running = !document.hidden;
    let lastTime = performance.now();
    let lastDrawTime = 0;
    let lastSnapshotTime = 0;
    let smoothedFps = 60;
    let smoothedEngineMs = 0.8;

    const scheduleNext = () => {
      if (running) {
        rafId = requestAnimationFrame(render);
      }
    };

    const handleVisibilityChange = () => {
      const vid = propsRef.current.videoEl;
      if (document.hidden) {
        running = false;
        if (rafId) cancelAnimationFrame(rafId);
        rafId = 0;
        if (vid && !vid.paused && propsRef.current.sourceMode === 'video') {
          vid.pause();
        }
      } else {
        running = true;
        lastTime = performance.now();
        dirtyRef.current = true;
        if (
          vid &&
          vid.paused &&
          !propsRef.current.paused &&
          propsRef.current.sourceMode === 'video' &&
          !propsRef.current.imageEl
        ) {
          vid.play().catch(() => {});
        }
        scheduleNext();
      }
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);

    const render = (now: number) => {
      scheduleNext();

      // Throttle to <= 60 FPS so 120Hz/144Hz/165Hz laptop screens don't burn unnecessary CPU/GPU
      const sinceLastDraw = now - lastDrawTime;
      if (sinceLastDraw < TARGET_MIN_FRAME_MS - 1.2 && !dirtyRef.current) {
        return;
      }

      const p = propsRef.current;
      const isStaticPhoto = p.sourceMode === 'video' && p.imageEl !== null;
      const hasNewDetections = detectionSeqRef.current !== photoStepDoneSeqRef.current;

      // Skip redundant GPU redraws when paused or viewing an unchanged static photo
      if ((p.paused || isStaticPhoto) && !dirtyRef.current && !hasNewDetections) {
        lastTime = now;
        return;
      }
      dirtyRef.current = false;
      lastDrawTime = now;

      const dtMs = Math.max(1, now - lastTime);
      lastTime = now;
      const dtSec = Math.min(0.1, dtMs / 1000);
      smoothedFps = smoothedFps * 0.9 + (1000 / dtMs) * 0.1;

      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const { w: width, h: height, dpr } = canvasSizeRef.current;
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }

      const H = homographyRef.current;
      if (!H) return;

      const engStart = performance.now();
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
      } else if (isStaticPhoto && p.imageEl) {
        if (p.imageEl.naturalWidth > 0 && p.imageEl.naturalHeight > 0) {
          reportAspect(p.imageEl.naturalWidth / p.imageEl.naturalHeight);
        }
        ctx.fillStyle = '#090a0c';
        ctx.fillRect(0, 0, width, height);
        ctx.drawImage(p.imageEl, 0, 0, width, height);

        if (hasNewDetections || tracks.length === 0) {
          photoStepDoneSeqRef.current = detectionSeqRef.current;
          trackerRef.current.reset(101);
          contactGraphRef.current.reset();
          const dets = latestDetectionsRef.current.filter(
            (d) => d.score >= p.confidence
          );
          tracks = trackerRef.current.update(dets, H, 0.1);
          contactGraphRef.current.step(tracks, 1.0);
        }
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
            if (vid.currentTime + 0.5 < lastVideoTimeRef.current) {
              trackerRef.current.reset(101);
              contactGraphRef.current.reset();
              interpolatorRef.current.reset();
            }
            lastVideoTimeRef.current = vid.currentTime;

            if (p.inferenceBackend === 'hf-space' && p.wsLiveStreaming) {
              wsClient.submitVideoFrame(vid, 640);
              const seq = detectionSeqRef.current;
              if (seq !== lastAssimilatedSeqRef.current) {
                const obsDt = Math.max(
                  1 / 60,
                  Math.min(0.5, (now - lastAssimilatedTimeRef.current) / 1000)
                );
                lastAssimilatedSeqRef.current = seq;
                lastAssimilatedTimeRef.current = now;
                tracks = trackerRef.current.update(
                  latestDetectionsRef.current,
                  H,
                  obsDt
                );
              } else {
                tracks = trackerRef.current.predict(H, dtSec);
              }
            } else if (p.inferenceBackend === 'hf-space' && p.spaceAnalysis) {
              const interpolated = interpolatorRef.current.sampleAt(
                p.spaceAnalysis.frames,
                vid.currentTime,
                p.confidence
              );
              tracks = trackerRef.current.update(interpolated, H, dtSec);
            } else if (p.inferenceBackend === 'browser') {
              visionClient.submitVideoFrame(vid, p.confidence, 512);
              const seq = detectionSeqRef.current;
              if (seq !== lastAssimilatedSeqRef.current) {
                const obsDt = Math.max(
                  1 / 60,
                  Math.min(0.5, (now - lastAssimilatedTimeRef.current) / 1000)
                );
                lastAssimilatedSeqRef.current = seq;
                lastAssimilatedTimeRef.current = now;
                tracks = trackerRef.current.update(
                  latestDetectionsRef.current,
                  H,
                  obsDt
                );
              } else {
                tracks = trackerRef.current.predict(H, dtSec);
              }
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
      const engElapsed = performance.now() - engStart;
      smoothedEngineMs = smoothedEngineMs * 0.88 + engElapsed * 0.12;

      let activeId = p.selectedTrackId;
      if (activeId === null || !tracks.some((t) => t.id === activeId)) {
        const hero = tracks.find((t) => t.id === 143);
        if (hero) {
          activeId = hero.id;
        } else if (tracks.length > 0) {
          let best = tracks[0];
          let bestScore = -Infinity;
          for (let i = 0; i < tracks.length; i++) {
            const t = tracks[i];
            const centerDist = Math.hypot(t.footImage.x - 0.5, t.footImage.y - 0.55);
            const score = Math.min(t.ageFrames, 40) * 0.04 - centerDist;
            if (score > bestScore) {
              bestScore = score;
              best = t;
            }
          }
          activeId = best.id;
        } else {
          activeId = null;
        }
      }

      // Refresh index-case BFS only on selection change or throttled 10Hz snapshot (not 60Hz)
      const shouldSnapshot = now - lastSnapshotTime > 100 || activeId !== lastActiveIdRef.current;
      if (shouldSnapshot) {
        lastActiveIdRef.current = activeId;
        lastTraceRef.current =
          activeId !== null
            ? contactGraphRef.current.traceIndexCase(activeId)
            : null;
      }
      const trace = lastTraceRef.current;

      // 1. Batched Voronoi Polygons (cuts 150-500 GPU stroke calls down to ~4)
      if (p.overlays.showVoronoi && cells.length > 0) {
        ctx.save();
        const secondCells: VoronoiCellData[] = [];
        const firstCells: VoronoiCellData[] = [];
        let focusCell: VoronoiCellData | null = null;

        // Batch ALL normal cells into a single GPU path draw
        ctx.beginPath();
        for (let i = 0; i < cells.length; i++) {
          const cell = cells[i];
          const poly = cell.imagePolygon;
          if (poly.length < 3 || cell.areaSqM < 0.05) continue;

          if (cell.trackId === activeId) {
            focusCell = cell;
            continue;
          }
          if (trace?.firstDegreeIds.has(cell.trackId)) {
            firstCells.push(cell);
            continue;
          }
          if (trace?.secondDegreeIds.has(cell.trackId)) {
            secondCells.push(cell);
            continue;
          }

          ctx.moveTo(poly[0].x * width, poly[0].y * height);
          for (let k = 1; k < poly.length; k++) {
            ctx.lineTo(poly[k].x * width, poly[k].y * height);
          }
          ctx.closePath();
        }
        ctx.strokeStyle = 'rgba(240, 242, 245, 0.46)';
        ctx.lineWidth = 0.9 * dpr;
        ctx.stroke();

        const drawGroup = (
          list: VoronoiCellData[],
          fill: string,
          stroke: string,
          lw: number
        ) => {
          if (list.length === 0) return;
          ctx.beginPath();
          for (let i = 0; i < list.length; i++) {
            const poly = list[i].imagePolygon;
            ctx.moveTo(poly[0].x * width, poly[0].y * height);
            for (let k = 1; k < poly.length; k++) {
              ctx.lineTo(poly[k].x * width, poly[k].y * height);
            }
            ctx.closePath();
          }
          ctx.fillStyle = fill;
          ctx.fill();
          ctx.strokeStyle = stroke;
          ctx.lineWidth = lw;
          ctx.stroke();
        };

        drawGroup(
          secondCells,
          'rgba(202, 138, 4, 0.08)',
          'rgba(234, 179, 8, 0.42)',
          1.0 * dpr
        );
        drawGroup(
          firstCells,
          'rgba(245, 158, 11, 0.16)',
          'rgba(245, 158, 11, 0.78)',
          1.25 * dpr
        );
        if (focusCell) {
          drawGroup(
            [focusCell],
            'rgba(232, 85, 72, 0.30)',
            'rgba(240, 101, 88, 0.98)',
            1.8 * dpr
          );
        }
        ctx.restore();
      }

      // 2. Batched Contact Vectors (cuts 900+ dashed draw calls down to 2!)
      if (p.overlays.showContactVectors) {
        const trackMap = new Map<number, TrackedPerson>();
        for (let i = 0; i < tracks.length; i++) {
          trackMap.set(tracks[i].id, tracks[i]);
        }

        const activeEdges = contactGraphRef.current.getActiveEdges();
        ctx.save();
        ctx.setLineDash([4 * dpr, 3 * dpr]);

        // Ambient background vectors (batched into 1 GPU call, capped for clarity & speed)
        ctx.beginPath();
        let bgCount = 0;
        const focusLabels: Array<{ mx: number; my: number; dist: number }> = [];

        for (let i = 0; i < activeEdges.length; i++) {
          const edge = activeEdges[i];
          const involvesFocus = edge.aId === activeId || edge.bId === activeId;
          if (involvesFocus) continue;
          if (bgCount >= MAX_BG_CONTACT_VECTORS) continue;
          const a = trackMap.get(edge.aId);
          const b = trackMap.get(edge.bId);
          if (!a || !b) continue;
          ctx.moveTo(a.footImage.x * width, a.footImage.y * height);
          ctx.lineTo(b.footImage.x * width, b.footImage.y * height);
          bgCount += 1;
        }
        if (bgCount > 0) {
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.40)';
          ctx.lineWidth = 1.0 * dpr;
          ctx.stroke();
        }

        // Focus subject vectors (always 100% rendered, batched into 1 GPU call)
        ctx.beginPath();
        let hasFocusEdges = false;
        for (let i = 0; i < activeEdges.length; i++) {
          const edge = activeEdges[i];
          if (edge.aId !== activeId && edge.bId !== activeId) continue;
          const a = trackMap.get(edge.aId);
          const b = trackMap.get(edge.bId);
          if (!a || !b) continue;
          const ax = a.footImage.x * width;
          const ay = a.footImage.y * height;
          const bx = b.footImage.x * width;
          const by = b.footImage.y * height;
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          hasFocusEdges = true;
          focusLabels.push({
            mx: (ax + bx) * 0.5,
            my: (ay + by) * 0.5 - 4 * dpr,
            dist: edge.currentDistM,
          });
        }
        if (hasFocusEdges) {
          ctx.strokeStyle = 'rgba(239, 68, 68, 0.92)';
          ctx.lineWidth = 1.8 * dpr;
          ctx.stroke();

          ctx.setLineDash([]);
          ctx.font = `${Math.round(9.5 * dpr)}px "JetBrains Mono", monospace`;
          ctx.textAlign = 'center';
          for (let i = 0; i < focusLabels.length; i++) {
            const fl = focusLabels[i];
            ctx.fillStyle = 'rgba(9, 10, 12, 0.82)';
            ctx.fillRect(fl.mx - 20 * dpr, fl.my - 9 * dpr, 40 * dpr, 12 * dpr);
            ctx.fillStyle = '#fca5a5';
            ctx.fillText(`${fl.dist.toFixed(2)}m`, fl.mx, fl.my);
          }
        }
        ctx.restore();
      }

      // 3. Optional Detection Boxes (batched)
      if (p.overlays.showBoxes && tracks.length > 0) {
        ctx.save();
        ctx.lineWidth = 1.1 * dpr;
        ctx.beginPath();
        let focusTrack: TrackedPerson | null = null;
        for (let i = 0; i < tracks.length; i++) {
          const t = tracks[i];
          if (t.id === activeId) {
            focusTrack = t;
            continue;
          }
          ctx.rect(
            t.bbox.xmin * width,
            t.bbox.ymin * height,
            (t.bbox.xmax - t.bbox.xmin) * width,
            (t.bbox.ymax - t.bbox.ymin) * height
          );
        }
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
        ctx.stroke();

        if (focusTrack) {
          ctx.strokeStyle = 'rgba(232, 90, 79, 0.95)';
          ctx.strokeRect(
            focusTrack.bbox.xmin * width,
            focusTrack.bbox.ymin * height,
            (focusTrack.bbox.xmax - focusTrack.bbox.xmin) * width,
            (focusTrack.bbox.ymax - focusTrack.bbox.ymin) * height
          );
        }
        ctx.restore();
      }

      // 4. Crisp De-Cluttered Cell Labels (zero shadowBlur, integer cell occupancy keys)
      if (p.overlays.showLabels && cells.length > 0) {
        ctx.save();
        const basePx = cells.length > 55 ? 8.5 : cells.length > 30 ? 9.4 : 10.5;
        const fontSize = Math.max(8, Math.round(basePx * dpr));
        ctx.font = `500 ${fontSize}px "JetBrains Mono", monospace`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';

        const occupied = new Set<number>();
        const gridW = 46 * dpr;
        const gridH = 24 * dpr;
        const off = Math.max(1, Math.round(dpr));

        const labelOrder = [...cells].sort((a, b) => {
          const prio = (id: number) =>
            id === activeId ? 0 : trace?.firstDegreeIds.has(id) ? 1 : 2;
          return prio(a.trackId) - prio(b.trackId);
        });

        for (let i = 0; i < labelOrder.length; i++) {
          const cell = labelOrder[i];
          if (cell.areaSqM < 0.05) continue;
          const lx = cell.labelImagePos.x * width;
          const ly = cell.labelImagePos.y * height;
          if (
            lx < 16 * dpr ||
            lx > width - 16 * dpr ||
            ly < 14 * dpr ||
            ly > height - 14 * dpr
          ) {
            continue;
          }

          const isFocus = cell.trackId === activeId;
          const isFirst = trace?.firstDegreeIds.has(cell.trackId) ?? false;
          const cellKey = (Math.floor(lx / gridW) << 12) | (Math.floor(ly / gridH) & 0xfff);

          if (!isFocus && cells.length > 28) {
            if (occupied.has(cellKey)) continue;
          }
          occupied.add(cellKey);

          const y1 = ly - fontSize * 0.58;
          const y2 = ly + fontSize * 0.58;
          const areaStr = `${cell.areaSqM.toFixed(2)}m²`;

          ctx.fillStyle = 'rgba(0, 0, 0, 0.92)';
          ctx.fillText(cell.tag, lx + off, y1 + off);
          ctx.fillText(areaStr, lx + off, y2 + off);

          ctx.fillStyle = isFocus
            ? '#f06558'
            : isFirst
              ? '#fbbf24'
              : 'rgba(242, 245, 248, 0.92)';

          ctx.fillText(cell.tag, lx, y1);
          ctx.fillText(areaStr, lx, y2);
        }
        ctx.restore();
      }

      // 5. Throttled React HUD snapshot (~10 Hz)
      if (shouldSnapshot) {
        lastSnapshotTime = now;
        const n = cells.length;
        const avgArea =
          n > 0 ? cells.reduce((s, c) => s + c.areaSqM, 0) / n : 0;
        const sortedR = cells.map((c) => c.effectiveRadiusM).sort((a, b) => a - b);
        const medianR = n > 0 ? sortedR[Math.floor(n / 2)] : 0;
        const activeContacts = contactGraphRef.current.getActiveEdgeCount();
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
          engineMs: smoothedEngineMs,
        });
      }
    };

    scheduleNext();
    return () => {
      running = false;
      if (rafId) cancelAnimationFrame(rafId);
      document.removeEventListener('visibilitychange', handleVisibilityChange);
    };
  }, [contactGraphRef, detectionSeqRef, latestDetectionsRef, visionClient, wsClient]);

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
