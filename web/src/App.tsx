import { useCallback, useEffect, useRef, useState } from 'react';
import { PanelRightClose, PanelRightOpen } from 'lucide-react';
import { createDefaultCalibration } from './engine/homography';
import { CCTV_FEEDS, type CctvFeedId } from './engine/cctvFeeds';
import { ContactGraphEngine, DEFAULT_CONTACT_CONFIG } from './engine/contactGraph';
import type {
  ContactTraceConfig,
  CrowdTelemetry,
  Detection,
  HomographyCalibration,
  IndexTraceResult,
  VoronoiCellData,
} from './engine/types';
import {
  BROWSER_MODELS,
  DEFAULT_HF_SPACE_URL,
  DEFAULT_SPACE_MODELS,
  IS_NATIVE_HF_SPACE,
  type BrowserModelId,
  type SpaceModelKey,
  type SpaceModelMeta,
} from './vision/models';
import { BrowserVisionClient, type VisionStatus } from './vision/visionClient';
import {
  analyzeImageOnSpace,
  checkSpaceHealth,
  renderAnnotatedMp4OnSpace,
  streamAnalyzeVideoOnSpace,
  type SpaceVideoAnalysisResponse,
  type StreamProgressEvent,
} from './vision/spaceClient';
import { HudOverlay, StatusFooterBar } from './components/HudOverlay';
import { CalibrationOverlay } from './components/CalibrationOverlay';
import {
  ControlSidebar,
  type InferenceBackend,
  type InputSourceMode,
  type OverlayOptions,
} from './components/ControlSidebar';
import { ViewportCanvas } from './components/ViewportCanvas';
import type { TimelinePoint } from './components/ExposureTimeline';

function downloadBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function downloadText(filename: string, content: string, mime: string): void {
  downloadBlob(filename, new Blob([content], { type: mime }));
}

export function App() {
  // On Hugging Face Spaces, launch directly into real PETS 2009 CCTV + native Space SOTA
  const [sourceMode, setSourceMode] = useState<InputSourceMode>(
    IS_NATIVE_HF_SPACE ? 'video' : 'simulation'
  );
  const [inferenceBackend, setInferenceBackend] = useState<InferenceBackend>(
    IS_NATIVE_HF_SPACE ? 'hf-space' : 'hf-space'
  );
  const [browserModelId, setBrowserModelId] = useState<BrowserModelId>(
    'onnx-community/dfine_n_coco-ONNX'
  );
  const [spaceModelKey, setSpaceModelKey] = useState<SpaceModelKey>(
    IS_NATIVE_HF_SPACE ? 'dfine-small' : 'dfine-nano'
  );
  const [spaceModels, setSpaceModels] =
    useState<SpaceModelMeta[]>(DEFAULT_SPACE_MODELS);
  const [confidence, setConfidence] = useState<number>(0.24);
  const [sahiTiled, setSahiTiled] = useState<boolean>(true);
  const [mediaAspect, setMediaAspect] = useState<number>(16 / 9);
  const viewportWrapRef = useRef<HTMLDivElement | null>(null);
  const [stageBox, setStageBox] = useState<{ w: number; h: number } | null>(null);

  const [visionStatus, setVisionStatus] = useState<VisionStatus>({
    state: 'idle',
    progress: 0,
    message: 'Select Browser WebGPU to load client-side ONNX weights',
  });
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);

  // Hugging Face Space native state
  const [spaceUrl, setSpaceUrl] = useState<string>(DEFAULT_HF_SPACE_URL);
  const [spaceHealth, setSpaceHealth] = useState<
    'unknown' | 'checking' | 'online' | 'offline'
  >('checking');
  const [spaceDevice, setSpaceDevice] = useState<string>('cpu');
  const [spaceModelLabel, setSpaceModelLabel] = useState<string>('D-FINE Nano');
  const [spaceAnalysis, setSpaceAnalysis] =
    useState<SpaceVideoAnalysisResponse | null>(null);
  const [isAnalyzingSpace, setIsAnalyzingSpace] = useState(false);
  const [isRenderingMp4, setIsRenderingMp4] = useState(false);
  const [streamProgress, setStreamProgress] =
    useState<StreamProgressEvent | null>(null);

  // Media & playback state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const currentMediaFileRef = useRef<File | null>(null);
  const lastObjectUrlRef = useRef<string | null>(null);
  const feedRequestIdRef = useRef<number>(0);
  const [videoEl, setVideoEl] = useState<HTMLVideoElement | null>(null);
  const [imageEl, setImageEl] = useState<HTMLImageElement | null>(null);
  const [mediaFileName, setMediaFileName] = useState<string | null>(null);
  const [mediaIsImage, setMediaIsImage] = useState(false);
  const [activeCctvFeedId, setActiveCctvFeedId] = useState<CctvFeedId | null>(
    IS_NATIVE_HF_SPACE ? 'shibuya' : null
  );
  const [paused, setPaused] = useState(false);
  const [simCount, setSimCount] = useState(48);
  const [resetCounter, setResetCounter] = useState(0);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  // Geometry & contact tracing configuration
  const [calibration, setCalibration] = useState<HomographyCalibration>(() =>
    IS_NATIVE_HF_SPACE ? CCTV_FEEDS[0].calibration : createDefaultCalibration()
  );
  const [calibrating, setCalibrating] = useState(false);
  const [config, setConfig] = useState<ContactTraceConfig>(
    DEFAULT_CONTACT_CONFIG
  );
  const [overlays, setOverlays] = useState<OverlayOptions>({
    showVoronoi: true,
    showLabels: true,
    showContactVectors: true,
    showBoxes: false,
  });

  // Live telemetry & exposure timeline
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(143);
  const [telemetry, setTelemetry] = useState<CrowdTelemetry>({
    population: 0,
    avgAreaSqM: 0,
    medianRadiusM: 0,
    dominantZone: 'SOCIAL',
    barIndex: 0,
    activeContacts: 0,
    confirmedExposures: 0,
    fps: 60,
  });
  const [selectedCell, setSelectedCell] = useState<VoronoiCellData | null>(null);
  const [trace, setTrace] = useState<IndexTraceResult | null>(null);
  const [timeline, setTimeline] = useState<TimelinePoint[]>([]);
  const lastTimelineSampleRef = useRef<number>(0);

  const contactGraphRef = useRef<ContactGraphEngine>(
    new ContactGraphEngine(DEFAULT_CONTACT_CONFIG)
  );
  const latestDetectionsRef = useRef<Detection[]>([]);
  const visionClientRef = useRef<BrowserVisionClient | null>(null);
  if (!visionClientRef.current) {
    visionClientRef.current = new BrowserVisionClient();
  }

  // Wire worker callbacks once
  useEffect(() => {
    const client = visionClientRef.current!;
    client.onStatus((status) => setVisionStatus(status));
    client.onDetections(({ detections, inferenceMs: ms }) => {
      latestDetectionsRef.current = detections;
      setInferenceMs(ms);
    });
    return () => {
      client.dispose();
    };
  }, []);

  // Auto-ping HF Space on mount so native status & model list populate immediately
  const handleCheckSpace = useCallback(async () => {
    setSpaceHealth('checking');
    try {
      const res = await checkSpaceHealth(spaceUrl);
      setSpaceHealth('online');
      setSpaceDevice(res.device || 'cpu');
      setSpaceModelLabel(res.model);
      if (res.models && res.models.length > 0) {
        setSpaceModels(res.models);
      }
    } catch {
      setSpaceHealth('offline');
    }
  }, [spaceUrl]);

  useEffect(() => {
    void handleCheckSpace();
  }, [handleCheckSpace]);

  // Keep media stage locked to exact natural aspect ratio inside <main> (zero stretching/compression)
  useEffect(() => {
    const el = viewportWrapRef.current;
    if (!el) return;

    const recompute = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      const isDesktop = window.innerWidth >= 1024;
      if (!isDesktop) {
        const w = rect.width;
        const h = Math.min(window.innerHeight * 0.65, w / mediaAspect);
        setStageBox({ w: Math.round(h * mediaAspect), h: Math.round(h) });
        return;
      }
      const containerAspect = rect.width / rect.height;
      if (containerAspect > mediaAspect) {
        const h = rect.height;
        setStageBox({ w: Math.round(h * mediaAspect), h: Math.round(h) });
      } else {
        const w = rect.width;
        setStageBox({ w: Math.round(w), h: Math.round(w / mediaAspect) });
      }
    };

    recompute();
    const ro = new ResizeObserver(recompute);
    ro.observe(el);
    window.addEventListener('resize', recompute);
    return () => {
      ro.disconnect();
      window.removeEventListener('resize', recompute);
    };
  }, [mediaAspect, sidebarOpen]);

  // Load browser SOTA model when entering browser inference backend
  useEffect(() => {
    if (sourceMode !== 'simulation' && inferenceBackend === 'browser') {
      const spec = BROWSER_MODELS.find((m) => m.id === browserModelId);
      visionClientRef.current?.loadModel(
        browserModelId,
        spec?.dtype ?? 'fp32',
        true
      );
    }
  }, [sourceMode, inferenceBackend, browserModelId]);

  // Manage webcam lifecycle
  useEffect(() => {
    if (sourceMode !== 'webcam') return;
    let stream: MediaStream | null = null;
    let cancelled = false;

    navigator.mediaDevices
      ?.getUserMedia({ video: { facingMode: 'environment' }, audio: false })
      .then((s) => {
        if (cancelled) {
          s.getTracks().forEach((t) => t.stop());
          return;
        }
        stream = s;
        const vid = videoRef.current;
        if (vid) {
          vid.srcObject = s;
          vid.play().catch(() => {});
          setVideoEl(vid);
        }
      })
      .catch(() => {
        setVisionStatus({
          state: 'error',
          progress: 0,
          message: 'Webcam permission denied or unavailable',
        });
      });

    return () => {
      cancelled = true;
      stream?.getTracks().forEach((t) => t.stop());
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
    };
  }, [sourceMode]);

  const runLiveSpaceInference = useCallback(
    async (file: File, isImg: boolean, key: SpaceModelKey) => {
      setIsAnalyzingSpace(true);
      setStreamProgress({
        statusMessage: `Connecting to ${key}...`,
        processed: 0,
        total: 1,
        percent: 5,
        lastCount: 0,
        lastInferenceMs: 0,
      });
      try {
        if (isImg) {
          const res = await analyzeImageOnSpace(
            spaceUrl,
            file,
            key,
            confidence,
            sahiTiled
          );
          latestDetectionsRef.current = res.detections;
          setInferenceMs(res.inferenceMs);
          setSpaceModelLabel(res.model);
          setSpaceHealth('online');
        } else {
          const res = await streamAnalyzeVideoOnSpace(
            spaceUrl,
            file,
            key,
            6,
            confidence,
            sahiTiled,
            (ev) => {
              setStreamProgress(ev);
              if (ev.lastInferenceMs > 0) setInferenceMs(ev.lastInferenceMs);
            },
            (partial) => {
              setSpaceAnalysis(partial);
              setSpaceModelLabel(partial.model);
            }
          );
          setSpaceAnalysis(res);
          setSpaceModelLabel(res.model);
          setSpaceHealth('online');
        }
      } catch (err) {
        setSpaceHealth('offline');
        setVisionStatus({
          state: 'error',
          progress: 0,
          message:
            err instanceof Error ? err.message : 'HF Space inference error',
        });
      } finally {
        setIsAnalyzingSpace(false);
        setStreamProgress(null);
      }
    },
    [confidence, sahiTiled, spaceUrl]
  );

  // Switch between bundled real CCTV feeds (Shibuya, Oxford, Zurich, PETS 2009)
  const handleSelectCctvFeed = useCallback(async (feedId: CctvFeedId) => {
    const reqId = ++feedRequestIdRef.current;
    const feed = CCTV_FEEDS.find((f) => f.id === feedId) ?? CCTV_FEEDS[0];

    if (lastObjectUrlRef.current) {
      URL.revokeObjectURL(lastObjectUrlRef.current);
      lastObjectUrlRef.current = null;
    }

    setActiveCctvFeedId(feed.id);
    setCalibration(feed.calibration);
    setConfidence(feed.defaultConfidence);
    setSpaceModelKey(feed.defaultModelKey);
    setSahiTiled(feed.defaultTiled);
    setConfig((prev) => ({
      ...prev,
      maxVoronoiRadiusM: feed.defaultMaxVoronoiRadiusM,
    }));
    setSourceMode('video');
    setImageEl(null);
    setMediaIsImage(false);
    setMediaFileName(`${feed.camCode} • ${feed.name} (${feed.location})`);
    setSelectedTrackId(null);
    setResetCounter((c) => c + 1);
    setTimeline([]);
    setSpaceAnalysis(null);

    const vid = videoRef.current;
    if (vid) {
      vid.srcObject = null;
      vid.src = feed.videoUrl;
      vid.loop = true;
      vid.muted = true;
      vid.play().catch(() => {});
      setVideoEl(vid);
    }

    // Load pre-computed real D-FINE SOTA detections immediately (0ms wait)
    try {
      const jsonResp = await fetch(feed.precomputedJsonUrl);
      if (reqId !== feedRequestIdRef.current) return;
      if (jsonResp.ok) {
        const cached = (await jsonResp.json()) as SpaceVideoAnalysisResponse;
        if (reqId !== feedRequestIdRef.current) return;
        setSpaceAnalysis(cached);
        setSpaceModelLabel(cached.model);
      }
    } catch {
      // Fallback gracefully if precomputed JSON unavailable
    }

    // Stage File blob so user can re-run live with another SOTA model or export MP4
    try {
      const resp = await fetch(feed.videoUrl);
      if (reqId !== feedRequestIdRef.current) return;
      const blob = await resp.blob();
      if (reqId !== feedRequestIdRef.current) return;
      currentMediaFileRef.current = new File([blob], `${feed.id}.mp4`, {
        type: 'video/mp4',
      });
    } catch {
      // Ignore
    }
  }, []);

  // Auto-load Shibuya Scramble Crossing immediately on Hugging Face Spaces
  const didAutoLoadSpaceSample = useRef(false);
  useEffect(() => {
    if (IS_NATIVE_HF_SPACE && !didAutoLoadSpaceSample.current) {
      didAutoLoadSpaceSample.current = true;
      void handleSelectCctvFeed('shibuya');
    }
  }, [handleSelectCctvFeed]);

  // Revoke any active object URL on unmount
  useEffect(() => {
    return () => {
      if (lastObjectUrlRef.current) {
        URL.revokeObjectURL(lastObjectUrlRef.current);
      }
    };
  }, []);

  const handleUploadMedia = useCallback(
    async (file: File) => {
      feedRequestIdRef.current += 1;
      if (lastObjectUrlRef.current) {
        URL.revokeObjectURL(lastObjectUrlRef.current);
      }
      const url = URL.createObjectURL(file);
      lastObjectUrlRef.current = url;

      const isImg = file.type.startsWith('image/');
      currentMediaFileRef.current = file;
      setActiveCctvFeedId(null);
      setMediaFileName(file.name);
      setMediaIsImage(isImg);
      setSelectedTrackId(null);
      setSpaceAnalysis(null);
      setResetCounter((c) => c + 1);
      setTimeline([]);

      if (isImg) {
        const img = new Image();
        img.onload = () => {
          setImageEl(img);
          setVideoEl(null);
        };
        img.src = url;
        setCalibration(createDefaultCalibration());
      } else {
        setImageEl(null);
        const vid = videoRef.current;
        if (vid) {
          vid.srcObject = null;
          vid.src = url;
          vid.loop = true;
          vid.muted = true;
          vid.play().catch(() => {});
          setVideoEl(vid);
        }
      }

      if (inferenceBackend === 'hf-space') {
        await runLiveSpaceInference(file, isImg, spaceModelKey);
      }
    },
    [inferenceBackend, runLiveSpaceInference, spaceModelKey]
  );

  const handleRunSpaceStream = useCallback(async () => {
    const file = currentMediaFileRef.current;
    if (!file) return;
    await runLiveSpaceInference(file, mediaIsImage, spaceModelKey);
  }, [mediaIsImage, runLiveSpaceInference, spaceModelKey]);

  const handleRenderMp4 = useCallback(async () => {
    const file = currentMediaFileRef.current;
    if (!file || mediaIsImage) return;
    setIsRenderingMp4(true);
    try {
      const blob = await renderAnnotatedMp4OnSpace(
        spaceUrl,
        file,
        calibration,
        config,
        spaceModelKey,
        confidence
      );
      downloadBlob('contact-trace-annotated.mp4', blob);
    } catch (err) {
      setVisionStatus({
        state: 'error',
        progress: 0,
        message: err instanceof Error ? err.message : 'MP4 render failed',
      });
    } finally {
      setIsRenderingMp4(false);
    }
  }, [calibration, confidence, config, mediaIsImage, spaceModelKey, spaceUrl]);

  const handleTogglePause = useCallback(() => {
    setPaused((prev) => {
      const next = !prev;
      const vid = videoRef.current;
      if (vid && sourceMode === 'video' && !mediaIsImage) {
        if (next) vid.pause();
        else vid.play().catch(() => {});
      }
      return next;
    });
  }, [mediaIsImage, sourceMode]);

  const engineBadge =
    sourceMode === 'simulation'
      ? 'SIMULATOR • SOCIAL-FORCE'
      : inferenceBackend === 'hf-space'
        ? `HF SPACE • ${spaceModelLabel.toUpperCase()}`
        : `${
            BROWSER_MODELS.find((m) => m.id === browserModelId)?.name.toUpperCase() ??
            'D-FINE'
          } • ${(visionStatus.device ?? 'WEBGPU').toUpperCase()}`;

  return (
    <div className="flex min-h-[100dvh] lg:h-[100dvh] w-full flex-col lg:flex-row lg:overflow-hidden bg-[#060709]">
      <video ref={videoRef} playsInline muted className="hidden" />

      {/* Responsive Aspect-Preserving Tactical Viewport + Non-Overlapping Footer */}
      <main className="flex w-full lg:flex-1 flex-col overflow-hidden bg-[#060709]">
        <div
          ref={viewportWrapRef}
          className="relative flex flex-1 w-full items-center justify-center overflow-hidden bg-[#060709] min-h-[260px] sm:min-h-[360px] lg:min-h-0"
        >
          <div
            className="relative overflow-hidden bg-[#090a0c] shadow-2xl"
            style={
              stageBox
                ? { width: `${stageBox.w}px`, height: `${stageBox.h}px` }
                : { width: '100%', aspectRatio: String(mediaAspect) }
            }
          >
            <ViewportCanvas
              sourceMode={sourceMode}
              inferenceBackend={inferenceBackend}
              videoEl={videoEl}
              imageEl={imageEl}
              visionClient={visionClientRef.current}
              latestDetectionsRef={latestDetectionsRef}
              spaceAnalysis={spaceAnalysis}
              calibration={calibration}
              config={config}
              confidence={confidence}
              overlays={overlays}
              paused={paused}
              simCount={simCount}
              resetCounter={resetCounter}
              selectedTrackId={selectedTrackId}
              onSelectTrack={setSelectedTrackId}
              onMediaAspectChange={setMediaAspect}
              contactGraphRef={contactGraphRef}
              onFrameSnapshot={({ telemetry: t, selectedCell: sc, trace: tr }) => {
                setTelemetry(t);
                setSelectedCell(sc);
                setTrace(tr);
                const now = performance.now();
                if (now - lastTimelineSampleRef.current > 450) {
                  lastTimelineSampleRef.current = now;
                  setTimeline((prev) => {
                    const next = [
                      ...prev,
                      { contacts: t.activeContacts, barIndex: t.barIndex },
                    ];
                    return next.length > 56 ? next.slice(next.length - 56) : next;
                  });
                }
              }}
            />

            {calibrating && (
              <CalibrationOverlay
                calibration={calibration}
                onChange={setCalibration}
                onDone={() => setCalibrating(false)}
              />
            )}
          </div>

          <HudOverlay telemetry={telemetry} selectedCell={selectedCell} />

          <button
            type="button"
            onClick={() => setSidebarOpen((v) => !v)}
            title={sidebarOpen ? 'Hide controls' : 'Show controls'}
            className="hidden lg:flex absolute top-4 right-4 z-20 rounded-md border border-white/15 bg-black/70 p-2 text-zinc-200 backdrop-blur-md hover:bg-zinc-900 hover:text-white transition-colors"
          >
            {sidebarOpen ? (
              <PanelRightClose className="h-4 w-4" />
            ) : (
              <PanelRightOpen className="h-4 w-4" />
            )}
          </button>
        </div>

        <StatusFooterBar
          telemetry={telemetry}
          engineBadge={engineBadge}
          inferenceMs={sourceMode === 'simulation' ? null : inferenceMs}
        />
      </main>

      {sidebarOpen && (
        <ControlSidebar
          sourceMode={sourceMode}
          onSourceModeChange={(mode) => {
            setSourceMode(mode);
            setPaused(false);
            setResetCounter((c) => c + 1);
            setTimeline([]);
            if (mode === 'webcam') {
              setInferenceBackend('browser');
              setCalibration(createDefaultCalibration());
            } else if (mode === 'simulation') {
              setCalibration(createDefaultCalibration());
            } else if (mode === 'video' && !mediaFileName) {
              void handleSelectCctvFeed('shibuya');
            }
          }}
          inferenceBackend={inferenceBackend}
          onInferenceBackendChange={setInferenceBackend}
          browserModelId={browserModelId}
          onBrowserModelChange={setBrowserModelId}
          spaceModelKey={spaceModelKey}
          onSpaceModelChange={setSpaceModelKey}
          spaceModels={spaceModels}
          confidence={confidence}
          onConfidenceChange={setConfidence}
          sahiTiled={sahiTiled}
          onSahiTiledChange={setSahiTiled}
          visionStatus={visionStatus}
          spaceUrl={spaceUrl}
          onSpaceUrlChange={setSpaceUrl}
          spaceHealth={spaceHealth}
          spaceDevice={spaceDevice}
          onCheckSpace={handleCheckSpace}
          onUploadMedia={handleUploadMedia}
          activeCctvFeedId={activeCctvFeedId}
          onSelectCctvFeed={handleSelectCctvFeed}
          onRunSpaceStream={handleRunSpaceStream}
          onRenderMp4={handleRenderMp4}
          isAnalyzingSpace={isAnalyzingSpace}
          isRenderingMp4={isRenderingMp4}
          streamProgress={streamProgress}
          mediaFileName={mediaFileName}
          mediaIsImage={mediaIsImage}
          paused={paused}
          onTogglePause={handleTogglePause}
          onResetSession={() => {
            setResetCounter((c) => c + 1);
            setTimeline([]);
          }}
          simCount={simCount}
          onSimCountChange={setSimCount}
          config={config}
          onConfigChange={(patch) =>
            setConfig((prev) => ({ ...prev, ...patch }))
          }
          calibration={calibration}
          onCalibrationChange={setCalibration}
          calibrating={calibrating}
          onToggleCalibrating={() => setCalibrating((v) => !v)}
          overlays={overlays}
          onOverlaysChange={(patch) =>
            setOverlays((prev) => ({ ...prev, ...patch }))
          }
          timeline={timeline}
          trace={trace}
          onSelectTrack={setSelectedTrackId}
          onExportJSON={() =>
            downloadText(
              'contact-trace-report.json',
              contactGraphRef.current.exportJSON(),
              'application/json'
            )
          }
          onExportCSV={() =>
            downloadText(
              'contact-trace-pairs.csv',
              contactGraphRef.current.exportCSV(),
              'text/csv'
            )
          }
        />
      )}
    </div>
  );
}
