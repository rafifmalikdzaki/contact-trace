import { useCallback, useEffect, useRef, useState } from 'react';
import { PanelRightClose, PanelRightOpen } from 'lucide-react';
import {
  createDefaultCalibration,
  createPets2009Calibration,
} from './engine/homography';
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
  type BrowserModelId,
} from './vision/models';
import { BrowserVisionClient, type VisionStatus } from './vision/visionClient';
import {
  analyzeVideoOnSpace,
  checkSpaceHealth,
  type SpaceVideoAnalysisResponse,
} from './vision/spaceClient';
import { HudOverlay } from './components/HudOverlay';
import { CalibrationOverlay } from './components/CalibrationOverlay';
import {
  ControlSidebar,
  type InferenceBackend,
  type InputSourceMode,
  type OverlayOptions,
} from './components/ControlSidebar';
import { ViewportCanvas } from './components/ViewportCanvas';

function downloadText(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function App() {
  const [sourceMode, setSourceMode] = useState<InputSourceMode>('simulation');
  const [inferenceBackend, setInferenceBackend] =
    useState<InferenceBackend>('browser');
  const [modelId, setModelId] = useState<BrowserModelId>(
    'onnx-community/dfine_n_coco-ONNX'
  );
  const [visionStatus, setVisionStatus] = useState<VisionStatus>({
    state: 'idle',
    progress: 0,
    message: 'Select Video or Webcam to load SOTA weights',
  });
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);

  // Hugging Face Space state
  const [spaceUrl, setSpaceUrl] = useState<string>(DEFAULT_HF_SPACE_URL);
  const [spaceHealth, setSpaceHealth] = useState<
    'unknown' | 'checking' | 'online' | 'offline'
  >('unknown');
  const [spaceModelName, setSpaceModelName] = useState<string>('');
  const [spaceAnalysis, setSpaceAnalysis] =
    useState<SpaceVideoAnalysisResponse | null>(null);
  const [isAnalyzingSpace, setIsAnalyzingSpace] = useState(false);

  // Media & playback state
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const currentVideoFileRef = useRef<File | null>(null);
  const [videoEl, setVideoEl] = useState<HTMLVideoElement | null>(null);
  const [videoFileName, setVideoFileName] = useState<string | null>(null);
  const [paused, setPaused] = useState(false);
  const [simCount, setSimCount] = useState(48);
  const [resetCounter, setResetCounter] = useState(0);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  // Geometry & contact tracing configuration
  const [calibration, setCalibration] = useState<HomographyCalibration>(() =>
    createDefaultCalibration()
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

  // Live telemetry & focus subject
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

  // Load browser SOTA model automatically when entering Video/Webcam + browser backend
  useEffect(() => {
    if (sourceMode !== 'simulation' && inferenceBackend === 'browser') {
      const spec = BROWSER_MODELS.find((m) => m.id === modelId);
      visionClientRef.current?.loadModel(modelId, spec?.dtype ?? 'fp32', true);
    }
  }, [sourceMode, inferenceBackend, modelId]);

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

  const handleCheckSpace = useCallback(async () => {
    setSpaceHealth('checking');
    try {
      const res = await checkSpaceHealth(spaceUrl);
      setSpaceHealth('online');
      setSpaceModelName(`${res.model} (${res.device})`);
    } catch {
      setSpaceHealth('offline');
      setSpaceModelName('');
    }
  }, [spaceUrl]);

  const runSpaceInferenceForFile = useCallback(
    async (file: File, cal: HomographyCalibration) => {
      setIsAnalyzingSpace(true);
      try {
        const result = await analyzeVideoOnSpace(spaceUrl, file, cal, 6, 0.35);
        setSpaceAnalysis(result);
        setSpaceHealth('online');
        setSpaceModelName(result.model);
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
      }
    },
    [spaceUrl]
  );

  const handleUploadVideo = useCallback(
    async (file: File) => {
      currentVideoFileRef.current = file;
      setVideoFileName(file.name);
      setSpaceAnalysis(null);
      setResetCounter((c) => c + 1);

      const url = URL.createObjectURL(file);
      const vid = videoRef.current;
      if (vid) {
        vid.srcObject = null;
        vid.src = url;
        vid.loop = true;
        vid.muted = true;
        vid.play().catch(() => {});
        setVideoEl(vid);
      }

      if (inferenceBackend === 'hf-space') {
        await runSpaceInferenceForFile(file, calibration);
      }
    },
    [calibration, inferenceBackend, runSpaceInferenceForFile]
  );

  const handleLoadSampleCCTV = useCallback(async () => {
    const sampleCal = createPets2009Calibration();
    setCalibration(sampleCal);
    setSpaceAnalysis(null);
    setResetCounter((c) => c + 1);
    setVideoFileName('cctv-plaza.mp4 (PETS 2009)');

    const sampleUrl = './samples/cctv-plaza.mp4';
    const vid = videoRef.current;
    if (vid) {
      vid.srcObject = null;
      vid.src = sampleUrl;
      vid.loop = true;
      vid.muted = true;
      vid.play().catch(() => {});
      setVideoEl(vid);
    }

    try {
      const resp = await fetch(sampleUrl);
      const blob = await resp.blob();
      const file = new File([blob], 'cctv-plaza.mp4', { type: 'video/mp4' });
      currentVideoFileRef.current = file;
      if (inferenceBackend === 'hf-space') {
        await runSpaceInferenceForFile(file, sampleCal);
      }
    } catch {
      // Sample still plays locally even if fetch-to-File fails
    }
  }, [inferenceBackend, runSpaceInferenceForFile]);

  const handleAnalyzeCurrentOnSpace = useCallback(async () => {
    const file = currentVideoFileRef.current;
    if (!file) return;
    await runSpaceInferenceForFile(file, calibration);
  }, [calibration, runSpaceInferenceForFile]);

  const handleTogglePause = useCallback(() => {
    setPaused((prev) => {
      const next = !prev;
      const vid = videoRef.current;
      if (vid && sourceMode === 'video') {
        if (next) vid.pause();
        else vid.play().catch(() => {});
      }
      return next;
    });
  }, [sourceMode]);

  const engineBadge =
    sourceMode === 'simulation'
      ? 'SIMULATOR • SOCIAL-FORCE'
      : inferenceBackend === 'hf-space'
        ? `HF SPACE • ${spaceModelName || 'RF-DETR / D-FINE'}`
        : `${
            BROWSER_MODELS.find((m) => m.id === modelId)?.name.toUpperCase() ??
            'D-FINE'
          } • ${(visionStatus.device ?? 'WEBGPU').toUpperCase()}`;

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#090a0c]">
      {/* Hidden video element powering Canvas frames for Video & Webcam modes */}
      <video ref={videoRef} playsInline muted className="hidden" />

      {/* Main Tactical Viewport */}
      <main className="relative flex-1 overflow-hidden bg-[#090a0c]">
        <ViewportCanvas
          sourceMode={sourceMode}
          inferenceBackend={inferenceBackend}
          videoEl={videoEl}
          visionClient={visionClientRef.current}
          latestDetectionsRef={latestDetectionsRef}
          spaceAnalysis={spaceAnalysis}
          calibration={calibration}
          config={config}
          overlays={overlays}
          paused={paused}
          simCount={simCount}
          resetCounter={resetCounter}
          selectedTrackId={selectedTrackId}
          onSelectTrack={setSelectedTrackId}
          contactGraphRef={contactGraphRef}
          onFrameSnapshot={({ telemetry: t, selectedCell: sc, trace: tr }) => {
            setTelemetry(t);
            setSelectedCell(sc);
            setTrace(tr);
          }}
        />

        <HudOverlay
          telemetry={telemetry}
          selectedCell={selectedCell}
          engineBadge={engineBadge}
          inferenceMs={sourceMode === 'simulation' ? null : inferenceMs}
        />

        {calibrating && (
          <CalibrationOverlay
            calibration={calibration}
            onChange={setCalibration}
            onDone={() => setCalibrating(false)}
          />
        )}

        {/* Sidebar Collapse/Expand Floating Toggle */}
        <button
          type="button"
          onClick={() => setSidebarOpen((v) => !v)}
          title={sidebarOpen ? 'Hide controls' : 'Show controls'}
          className="absolute top-4 right-4 z-20 rounded-md border border-white/15 bg-black/70 p-2 text-zinc-200 backdrop-blur-md hover:bg-zinc-900 hover:text-white transition-colors"
        >
          {sidebarOpen ? (
            <PanelRightClose className="h-4 w-4" />
          ) : (
            <PanelRightOpen className="h-4 w-4" />
          )}
        </button>
      </main>

      {/* Right Control & Contact Graph Drawer */}
      {sidebarOpen && (
        <ControlSidebar
          sourceMode={sourceMode}
          onSourceModeChange={(mode) => {
            setSourceMode(mode);
            setPaused(false);
            setResetCounter((c) => c + 1);
            if (mode === 'webcam') setInferenceBackend('browser');
          }}
          inferenceBackend={inferenceBackend}
          onInferenceBackendChange={setInferenceBackend}
          modelId={modelId}
          onModelChange={setModelId}
          visionStatus={visionStatus}
          spaceUrl={spaceUrl}
          onSpaceUrlChange={setSpaceUrl}
          spaceHealth={spaceHealth}
          spaceModelName={spaceModelName}
          onCheckSpace={handleCheckSpace}
          onUploadVideo={handleUploadVideo}
          onLoadSampleCCTV={handleLoadSampleCCTV}
          onAnalyzeCurrentOnSpace={handleAnalyzeCurrentOnSpace}
          isAnalyzingSpace={isAnalyzingSpace}
          videoFileName={videoFileName}
          paused={paused}
          onTogglePause={handleTogglePause}
          onResetSession={() => setResetCounter((c) => c + 1)}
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
