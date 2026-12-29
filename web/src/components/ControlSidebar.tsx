import {
  Activity,
  Camera,
  Cloud,
  Cpu,
  Crosshair,
  Film,
  Pause,
  Play,
  RotateCcw,
  SlidersHorizontal,
  Upload,
} from 'lucide-react';
import { BROWSER_MODELS, type BrowserModelId } from '../vision/models';
import type { VisionStatus } from '../vision/visionClient';
import type {
  ContactTraceConfig,
  HomographyCalibration,
  IndexTraceResult,
} from '../engine/types';
import { ContactGraphPanel } from './ContactGraphPanel';

export type InputSourceMode = 'simulation' | 'video' | 'webcam';
export type InferenceBackend = 'browser' | 'hf-space';

export interface OverlayOptions {
  showVoronoi: boolean;
  showLabels: boolean;
  showContactVectors: boolean;
  showBoxes: boolean;
}

interface ControlSidebarProps {
  sourceMode: InputSourceMode;
  onSourceModeChange: (mode: InputSourceMode) => void;
  inferenceBackend: InferenceBackend;
  onInferenceBackendChange: (backend: InferenceBackend) => void;
  modelId: BrowserModelId;
  onModelChange: (id: BrowserModelId) => void;
  visionStatus: VisionStatus;
  spaceUrl: string;
  onSpaceUrlChange: (url: string) => void;
  spaceHealth: 'unknown' | 'checking' | 'online' | 'offline';
  spaceModelName: string;
  onCheckSpace: () => void;
  onUploadVideo: (file: File) => void;
  onLoadSampleCCTV: () => void;
  onAnalyzeCurrentOnSpace: () => void;
  isAnalyzingSpace: boolean;
  videoFileName: string | null;
  paused: boolean;
  onTogglePause: () => void;
  onResetSession: () => void;
  simCount: number;
  onSimCountChange: (n: number) => void;
  config: ContactTraceConfig;
  onConfigChange: (patch: Partial<ContactTraceConfig>) => void;
  calibration: HomographyCalibration;
  onCalibrationChange: (next: HomographyCalibration) => void;
  calibrating: boolean;
  onToggleCalibrating: () => void;
  overlays: OverlayOptions;
  onOverlaysChange: (patch: Partial<OverlayOptions>) => void;
  trace: IndexTraceResult | null;
  onSelectTrack: (trackId: number) => void;
  onExportJSON: () => void;
  onExportCSV: () => void;
}

export function ControlSidebar(props: ControlSidebarProps) {
  const {
    sourceMode,
    onSourceModeChange,
    inferenceBackend,
    onInferenceBackendChange,
    modelId,
    onModelChange,
    visionStatus,
    spaceUrl,
    onSpaceUrlChange,
    spaceHealth,
    spaceModelName,
    onCheckSpace,
    onUploadVideo,
    onLoadSampleCCTV,
    onAnalyzeCurrentOnSpace,
    isAnalyzingSpace,
    videoFileName,
    paused,
    onTogglePause,
    onResetSession,
    simCount,
    onSimCountChange,
    config,
    onConfigChange,
    calibration,
    onCalibrationChange,
    calibrating,
    onToggleCalibrating,
    overlays,
    onOverlaysChange,
    trace,
    onSelectTrack,
    onExportJSON,
    onExportCSV,
  } = props;

  return (
    <aside className="flex h-full w-full sm:w-[340px] flex-col border-l border-zinc-800/90 bg-[#0d0f13] text-zinc-200">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-zinc-800/90 px-4 py-3">
        <div className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-full bg-[#e85a4f] shadow-[0_0_8px_#e85a4f]" />
          <div>
            <h1 className="font-mono text-xs font-bold tracking-widest text-white uppercase">
              Contact-Trace
            </h1>
            <p className="font-mono text-[10px] text-zinc-400">
              SOTA Proxemics & Exposure Engine
            </p>
          </div>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onTogglePause}
            title={paused ? 'Resume' : 'Pause'}
            className="rounded-md border border-zinc-700/80 bg-zinc-900 p-1.5 text-zinc-300 hover:bg-zinc-800 hover:text-white transition-colors"
          >
            {paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
          </button>
          <button
            type="button"
            onClick={onResetSession}
            title="Reset tracks & contact history"
            className="rounded-md border border-zinc-700/80 bg-zinc-900 p-1.5 text-zinc-300 hover:bg-zinc-800 hover:text-white transition-colors"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Scrollable Body */}
      <div className="flex-1 space-y-5 overflow-y-auto px-4 py-3.5">
        {/* 1. Source Selector */}
        <section className="space-y-2">
          <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
            Input Stream
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            {(
              [
                { id: 'simulation', label: 'Sim 60fps', icon: Activity },
                { id: 'video', label: 'Video', icon: Film },
                { id: 'webcam', label: 'Webcam', icon: Camera },
              ] as const
            ).map(({ id, label, icon: Icon }) => {
              const active = sourceMode === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => onSourceModeChange(id)}
                  className={`flex flex-col items-center gap-1 rounded-md border px-2 py-2 font-mono text-[10px] transition-colors ${
                    active
                      ? 'border-[#e85a4f]/70 bg-[#e85a4f]/15 text-white'
                      : 'border-zinc-800 bg-zinc-900/70 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>

          {sourceMode === 'simulation' && (
            <div className="rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-2.5 space-y-1.5">
              <div className="flex justify-between font-mono text-[11px]">
                <span className="text-zinc-400">Crowd Density (N)</span>
                <span className="text-white">{simCount}</span>
              </div>
              <input
                type="range"
                min={12}
                max={140}
                value={simCount}
                onChange={(e) => onSimCountChange(Number(e.target.value))}
                className="w-full accent-[#e85a4f]"
              />
            </div>
          )}

          {sourceMode === 'video' && (
            <div className="space-y-2 rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-2.5">
              <button
                type="button"
                onClick={onLoadSampleCCTV}
                className="flex w-full items-center justify-center gap-1.5 rounded-md border border-[#e85a4f]/50 bg-[#e85a4f]/15 px-3 py-1.5 font-mono text-[11px] font-medium text-red-200 hover:bg-[#e85a4f]/25 transition-colors"
              >
                <Film className="h-3.5 w-3.5 text-[#e85a4f]" />
                <span>Load Real CCTV Sample (PETS 2009)</span>
              </button>

              <label className="flex cursor-pointer items-center justify-center gap-2 rounded-md border border-dashed border-zinc-700 bg-zinc-950/70 px-3 py-2 font-mono text-[11px] text-zinc-300 hover:border-[#e85a4f]/60 hover:text-white transition-colors">
                <Upload className="h-3.5 w-3.5 text-zinc-400" />
                <span className="truncate">
                  {videoFileName ? videoFileName : 'Or upload custom MP4 / WebM'}
                </span>
                <input
                  type="file"
                  accept="video/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) onUploadVideo(f);
                  }}
                />
              </label>

              {inferenceBackend === 'hf-space' && videoFileName && (
                <button
                  type="button"
                  disabled={isAnalyzingSpace}
                  onClick={onAnalyzeCurrentOnSpace}
                  className="flex w-full items-center justify-center gap-1.5 rounded-md border border-sky-500/50 bg-sky-500/15 px-3 py-1.5 font-mono text-[11px] text-sky-200 hover:bg-sky-500/25 disabled:opacity-50 transition-colors"
                >
                  <Cloud className="h-3.5 w-3.5" />
                  <span>
                    {isAnalyzingSpace
                      ? 'Analyzing on HF Space...'
                      : 'Run SOTA Inference on HF Space'}
                  </span>
                </button>
              )}
            </div>
          )}
        </section>

        {/* 2. SOTA Vision Backend (shown for Video & Webcam) */}
        {sourceMode !== 'simulation' && (
          <section className="space-y-2">
            <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              SOTA Vision Inference
            </div>
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => onInferenceBackendChange('browser')}
                className={`flex items-center justify-center gap-1.5 rounded-md border px-2 py-1.5 font-mono text-[10px] transition-colors ${
                  inferenceBackend === 'browser'
                    ? 'border-emerald-500/60 bg-emerald-500/15 text-emerald-200'
                    : 'border-zinc-800 bg-zinc-900/70 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Cpu className="h-3.5 w-3.5" />
                WebGPU / WASM
              </button>
              <button
                type="button"
                disabled={sourceMode === 'webcam'}
                onClick={() => onInferenceBackendChange('hf-space')}
                className={`flex items-center justify-center gap-1.5 rounded-md border px-2 py-1.5 font-mono text-[10px] transition-colors disabled:opacity-40 ${
                  inferenceBackend === 'hf-space'
                    ? 'border-sky-500/60 bg-sky-500/15 text-sky-200'
                    : 'border-zinc-800 bg-zinc-900/70 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Cloud className="h-3.5 w-3.5" />
                HF Space Cloud
              </button>
            </div>

            {inferenceBackend === 'browser' ? (
              <div className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-900/50 p-2.5">
                <select
                  value={modelId}
                  onChange={(e) => onModelChange(e.target.value as BrowserModelId)}
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-[11px] text-white focus:border-[#e85a4f] focus:outline-none"
                >
                  {BROWSER_MODELS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} ({m.paper})
                    </option>
                  ))}
                </select>
                <div className="space-y-1 font-mono text-[10px]">
                  <div className="flex items-center justify-between text-zinc-400">
                    <span className="truncate">{visionStatus.message || 'Idle'}</span>
                    {visionStatus.device && (
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300 uppercase">
                        {visionStatus.device}
                      </span>
                    )}
                  </div>
                  {visionStatus.state === 'loading' && (
                    <div className="h-1 w-full overflow-hidden rounded-full bg-zinc-800">
                      <div
                        className="h-full bg-[#e85a4f] transition-all duration-200"
                        style={{ width: `${visionStatus.progress}%` }}
                      />
                    </div>
                  )}
                </div>
              </div>
            ) : (
              <div className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-900/50 p-2.5 font-mono text-[10px]">
                <div className="flex items-center justify-between">
                  <span className="text-zinc-400">HF Space Endpoint</span>
                  <span
                    className={`rounded px-1.5 py-0.5 uppercase ${
                      spaceHealth === 'online'
                        ? 'bg-emerald-500/15 text-emerald-300'
                        : spaceHealth === 'offline'
                          ? 'bg-red-500/15 text-red-300'
                          : 'bg-zinc-800 text-zinc-400'
                    }`}
                  >
                    {spaceHealth}
                  </span>
                </div>
                <input
                  type="url"
                  value={spaceUrl}
                  onChange={(e) => onSpaceUrlChange(e.target.value)}
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[10px] text-zinc-200 focus:border-sky-500 focus:outline-none"
                />
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate text-zinc-400">
                    {spaceModelName || 'RF-DETR / D-FINE + ByteTrack'}
                  </span>
                  <button
                    type="button"
                    onClick={onCheckSpace}
                    className="rounded border border-zinc-700 bg-zinc-800 px-2 py-0.5 text-zinc-200 hover:bg-zinc-700"
                  >
                    Ping
                  </button>
                </div>
              </div>
            )}
          </section>
        )}

        {/* 3. Homography & Proxemics Controls */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
              <SlidersHorizontal className="h-3 w-3" />
              Proxemics & Homography
            </span>
            <button
              type="button"
              onClick={onToggleCalibrating}
              className={`flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[10px] border transition-colors ${
                calibrating
                  ? 'border-sky-400 bg-sky-500/20 text-sky-200'
                  : 'border-zinc-700 bg-zinc-900 text-zinc-300 hover:border-zinc-600'
              }`}
            >
              <Crosshair className="h-3 w-3" />
              {calibrating ? 'Calibrating' : '4-Pt Plane'}
            </button>
          </div>

          <div className="space-y-2.5 rounded-lg border border-zinc-800 bg-zinc-900/50 p-2.5 font-mono text-[11px]">
            <div>
              <div className="flex justify-between text-zinc-400">
                <span>Close-Contact Threshold</span>
                <span className="text-amber-300">
                  {config.distanceThresholdM.toFixed(1)}m
                </span>
              </div>
              <input
                type="range"
                min={0.6}
                max={4.0}
                step={0.1}
                value={config.distanceThresholdM}
                onChange={(e) =>
                  onConfigChange({ distanceThresholdM: Number(e.target.value) })
                }
                className="w-full accent-amber-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-zinc-400">
                <span>Voronoi Clip Radius (Rmax)</span>
                <span className="text-white">
                  {config.maxVoronoiRadiusM.toFixed(1)}m
                </span>
              </div>
              <input
                type="range"
                min={1.5}
                max={5.0}
                step={0.1}
                value={config.maxVoronoiRadiusM}
                onChange={(e) =>
                  onConfigChange({ maxVoronoiRadiusM: Number(e.target.value) })
                }
                className="w-full accent-[#e85a4f]"
              />
            </div>

            <div className="grid grid-cols-2 gap-2 pt-1">
              <label className="space-y-0.5 text-[10px] text-zinc-400">
                <span>Plane Width (m)</span>
                <input
                  type="number"
                  min={2}
                  max={80}
                  value={calibration.widthMeters}
                  onChange={(e) =>
                    onCalibrationChange({
                      ...calibration,
                      widthMeters: Math.max(2, Number(e.target.value) || 10),
                    })
                  }
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-white"
                />
              </label>
              <label className="space-y-0.5 text-[10px] text-zinc-400">
                <span>Plane Depth (m)</span>
                <input
                  type="number"
                  min={2}
                  max={80}
                  value={calibration.heightMeters}
                  onChange={(e) =>
                    onCalibrationChange({
                      ...calibration,
                      heightMeters: Math.max(2, Number(e.target.value) || 10),
                    })
                  }
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-white"
                />
              </label>
            </div>

            {/* Layer Toggles */}
            <div className="grid grid-cols-2 gap-1.5 pt-1 text-[10px]">
              {(
                [
                  ['showVoronoi', 'Voronoi Mesh'],
                  ['showLabels', 'Area Labels'],
                  ['showContactVectors', 'Contact Vectors'],
                  ['showBoxes', 'Det Boxes'],
                ] as const
              ).map(([key, label]) => (
                <label
                  key={key}
                  className="flex cursor-pointer items-center gap-1.5 rounded border border-zinc-800 bg-zinc-950/70 px-2 py-1 text-zinc-300"
                >
                  <input
                    type="checkbox"
                    checked={overlays[key]}
                    onChange={(e) => onOverlaysChange({ [key]: e.target.checked })}
                    className="accent-[#e85a4f]"
                  />
                  <span>{label}</span>
                </label>
              ))}
            </div>
          </div>
        </section>

        {/* 4. Live Contact Tracing Network & Exports */}
        <section>
          <ContactGraphPanel
            trace={trace}
            onSelectTrack={onSelectTrack}
            onExportJSON={onExportJSON}
            onExportCSV={onExportCSV}
          />
        </section>
      </div>
    </aside>
  );
}
