import { useState } from 'react';
import {
  Activity,
  Camera,
  Cloud,
  Cpu,
  Crosshair,
  ExternalLink,
  Film,
  Pause,
  Play,
  Radio,
  RotateCcw,
  SlidersHorizontal,
  Upload,
  Video,
} from 'lucide-react';
import { CCTV_FEEDS, type CctvFeedId } from '../engine/cctvFeeds';
import {
  BROWSER_MODELS,
  IS_NATIVE_HF_SPACE,
  type BrowserModelId,
  type SpaceModelKey,
  type SpaceModelMeta,
} from '../vision/models';
import type { VisionStatus } from '../vision/visionClient';
import type { TileMode, WsConnectionState } from '../vision/streamClient';
import type { StreamProgressEvent } from '../vision/spaceClient';
import type {
  ContactTraceConfig,
  HomographyCalibration,
  IndexTraceResult,
} from '../engine/types';
import { ContactGraphPanel } from './ContactGraphPanel';
import { ExposureTimeline, type TimelinePoint } from './ExposureTimeline';

export type InputSourceMode = 'video' | 'simulation' | 'webcam';
export type InferenceBackend = 'hf-space' | 'browser';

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
  browserModelId: BrowserModelId;
  onBrowserModelChange: (id: BrowserModelId) => void;
  spaceModelKey: SpaceModelKey;
  onSpaceModelChange: (key: SpaceModelKey) => void;
  spaceModels: SpaceModelMeta[];
  confidence: number;
  onConfidenceChange: (v: number) => void;
  tileMode: TileMode;
  onTileModeChange: (m: TileMode) => void;
  wsLiveStreaming: boolean;
  wsState: WsConnectionState;
  onToggleWsStream: () => void;
  visionStatus: VisionStatus;
  spaceUrl: string;
  onSpaceUrlChange: (url: string) => void;
  spaceHealth: 'unknown' | 'checking' | 'online' | 'offline';
  spaceDevice: string;
  onCheckSpace: () => void;
  onUploadMedia: (file: File) => void;
  activeCctvFeedId: CctvFeedId | null;
  onSelectCctvFeed: (id: CctvFeedId) => void;
  onRunSpaceStream: () => void;
  onRenderMp4: () => void;
  isAnalyzingSpace: boolean;
  isRenderingMp4: boolean;
  streamProgress: StreamProgressEvent | null;
  mediaFileName: string | null;
  mediaIsImage: boolean;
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
  timeline: TimelinePoint[];
  trace: IndexTraceResult | null;
  onSelectTrack: (trackId: number) => void;
  onExportJSON: () => void;
  onExportCSV: () => void;
}

export function ControlSidebar(props: ControlSidebarProps) {
  const [showEndpointInput, setShowEndpointInput] = useState(false);

  const {
    sourceMode,
    onSourceModeChange,
    inferenceBackend,
    onInferenceBackendChange,
    browserModelId,
    onBrowserModelChange,
    spaceModelKey,
    onSpaceModelChange,
    spaceModels,
    confidence,
    onConfidenceChange,
    tileMode,
    onTileModeChange,
    wsLiveStreaming,
    wsState,
    onToggleWsStream,
    visionStatus,
    spaceUrl,
    onSpaceUrlChange,
    spaceHealth,
    spaceDevice,
    onCheckSpace,
    onUploadMedia,
    activeCctvFeedId,
    onSelectCctvFeed,
    onRunSpaceStream,
    onRenderMp4,
    isAnalyzingSpace,
    isRenderingMp4,
    streamProgress,
    mediaFileName,
    mediaIsImage,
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
    timeline,
    trace,
    onSelectTrack,
    onExportJSON,
    onExportCSV,
  } = props;

  const activeSpaceModel = spaceModels.find((m) => m.key === spaceModelKey);

  return (
    <aside className="flex w-full lg:w-[348px] xl:w-[368px] lg:h-full shrink-0 flex-col border-t lg:border-t-0 lg:border-l border-zinc-800/90 bg-[#0c0e12] text-zinc-200">
      {/* Header with Live Native Space Status */}
      <div className="border-b border-zinc-800/90 px-4 py-3 space-y-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="h-2.5 w-2.5 rounded-full bg-[#e85a4f] shadow-[0_0_8px_#e85a4f]" />
            <div>
              <h1 className="font-mono text-xs font-bold tracking-widest text-white uppercase">
                Contact-Trace
              </h1>
              <p className="font-mono text-[10px] text-zinc-400">
                {IS_NATIVE_HF_SPACE
                  ? 'Hugging Face SOTA Studio'
                  : 'SOTA Proxemics & Contact Engine'}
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

        {/* Live Space Connection Strip */}
        <div className="flex items-center justify-between rounded-md border border-zinc-800/90 bg-zinc-950/70 px-2.5 py-1.5 font-mono text-[10px]">
          <button
            type="button"
            onClick={onCheckSpace}
            className="flex items-center gap-1.5 text-left hover:text-white transition-colors"
            title="Click to refresh backend status"
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                spaceHealth === 'online'
                  ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
                  : spaceHealth === 'checking'
                    ? 'bg-amber-400 animate-pulse'
                    : 'bg-zinc-500'
              }`}
            />
            <span className="text-zinc-300">
              {spaceHealth === 'online'
                ? `HF SPACE • ${spaceDevice.toUpperCase()}`
                : spaceHealth === 'checking'
                  ? 'CONNECTING SPACE...'
                  : 'HF SPACE OFFLINE'}
            </span>
          </button>

          <div className="flex items-center gap-2 text-zinc-400">
            <a
              href={`${spaceUrl.replace(/\/+$/, '')}/docs`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-0.5 hover:text-sky-300 transition-colors"
            >
              API <ExternalLink className="h-2.5 w-2.5" />
            </a>
            <a
              href="https://github.com/rafifmalikdzaki/contact-trace"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-0.5 hover:text-white transition-colors"
            >
              GitHub <ExternalLink className="h-2.5 w-2.5" />
            </a>
          </div>
        </div>
      </div>

      {/* Scrollable Controls */}
      <div className="flex-1 space-y-4 lg:overflow-y-auto px-4 py-3.5">
        {/* 1. Source Stream */}
        <section className="space-y-2">
          <div className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
            Input Stream
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            {(
              [
                { id: 'video', label: 'CCTV / Media', icon: Film },
                { id: 'simulation', label: 'Sim 60fps', icon: Activity },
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
                <span className="text-zinc-400">Crowd Density (N — up to 500)</span>
                <span className="text-white">{simCount}</span>
              </div>
              <input
                type="range"
                min={12}
                max={500}
                step={4}
                value={simCount}
                onChange={(e) => onSimCountChange(Number(e.target.value))}
                className="w-full accent-[#e85a4f]"
              />
            </div>
          )}

          {sourceMode === 'video' && (
            <div className="space-y-2 rounded-lg border border-zinc-800/80 bg-zinc-900/50 p-2.5">
              <div className="flex items-center justify-between font-mono text-[10px]">
                <span className="text-zinc-400 uppercase tracking-wider">
                  Live CCTV Feeds
                </span>
                <label className="flex cursor-pointer items-center gap-1 rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[10px] text-sky-300 hover:border-sky-400/60 hover:text-white transition-colors">
                  <Upload className="h-2.5 w-2.5" />
                  <span>Upload MP4 / Photo</span>
                  <input
                    type="file"
                    accept="video/*,image/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) onUploadMedia(f);
                    }}
                  />
                </label>
              </div>

              <div className="grid grid-cols-2 gap-1.5">
                {CCTV_FEEDS.map((feed) => {
                  const selected = activeCctvFeedId === feed.id;
                  return (
                    <button
                      key={feed.id}
                      type="button"
                      onClick={() => onSelectCctvFeed(feed.id)}
                      className={`rounded-md border px-2 py-1.5 text-left font-mono transition-colors ${
                        selected
                          ? 'border-[#e85a4f]/75 bg-[#e85a4f]/15 text-white'
                          : 'border-zinc-800 bg-zinc-950/75 text-zinc-300 hover:border-zinc-700 hover:text-white'
                      }`}
                    >
                      <div className="flex items-center justify-between text-[9px]">
                        <span
                          className={
                            selected
                              ? 'text-[#f06558] font-semibold'
                              : 'text-zinc-500'
                          }
                        >
                          {feed.camCode}
                        </span>
                        <span className="flex items-center gap-1 text-zinc-500">
                          <span>{feed.durationLabel}</span>
                          {selected && (
                            <span className="h-1.5 w-1.5 rounded-full bg-[#e85a4f] animate-pulse" />
                          )}
                        </span>
                      </div>
                      <div className="truncate text-[10px] font-medium leading-tight mt-0.5">
                        {feed.name}
                      </div>
                      <div className="truncate text-[9px] text-zinc-400">
                        {feed.location}
                      </div>
                    </button>
                  );
                })}
              </div>

              {mediaFileName && (
                <div className="flex items-center justify-between font-mono text-[10px] text-zinc-400 px-0.5 pt-0.5">
                  <span className="truncate">{mediaFileName}</span>
                  <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-[9px] uppercase text-zinc-300">
                    {mediaIsImage ? 'IMAGE' : 'VIDEO'}
                  </span>
                </div>
              )}
            </div>
          )}
        </section>

        {/* 2. SOTA Model Studio (Video / Photo / Webcam) */}
        {sourceMode !== 'simulation' && (
          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-400">
                SOTA Vision Engine
              </span>
              {!IS_NATIVE_HF_SPACE && inferenceBackend === 'hf-space' && (
                <button
                  type="button"
                  onClick={() => setShowEndpointInput((v) => !v)}
                  className="font-mono text-[10px] text-zinc-500 hover:text-zinc-300"
                >
                  {showEndpointInput ? 'Hide URL' : 'Endpoint'}
                </button>
              )}
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => onInferenceBackendChange('hf-space')}
                className={`flex items-center justify-center gap-1.5 rounded-md border px-2 py-1.5 font-mono text-[10px] transition-colors ${
                  inferenceBackend === 'hf-space'
                    ? 'border-sky-500/60 bg-sky-500/15 text-sky-200'
                    : 'border-zinc-800 bg-zinc-900/70 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <Cloud className="h-3.5 w-3.5" />
                HF Space SOTA
              </button>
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
                Browser WebGPU
              </button>
            </div>

            {inferenceBackend === 'hf-space' ? (
              <div className="space-y-2.5 rounded-lg border border-zinc-800 bg-zinc-900/50 p-2.5 font-mono text-[10px]">
                <select
                  value={spaceModelKey}
                  onChange={(e) =>
                    onSpaceModelChange(e.target.value as SpaceModelKey)
                  }
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-[11px] text-white focus:border-sky-500 focus:outline-none"
                >
                  {spaceModels.map((m) => (
                    <option key={m.key} value={m.key}>
                      {m.name} • {m.coco_ap} ({m.params})
                    </option>
                  ))}
                </select>

                {activeSpaceModel && (
                  <p className="text-[10px] leading-relaxed text-zinc-400">
                    {activeSpaceModel.paper} — {activeSpaceModel.description}
                  </p>
                )}

                <div>
                  <div className="flex justify-between text-zinc-400">
                    <span>Confidence Threshold</span>
                    <span className="text-white">{confidence.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.15}
                    max={0.85}
                    step={0.05}
                    value={confidence}
                    onChange={(e) => onConfidenceChange(Number(e.target.value))}
                    className="w-full accent-sky-400"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-zinc-400">
                    <span>Crowd Tiling (Batched SAHI)</span>
                    <span className="text-sky-300 uppercase">{tileMode}</span>
                  </div>
                  <div className="grid grid-cols-3 gap-1">
                    {(
                      [
                        { id: 'off', label: 'Fast 1×' },
                        { id: '2x2', label: 'SAHI 2×2' },
                        { id: '3x2', label: 'Ultra 3×2' },
                      ] as const
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => onTileModeChange(opt.id)}
                        className={`rounded border py-1 text-[9.5px] transition-colors ${
                          tileMode === opt.id
                            ? 'border-sky-400/70 bg-sky-500/20 text-sky-100'
                            : 'border-zinc-800 bg-zinc-950/70 text-zinc-400 hover:text-zinc-200'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                {showEndpointInput && (
                  <input
                    type="url"
                    value={spaceUrl}
                    onChange={(e) => onSpaceUrlChange(e.target.value)}
                    className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1 text-[10px] text-zinc-200"
                  />
                )}

                {!mediaIsImage && (mediaFileName || sourceMode === 'webcam') && (
                  <button
                    type="button"
                    onClick={onToggleWsStream}
                    className={`flex w-full items-center justify-center gap-1.5 rounded-md border px-2.5 py-1.5 text-[11px] font-medium transition-colors ${
                      wsLiveStreaming
                        ? 'border-emerald-500/70 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30'
                        : 'border-zinc-700 bg-zinc-950 text-zinc-200 hover:border-emerald-500/50 hover:text-white'
                    }`}
                  >
                    <Radio
                      className={`h-3.5 w-3.5 ${
                        wsLiveStreaming ? 'text-emerald-400 animate-pulse' : 'text-zinc-400'
                      }`}
                    />
                    {wsLiveStreaming
                      ? `Live WebSocket (${wsState.toUpperCase()}) — Stop`
                      : 'Start Live WebSocket Stream (/ws)'}
                  </button>
                )}

                {mediaFileName && (
                  <div className="space-y-1.5">
                    <button
                      type="button"
                      disabled={isAnalyzingSpace || isRenderingMp4}
                      onClick={onRunSpaceStream}
                      className="flex w-full items-center justify-center gap-1.5 rounded-md border border-sky-500/60 bg-sky-500/20 px-2.5 py-1.5 text-[11px] font-medium text-sky-100 hover:bg-sky-500/30 disabled:opacity-50 transition-colors"
                    >
                      <Cloud className="h-3.5 w-3.5" />
                      {isAnalyzingSpace
                        ? streamProgress?.statusMessage || 'Streaming SOTA...'
                        : mediaIsImage
                          ? 'Run Live SOTA on Photo'
                          : 'Stream Live SOTA Analysis'}
                    </button>

                    {isAnalyzingSpace && streamProgress && (
                      <div className="space-y-1">
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-zinc-800">
                          <div
                            className="h-full bg-sky-400 transition-all duration-150"
                            style={{ width: `${streamProgress.percent}%` }}
                          />
                        </div>
                      </div>
                    )}

                    {!mediaIsImage && (
                      <button
                        type="button"
                        disabled={isRenderingMp4 || isAnalyzingSpace}
                        onClick={onRenderMp4}
                        className="flex w-full items-center justify-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-[10px] text-zinc-200 hover:border-[#e85a4f]/60 hover:text-white disabled:opacity-50 transition-colors"
                      >
                        <Video className="h-3.5 w-3.5 text-[#e85a4f]" />
                        {isRenderingMp4
                          ? 'Rendering Annotated H.264 MP4...'
                          : 'Render & Download Annotated MP4'}
                      </button>
                    )}
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-2 rounded-lg border border-zinc-800 bg-zinc-900/50 p-2.5">
                <select
                  value={browserModelId}
                  onChange={(e) =>
                    onBrowserModelChange(e.target.value as BrowserModelId)
                  }
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-1.5 font-mono text-[11px] text-white focus:border-emerald-500 focus:outline-none"
                >
                  {BROWSER_MODELS.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name} • {m.cocoAp} ({m.paper})
                    </option>
                  ))}
                </select>
                <div className="space-y-1 font-mono text-[10px]">
                  <div className="flex items-center justify-between text-zinc-400">
                    <span className="truncate">
                      {visionStatus.message || 'Idle'}
                    </span>
                    {visionStatus.device && (
                      <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-300 uppercase">
                        {visionStatus.device}
                      </span>
                    )}
                  </div>
                  {visionStatus.state === 'loading' && (
                    <div className="h-1 w-full overflow-hidden rounded-full bg-zinc-800">
                      <div
                        className="h-full bg-emerald-400 transition-all duration-200"
                        style={{ width: `${visionStatus.progress}%` }}
                      />
                    </div>
                  )}
                </div>
              </div>
            )}
          </section>
        )}

        {/* 3. Homography & Proxemics Controls */}
        <section className="space-y-2">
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

            <div className="grid grid-cols-2 gap-2 pt-0.5">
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

            <div className="grid grid-cols-2 gap-1.5 pt-0.5 text-[10px]">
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

        {/* 4. Live Exposure Timeline */}
        <section>
          <ExposureTimeline history={timeline} />
        </section>

        {/* 5. Live Contact Tracing Network & Exports */}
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
