import type {
  ContactTraceConfig,
  Detection,
  HomographyCalibration,
} from '../engine/types';
import type { SpaceModelKey, SpaceModelMeta } from './models';
import type { TileMode } from './streamClient';

export interface SpaceHealthResponse {
  status: string;
  model: string;
  defaultModel?: SpaceModelKey;
  loadedModels?: string[];
  device: string;
  hardware?: string;
  version: string;
  models?: SpaceModelMeta[];
}

export interface SpaceFrameAnalysisResponse {
  model: string;
  modelKey: string;
  device: string;
  inferenceMs: number;
  count: number;
  detections: Detection[];
}

export interface SpaceVideoAnalysisResponse {
  fps: number;
  totalFrames: number;
  sampledFrames: number;
  model: string;
  modelKey?: string;
  frames: Array<{
    timeSec: number;
    detections: Detection[];
  }>;
}

export interface StreamProgressEvent {
  statusMessage: string;
  processed: number;
  total: number;
  percent: number;
  lastCount: number;
  lastInferenceMs: number;
  model?: string;
}

export async function checkSpaceHealth(baseUrl: string): Promise<SpaceHealthResponse> {
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  const res = await fetch(`${cleanUrl}/health`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
  });
  if (!res.ok) {
    throw new Error(`Space health check failed (${res.status})`);
  }
  return (await res.json()) as SpaceHealthResponse;
}

export async function analyzeImageOnSpace(
  baseUrl: string,
  file: File,
  modelKey: SpaceModelKey = 'dfine-nano',
  confidence = 0.35,
  tileMode: TileMode = 'off'
): Promise<SpaceFrameAnalysisResponse> {
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  const form = new FormData();
  form.append('file', file);
  form.append('confidence', String(confidence));
  form.append('model_key', modelKey);
  form.append('tile_mode', tileMode);
  form.append('tiled', String(tileMode !== 'off'));

  const res = await fetch(`${cleanUrl}/api/analyze-frame`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`Image inference failed (${res.status}): ${text}`);
  }
  return (await res.json()) as SpaceFrameAnalysisResponse;
}

/**
 * Streams frame-by-frame SOTA detections over NDJSON (/api/analyze-video-stream),
 * invoking onProgress and onPartialAnalysis as each frame completes.
 */
export async function streamAnalyzeVideoOnSpace(
  baseUrl: string,
  file: File,
  modelKey: SpaceModelKey = 'dfine-nano',
  sampleFps = 6,
  confidence = 0.35,
  tileMode: TileMode = 'off',
  onProgress?: (ev: StreamProgressEvent) => void,
  onPartialAnalysis?: (partial: SpaceVideoAnalysisResponse) => void
): Promise<SpaceVideoAnalysisResponse> {
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  const form = new FormData();
  form.append('file', file);
  form.append('sample_fps', String(sampleFps));
  form.append('confidence', String(confidence));
  form.append('model_key', modelKey);
  form.append('tile_mode', tileMode);
  form.append('tiled', String(tileMode !== 'off'));

  const res = await fetch(`${cleanUrl}/api/analyze-video-stream`, {
    method: 'POST',
    body: form,
  });

  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => '');
    throw new Error(`HF Space stream failed (${res.status}): ${text}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const analysis: SpaceVideoAnalysisResponse = {
    fps: 25,
    totalFrames: 0,
    sampledFrames: 0,
    model: modelKey,
    modelKey,
    frames: [],
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let newlineIdx = buffer.indexOf('\n');
    while (newlineIdx !== -1) {
      const line = buffer.slice(0, newlineIdx).trim();
      buffer = buffer.slice(newlineIdx + 1);
      if (line) {
        const msg = JSON.parse(line) as Record<string, unknown>;
        if (msg.type === 'status') {
          onProgress?.({
            statusMessage: String(msg.message ?? 'Loading model...'),
            processed: 0,
            total: 1,
            percent: 2,
            lastCount: 0,
            lastInferenceMs: 0,
          });
        } else if (msg.type === 'meta') {
          analysis.fps = Number(msg.fps ?? 25);
          analysis.totalFrames = Number(msg.totalFrames ?? 0);
          analysis.model = String(msg.model ?? modelKey);
          analysis.modelKey = String(msg.modelKey ?? modelKey);
          onProgress?.({
            statusMessage: `Running ${analysis.model}...`,
            processed: 0,
            total: Number(msg.expectedSamples ?? 1),
            percent: 4,
            lastCount: 0,
            lastInferenceMs: 0,
            model: analysis.model,
          });
        } else if (msg.type === 'frame') {
          const idx = Number(msg.index ?? 0);
          const total = Math.max(1, Number(msg.total ?? 1));
          const count = Number(msg.count ?? 0);
          const infMs = Number(msg.inferenceMs ?? 0);
          analysis.frames.push({
            timeSec: Number(msg.timeSec ?? 0),
            detections: (msg.detections as Detection[]) ?? [],
          });
          analysis.sampledFrames = analysis.frames.length;
          onProgress?.({
            statusMessage: `Frame ${idx}/${total} • ${count} persons (${Math.round(infMs)}ms)`,
            processed: idx,
            total,
            percent: Math.min(99, Math.round((idx / total) * 100)),
            lastCount: count,
            lastInferenceMs: infMs,
            model: analysis.model,
          });
          if (idx === 1 || idx % 4 === 0) {
            onPartialAnalysis?.({ ...analysis, frames: [...analysis.frames] });
          }
        } else if (msg.type === 'error') {
          throw new Error(String(msg.message ?? 'Stream inference error'));
        }
      }
      newlineIdx = buffer.indexOf('\n');
    }
  }

  onPartialAnalysis?.({ ...analysis, frames: [...analysis.frames] });
  return analysis;
}

/**
 * Triggers server-side annotated H.264 MP4 rendering on the Hugging Face Space
 * and returns a Blob ready for immediate download.
 */
export async function renderAnnotatedMp4OnSpace(
  baseUrl: string,
  file: File,
  calibration: HomographyCalibration,
  config: ContactTraceConfig,
  modelKey: SpaceModelKey = 'dfine-nano',
  confidence = 0.35,
  tileMode: TileMode = 'off'
): Promise<Blob> {
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  const form = new FormData();
  form.append('file', file);
  form.append('calibration_json', JSON.stringify(calibration));
  form.append('distance_threshold_m', String(config.distanceThresholdM));
  form.append('max_voronoi_radius_m', String(config.maxVoronoiRadiusM));
  form.append('confidence', String(confidence));
  form.append('model_key', modelKey);
  form.append('tile_mode', tileMode);
  form.append('sample_fps', '8');

  const res = await fetch(`${cleanUrl}/api/render-video`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`MP4 render failed (${res.status}): ${text}`);
  }
  return await res.blob();
}
