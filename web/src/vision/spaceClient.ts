import type { Detection, HomographyCalibration } from '../engine/types';

export interface SpaceHealthResponse {
  status: string;
  model: string;
  device: string;
  version: string;
}

export interface SpaceFrameTrack {
  id: number;
  tag: string;
  bbox: { xmin: number; ymin: number; xmax: number; ymax: number };
  score: number;
}

export interface SpaceVideoAnalysisResponse {
  fps: number;
  totalFrames: number;
  sampledFrames: number;
  model: string;
  frames: Array<{
    timeSec: number;
    detections: Detection[];
  }>;
}

/**
 * Checks connectivity and loaded SOTA model on the Hugging Face Space backend.
 */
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

/**
 * Sends a video clip to the Hugging Face Space for server-side SOTA inference
 * (RF-DETR / D-FINE + ByteTrack) and returns frame-indexed normalized detections.
 */
export async function analyzeVideoOnSpace(
  baseUrl: string,
  file: File,
  calibration: HomographyCalibration,
  sampleFps = 6,
  confidence = 0.35
): Promise<SpaceVideoAnalysisResponse> {
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  const form = new FormData();
  form.append('file', file);
  form.append('sample_fps', String(sampleFps));
  form.append('confidence', String(confidence));
  form.append('calibration_json', JSON.stringify(calibration));

  const res = await fetch(`${cleanUrl}/api/analyze-video`, {
    method: 'POST',
    body: form,
  });

  if (!res.ok) {
    const text = await res.text().catch(() => '');
    throw new Error(`HF Space inference failed (${res.status}): ${text}`);
  }

  return (await res.json()) as SpaceVideoAnalysisResponse;
}
