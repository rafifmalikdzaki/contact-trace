import {
  env,
  pipeline,
  RawImage,
  type ObjectDetectionPipeline,
} from '@huggingface/transformers';
import type { Detection } from '../engine/types';
import type { BrowserModelId } from './models';

// Allow remote Hugging Face Hub models and browser cache
env.allowLocalModels = false;
env.useBrowserCache = true;

type WorkerInbound =
  | {
      type: 'load';
      modelId: BrowserModelId;
      dtype: 'fp32' | 'fp16' | 'q8';
      preferWebGPU: boolean;
    }
  | {
      type: 'detect';
      requestId: number;
      width: number;
      height: number;
      rgbaBuffer: ArrayBuffer;
      threshold: number;
    };

export type WorkerOutbound =
  | {
      type: 'status';
      state: 'loading' | 'ready' | 'error';
      device?: 'webgpu' | 'wasm';
      modelId?: string;
      progress?: number;
      message?: string;
    }
  | {
      type: 'detections';
      requestId: number;
      detections: Detection[];
      inferenceMs: number;
    };

let activeDetector: ObjectDetectionPipeline | null = null;
let activeModelId: string | null = null;

async function hasWebGPU(): Promise<boolean> {
  try {
    const nav = self.navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<unknown | null> };
    };
    if (!nav?.gpu) return false;
    const adapter = await nav.gpu.requestAdapter();
    return adapter !== null;
  } catch {
    return false;
  }
}

async function loadModel(
  modelId: BrowserModelId,
  dtype: 'fp32' | 'fp16' | 'q8',
  preferWebGPU: boolean
): Promise<void> {
  const post = (msg: WorkerOutbound) => self.postMessage(msg);
  post({
    type: 'status',
    state: 'loading',
    modelId,
    progress: 0,
    message: `Initializing ${modelId}...`,
  });

  const webgpuAvailable = preferWebGPU && (await hasWebGPU());
  const device: 'webgpu' | 'wasm' = webgpuAvailable ? 'webgpu' : 'wasm';

  try {
    const det = await pipeline('object-detection', modelId, {
      device,
      dtype: device === 'webgpu' ? 'fp32' : dtype,
      progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
        if (typeof info.progress === 'number') {
          post({
            type: 'status',
            state: 'loading',
            modelId,
            device,
            progress: Math.round(info.progress),
            message: info.file ? `Loading ${info.file}` : 'Downloading weights...',
          });
        }
      },
    });
    activeDetector = det as ObjectDetectionPipeline;
    activeModelId = modelId;
    post({
      type: 'status',
      state: 'ready',
      device,
      modelId,
      progress: 100,
      message: `Ready (${device.toUpperCase()})`,
    });
  } catch (err) {
    // Fallback to WASM if WebGPU shader compilation fails on a specific driver
    if (device === 'webgpu') {
      post({
        type: 'status',
        state: 'loading',
        modelId,
        device: 'wasm',
        progress: 10,
        message: 'WebGPU unavailable for model; falling back to WASM...',
      });
      try {
        const det = await pipeline('object-detection', modelId, {
          device: 'wasm',
          dtype,
        });
        activeDetector = det as ObjectDetectionPipeline;
        activeModelId = modelId;
        post({
          type: 'status',
          state: 'ready',
          device: 'wasm',
          modelId,
          progress: 100,
          message: 'Ready (WASM)',
        });
        return;
      } catch (fallbackErr) {
        post({
          type: 'status',
          state: 'error',
          modelId,
          message:
            fallbackErr instanceof Error
              ? fallbackErr.message
              : 'Failed to load model on WASM.',
        });
        return;
      }
    }

    post({
      type: 'status',
      state: 'error',
      modelId,
      message: err instanceof Error ? err.message : 'Model load error.',
    });
  }
}

self.onmessage = async (event: MessageEvent<WorkerInbound>) => {
  const msg = event.data;
  if (msg.type === 'load') {
    if (activeDetector && activeModelId === msg.modelId) {
      self.postMessage({
        type: 'status',
        state: 'ready',
        modelId: msg.modelId,
        progress: 100,
        message: 'Model cached & ready',
      } satisfies WorkerOutbound);
      return;
    }
    await loadModel(msg.modelId, msg.dtype, msg.preferWebGPU);
    return;
  }

  if (msg.type === 'detect') {
    if (!activeDetector) {
      self.postMessage({
        type: 'detections',
        requestId: msg.requestId,
        detections: [],
        inferenceMs: 0,
      } satisfies WorkerOutbound);
      return;
    }

    const t0 = performance.now();
    try {
      const rgba = new Uint8ClampedArray(msg.rgbaBuffer);
      const rawImg = new RawImage(rgba, msg.width, msg.height, 4);
      const results = await activeDetector(rawImg, {
        threshold: msg.threshold,
        percentage: true,
      });

      const list = (Array.isArray(results) ? results.flat() : [results]) as Array<{
        label?: string;
        score?: number;
        box?: { xmin: number; ymin: number; xmax: number; ymax: number };
      }>;
      const detections: Detection[] = [];
      for (const item of list) {
        if (!item || typeof item !== 'object') continue;
        const label = String(item.label ?? '').toLowerCase();
        if (label !== 'person') continue;
        const box = item.box;
        if (!box) continue;
        detections.push({
          label: 'person',
          score: Number(item.score ?? 0),
          bbox: {
            xmin: Math.max(0, Math.min(1, box.xmin)),
            ymin: Math.max(0, Math.min(1, box.ymin)),
            xmax: Math.max(0, Math.min(1, box.xmax)),
            ymax: Math.max(0, Math.min(1, box.ymax)),
          },
        });
      }

      self.postMessage({
        type: 'detections',
        requestId: msg.requestId,
        detections,
        inferenceMs: performance.now() - t0,
      } satisfies WorkerOutbound);
    } catch {
      self.postMessage({
        type: 'detections',
        requestId: msg.requestId,
        detections: [],
        inferenceMs: performance.now() - t0,
      } satisfies WorkerOutbound);
    }
  }
};
