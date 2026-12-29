import type { Detection } from '../engine/types';
import type { BrowserModelId } from './models';
import type { WorkerOutbound } from './detector.worker';

export interface VisionStatus {
  state: 'idle' | 'loading' | 'ready' | 'error';
  device?: 'webgpu' | 'wasm';
  modelId?: string;
  progress: number;
  message: string;
}

export interface DetectionCallbackPayload {
  detections: Detection[];
  inferenceMs: number;
}

/**
 * Main-thread client managing the SOTA object-detection Web Worker with
 * non-blocking backpressure (never queues stale video frames).
 */
export class BrowserVisionClient {
  private worker: Worker | null = null;
  private busy = false;
  private requestId = 0;
  private statusListener: ((status: VisionStatus) => void) | null = null;
  private detectionListener: ((payload: DetectionCallbackPayload) => void) | null = null;
  private offscreen: HTMLCanvasElement | null = null;
  private offscreenCtx: CanvasRenderingContext2D | null = null;

  public onStatus(cb: (status: VisionStatus) => void): void {
    this.statusListener = cb;
  }

  public onDetections(cb: (payload: DetectionCallbackPayload) => void): void {
    this.detectionListener = cb;
  }

  public isBusy(): boolean {
    return this.busy;
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('./detector.worker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = (event: MessageEvent<WorkerOutbound>) => {
        const msg = event.data;
        if (msg.type === 'status') {
          this.statusListener?.({
            state: msg.state,
            device: msg.device,
            modelId: msg.modelId,
            progress: msg.progress ?? 0,
            message: msg.message ?? '',
          });
        } else if (msg.type === 'detections') {
          this.busy = false;
          this.detectionListener?.({
            detections: msg.detections,
            inferenceMs: msg.inferenceMs,
          });
        }
      };
    }
    return this.worker;
  }

  public loadModel(
    modelId: BrowserModelId,
    dtype: 'fp32' | 'fp16' | 'q8' = 'fp32',
    preferWebGPU = true
  ): void {
    const worker = this.ensureWorker();
    this.busy = false;
    worker.postMessage({
      type: 'load',
      modelId,
      dtype,
      preferWebGPU,
    });
  }

  /**
   * Captures a downscaled RGBA frame from a video element and dispatches it
   * zero-copy to the worker if idle. Returns false when skipped due to backpressure.
   */
  public submitVideoFrame(
    video: HTMLVideoElement,
    threshold = 0.35,
    maxDim = 512
  ): boolean {
    if (this.busy || !this.worker) return false;
    if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
      return false;
    }

    const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.max(64, Math.round(video.videoWidth * scale));
    const h = Math.max(64, Math.round(video.videoHeight * scale));

    if (!this.offscreen) {
      this.offscreen = document.createElement('canvas');
      this.offscreenCtx = this.offscreen.getContext('2d', {
        willReadFrequently: true,
      });
    }
    if (!this.offscreenCtx) return false;

    if (this.offscreen.width !== w || this.offscreen.height !== h) {
      this.offscreen.width = w;
      this.offscreen.height = h;
    }

    this.offscreenCtx.drawImage(video, 0, 0, w, h);
    const imgData = this.offscreenCtx.getImageData(0, 0, w, h);
    const buffer = imgData.data.buffer;

    this.busy = true;
    const reqId = ++this.requestId;
    this.worker.postMessage(
      {
        type: 'detect',
        requestId: reqId,
        width: w,
        height: h,
        rgbaBuffer: buffer,
        threshold,
      },
      [buffer]
    );
    return true;
  }

  public dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    this.busy = false;
  }
}
