import type { Detection } from '../engine/types';
import type { SpaceModelKey } from './models';

export type TileMode = 'off' | '2x2' | '3x2';

export interface WsStreamPayload {
  seq: number;
  detections: Detection[];
  inferenceMs: number;
  model: string;
}

export type WsConnectionState = 'disconnected' | 'connecting' | 'streaming' | 'error';

/**
 * Low-latency persistent WebSocket streaming client (/ws/stream) with strict
 * single-frame backpressure: always streams the freshest JPEG frame and never
 * builds latency queues.
 */
export class SpaceWebSocketClient {
  private ws: WebSocket | null = null;
  private inFlight = false;
  private encoding = false;
  private offscreen: HTMLCanvasElement | null = null;
  private offscreenCtx: CanvasRenderingContext2D | null = null;
  private stateListener: ((state: WsConnectionState) => void) | null = null;
  private detListener: ((payload: WsStreamPayload) => void) | null = null;

  public onState(cb: (state: WsConnectionState) => void): void {
    this.stateListener = cb;
  }

  public onDetections(cb: (payload: WsStreamPayload) => void): void {
    this.detListener = cb;
  }

  public isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN;
  }

  public connect(
    baseUrl: string,
    modelKey: SpaceModelKey,
    confidence: number,
    tileMode: TileMode
  ): void {
    this.disconnect();
    const clean = baseUrl.replace(/\/+$/, '');
    const wsBase = clean.replace(/^https:/, 'wss:').replace(/^http:/, 'ws:');
    const url = `${wsBase}/ws/stream?model_key=${encodeURIComponent(
      modelKey
    )}&confidence=${confidence.toFixed(2)}&tile_mode=${encodeURIComponent(tileMode)}`;

    this.stateListener?.('connecting');
    const ws = new WebSocket(url);
    this.ws = ws;

    ws.onopen = () => {
      this.inFlight = false;
      this.stateListener?.('streaming');
    };

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(String(event.data)) as Record<string, unknown>;
        if (msg.type === 'detections') {
          this.inFlight = false;
          this.detListener?.({
            seq: Number(msg.seq ?? 0),
            detections: (msg.detections as Detection[]) ?? [],
            inferenceMs: Number(msg.inferenceMs ?? 0),
            model: String(msg.model ?? ''),
          });
        }
      } catch {
        this.inFlight = false;
      }
    };

    ws.onerror = () => {
      this.inFlight = false;
      this.stateListener?.('error');
    };

    ws.onclose = () => {
      this.inFlight = false;
      if (this.ws === ws) {
        this.ws = null;
        this.stateListener?.('disconnected');
      }
    };
  }

  public updateConfig(
    modelKey: SpaceModelKey,
    confidence: number,
    tileMode: TileMode
  ): void {
    if (!this.isConnected()) return;
    this.ws?.send(
      JSON.stringify({
        model_key: modelKey,
        confidence,
        tile_mode: tileMode,
      })
    );
  }

  /**
   * Captures the latest video frame as a compact JPEG and streams it over WebSocket
   * if the pipeline is ready. Drops frames automatically under backpressure.
   */
  public submitVideoFrame(video: HTMLVideoElement, maxDim = 640): boolean {
    if (!this.isConnected() || this.inFlight || this.encoding) return false;
    if (video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0) {
      return false;
    }

    const scale = Math.min(1, maxDim / Math.max(video.videoWidth, video.videoHeight));
    const w = Math.max(64, Math.round(video.videoWidth * scale));
    const h = Math.max(64, Math.round(video.videoHeight * scale));

    if (!this.offscreen) {
      this.offscreen = document.createElement('canvas');
      this.offscreenCtx = this.offscreen.getContext('2d');
    }
    if (!this.offscreenCtx) return false;

    if (this.offscreen.width !== w || this.offscreen.height !== h) {
      this.offscreen.width = w;
      this.offscreen.height = h;
    }

    this.offscreenCtx.drawImage(video, 0, 0, w, h);
    this.encoding = true;

    this.offscreen.toBlob(
      (blob) => {
        this.encoding = false;
        if (!blob || !this.isConnected() || this.inFlight) return;
        this.inFlight = true;
        blob.arrayBuffer().then((buf) => {
          if (this.isConnected()) {
            this.ws?.send(buf);
          } else {
            this.inFlight = false;
          }
        });
      },
      'image/jpeg',
      0.78
    );

    return true;
  }

  public disconnect(): void {
    const old = this.ws;
    this.ws = null;
    this.inFlight = false;
    this.encoding = false;
    if (old) {
      old.onclose = null;
      old.onerror = null;
      old.onmessage = null;
      try {
        old.close();
      } catch {
        // Ignore
      }
    }
    this.stateListener?.('disconnected');
  }
}
