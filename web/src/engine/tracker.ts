import { imageToWorld, worldToImage } from './homography';
import { SpatialHashGrid } from './spatialGrid';
import type { BBox, Detection, HomographyMatrix, Point2D, TrackedPerson } from './types';

export interface TrackerConfig {
  highConfThresh: number;
  lowConfThresh: number;
  maxMatchDistM: number;
  maxMissedFrames: number;
  positionAlpha: number;
  velocityBeta: number;
}

const DEFAULT_CONFIG: TrackerConfig = {
  highConfThresh: 0.45,
  lowConfThresh: 0.18,
  maxMatchDistM: 1.8,
  maxMissedFrames: 24,
  positionAlpha: 0.65,
  velocityBeta: 0.25,
};

export function formatTrackTag(id: number): string {
  return `#${String(id).padStart(4, '0')}`;
}

export function extractFootPoint(bbox: BBox): Point2D {
  return {
    x: (bbox.xmin + bbox.xmax) * 0.5,
    y: bbox.ymax,
  };
}

export function computeIoU(a: BBox, b: BBox): number {
  const x1 = Math.max(a.xmin, b.xmin);
  const y1 = Math.max(a.ymin, b.ymin);
  const x2 = Math.min(a.xmax, b.xmax);
  const y2 = Math.min(a.ymax, b.ymax);
  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const inter = interW * interH;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.xmax - a.xmin) * Math.max(0, a.ymax - a.ymin);
  const areaB = Math.max(0, b.xmax - b.xmin) * Math.max(0, b.ymax - b.ymin);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

interface InternalDetection {
  idx: number;
  det: Detection;
  footImage: Point2D;
  worldPos: Point2D;
}

/**
 * Spatial-Hash-accelerated ByteTrack-inspired two-stage multi-object tracker.
 * Supports decoupled 60Hz `predict(H, dt)` between asynchronous detector arrivals
 * so live WebGPU & WebSocket streams glide continuously without snapping.
 */
export class MultiObjectTracker {
  private tracks: TrackedPerson[] = [];
  private nextId: number;
  private config: TrackerConfig;
  private detGrid = new SpatialHashGrid<InternalDetection>(2.5);

  constructor(config?: Partial<TrackerConfig>, initialId = 1) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.nextId = initialId;
  }

  public reset(initialId = 1): void {
    this.tracks = [];
    this.nextId = initialId;
    this.detGrid.clear();
  }

  public setConfidenceThresholds(confidence: number): void {
    const high = Math.max(0.12, Math.min(0.9, confidence));
    this.config.highConfThresh = high;
    this.config.lowConfThresh = Math.max(0.08, high * 0.65);
  }

  public getActiveTracks(): TrackedPerson[] {
    return this.tracks.filter((t) => t.missedFrames === 0);
  }

  /**
   * Smoothly extrapolates all active tracks forward at 60-120Hz between
   * asynchronous detector arrivals (WebGPU worker or live WebSocket stream).
   */
  public predict(homography: HomographyMatrix, dtSec: number): TrackedPerson[] {
    const safeDt = Math.max(0, Math.min(0.1, dtSec));
    const damping = Math.exp(-1.2 * safeDt); // gentle velocity decay if detector lags

    for (let i = 0; i < this.tracks.length; i++) {
      const t = this.tracks[i];
      if (t.missedFrames > 4) continue;
      t.worldPos = {
        x: t.worldPos.x + t.worldVel.x * safeDt,
        y: t.worldPos.y + t.worldVel.y * safeDt,
      };
      t.worldVel.x *= damping;
      t.worldVel.y *= damping;

      const prevFoot = t.footImage;
      const nextFoot = worldToImage(homography, t.worldPos);
      const dx = nextFoot.x - prevFoot.x;
      const dy = nextFoot.y - prevFoot.y;
      t.footImage = nextFoot;
      t.bbox = {
        xmin: t.bbox.xmin + dx,
        ymin: t.bbox.ymin + dy,
        xmax: t.bbox.xmax + dx,
        ymax: t.bbox.ymax + dy,
      };
    }

    return this.getActiveTracks();
  }

  public update(
    detections: Detection[],
    homography: HomographyMatrix,
    dtSec: number
  ): TrackedPerson[] {
    const safeDt = Math.max(1 / 120, Math.min(0.5, dtSec));

    for (let i = 0; i < this.tracks.length; i++) {
      const track = this.tracks[i];
      track.worldPos = {
        x: track.worldPos.x + track.worldVel.x * safeDt,
        y: track.worldPos.y + track.worldVel.y * safeDt,
      };
    }

    const highDets: InternalDetection[] = [];
    const lowDets: InternalDetection[] = [];
    for (let i = 0; i < detections.length; i++) {
      const det = detections[i];
      if (det.score < this.config.lowConfThresh) continue;
      const footImage = extractFootPoint(det.bbox);
      const worldPos = imageToWorld(homography, footImage);
      if (det.score >= this.config.highConfThresh) {
        highDets.push({ idx: highDets.length, det, footImage, worldPos });
      } else {
        lowDets.push({ idx: lowDets.length, det, footImage, worldPos });
      }
    }

    const matchedTrackIndices = new Uint8Array(this.tracks.length);
    const matchedHighIndices = new Uint8Array(highDets.length);

    // Stage 1: Spatial-hash gated high-confidence association
    const stage1Pairs = this.associate(
      this.tracks,
      highDets,
      this.config.maxMatchDistM
    );

    for (let k = 0; k < stage1Pairs.length; k++) {
      const [ti, di] = stage1Pairs[k];
      this.updateTrack(this.tracks[ti], highDets[di], safeDt);
      matchedTrackIndices[ti] = 1;
      matchedHighIndices[di] = 1;
    }

    // Stage 2: Low-confidence ByteTrack recovery
    const unmatchedTrackIndices: number[] = [];
    for (let i = 0; i < this.tracks.length; i++) {
      if (!matchedTrackIndices[i]) {
        unmatchedTrackIndices.push(i);
      }
    }

    if (unmatchedTrackIndices.length > 0 && lowDets.length > 0) {
      const remainingTracks = unmatchedTrackIndices.map((i) => this.tracks[i]);
      const stage2Pairs = this.associate(
        remainingTracks,
        lowDets,
        this.config.maxMatchDistM * 0.85
      );
      for (let k = 0; k < stage2Pairs.length; k++) {
        const [localTi, di] = stage2Pairs[k];
        const ti = unmatchedTrackIndices[localTi];
        this.updateTrack(this.tracks[ti], lowDets[di], safeDt);
        matchedTrackIndices[ti] = 1;
      }
    }

    for (let i = 0; i < this.tracks.length; i++) {
      if (!matchedTrackIndices[i]) {
        this.tracks[i].missedFrames += 1;
      }
    }

    for (let di = 0; di < highDets.length; di++) {
      if (matchedHighIndices[di]) continue;
      const item = highDets[di];
      const id = this.nextId++;
      this.tracks.push({
        id,
        tag: formatTrackTag(id),
        bbox: item.det.bbox,
        footImage: item.footImage,
        worldPos: item.worldPos,
        worldVel: { x: 0, y: 0 },
        score: item.det.score,
        ageFrames: 1,
        missedFrames: 0,
      });
    }

    this.tracks = this.tracks.filter(
      (t) => t.missedFrames <= this.config.maxMissedFrames
    );

    return this.getActiveTracks();
  }

  private updateTrack(
    track: TrackedPerson,
    obs: InternalDetection,
    dtSec: number
  ): void {
    const residualX = obs.worldPos.x - track.worldPos.x;
    const residualY = obs.worldPos.y - track.worldPos.y;
    const alpha = this.config.positionAlpha;
    const beta = this.config.velocityBeta;

    track.worldPos = {
      x: track.worldPos.x + alpha * residualX,
      y: track.worldPos.y + alpha * residualY,
    };
    track.worldVel = {
      x: track.worldVel.x + (beta / dtSec) * residualX,
      y: track.worldVel.y + (beta / dtSec) * residualY,
    };

    const speed = Math.hypot(track.worldVel.x, track.worldVel.y);
    if (speed > 6.0) {
      const scale = 6.0 / speed;
      track.worldVel.x *= scale;
      track.worldVel.y *= scale;
    }

    track.bbox = obs.det.bbox;
    track.footImage = obs.footImage;
    track.score = obs.det.score;
    track.ageFrames += 1;
    track.missedFrames = 0;
  }

  /**
   * O(T * k) spatial-hash gated association minimizing metric distance + (1 - IoU).
   */
  private associate(
    tracks: TrackedPerson[],
    dets: InternalDetection[],
    maxDistM: number
  ): Array<[number, number]> {
    if (tracks.length === 0 || dets.length === 0) return [];

    const maxGate = maxDistM * 1.72;
    this.detGrid.setCellSize(maxGate);
    this.detGrid.clear();
    for (let di = 0; di < dets.length; di++) {
      const d = dets[di];
      this.detGrid.insert(d.worldPos.x, d.worldPos.y, d);
    }

    const candidates: Array<{ ti: number; di: number; cost: number }> = [];
    for (let ti = 0; ti < tracks.length; ti++) {
      const t = tracks[ti];
      const gate = maxDistM * (1 + Math.min(t.missedFrames, 6) * 0.12);
      const gateSq = gate * gate;

      this.detGrid.queryNeighborhood(t.worldPos.x, t.worldPos.y, (d) => {
        const dx = t.worldPos.x - d.worldPos.x;
        const dy = t.worldPos.y - d.worldPos.y;
        const distSq = dx * dx + dy * dy;
        if (distSq > gateSq) return;
        const dist = Math.sqrt(distSq);
        const iou = computeIoU(t.bbox, d.det.bbox);
        const cost = (dist / gate) * 0.75 + (1 - iou) * 0.25;
        candidates.push({ ti, di: d.idx, cost });
      });
    }

    candidates.sort((a, b) => a.cost - b.cost);

    const usedT = new Uint8Array(tracks.length);
    const usedD = new Uint8Array(dets.length);
    const pairs: Array<[number, number]> = [];

    for (let k = 0; k < candidates.length; k++) {
      const c = candidates[k];
      if (usedT[c.ti] || usedD[c.di]) continue;
      usedT[c.ti] = 1;
      usedD[c.di] = 1;
      pairs.push([c.ti, c.di]);
    }

    return pairs;
  }
}
