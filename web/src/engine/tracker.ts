import { imageToWorld } from './homography';
import type { BBox, Detection, HomographyMatrix, Point2D, TrackedPerson } from './types';

export interface TrackerConfig {
  highConfThresh: number;
  lowConfThresh: number;
  maxMatchDistM: number;
  maxMissedFrames: number;
  /** Alpha-beta smoothing factor for ground position (0..1, higher = more reactive) */
  positionAlpha: number;
  /** Velocity smoothing factor (0..1) */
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
  det: Detection;
  footImage: Point2D;
  worldPos: Point2D;
}

/**
 * ByteTrack-inspired two-stage multi-object tracker operating in calibrated
 * metric ground-plane coordinates with constant-velocity prediction.
 */
export class MultiObjectTracker {
  private tracks: TrackedPerson[] = [];
  private nextId: number;
  private config: TrackerConfig;

  constructor(config?: Partial<TrackerConfig>, initialId = 1) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.nextId = initialId;
  }

  public reset(initialId = 1): void {
    this.tracks = [];
    this.nextId = initialId;
  }

  public setConfidenceThresholds(confidence: number): void {
    const high = Math.max(0.12, Math.min(0.9, confidence));
    this.config.highConfThresh = high;
    this.config.lowConfThresh = Math.max(0.08, high * 0.65);
  }

  public getActiveTracks(): TrackedPerson[] {
    return this.tracks.filter((t) => t.missedFrames === 0);
  }

  public update(
    detections: Detection[],
    homography: HomographyMatrix,
    dtSec: number
  ): TrackedPerson[] {
    const safeDt = Math.max(1 / 120, Math.min(0.25, dtSec));

    // 1. Predict all existing tracks forward via constant-velocity model
    for (const track of this.tracks) {
      track.worldPos = {
        x: track.worldPos.x + track.worldVel.x * safeDt,
        y: track.worldPos.y + track.worldVel.y * safeDt,
      };
    }

    // 2. Partition detections into high-confidence and low-confidence (ByteTrack)
    const highDets: InternalDetection[] = [];
    const lowDets: InternalDetection[] = [];
    for (const det of detections) {
      if (det.score < this.config.lowConfThresh) continue;
      const footImage = extractFootPoint(det.bbox);
      const worldPos = imageToWorld(homography, footImage);
      const item: InternalDetection = { det, footImage, worldPos };
      if (det.score >= this.config.highConfThresh) {
        highDets.push(item);
      } else {
        lowDets.push(item);
      }
    }

    const matchedTrackIndices = new Set<number>();
    const matchedHighIndices = new Set<number>();

    // Stage 1: Match active/lost tracks with high-confidence detections
    const stage1Pairs = this.associate(
      this.tracks,
      highDets,
      this.config.maxMatchDistM
    );

    for (const [ti, di] of stage1Pairs) {
      this.updateTrack(this.tracks[ti], highDets[di], safeDt);
      matchedTrackIndices.add(ti);
      matchedHighIndices.add(di);
    }

    // Stage 2: Match remaining unmatched tracks with low-confidence detections
    const unmatchedTrackIndices: number[] = [];
    for (let i = 0; i < this.tracks.length; i++) {
      if (!matchedTrackIndices.has(i)) {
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
      for (const [localTi, di] of stage2Pairs) {
        const ti = unmatchedTrackIndices[localTi];
        this.updateTrack(this.tracks[ti], lowDets[di], safeDt);
        matchedTrackIndices.add(ti);
      }
    }

    // Increment missed count for still-unmatched tracks
    for (let i = 0; i < this.tracks.length; i++) {
      if (!matchedTrackIndices.has(i)) {
        this.tracks[i].missedFrames += 1;
      }
    }

    // Spawn new tracks for unmatched high-confidence detections
    for (let di = 0; di < highDets.length; di++) {
      if (matchedHighIndices.has(di)) continue;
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

    // Prune expired tracks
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
    // Clamp unrealistic velocity spikes from noisy boxes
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
   * Associates tracks and detections by minimizing combined metric distance
   * and (1 - IoU) cost.
   */
  private associate(
    tracks: TrackedPerson[],
    dets: InternalDetection[],
    maxDistM: number
  ): Array<[number, number]> {
    interface Candidate {
      ti: number;
      di: number;
      cost: number;
    }

    const candidates: Candidate[] = [];
    for (let ti = 0; ti < tracks.length; ti++) {
      const t = tracks[ti];
      // Allow slightly larger gate for recently occluded tracks
      const gate = maxDistM * (1 + Math.min(t.missedFrames, 6) * 0.12);
      for (let di = 0; di < dets.length; di++) {
        const d = dets[di];
        const dist = Math.hypot(
          t.worldPos.x - d.worldPos.x,
          t.worldPos.y - d.worldPos.y
        );
        if (dist > gate) continue;
        const iou = computeIoU(t.bbox, d.det.bbox);
        // Combined normalized metric + visual overlap cost
        const cost = dist / gate * 0.75 + (1 - iou) * 0.25;
        candidates.push({ ti, di, cost });
      }
    }

    candidates.sort((a, b) => a.cost - b.cost);

    const usedT = new Set<number>();
    const usedD = new Set<number>();
    const pairs: Array<[number, number]> = [];

    for (const c of candidates) {
      if (usedT.has(c.ti) || usedD.has(c.di)) continue;
      usedT.add(c.ti);
      usedD.add(c.di);
      pairs.push([c.ti, c.di]);
    }

    return pairs;
  }
}
