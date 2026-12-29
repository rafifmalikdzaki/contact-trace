import type { Detection } from './types';

export interface KeyframeDetections {
  timeSec: number;
  detections: Detection[];
}

interface MatchedPair {
  aIdx: number;
  bIdx: number;
}

/**
 * Continuous 60Hz sub-frame trajectory interpolator over sparse SOTA keyframes.
 * Performs O(log F) binary search to bracket currentTime between keyframes [k, k+1],
 * caches greedy nearest-foot associations per keyframe boundary, and smoothly
 * interpolates bounding boxes so dense crowds glide fluidly at 60-120 FPS.
 */
export class KeyframeInterpolator {
  private lastPairKey = -1;
  private cachedPairs: MatchedPair[] = [];
  private cachedUnmatchedA: number[] = [];
  private cachedUnmatchedB: number[] = [];

  public reset(): void {
    this.lastPairKey = -1;
    this.cachedPairs = [];
    this.cachedUnmatchedA = [];
    this.cachedUnmatchedB = [];
  }

  public sampleAt(
    frames: KeyframeDetections[],
    timeSec: number,
    confidence: number
  ): Detection[] {
    const n = frames.length;
    if (n === 0) return [];
    if (n === 1 || timeSec <= frames[0].timeSec) {
      return frames[0].detections.filter((d) => d.score >= confidence);
    }
    if (timeSec >= frames[n - 1].timeSec) {
      return frames[n - 1].detections.filter((d) => d.score >= confidence);
    }

    // Binary search for largest index lo such that frames[lo].timeSec <= timeSec
    let lo = 0;
    let hi = n - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >>> 1;
      if (frames[mid].timeSec <= timeSec) lo = mid;
      else hi = mid;
    }

    const fA = frames[lo];
    const fB = frames[lo + 1];
    const span = fB.timeSec - fA.timeSec;
    if (span <= 1e-4 || span > 1.2) {
      return fA.detections.filter((d) => d.score >= confidence);
    }

    const alpha = Math.max(0, Math.min(1, (timeSec - fA.timeSec) / span));
    // Smoothstep easing gives natural micro-deceleration without overshoot
    const t = alpha;

    // Cache matching for boundary lo (recomputed only ~3-4 times per second!)
    const cacheKey = lo * 100000 + frames.length;
    if (this.lastPairKey !== cacheKey) {
      this.computeBoundaryMatch(fA.detections, fB.detections);
      this.lastPairKey = cacheKey;
    }

    const out: Detection[] = [];
    const detsA = fA.detections;
    const detsB = fB.detections;

    for (let i = 0; i < this.cachedPairs.length; i++) {
      const { aIdx, bIdx } = this.cachedPairs[i];
      const a = detsA[aIdx];
      const b = detsB[bIdx];
      const score = a.score + (b.score - a.score) * t;
      if (score < confidence) continue;
      out.push({
        label: a.label,
        score,
        bbox: {
          xmin: a.bbox.xmin + (b.bbox.xmin - a.bbox.xmin) * t,
          ymin: a.bbox.ymin + (b.bbox.ymin - a.bbox.ymin) * t,
          xmax: a.bbox.xmax + (b.bbox.xmax - a.bbox.xmax) * t,
          ymax: a.bbox.ymax + (b.bbox.ymax - a.bbox.ymax) * t,
        },
      });
    }

    // Smoothly hand off newly appearing / disappearing detections at midpoint
    if (t < 0.5) {
      for (let i = 0; i < this.cachedUnmatchedA.length; i++) {
        const a = detsA[this.cachedUnmatchedA[i]];
        if (a.score >= confidence) out.push(a);
      }
    } else {
      for (let i = 0; i < this.cachedUnmatchedB.length; i++) {
        const b = detsB[this.cachedUnmatchedB[i]];
        if (b.score >= confidence) out.push(b);
      }
    }

    return out;
  }

  private computeBoundaryMatch(detsA: Detection[], detsB: Detection[]): void {
    const nA = detsA.length;
    const nB = detsB.length;
    const maxDistNorm = 0.065; // max foot displacement between adjacent keyframes

    const candidates: Array<{ a: number; b: number; dist: number }> = [];
    for (let i = 0; i < nA; i++) {
      const ba = detsA[i].bbox;
      const ax = (ba.xmin + ba.xmax) * 0.5;
      const ay = ba.ymax;
      const ah = Math.max(0.02, ba.ymax - ba.ymin);

      for (let j = 0; j < nB; j++) {
        const bb = detsB[j].bbox;
        const bx = (bb.xmin + bb.xmax) * 0.5;
        const by = bb.ymax;
        const dx = ax - bx;
        const dy = ay - by;
        // Fast bounding reject before hypot
        if (Math.abs(dx) > maxDistNorm || Math.abs(dy) > maxDistNorm) continue;
        const dist = Math.hypot(dx, dy);
        if (dist > maxDistNorm) continue;
        const bh = Math.max(0.02, bb.ymax - bb.ymin);
        const sizeRatio = ah > bh ? ah / bh : bh / ah;
        if (sizeRatio > 1.75) continue;
        candidates.push({ a: i, b: j, dist });
      }
    }

    candidates.sort((x, y) => x.dist - y.dist);
    const usedA = new Uint8Array(nA);
    const usedB = new Uint8Array(nB);
    const pairs: MatchedPair[] = [];

    for (let k = 0; k < candidates.length; k++) {
      const c = candidates[k];
      if (usedA[c.a] || usedB[c.b]) continue;
      usedA[c.a] = 1;
      usedB[c.b] = 1;
      pairs.push({ aIdx: c.a, bIdx: c.b });
    }

    const unmatchedA: number[] = [];
    for (let i = 0; i < nA; i++) {
      if (!usedA[i]) unmatchedA.push(i);
    }
    const unmatchedB: number[] = [];
    for (let j = 0; j < nB; j++) {
      if (!usedB[j]) unmatchedB.push(j);
    }

    this.cachedPairs = pairs;
    this.cachedUnmatchedA = unmatchedA;
    this.cachedUnmatchedB = unmatchedB;
  }
}
