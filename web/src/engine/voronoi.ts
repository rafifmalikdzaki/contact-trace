import { Delaunay } from 'd3-delaunay';
import { worldToImage } from './homography';
import type {
  HomographyMatrix,
  Point2D,
  ProxemicZone,
  TrackedPerson,
  VoronoiCellData,
} from './types';

/**
 * Classifies a metric distance (meters) into Hall's Proxemics zones.
 */
export function classifyProxemicZone(distanceMeters: number): ProxemicZone {
  if (distanceMeters < 0.45) return 'INTIMATE';
  if (distanceMeters < 1.2) return 'PERSONAL';
  if (distanceMeters < 3.6) return 'SOCIAL';
  return 'PUBLIC';
}

/**
 * Computes exact polygon area via the Shoelace formula (unsigned, in m²).
 */
export function computePolygonArea(polygon: Point2D[]): number {
  const n = polygon.length;
  if (n < 3) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const a = polygon[i];
    const b = polygon[(i + 1) % n];
    sum += a.x * b.y - b.x * a.y;
  }
  return Math.abs(sum) * 0.5;
}

/**
 * Computes the area-weighted centroid of a simple polygon.
 */
export function computePolygonCentroid(polygon: Point2D[]): Point2D {
  const n = polygon.length;
  if (n === 0) return { x: 0, y: 0 };
  if (n < 3) {
    return {
      x: polygon.reduce((s, p) => s + p.x, 0) / n,
      y: polygon.reduce((s, p) => s + p.y, 0) / n,
    };
  }
  let signedArea2 = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < n; i++) {
    const a = polygon[i];
    const b = polygon[(i + 1) % n];
    const cross = a.x * b.y - b.x * a.y;
    signedArea2 += cross;
    cx += (a.x + b.x) * cross;
    cy += (a.y + b.y) * cross;
  }
  if (Math.abs(signedArea2) < 1e-9) {
    return {
      x: polygon.reduce((s, p) => s + p.x, 0) / n,
      y: polygon.reduce((s, p) => s + p.y, 0) / n,
    };
  }
  const factor = 1 / (3 * signedArea2);
  return { x: cx * factor, y: cy * factor };
}

const DEFAULT_CIRCLE_SEGMENTS = 20;
const UNIT_CIRCLE_20: ReadonlyArray<{ c: number; s: number }> = Array.from(
  { length: DEFAULT_CIRCLE_SEGMENTS },
  (_, i) => {
    const theta = (2 * Math.PI * i) / DEFAULT_CIRCLE_SEGMENTS;
    return { c: Math.cos(theta), s: Math.sin(theta) };
  }
);

/**
 * Generates a counter-clockwise regular N-gon approximating a circle of radius R.
 * Uses a precomputed 20-vertex unit-circle LUT for zero per-frame trig overhead
 * while staying within 1.7% of exact pi*R^2 area.
 */
export function createCirclePolygon(
  center: Point2D,
  radius: number,
  segments = DEFAULT_CIRCLE_SEGMENTS
): Point2D[] {
  if (segments === DEFAULT_CIRCLE_SEGMENTS) {
    const pts = new Array<Point2D>(DEFAULT_CIRCLE_SEGMENTS);
    for (let i = 0; i < DEFAULT_CIRCLE_SEGMENTS; i++) {
      const u = UNIT_CIRCLE_20[i];
      pts[i] = { x: center.x + radius * u.c, y: center.y + radius * u.s };
    }
    return pts;
  }
  const pts: Point2D[] = [];
  for (let i = 0; i < segments; i++) {
    const theta = (2 * Math.PI * i) / segments;
    pts.push({
      x: center.x + radius * Math.cos(theta),
      y: center.y + radius * Math.sin(theta),
    });
  }
  return pts;
}

/**
 * Clips a subject polygon against a convex counter-clockwise clip polygon
 * using the Sutherland-Hodgman algorithm.
 */
export function clipPolygonConvex(subject: Point2D[], clipCCW: Point2D[]): Point2D[] {
  if (subject.length < 3 || clipCCW.length < 3) return [];
  let output = subject;

  for (let i = 0; i < clipCCW.length; i++) {
    const edgeStart = clipCCW[i];
    const edgeEnd = clipCCW[(i + 1) % clipCCW.length];
    const input = output;
    output = [];
    if (input.length === 0) break;

    const ex = edgeEnd.x - edgeStart.x;
    const ey = edgeEnd.y - edgeStart.y;

    const isInside = (p: Point2D): boolean =>
      ex * (p.y - edgeStart.y) - ey * (p.x - edgeStart.x) >= -1e-9;

    const intersect = (a: Point2D, b: Point2D): Point2D => {
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const denom = ex * dy - ey * dx;
      if (Math.abs(denom) < 1e-12) return b;
      const t = (ex * (edgeStart.y - a.y) - ey * (edgeStart.x - a.x)) / denom;
      return {
        x: a.x + t * dx,
        y: a.y + t * dy,
      };
    };

    let prev = input[input.length - 1];
    let prevInside = isInside(prev);

    for (const curr of input) {
      const currInside = isInside(curr);
      if (currInside) {
        if (!prevInside) {
          output.push(intersect(prev, curr));
        }
        output.push(curr);
      } else if (prevInside) {
        output.push(intersect(prev, curr));
      }
      prev = curr;
      prevInside = currInside;
    }
  }

  return output;
}

/**
 * Computes radius-clipped metric Voronoi cells on the calibrated ground plane
 * and projects each cell back into normalized image space via H^-1.
 */
export function computeMetricVoronoi(
  tracks: TrackedPerson[],
  homography: HomographyMatrix,
  roiBounds: { minX: number; minY: number; maxX: number; maxY: number },
  maxRadiusM = 3.6
): VoronoiCellData[] {
  const n = tracks.length;
  if (n === 0) return [];

  // Expand clipping ROI gently to encompass pedestrians slightly outside the 4-pt calibration quad
  // (avoiding 0.00m² edge clips while bounding horizon outliers)
  const maxMargin = Math.max(6, maxRadiusM * 2);
  let minX = roiBounds.minX;
  let minY = roiBounds.minY;
  let maxX = roiBounds.maxX;
  let maxY = roiBounds.maxY;
  for (const t of tracks) {
    if (
      t.worldPos.x >= roiBounds.minX - maxMargin &&
      t.worldPos.x <= roiBounds.maxX + maxMargin &&
      t.worldPos.y >= roiBounds.minY - maxMargin &&
      t.worldPos.y <= roiBounds.maxY + maxMargin
    ) {
      minX = Math.min(minX, t.worldPos.x - 0.5);
      minY = Math.min(minY, t.worldPos.y - 0.5);
      maxX = Math.max(maxX, t.worldPos.x + 0.5);
      maxY = Math.max(maxY, t.worldPos.y + 0.5);
    }
  }

  const roiPolygonCCW: Point2D[] = [
    { x: minX, y: minY },
    { x: maxX, y: minY },
    { x: maxX, y: maxY },
    { x: minX, y: maxY },
  ];

  // Single pedestrian edge case: clipped circle inside ROI
  if (n === 1) {
    const t = tracks[0];
    const circle = createCirclePolygon(t.worldPos, maxRadiusM);
    const clipped = clipPolygonConvex(circle, roiPolygonCCW);
    const areaSqM = computePolygonArea(clipped);
    const imagePolygon = clipped.map((p) => worldToImage(homography, p));
    const centroidWorld = clipped.length >= 3 ? computePolygonCentroid(clipped) : t.worldPos;
    return [
      {
        trackId: t.id,
        tag: t.tag,
        worldPolygon: clipped,
        imagePolygon,
        labelImagePos: worldToImage(homography, centroidWorld),
        areaSqM,
        effectiveRadiusM: Math.sqrt(areaSqM / Math.PI),
        nearestDistM: maxRadiusM * 2,
        zone: classifyProxemicZone(maxRadiusM * 2),
        neighborIds: [],
      },
    ];
  }

  const coords = new Float64Array(n * 2);
  for (let i = 0; i < n; i++) {
    coords[i * 2] = tracks[i].worldPos.x;
    coords[i * 2 + 1] = tracks[i].worldPos.y;
  }

  const pad = maxRadiusM * 2;
  const delaunay = new Delaunay(coords);
  const voronoi = delaunay.voronoi([
    minX - pad,
    minY - pad,
    maxX + pad,
    maxY + pad,
  ]);

  const cells: VoronoiCellData[] = [];

  for (let i = 0; i < n; i++) {
    const t = tracks[i];
    const rawPoly = voronoi.cellPolygon(i);

    let worldPolygon: Point2D[] = [];
    if (rawPoly && rawPoly.length >= 4) {
      // d3-delaunay repeats the first vertex at the end; strip duplicate closing vertex
      const pts: Point2D[] = [];
      for (let k = 0; k < rawPoly.length - 1; k++) {
        pts.push({ x: rawPoly[k][0], y: rawPoly[k][1] });
      }
      // Clip to personal-space circle (Hall Public limit) and ROI bounds
      const circle = createCirclePolygon(t.worldPos, maxRadiusM);
      const circleClipped = clipPolygonConvex(pts, circle);
      worldPolygon = clipPolygonConvex(circleClipped, roiPolygonCCW);
    }

    const neighborIds: number[] = [];
    let nearestDistM = Infinity;
    for (const j of delaunay.neighbors(i)) {
      const other = tracks[j];
      neighborIds.push(other.id);
      const dist = Math.hypot(
        t.worldPos.x - other.worldPos.x,
        t.worldPos.y - other.worldPos.y
      );
      if (dist < nearestDistM) {
        nearestDistM = dist;
      }
    }

    if (!Number.isFinite(nearestDistM)) {
      nearestDistM = maxRadiusM * 2;
    }

    const areaSqM = computePolygonArea(worldPolygon);
    const effectiveRadiusM = Math.sqrt(areaSqM / Math.PI);
    const imagePolygon = worldPolygon.map((p) => worldToImage(homography, p));
    const labelWorld =
      worldPolygon.length >= 3
        ? {
            // Blend foot position and centroid so labels stay cleanly inside cells
            x: t.worldPos.x * 0.35 + computePolygonCentroid(worldPolygon).x * 0.65,
            y: t.worldPos.y * 0.35 + computePolygonCentroid(worldPolygon).y * 0.65,
          }
        : t.worldPos;

    cells.push({
      trackId: t.id,
      tag: t.tag,
      worldPolygon,
      imagePolygon,
      labelImagePos: worldToImage(homography, labelWorld),
      areaSqM,
      effectiveRadiusM,
      nearestDistM,
      zone: classifyProxemicZone(nearestDistM),
      neighborIds,
    });
  }

  return cells;
}
