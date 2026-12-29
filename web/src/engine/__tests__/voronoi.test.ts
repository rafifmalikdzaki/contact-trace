import { describe, expect, it } from 'vitest';
import { buildHomography, createDefaultCalibration, worldToImage } from '../homography';
import {
  classifyProxemicZone,
  clipPolygonConvex,
  computeMetricVoronoi,
  computePolygonArea,
  createCirclePolygon,
} from '../voronoi';
import type { TrackedPerson } from '../types';

function makeTrack(id: number, wx: number, wy: number, H: ReturnType<typeof buildHomography>): TrackedPerson {
  const foot = worldToImage(H, { x: wx, y: wy });
  return {
    id,
    tag: `#${String(id).padStart(4, '0')}`,
    bbox: { xmin: foot.x - 0.02, ymin: foot.y - 0.06, xmax: foot.x + 0.02, ymax: foot.y },
    footImage: foot,
    worldPos: { x: wx, y: wy },
    worldVel: { x: 0, y: 0 },
    score: 0.95,
    ageFrames: 10,
    missedFrames: 0,
  };
}

describe('voronoi & proxemics', () => {
  it('classifies Hall proxemic zones accurately', () => {
    expect(classifyProxemicZone(0.3)).toBe('INTIMATE');
    expect(classifyProxemicZone(0.9)).toBe('PERSONAL');
    expect(classifyProxemicZone(2.1)).toBe('SOCIAL');
    expect(classifyProxemicZone(4.5)).toBe('PUBLIC');
  });

  it('computes accurate area for an isolated subject clipped to radius R', () => {
    const cal = createDefaultCalibration();
    const H = buildHomography(cal);
    const R = 3.0;
    const t = makeTrack(143, 9, 7, H);

    const cells = computeMetricVoronoi(
      [t],
      H,
      { minX: 0, minY: 0, maxX: cal.widthMeters, maxY: cal.heightMeters },
      R
    );

    expect(cells).toHaveLength(1);
    const analytical = Math.PI * R * R;
    // 24-gon approximation of circle is within ~1.2% of exact pi * R^2
    expect(cells[0].areaSqM).toBeGreaterThan(analytical * 0.98);
    expect(cells[0].areaSqM).toBeLessThanOrEqual(analytical);
  });

  it('splits area symmetrically between two equidistant pedestrians', () => {
    const cal = createDefaultCalibration();
    const H = buildHomography(cal);
    const a = makeTrack(1, 7, 7, H);
    const b = makeTrack(2, 9, 7, H); // 2.0m apart

    const cells = computeMetricVoronoi(
      [a, b],
      H,
      { minX: 0, minY: 0, maxX: cal.widthMeters, maxY: cal.heightMeters },
      3.6
    );

    expect(cells).toHaveLength(2);
    expect(cells[0].nearestDistM).toBeCloseTo(2.0, 5);
    expect(cells[1].nearestDistM).toBeCloseTo(2.0, 5);
    expect(cells[0].areaSqM).toBeCloseTo(cells[1].areaSqM, 4);
    expect(cells[0].zone).toBe('SOCIAL');
    expect(cells[0].neighborIds).toContain(2);
  });

  it('clips a circle cleanly against a convex square ROI', () => {
    const circle = createCirclePolygon({ x: 0, y: 0 }, 2.0, 24);
    const quadrant = [
      { x: 0, y: 0 },
      { x: 5, y: 0 },
      { x: 5, y: 5 },
      { x: 0, y: 5 },
    ];
    const clipped = clipPolygonConvex(circle, quadrant);
    const quarterCircle = (Math.PI * 4) / 4;
    const area = computePolygonArea(clipped);
    expect(area).toBeGreaterThan(quarterCircle * 0.96);
    expect(area).toBeLessThanOrEqual(quarterCircle);
  });
});
