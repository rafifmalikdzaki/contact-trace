import { describe, expect, it } from 'vitest';
import {
  buildHomography,
  createDefaultCalibration,
  imageToWorld,
  worldToImage,
} from '../homography';

describe('homography', () => {
  it('maps the 4 calibration corners to exact metric world bounds', () => {
    const cal = createDefaultCalibration();
    const H = buildHomography(cal);

    const expected = [
      { x: 0, y: 0 },
      { x: cal.widthMeters, y: 0 },
      { x: cal.widthMeters, y: cal.heightMeters },
      { x: 0, y: cal.heightMeters },
    ];

    cal.imagePoints.forEach((imgPt, idx) => {
      const world = imageToWorld(H, imgPt);
      expect(world.x).toBeCloseTo(expected[idx].x, 6);
      expect(world.y).toBeCloseTo(expected[idx].y, 6);
    });
  });

  it('satisfies round-trip invertibility image -> world -> image within 1e-6', () => {
    const cal = createDefaultCalibration();
    const H = buildHomography(cal);

    const samples = [
      { x: 0.5, y: 0.5 },
      { x: 0.35, y: 0.25 },
      { x: 0.72, y: 0.81 },
      { x: 0.18, y: 0.66 },
    ];

    for (const p of samples) {
      const w = imageToWorld(H, p);
      const back = worldToImage(H, w);
      expect(back.x).toBeCloseTo(p.x, 6);
      expect(back.y).toBeCloseTo(p.y, 6);
    }
  });

  it('throws on degenerate collinear calibration points', () => {
    expect(() =>
      buildHomography({
        imagePoints: [
          { x: 0.1, y: 0.1 },
          { x: 0.2, y: 0.2 },
          { x: 0.3, y: 0.3 },
          { x: 0.4, y: 0.4 },
        ],
        widthMeters: 10,
        heightMeters: 10,
      })
    ).toThrow();
  });
});
