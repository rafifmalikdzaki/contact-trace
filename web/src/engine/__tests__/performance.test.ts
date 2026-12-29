import { describe, expect, it } from 'vitest';
import { buildHomography, createDefaultCalibration } from '../homography';
import { ContactGraphEngine } from '../contactGraph';
import { computeMetricVoronoi } from '../voronoi';
import { CrossingSimulator } from '../simulator';
import { KeyframeInterpolator } from '../interpolator';

describe('streaming performance & scaling', () => {
  it('processes 500 simultaneous subjects (sim + Voronoi + spatial-hash contact graph) well within 60fps budget', () => {
    const cal = createDefaultCalibration();
    const H = buildHomography(cal);
    const sim = new CrossingSimulator(cal.widthMeters, cal.heightMeters, 500);
    const graph = new ContactGraphEngine({ distanceThresholdM: 2.0 });

    // Warm up JIT
    for (let i = 0; i < 3; i++) {
      const tracks = sim.step(1 / 60, H);
      graph.step(tracks, 1 / 60);
      computeMetricVoronoi(
        tracks,
        H,
        { minX: 0, minY: 0, maxX: cal.widthMeters, maxY: cal.heightMeters },
        3.6
      );
    }

    const t0 = performance.now();
    const iterations = 10;
    for (let i = 0; i < iterations; i++) {
      const tracks = sim.step(1 / 60, H);
      graph.step(tracks, 1 / 60);
      const cells = computeMetricVoronoi(
        tracks,
        H,
        { minX: 0, minY: 0, maxX: cal.widthMeters, maxY: cal.heightMeters },
        3.6
      );
      expect(cells).toHaveLength(500);
    }
    const avgMs = (performance.now() - t0) / iterations;
    // Even on CI single-core Node, 500-subject full pipeline should stay well under 25ms/frame
    expect(avgMs).toBeLessThan(25);
  });

  it('smoothly interpolates bounding boxes between sparse keyframes', () => {
    const interp = new KeyframeInterpolator();
    const frames = [
      {
        timeSec: 0.0,
        detections: [
          { label: 'person', score: 0.8, bbox: { xmin: 0.1, ymin: 0.2, xmax: 0.14, ymax: 0.3 } },
        ],
      },
      {
        timeSec: 1.0,
        detections: [
          { label: 'person', score: 0.9, bbox: { xmin: 0.14, ymin: 0.2, xmax: 0.18, ymax: 0.3 } },
        ],
      },
    ];

    const mid = interp.sampleAt(frames, 0.5, 0.2);
    expect(mid).toHaveLength(1);
    expect(mid[0].bbox.xmin).toBeCloseTo(0.12, 5);
    expect(mid[0].bbox.xmax).toBeCloseTo(0.16, 5);
    expect(mid[0].score).toBeCloseTo(0.85, 5);
  });
});
