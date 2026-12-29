import { describe, expect, it } from 'vitest';
import { buildHomography, createDefaultCalibration, worldToImage } from '../homography';
import { MultiObjectTracker } from '../tracker';
import { ContactGraphEngine } from '../contactGraph';
import type { Detection, TrackedPerson } from '../types';

function detectionAtWorld(
  wx: number,
  wy: number,
  H: ReturnType<typeof buildHomography>,
  score = 0.9
): Detection {
  const foot = worldToImage(H, { x: wx, y: wy });
  return {
    bbox: {
      xmin: foot.x - 0.02,
      ymin: foot.y - 0.06,
      xmax: foot.x + 0.02,
      ymax: foot.y,
    },
    score,
    label: 'person',
  };
}

describe('MultiObjectTracker', () => {
  it('preserves persistent track IDs across motion and brief low-confidence occlusion', () => {
    const cal = createDefaultCalibration();
    const H = buildHomography(cal);
    const tracker = new MultiObjectTracker({}, 100);

    // Frame 1: two pedestrians
    const f1 = tracker.update(
      [detectionAtWorld(4, 5, H, 0.92), detectionAtWorld(10, 5, H, 0.91)],
      H,
      0.1
    );
    expect(f1).toHaveLength(2);
    const idA = f1[0].id;
    const idB = f1[1].id;

    // Frame 2: smooth motion, person A drops to low-confidence (ByteTrack Stage 2)
    const f2 = tracker.update(
      [detectionAtWorld(4.12, 5.02, H, 0.25), detectionAtWorld(9.9, 5.0, H, 0.89)],
      H,
      0.1
    );
    expect(f2.map((t) => t.id).sort()).toEqual([idA, idB].sort());

    // Frame 3: person A completely occluded for 1 frame
    const f3 = tracker.update([detectionAtWorld(9.8, 5.0, H, 0.9)], H, 0.1);
    expect(f3).toHaveLength(1);
    expect(f3[0].id).toBe(idB);

    // Frame 4: person A reappears near predicted position -> keeps same ID
    const f4 = tracker.update(
      [detectionAtWorld(4.35, 5.05, H, 0.88), detectionAtWorld(9.7, 5.0, H, 0.9)],
      H,
      0.1
    );
    expect(f4.map((t) => t.id).sort()).toEqual([idA, idB].sort());
  });
});

describe('ContactGraphEngine', () => {
  const makePerson = (id: number, x: number, y: number): TrackedPerson => ({
    id,
    tag: `#${String(id).padStart(4, '0')}`,
    bbox: { xmin: 0, ymin: 0, xmax: 0.1, ymax: 0.1 },
    footImage: { x: 0.05, y: 0.1 },
    worldPos: { x, y },
    worldVel: { x: 0, y: 0 },
    score: 0.95,
    ageFrames: 5,
    missedFrames: 0,
  });

  it('accumulates exposure duration and identifies 1st and 2nd degree contact chains', () => {
    const graph = new ContactGraphEngine({
      distanceThresholdM: 2.0,
      minDurationSec: 1.0,
      occlusionGraceSec: 1.0,
    });

    // t = 0..2s: Subject #143 is 1.0m from #200; #200 is 1.2m from #300; #143 is 2.2m from #300
    for (let step = 0; step < 20; step++) {
      graph.step(
        [
          makePerson(143, 5.0, 5.0),
          makePerson(200, 6.0, 5.0),
          makePerson(300, 7.2, 5.0),
          makePerson(999, 15.0, 12.0), // far away
        ],
        0.1
      );
    }

    const trace = graph.traceIndexCase(143);
    expect(trace.firstDegreeIds.has(200)).toBe(true);
    expect(trace.firstDegreeIds.has(300)).toBe(false);
    expect(trace.secondDegreeIds.has(300)).toBe(true);
    expect(trace.secondDegreeIds.has(999)).toBe(false);

    const confirmed = graph.getConfirmedEdges();
    expect(confirmed).toHaveLength(2);
    expect(confirmed[0].durationSec).toBeCloseTo(2.0, 3);
    expect(confirmed[0].exposureScore).toBeGreaterThan(0);

    // Verify JSON and CSV exports contain expected tags
    expect(graph.exportJSON()).toContain('#0143');
    expect(graph.exportCSV()).toContain('#0143,#0200');
  });
});
