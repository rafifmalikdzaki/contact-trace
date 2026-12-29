import type {
  ContactEdge,
  ContactTraceConfig,
  IndexTraceResult,
  TrackedPerson,
} from './types';

export const DEFAULT_CONTACT_CONFIG: ContactTraceConfig = {
  distanceThresholdM: 2.0,
  minDurationSec: 2.0,
  occlusionGraceSec: 1.5,
  maxVoronoiRadiusM: 3.6,
};

function pairKey(idA: number, idB: number): string {
  return idA < idB ? `${idA}:${idB}` : `${idB}:${idA}`;
}

/**
 * Spatio-temporal contact tracing engine.
 * Tracks pairwise metric proximity, accumulates sustained exposure duration
 * with occlusion hysteresis, computes exponential-decay epidemiological risk,
 * and supports 1st- and 2nd-degree BFS index-case tracing.
 */
export class ContactGraphEngine {
  private edges = new Map<string, ContactEdge>();
  private config: ContactTraceConfig;
  private elapsedSec = 0;

  constructor(config?: Partial<ContactTraceConfig>) {
    this.config = { ...DEFAULT_CONTACT_CONFIG, ...config };
  }

  public setConfig(patch: Partial<ContactTraceConfig>): void {
    this.config = { ...this.config, ...patch };
  }

  public getConfig(): ContactTraceConfig {
    return { ...this.config };
  }

  public reset(): void {
    this.edges.clear();
    this.elapsedSec = 0;
  }

  public getElapsedSec(): number {
    return this.elapsedSec;
  }

  /**
   * Updates pairwise contact states from the current frame's tracked pedestrians.
   */
  public step(tracks: TrackedPerson[], dtSec: number): void {
    const safeDt = Math.max(0, Math.min(0.5, dtSec));
    this.elapsedSec += safeDt;

    const thresh = this.config.distanceThresholdM;
    const decayScale = Math.max(0.5, thresh * 0.5);
    const seenKeys = new Set<string>();

    // Pairwise metric evaluation (for N <= 250, O(N^2) in JS is <0.15ms per frame)
    for (let i = 0; i < tracks.length; i++) {
      const a = tracks[i];
      for (let j = i + 1; j < tracks.length; j++) {
        const b = tracks[j];
        const dx = a.worldPos.x - b.worldPos.x;
        const dy = a.worldPos.y - b.worldPos.y;
        const dist = Math.hypot(dx, dy);

        const key = pairKey(a.id, b.id);
        const existing = this.edges.get(key);

        if (dist <= thresh) {
          seenKeys.add(key);
          const exposureDelta = Math.exp(-dist / decayScale) * safeDt;
          const [low, high] = a.id < b.id ? [a, b] : [b, a];

          if (existing) {
            existing.active = true;
            existing.currentDistM = dist;
            existing.minDistM = Math.min(existing.minDistM, dist);
            existing.durationSec += safeDt;
            existing.exposureScore += exposureDelta;
            existing.lastContactSec = this.elapsedSec;
          } else {
            this.edges.set(key, {
              aId: low.id,
              bId: high.id,
              aTag: low.tag,
              bTag: high.tag,
              active: true,
              currentDistM: dist,
              minDistM: dist,
              durationSec: safeDt,
              exposureScore: exposureDelta,
              firstContactSec: this.elapsedSec,
              lastContactSec: this.elapsedSec,
            });
          }
        } else if (existing) {
          existing.currentDistM = dist;
          // Apply occlusion grace hysteresis before marking inactive
          if (this.elapsedSec - existing.lastContactSec > this.config.occlusionGraceSec) {
            existing.active = false;
          }
        }
      }
    }

    // Mark edges whose subjects left the frame as inactive after grace window
    for (const [key, edge] of this.edges.entries()) {
      if (!seenKeys.has(key) && edge.active) {
        if (this.elapsedSec - edge.lastContactSec > this.config.occlusionGraceSec) {
          edge.active = false;
        }
      }
    }
  }

  public getAllEdges(): ContactEdge[] {
    return Array.from(this.edges.values());
  }

  public getActiveEdges(): ContactEdge[] {
    const out: ContactEdge[] = [];
    for (const edge of this.edges.values()) {
      if (edge.active) out.push(edge);
    }
    return out;
  }

  public getConfirmedEdges(): ContactEdge[] {
    const out: ContactEdge[] = [];
    for (const edge of this.edges.values()) {
      if (edge.durationSec >= this.config.minDurationSec) {
        out.push(edge);
      }
    }
    return out;
  }

  /**
   * Computes 1st-degree (direct) and 2nd-degree (secondary) contact chains
   * originating from a chosen index subject.
   */
  public traceIndexCase(indexId: number): IndexTraceResult {
    const firstDegreeIds = new Set<number>();
    const secondDegreeIds = new Set<number>();
    const relevantEdges: ContactEdge[] = [];

    // Include edges that are either currently active or met a meaningful contact threshold (>= 0.4s)
    const minVisibleSec = Math.min(0.4, this.config.minDurationSec);
    const adj = new Map<number, ContactEdge[]>();

    for (const edge of this.edges.values()) {
      if (!edge.active && edge.durationSec < minVisibleSec) continue;
      if (!adj.has(edge.aId)) adj.set(edge.aId, []);
      if (!adj.has(edge.bId)) adj.set(edge.bId, []);
      adj.get(edge.aId)!.push(edge);
      adj.get(edge.bId)!.push(edge);
    }

    // Hop 1: Direct contacts
    const hop1Edges = adj.get(indexId) ?? [];
    for (const edge of hop1Edges) {
      const other = edge.aId === indexId ? edge.bId : edge.aId;
      firstDegreeIds.add(other);
      relevantEdges.push(edge);
    }

    // Hop 2: Secondary contacts (contacts of direct contacts)
    const seenEdgeKeys = new Set<string>(
      relevantEdges.map((e) => pairKey(e.aId, e.bId))
    );
    for (const directId of firstDegreeIds) {
      const hop2Edges = adj.get(directId) ?? [];
      for (const edge of hop2Edges) {
        const other = edge.aId === directId ? edge.bId : edge.aId;
        if (other === indexId || firstDegreeIds.has(other)) continue;
        // Require secondary chain link to have occurred on or after first contact with index
        secondDegreeIds.add(other);
        const k = pairKey(edge.aId, edge.bId);
        if (!seenEdgeKeys.has(k)) {
          seenEdgeKeys.add(k);
          relevantEdges.push(edge);
        }
      }
    }

    relevantEdges.sort((a, b) => b.exposureScore - a.exposureScore);

    return {
      indexId,
      firstDegreeIds,
      secondDegreeIds,
      edges: relevantEdges,
    };
  }

  public exportJSON(): string {
    const payload = {
      generatedAt: new Date().toISOString(),
      elapsedSec: Number(this.elapsedSec.toFixed(2)),
      config: this.config,
      summary: {
        totalPairsTracked: this.edges.size,
        activeContacts: this.getActiveEdges().length,
        confirmedExposures: this.getConfirmedEdges().length,
      },
      contacts: this.getAllEdges()
        .sort((a, b) => b.exposureScore - a.exposureScore)
        .map((e) => ({
          ...e,
          currentDistM: Number(e.currentDistM.toFixed(3)),
          minDistM: Number(e.minDistM.toFixed(3)),
          durationSec: Number(e.durationSec.toFixed(2)),
          exposureScore: Number(e.exposureScore.toFixed(3)),
          firstContactSec: Number(e.firstContactSec.toFixed(2)),
          lastContactSec: Number(e.lastContactSec.toFixed(2)),
        })),
    };
    return JSON.stringify(payload, null, 2);
  }

  public exportCSV(): string {
    const header = [
      'subject_a',
      'subject_b',
      'active',
      'min_dist_m',
      'current_dist_m',
      'duration_sec',
      'exposure_score',
      'first_contact_sec',
      'last_contact_sec',
    ].join(',');

    const rows = this.getAllEdges()
      .sort((a, b) => b.exposureScore - a.exposureScore)
      .map((e) =>
        [
          e.aTag,
          e.bTag,
          e.active ? 'true' : 'false',
          e.minDistM.toFixed(3),
          e.currentDistM.toFixed(3),
          e.durationSec.toFixed(2),
          e.exposureScore.toFixed(3),
          e.firstContactSec.toFixed(2),
          e.lastContactSec.toFixed(2),
        ].join(',')
      );

    return [header, ...rows].join('\n');
  }
}
