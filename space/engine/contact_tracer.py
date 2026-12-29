"""O(N) Spatial-Hash spatio-temporal epidemiological contact tracing graph (Python engine)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Set, Tuple


@dataclass
class ContactRecord:
    a_id: int
    b_id: int
    active: bool
    current_dist_m: float
    min_dist_m: float
    duration_sec: float
    exposure_score: float
    first_contact_sec: float
    last_contact_sec: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["a_tag"] = f"#{self.a_id:04d}"
        d["b_tag"] = f"#{self.b_id:04d}"
        return d


class ContactTracer:
    """Tracks pairwise metric close contacts via O(N) spatial hashing and 2-hop BFS."""

    def __init__(
        self,
        distance_threshold_m: float = 2.0,
        min_duration_sec: float = 2.0,
        occlusion_grace_sec: float = 1.5,
    ) -> None:
        self.distance_threshold_m = distance_threshold_m
        self.min_duration_sec = min_duration_sec
        self.occlusion_grace_sec = occlusion_grace_sec
        self.elapsed_sec = 0.0
        self._edges: Dict[Tuple[int, int], ContactRecord] = {}
        self._active_keys: Set[Tuple[int, int]] = set()

    def step(self, world_tracks: List[Tuple[int, float, float]], dt_sec: float) -> None:
        """Advance contact graph with [(track_id, world_x_m, world_y_m), ...] in O(N * k)."""
        dt = max(0.0, min(1.0, dt_sec))
        self.elapsed_sec += dt
        thresh = self.distance_threshold_m
        thresh_sq = thresh * thresh
        inv_cell = 1.0 / max(0.5, thresh)
        decay = max(0.5, thresh * 0.5)
        seen: Set[Tuple[int, int]] = set()

        grid: Dict[Tuple[int, int], List[Tuple[int, float, float]]] = {}
        for item in world_tracks:
            _, x, y = item
            cell = (int(math.floor(x * inv_cell)), int(math.floor(y * inv_cell)))
            grid.setdefault(cell, []).append(item)

        for id_a, ax, ay in world_tracks:
            cx = int(math.floor(ax * inv_cell))
            cy = int(math.floor(ay * inv_cell))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    bucket = grid.get((cx + dx, cy + dy))
                    if not bucket:
                        continue
                    for id_b, bx, by in bucket:
                        if id_b <= id_a:
                            continue
                        ddx = ax - bx
                        ddy = ay - by
                        dist_sq = ddx * ddx + ddy * ddy
                        if dist_sq > thresh_sq:
                            continue
                        dist = math.sqrt(dist_sq)
                        key = (id_a, id_b)
                        seen.add(key)
                        exp_delta = math.exp(-dist / decay) * dt
                        rec = self._edges.get(key)
                        if rec is None:
                            self._edges[key] = ContactRecord(
                                a_id=id_a,
                                b_id=id_b,
                                active=True,
                                current_dist_m=dist,
                                min_dist_m=dist,
                                duration_sec=dt,
                                exposure_score=exp_delta,
                                first_contact_sec=self.elapsed_sec,
                                last_contact_sec=self.elapsed_sec,
                            )
                        else:
                            rec.active = True
                            rec.current_dist_m = dist
                            if dist < rec.min_dist_m:
                                rec.min_dist_m = dist
                            rec.duration_sec += dt
                            rec.exposure_score += exp_delta
                            rec.last_contact_sec = self.elapsed_sec
                        self._active_keys.add(key)

        stale: List[Tuple[int, int]] = []
        for key in self._active_keys:
            if key in seen:
                continue
            rec = self._edges.get(key)
            if rec is None or (self.elapsed_sec - rec.last_contact_sec > self.occlusion_grace_sec):
                if rec is not None:
                    rec.active = False
                stale.append(key)
        for key in stale:
            self._active_keys.discard(key)

    def active_records(self) -> List[ContactRecord]:
        return [
            self._edges[k]
            for k in self._active_keys
            if k in self._edges and self._edges[k].active
        ]

    def trace_index_case(self, index_id: int) -> Dict[str, object]:
        """Returns 1st- and 2nd-degree contact sets for an index subject."""
        adj: Dict[int, List[ContactRecord]] = {}
        min_vis = min(0.4, self.min_duration_sec)
        for rec in self._edges.values():
            if not rec.active and rec.duration_sec < min_vis:
                continue
            adj.setdefault(rec.a_id, []).append(rec)
            adj.setdefault(rec.b_id, []).append(rec)

        first_deg: Set[int] = set()
        for rec in adj.get(index_id, []):
            other = rec.b_id if rec.a_id == index_id else rec.a_id
            first_deg.add(other)

        second_deg: Set[int] = set()
        for d1 in first_deg:
            for rec in adj.get(d1, []):
                other = rec.b_id if rec.a_id == d1 else rec.a_id
                if other != index_id and other not in first_deg:
                    second_deg.add(other)

        return {
            "index_id": index_id,
            "first_degree": sorted(first_deg),
            "second_degree": sorted(second_deg),
        }

    def export_records(self) -> List[dict]:
        return [
            r.to_dict()
            for r in sorted(
                self._edges.values(), key=lambda x: x.exposure_score, reverse=True
            )
        ]
