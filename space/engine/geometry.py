"""Metric ground-plane homography and radius-clipped Voronoi tessellation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial import Voronoi


@dataclass(frozen=True)
class Calibration:
    """Four normalized [0..1] image corners mapped to metric width x height (meters)."""

    image_points: Tuple[Tuple[float, float], ...]
    width_meters: float = 18.0
    height_meters: float = 14.0


def classify_proxemic_zone(distance_m: float) -> str:
    if distance_m < 0.45:
        return "INTIMATE"
    if distance_m < 1.2:
        return "PERSONAL"
    if distance_m < 3.6:
        return "SOCIAL"
    return "PUBLIC"


def build_homography(cal: Calibration) -> Tuple[np.ndarray, np.ndarray]:
    """Computes forward (normalized image -> world meters) and inverse 3x3 homography."""
    src = np.array(cal.image_points, dtype=np.float32)
    dst = np.array(
        [
            [0.0, 0.0],
            [cal.width_meters, 0.0],
            [cal.width_meters, cal.height_meters],
            [0.0, cal.height_meters],
        ],
        dtype=np.float32,
    )
    h_fwd = cv2.getPerspectiveTransform(src, dst)
    h_inv = np.linalg.inv(h_fwd)
    return h_fwd.astype(np.float64), h_inv.astype(np.float64)


def apply_homography(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Transforms Nx2 points using a 3x3 homography matrix."""
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    ones = np.ones((len(pts), 1), dtype=np.float64)
    homog = np.hstack([pts.astype(np.float64), ones])
    proj = homog @ h.T
    w = np.where(np.abs(proj[:, 2:3]) < 1e-9, 1e-9, proj[:, 2:3])
    return proj[:, :2] / w


def polygon_area(poly: Sequence[Tuple[float, float]]) -> float:
    """Exact polygon area via the Shoelace formula."""
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def circle_polygon(cx: float, cy: float, radius: float, segments: int = 24) -> List[Tuple[float, float]]:
    return [
        (
            cx + radius * math.cos(2.0 * math.pi * i / segments),
            cy + radius * math.sin(2.0 * math.pi * i / segments),
        )
        for i in range(segments)
    ]


def clip_polygon_convex(
    subject: Sequence[Tuple[float, float]],
    clip_ccw: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman clipping of a polygon against a convex CCW clip polygon."""
    if len(subject) < 3 or len(clip_ccw) < 3:
        return []
    output = list(subject)

    for i in range(len(clip_ccw)):
        ax, ay = clip_ccw[i]
        bx, by = clip_ccw[(i + 1) % len(clip_ccw)]
        ex, ey = bx - ax, by - ay
        inp = output
        output = []
        if not inp:
            break

        def inside(pt: Tuple[float, float]) -> bool:
            return ex * (pt[1] - ay) - ey * (pt[0] - ax) >= -1e-9

        def intersect(p1: Tuple[float, float], p2: Tuple[float, float]) -> Tuple[float, float]:
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            denom = ex * dy - ey * dx
            if abs(denom) < 1e-12:
                return p2
            t = (ex * (ay - p1[1]) - ey * (ax - p1[0])) / denom
            return (p1[0] + t * dx, p1[1] + t * dy)

        prev = inp[-1]
        prev_in = inside(prev)
        for curr in inp:
            curr_in = inside(curr)
            if curr_in:
                if not prev_in:
                    output.append(intersect(prev, curr))
                output.append(curr)
            elif prev_in:
                output.append(intersect(prev, curr))
            prev = curr
            prev_in = curr_in

    return output


@dataclass
class VoronoiCell:
    track_id: int
    world_polygon: List[Tuple[float, float]]
    image_polygon: List[Tuple[float, float]]
    area_sqm: float
    effective_radius_m: float
    nearest_dist_m: float
    zone: str


def compute_clipped_voronoi_cells(
    track_ids: Sequence[int],
    world_points: np.ndarray,
    h_inv: np.ndarray,
    width_m: float,
    height_m: float,
    max_radius_m: float = 3.6,
) -> List[VoronoiCell]:
    """Computes full radius- and ROI-clipped Voronoi polygons projected back to image space."""
    n = len(world_points)
    if n == 0:
        return []

    roi_ccw = [
        (0.0, 0.0),
        (width_m, 0.0),
        (width_m, height_m),
        (0.0, height_m),
    ]

    raw_polys: List[List[Tuple[float, float]]] = []
    if n < 4:
        for i in range(n):
            px, py = float(world_points[i, 0]), float(world_points[i, 1])
            poly = clip_polygon_convex(circle_polygon(px, py, max_radius_m), roi_ccw)
            for j in range(n):
                if i == j:
                    continue
                qx, qy = float(world_points[j, 0]), float(world_points[j, 1])
                mx, my = 0.5 * (px + qx), 0.5 * (py + qy)
                nx, ny = px - qx, py - qy
                tx, ty = ny, -nx
                big = 1e4
                half_plane = [
                    (mx - tx * big, my - ty * big),
                    (mx + tx * big, my + ty * big),
                    (mx + tx * big + nx * big, my + ty * big + ny * big),
                    (mx - tx * big + nx * big, my - ty * big + ny * big),
                ]
                poly = clip_polygon_convex(poly, half_plane)
            raw_polys.append(poly)
    else:
        pad = max(width_m, height_m) * 2.0
        dummies = np.array(
            [
                [-pad, -pad],
                [width_m + pad, -pad],
                [width_m + pad, height_m + pad],
                [-pad, height_m + pad],
            ],
            dtype=np.float64,
        )
        vor = Voronoi(np.vstack([world_points.astype(np.float64), dummies]))
        for i in range(n):
            verts_idx = vor.regions[vor.point_region[i]]
            if not verts_idx or -1 in verts_idx:
                poly = circle_polygon(float(world_points[i, 0]), float(world_points[i, 1]), max_radius_m)
            else:
                poly = [(float(vor.vertices[v, 0]), float(vor.vertices[v, 1])) for v in verts_idx]
                signed = sum(
                    poly[k][0] * poly[(k + 1) % len(poly)][1]
                    - poly[(k + 1) % len(poly)][0] * poly[k][1]
                    for k in range(len(poly))
                )
                if signed < 0:
                    poly.reverse()
            circ = circle_polygon(float(world_points[i, 0]), float(world_points[i, 1]), max_radius_m)
            raw_polys.append(clip_polygon_convex(clip_polygon_convex(poly, circ), roi_ccw))

    cells: List[VoronoiCell] = []
    for i in range(n):
        poly = raw_polys[i]
        area = polygon_area(poly)
        if poly:
            img_arr = apply_homography(h_inv, np.array(poly, dtype=np.float64))
            img_poly = [(float(p[0]), float(p[1])) for p in img_arr]
        else:
            img_poly = []

        nearest = max_radius_m * 2.0
        for j in range(n):
            if i == j:
                continue
            d = math.hypot(
                float(world_points[i, 0] - world_points[j, 0]),
                float(world_points[i, 1] - world_points[j, 1]),
            )
            if d < nearest:
                nearest = d

        cells.append(
            VoronoiCell(
                track_id=int(track_ids[i]),
                world_polygon=poly,
                image_polygon=img_poly,
                area_sqm=area,
                effective_radius_m=math.sqrt(area / math.pi) if area > 0 else 0.0,
                nearest_dist_m=nearest,
                zone=classify_proxemic_zone(nearest),
            )
        )
    return cells


def compute_clipped_voronoi_areas(
    world_points: np.ndarray,
    width_m: float,
    height_m: float,
    max_radius_m: float = 3.6,
) -> List[float]:
    """Computes radius- and ROI-clipped Voronoi personal-space areas (m²) for N points."""
    cells = compute_clipped_voronoi_cells(
        track_ids=list(range(len(world_points))),
        world_points=world_points,
        h_inv=np.eye(3, dtype=np.float64),
        width_m=width_m,
        height_m=height_m,
        max_radius_m=max_radius_m,
    )
    return [c.area_sqm for c in cells]
