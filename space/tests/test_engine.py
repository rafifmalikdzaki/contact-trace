"""Unit tests for the Python geometry and contact tracing engine."""

import math
import numpy as np
import pytest

from engine.contact_tracer import ContactTracer
from engine.geometry import (
    Calibration,
    apply_homography,
    build_homography,
    classify_proxemic_zone,
    compute_clipped_voronoi_areas,
)


def test_homography_round_trip():
    cal = Calibration(
        image_points=((0.22, 0.14), (0.78, 0.14), (0.96, 0.92), (0.04, 0.92)),
        width_meters=18.0,
        height_meters=14.0,
    )
    h_fwd, h_inv = build_homography(cal)
    pts = np.array([[0.5, 0.5], [0.3, 0.25], [0.75, 0.8]], dtype=np.float64)
    world = apply_homography(h_fwd, pts)
    reproj = apply_homography(h_inv, world)
    assert np.allclose(pts, reproj, atol=1e-5)


def test_clipped_voronoi_isolated_and_dense():
    # Single isolated subject at center of 18x14m space with R=3.0m
    areas_1 = compute_clipped_voronoi_areas(np.array([[9.0, 7.0]]), 18.0, 14.0, max_radius_m=3.0)
    expected_circle = math.pi * 9.0
    assert areas_1[0] == pytest.approx(expected_circle, rel=0.02)

    # 5 symmetric points
    pts = np.array([[5.0, 5.0], [9.0, 5.0], [5.0, 9.0], [9.0, 9.0], [7.0, 7.0]])
    areas_5 = compute_clipped_voronoi_areas(pts, 18.0, 14.0, max_radius_m=3.6)
    assert len(areas_5) == 5
    # Center point is enclosed by 4 equidistant neighbors (2*sqrt(2)m away) -> square of area 8 m²
    assert areas_5[4] == pytest.approx(8.0, rel=0.02)


def test_proxemics_zones():
    assert classify_proxemic_zone(0.3) == "INTIMATE"
    assert classify_proxemic_zone(0.8) == "PERSONAL"
    assert classify_proxemic_zone(2.2) == "SOCIAL"
    assert classify_proxemic_zone(4.0) == "PUBLIC"


def test_contact_tracer_two_hop_chain():
    tracer = ContactTracer(distance_threshold_m=2.0, min_duration_sec=1.0, occlusion_grace_sec=1.0)
    for _ in range(15):
        tracer.step(
            [
                (143, 5.0, 5.0),
                (201, 6.0, 5.0),
                (305, 7.3, 5.0),
                (900, 16.0, 12.0),
            ],
            dt_sec=0.1,
        )

    chain = tracer.trace_index_case(143)
    assert chain["first_degree"] == [201]
    assert chain["second_degree"] == [305]

    records = tracer.export_records()
    assert len(records) == 2
    assert records[0]["duration_sec"] == pytest.approx(1.5, rel=1e-3)
