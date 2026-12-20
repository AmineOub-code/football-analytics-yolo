import numpy as np

from football_analytics.view_transformer import PitchConfig, ViewTransformer

SOURCE = np.array([[300, 200], [1600, 220], [1850, 950], [80, 900]], dtype=np.float32)


def test_corners_map_exactly():
    pitch = PitchConfig()
    vt = ViewTransformer.from_pixel_corners(SOURCE, pitch)
    out = vt.transform_points(SOURCE)
    np.testing.assert_allclose(out, pitch.corners, atol=1e-3)


def test_midpoint_of_rectangle():
    # An affine-looking source (parallelogram) keeps midpoints.
    src = np.array([[100, 100], [500, 100], [500, 300], [100, 300]], dtype=np.float32)
    dst = np.array([[0, 0], [40, 0], [40, 20], [0, 20]], dtype=np.float32)
    vt = ViewTransformer(src, dst)
    out = vt.transform_points(np.array([[300, 200]]))
    np.testing.assert_allclose(out, [[20, 10]], atol=1e-4)


def test_perspective_centre_maps_to_diagonal_intersection():
    pitch = PitchConfig()
    vt = ViewTransformer.from_pixel_corners(SOURCE, pitch)
    # Intersection of the image diagonals is the image of the pitch centre.
    p1, p2, p3, p4 = SOURCE.astype(np.float64)
    d1, d2 = p3 - p1, p4 - p2
    def cross2(a, b):
        return a[0] * b[1] - a[1] * b[0]

    t = cross2(p2 - p1, d2) / cross2(d1, d2)
    centre_px = p1 + t * d1
    out = vt.transform_points(centre_px[None])
    np.testing.assert_allclose(out[0], [pitch.length / 2, pitch.width / 2], atol=1e-2)


def test_target_region():
    region = np.array([[0, 13.84], [16.5, 13.84], [16.5, 54.16], [0, 54.16]], dtype=np.float32)
    vt = ViewTransformer.from_pixel_corners(SOURCE, target_region=region)
    np.testing.assert_allclose(vt.transform_points(SOURCE), region, atol=1e-3)


def test_empty_points():
    vt = ViewTransformer.from_pixel_corners(SOURCE)
    out = vt.transform_points(np.empty((0, 2)))
    assert out.shape == (0, 2)
