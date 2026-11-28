import itertools

import pytest

from formalens.rendering.coords import (
    PageGeometry,
    crop_to_page,
    norm_to_pdf,
    norm_to_pixels,
    pdf_to_norm,
)

W, H = 612.0, 792.0


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
@pytest.mark.parametrize("crop", [(0, 0, W, H), (20, 30, 600, 780)])
def test_round_trip(rot, crop):
    g = PageGeometry(*crop, rotation=rot)
    for box in [(72, 700, 126, 709), (crop[0], crop[1], crop[2], crop[3]), (300, 100, 310, 400)]:
        n = pdf_to_norm(box, g)
        assert all(0 <= c <= 1 for c in n) and n[0] < n[2] and n[1] < n[3]
        back = norm_to_pdf(n, g)
        assert back == pytest.approx(box, abs=1e-6)


def test_unrotated_top_left_text_is_near_origin():
    g = PageGeometry(0, 0, W, H, 0)
    x0, y0, x1, y1 = pdf_to_norm((72, 700, 126, 709), g)
    assert x0 == pytest.approx(72 / W) and y0 == pytest.approx((H - 709) / H)


@pytest.mark.parametrize(
    ("rot", "corner"),
    [(0, "tl"), (90, "tr"), (180, "br"), (270, "bl")],
)
def test_rotation_moves_top_left_corner_clockwise(rot, corner):
    g = PageGeometry(0, 0, W, H, rot)
    x0, y0, x1, y1 = pdf_to_norm((0, H - 10, 10, H), g)  # tiny box at unrotated top-left
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    expect = {"tl": (0, 0), "tr": (1, 0), "br": (1, 1), "bl": (0, 1)}[corner]
    assert abs(cx - expect[0]) < 0.05 and abs(cy - expect[1]) < 0.05


def test_display_size_swaps_for_quarter_turns():
    assert PageGeometry(0, 0, W, H, 90).display_size == (H, W)
    assert PageGeometry(0, 0, W, H, 180).display_size == (W, H)


def test_invalid_geometry():
    with pytest.raises(ValueError):
        PageGeometry(0, 0, W, H, 45)
    with pytest.raises(ValueError):
        PageGeometry(10, 0, 5, H, 0)


def test_pixels_cover_box_and_clip():
    assert norm_to_pixels((0.101, 0.2, 0.5, 0.999), 100, 200) == (10, 40, 50, 200)
    assert norm_to_pixels((0.0, 0.0, 1.0, 1.0), 7, 9) == (0, 0, 7, 9)


def test_crop_to_page():
    for a, b in itertools.product([0.0, 0.5], [0.5, 1.0]):
        box = crop_to_page((a, a, b, b), (0.2, 0.4, 0.6, 0.8))
        assert box == pytest.approx((0.2 + a * 0.4, 0.4 + a * 0.4, 0.2 + b * 0.4, 0.4 + b * 0.4))
