"""Deterministic rendering tests on generated PDFs (no model, no network)."""

import numpy as np
import pytest

from formalens.core.errors import CorruptDocument, ResourceLimitExceeded
from formalens.rendering.coords import norm_to_pixels
from formalens.rendering.pdf import iter_pdf_pages, open_pdf
from pdf_factory import make_pdf

DPIS = {"preview": 36, "retrieval": 72, "detail": 144}


def _ink_centroid(img):
    a = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(a < 128)
    assert len(xs), "no ink rendered"
    return xs.mean() / a.shape[1], ys.mean() / a.shape[0]


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_text_box_matches_rendered_ink(rot):
    """The normalised box from the text layer must lie on the rendered glyphs, for every rotation."""
    pdf = make_pdf([[(72, 700, "REVENUE 2025")]], rotations=[rot], font_size=24)
    (page,) = list(iter_pdf_pages(pdf, DPIS, 10, 50_000_000))
    assert page.error is None
    assert page.geometry.rotation == rot
    (span,) = page.spans
    assert span.text == "REVENUE 2025"
    img = page.images["detail"]
    x0, y0, x1, y1 = norm_to_pixels(span.bbox, img.width, img.height)
    cx, cy = _ink_centroid(img)
    assert x0 / img.width <= cx <= x1 / img.width
    assert y0 / img.height <= cy <= y1 / img.height
    # Ink inside the box should be most of the page's ink.
    a = np.asarray(img.convert("L")) < 128
    assert a[y0:y1, x0:x1].sum() / a.sum() > 0.95


def test_rotated_page_dimensions_swap():
    pdf = make_pdf([[(72, 700, "x")]], rotations=[90])
    (page,) = list(iter_pdf_pages(pdf, DPIS, 10, 50_000_000))
    img = page.images["retrieval"]
    assert img.width > img.height  # portrait page rotated to landscape
    assert page.geometry.display_size == (792.0, 612.0)


def test_three_resolutions_increase():
    pdf = make_pdf([[(72, 700, "x")]])
    (page,) = list(iter_pdf_pages(pdf, DPIS, 10, 50_000_000))
    w = [page.images[k].width for k in ("preview", "retrieval", "detail")]
    assert w == sorted(w) and w[0] < w[2]
    assert page.dpis["retrieval"] == pytest.approx(72)


def test_pixel_budget_caps_render_size():
    pdf = make_pdf([[(72, 700, "x")]], width=14400, height=14400)  # 200in x 200in page
    (page,) = list(iter_pdf_pages(pdf, DPIS, 10, 2_000_000))
    img = page.images["detail"]
    assert img.width * img.height <= 2_000_000 * 1.01


def test_page_limit_and_corrupt_input():
    pdf = make_pdf([[(72, 700, "p")]] * 3)
    with pytest.raises(ResourceLimitExceeded):
        open_pdf(pdf, max_pages=2)
    with pytest.raises(CorruptDocument):
        open_pdf(b"%PDF-1.4\n garbage", max_pages=10)


def test_selected_pages_only():
    pdf = make_pdf([[(72, 700, f"page {i}")] for i in range(1, 4)])
    pages = list(iter_pdf_pages(pdf, DPIS, 10, 50_000_000, pages={2}))
    assert [p.page_number for p in pages] == [2]
    assert pages[0].spans[0].text == "page 2"
