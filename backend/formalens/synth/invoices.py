"""Invoice generator with controlled, template-preserving counterfactual edits.

Design
------
* Documents are rendered from a structured :class:`InvoiceSpec`, so every value and its bounding box is known.
* A **counterfactual variant** changes exactly one attribute and keeps the template, style and every other value.
* Queries are *attribute-conditioned*: each query names the value of one decisive attribute (for example
  "Which invoice has a total due of 1,250.00 USD?"). A variant that changes that attribute no longer matches the
  query → ``irrelevant``. A variant that changes a *different* attribute still matches → ``still_relevant``.
  This is how "a modified document is not automatically a negative" is enforced.
* Relevance is verified by construction **and** by an automated check that the decisive value string is
  present in the positive's rendered fields and absent from the negative's.
* All names, IDs and amounts are random and fictitious. No real personal or financial data is used.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from decimal import ROUND_HALF_UP, Decimal

from PIL import Image, ImageDraw, ImageFont

Box = tuple[float, float, float, float]

_VENDOR_A = ["Northwind", "Bluepeak", "Ironleaf", "Copperline", "Silverbay", "Redfern", "Oakridge", "Granite"]
_VENDOR_B = ["Supplies", "Industrial", "Logistics", "Components", "Systems", "Trading", "Machinery", "Services"]
_CUSTOMERS = ["Alder Retail", "Birch Foods", "Cedar Motors", "Dune Energy", "Elm Pharma", "Fjord Marine"]
_ITEMS = [
    "Hydraulic pump",
    "Steel bracket",
    "Control valve",
    "Cable assembly",
    "Bearing kit",
    "Pressure sensor",
    "Filter cartridge",
    "Drive belt",
    "Gasket set",
    "Relay module",
]
_TERMS = ["Net 15", "Net 30", "Net 45", "Net 60"]
_CURRENCIES = ["USD", "EUR", "GBP"]

ATTRIBUTES = ("invoice_id", "issue_date", "vendor", "total", "currency", "payment_terms")


@dataclass(frozen=True)
class LineItem:
    description: str
    quantity: int
    unit_price: Decimal

    @property
    def amount(self) -> Decimal:
        return (self.unit_price * self.quantity).quantize(Decimal("0.01"), ROUND_HALF_UP)


@dataclass(frozen=True)
class InvoiceSpec:
    spec_id: str
    invoice_id: str
    issue_date: str  # ISO yyyy-mm-dd
    vendor: str
    customer: str
    currency: str
    payment_terms: str
    items: tuple[LineItem, ...]

    @property
    def total(self) -> Decimal:
        return sum((i.amount for i in self.items), Decimal("0.00"))

    def field_text(self) -> dict[str, str]:
        """Rendered string of every decisive attribute (what a reader would see on the page)."""
        return {
            "invoice_id": self.invoice_id,
            "issue_date": self.issue_date,
            "vendor": self.vendor,
            "total": f"{self.total:,.2f}",
            "currency": self.currency,
            "payment_terms": self.payment_terms,
        }


@dataclass(frozen=True)
class Template:
    template_id: str
    family: str
    width: int = 1240
    height: int = 1754  # A4 at 150 dpi
    header_left: bool = True
    font_scale: float = 1.0
    accent: tuple[int, int, int] = (30, 60, 110)


TEMPLATES = {
    "inv_classic": Template("inv_classic", "invoice_a", header_left=True, accent=(30, 60, 110)),
    "inv_modern": Template("inv_modern", "invoice_b", header_left=False, font_scale=1.1, accent=(20, 110, 80)),
}


def random_spec(rng: random.Random, spec_id: str) -> InvoiceSpec:
    year = rng.choice([2023, 2024, 2025])
    items = tuple(
        LineItem(rng.choice(_ITEMS), rng.randint(1, 60), Decimal(rng.randint(500, 250000)) / 100)
        for _ in range(rng.randint(2, 5))
    )
    return InvoiceSpec(
        spec_id=spec_id,
        invoice_id=f"INV-{year}-{rng.randint(1000, 9999)}",
        issue_date=f"{year}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        vendor=f"{rng.choice(_VENDOR_A)} {rng.choice(_VENDOR_B)} Ltd",
        customer=rng.choice(_CUSTOMERS),
        currency=rng.choice(_CURRENCIES),
        payment_terms=rng.choice(_TERMS),
        items=items,
    )


# Finer-grained edit kinds used only by the stress test set (never by the 0.1.0 training data).
# ``kind=None`` is the original edit; its random-number use is unchanged so old datasets rebuild identically.
EDIT_KINDS: dict[str, tuple[str, ...]] = {
    "issue_date": ("month", "day"),  # month ±1 or day ±1, same year
    "invoice_id": ("digit",),  # last digit only
    "total": ("small",),  # one unit price ±0.01 on the smallest-quantity line → change < 1.00
    "vendor": ("word",),  # second word of the name only
}


def edit_name(attribute: str, kind: str | None) -> str:
    return attribute if kind is None else f"{attribute}@{kind}"


def _subtle(spec: InvoiceSpec, attribute: str, kind: str, rng: random.Random) -> InvoiceSpec:
    if attribute == "issue_date":
        y, m, d = (int(x) for x in spec.issue_date.split("-"))
        if kind == "month":
            m = m + rng.choice([-1, 1]) if 1 < m < 12 else (2 if m == 1 else 11)
        else:
            d = d + rng.choice([-1, 1]) if 1 < d < 28 else (2 if d == 1 else 27)
        return replace(spec, issue_date=f"{y}-{m:02d}-{d:02d}")
    if attribute == "invoice_id":
        last = spec.invoice_id[-1]
        return replace(spec, invoice_id=spec.invoice_id[:-1] + rng.choice([c for c in "0123456789" if c != last]))
    if attribute == "total":
        k = min(range(len(spec.items)), key=lambda i: (spec.items[i].quantity, i))
        it = spec.items[k]
        step = Decimal("0.01") * rng.choice([-1, 1])
        price = it.unit_price + step if it.unit_price + step > 0 else it.unit_price - step
        return replace(spec, items=spec.items[:k] + (replace(it, unit_price=price),) + spec.items[k + 1 :])
    if attribute == "vendor":
        first, second, suffix = spec.vendor.split(" ", 2)
        return replace(spec, vendor=f"{first} {rng.choice([w for w in _VENDOR_B if w != second])} {suffix}")
    raise ValueError(f"{attribute}@{kind}")


def counterfactual(spec: InvoiceSpec, attribute: str, rng: random.Random, kind: str | None = None) -> InvoiceSpec:
    """Change exactly ``attribute`` (the rendered value is guaranteed to differ).

    ``kind`` selects a finer edit from :data:`EDIT_KINDS`; the default is the original, coarser edit.
    """
    old = spec.field_text()[attribute]
    if kind is not None:
        if kind not in EDIT_KINDS.get(attribute, ()):
            raise ValueError(f"unknown edit {attribute}@{kind}")
        new = _subtle(spec, attribute, kind, rng)
        if new.field_text()[attribute] == old:  # pragma: no cover - every subtle edit changes the string
            raise RuntimeError(f"could not change {attribute}@{kind}")
        return replace(new, spec_id=f"{spec.spec_id}__{edit_name(attribute, kind)}")
    for _ in range(100):
        if attribute == "invoice_id":
            year = spec.invoice_id.split("-")[1]
            new = replace(spec, invoice_id=f"INV-{year}-{rng.randint(1000, 9999)}")
        elif attribute == "issue_date":
            y, m, d = spec.issue_date.split("-")
            new = replace(spec, issue_date=f"{int(y) + rng.choice([-1, 1])}-{m}-{d}")  # reporting-period shift
        elif attribute == "vendor":
            new = replace(spec, vendor=f"{rng.choice(_VENDOR_A)} {rng.choice(_VENDOR_B)} Ltd")
        elif attribute == "total":
            k = rng.randrange(len(spec.items))
            it = spec.items[k]
            q = max(1, it.quantity + rng.choice([-3, -2, -1, 1, 2, 3]))
            new = replace(spec, items=spec.items[:k] + (replace(it, quantity=q),) + spec.items[k + 1 :])
        elif attribute == "currency":
            new = replace(spec, currency=rng.choice([c for c in _CURRENCIES if c != spec.currency]))
        elif attribute == "payment_terms":
            new = replace(spec, payment_terms=rng.choice([t for t in _TERMS if t != spec.payment_terms]))
        else:
            raise ValueError(attribute)
        if new.field_text()[attribute] != old:
            return replace(new, spec_id=f"{spec.spec_id}__{attribute}")
    raise RuntimeError(f"could not change {attribute}")


QUERY_TEMPLATES = {
    "invoice_id": "What is the total due on invoice {invoice_id}?",
    "issue_date": "Which invoice was issued on {issue_date}?",
    "vendor": "Find the invoice from {vendor}.",
    "total": "Which invoice has a total due of {total} {currency}?",
    "currency": "Which invoice from {vendor} is billed in {currency}?",
    "payment_terms": "Which invoice from {vendor} has payment terms of {payment_terms}?",
}


# What each query asks for. The invoice_id query asks for the total; the others identify an invoice.
ANSWER_ATTRIBUTES = {
    "invoice_id": ("total", "currency"),
    "issue_date": ("invoice_id",),
    "vendor": ("invoice_id",),
    "total": ("invoice_id",),
    "currency": ("invoice_id",),
    "payment_terms": ("invoice_id",),
}

IRRELEVANT, STILL_RELEVANT, CONFLICTING = "irrelevant", "still_relevant", "conflicting"


def query_attributes(attribute: str) -> tuple[str, ...]:
    """Attributes whose values appear in the query for ``attribute`` (all of them must match for relevance)."""
    keys = [k for k in ATTRIBUTES if "{" + k + "}" in QUERY_TEMPLATES[attribute]]
    return tuple(keys)


def make_query(spec: InvoiceSpec, attribute: str) -> str:
    return QUERY_TEMPLATES[attribute].format(**spec.field_text())


def make_answer(spec: InvoiceSpec, attribute: str) -> str:
    f = spec.field_text()
    return " ".join(f[k] for k in ANSWER_ATTRIBUTES[attribute])


def relevance(query_spec: InvoiceSpec, attribute: str, candidate: InvoiceSpec) -> str:
    """Three-way label of ``candidate`` for the query built from ``query_spec`` and ``attribute``.

    irrelevant     – some value named in the query differs on the candidate (a valid hard negative);
    still_relevant – the query matches and the answer is the same (must NOT be used as a negative);
    conflicting    – the query matches but the answer differs (a contradictory document; excluded from both).
    """
    q, c = query_spec.field_text(), candidate.field_text()
    if any(q[k] != c[k] for k in query_attributes(attribute)):
        return IRRELEVANT
    if all(q[k] == c[k] for k in ANSWER_ATTRIBUTES[attribute]):
        return STILL_RELEVANT
    return CONFLICTING


# ---------------------------------------------------------------- rendering
@dataclass
class Rendered:
    image: Image.Image
    field_boxes: dict[str, Box] = field(default_factory=dict)  # normalised [x0,y0,x1,y1]


def _font(size: float) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.load_default(size=round(size))  # bundled font → identical across machines


def render(spec: InvoiceSpec, tpl: Template) -> Rendered:
    W, H, s = tpl.width, tpl.height, tpl.font_scale
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    boxes: dict[str, Box] = {}

    def text(xy: tuple[float, float], t: str, size: float, key: str | None = None, fill=(0, 0, 0)) -> None:
        f = _font(size * s)
        d.text(xy, t, font=f, fill=fill)
        if key:
            x0, y0, x1, y1 = d.textbbox(xy, t, font=f)
            boxes[key] = (x0 / W, y0 / H, x1 / W, y1 / H)

    m = 90
    title_x = m if tpl.header_left else W - m - 330 * s
    d.rectangle([0, 0, W, 24], fill=tpl.accent)
    text((title_x, 70), "INVOICE", 54, fill=tpl.accent)
    vend_x = W - m - 420 if tpl.header_left else m
    text((vend_x, 75), spec.vendor, 26, "vendor")
    text((vend_x, 112), "12 Example Road, Sampletown", 18, fill=(90, 90, 90))

    y = 230
    for label, key in (("Invoice no.", "invoice_id"), ("Issue date", "issue_date"), ("Payment terms", "payment_terms")):
        text((m, y), label, 20, fill=(90, 90, 90))
        text((m + 230, y), spec.field_text()[key], 22, key)
        y += 40
    text((m, y + 20), "Bill to:", 20, fill=(90, 90, 90))
    text((m + 230, y + 20), spec.customer, 22, "customer")

    y = 480
    cols = (m, m + 520, m + 680, m + 880)
    d.rectangle([m - 10, y - 10, W - m + 10, y + 34], fill=(235, 238, 242))
    for x, h in zip(cols, ("Description", "Qty", "Unit price", "Amount"), strict=True):
        text((x, y), h, 20)
    y += 55
    for it in spec.items:
        for x, v in zip(
            cols, (it.description, str(it.quantity), f"{it.unit_price:,.2f}", f"{it.amount:,.2f}"), strict=True
        ):
            text((x, y), v, 20)
        y += 42
    d.line([m, y + 10, W - m, y + 10], fill=(160, 160, 160), width=2)
    y += 35
    text((cols[2], y), "Total due", 24)
    text((cols[3], y), spec.field_text()["total"], 26, "total")
    text((boxes["total"][2] * W + 12, y), spec.currency, 26, "currency")  # placed after the measured total
    text(
        (m, H - 120),
        "All names and amounts on this document are fictitious (FormaLens synthetic data).",
        16,
        fill=(120, 120, 120),
    )
    return Rendered(img, boxes)
