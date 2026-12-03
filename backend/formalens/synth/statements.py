"""Income-statement generator (second document type) with controlled, template-preserving counterfactual edits.

Same contract as :mod:`formalens.synth.invoices` (spec → rendered page + field boxes, single-attribute
counterfactuals, attribute-conditioned queries, three-way relevance), on a different visual structure: a
one-period financial table whose figures are internally consistent (gross profit = revenue − cost of sales, …).

Edits (each changes exactly one rendered attribute and keeps the arithmetic consistent):
  company     another fictitious company name
  period      fiscal year ±1 (reporting-period shift; every period string on the page moves together)
  revenue     revenue and cost of sales change by the same amount, so gross profit and below are unchanged
  net_income  income tax and net income change by opposite amounts, so operating profit is unchanged
  unit        the stated unit or scale changes ("USD millions" → "EUR thousands", …); **every number is unchanged**

All names and figures are random and fictitious. No real company or financial data is used.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from PIL import Image, ImageDraw

from formalens.synth.invoices import CONFLICTING, IRRELEVANT, STILL_RELEVANT, Box, Rendered, _font

_NAME_A = ["Alder", "Basalt", "Cobalt", "Driftwood", "Ember", "Foxglove", "Harbor", "Juniper", "Kestrel", "Larch"]
_NAME_B = ["Holdings", "Group", "Industries", "Capital", "Resources", "Networks", "Partners", "Technologies"]
_UNITS = ["USD thousands", "USD millions", "EUR thousands", "EUR millions", "GBP millions"]

ATTRIBUTES = ("company", "period", "revenue", "net_income", "unit")
EDIT_KINDS: dict[str, tuple[str, ...]] = {}  # no finer edits yet


@dataclass(frozen=True)
class StatementSpec:
    spec_id: str
    company: str
    year: int
    unit: str
    revenue: int
    cost_of_sales: int
    operating_expenses: int
    income_tax: int

    @property
    def gross_profit(self) -> int:
        return self.revenue - self.cost_of_sales

    @property
    def operating_profit(self) -> int:
        return self.gross_profit - self.operating_expenses

    @property
    def net_income(self) -> int:
        return self.operating_profit - self.income_tax

    @property
    def period(self) -> str:
        return f"FY{self.year}"

    def field_text(self) -> dict[str, str]:
        return {
            "company": self.company,
            "period": self.period,
            "revenue": f"{self.revenue:,}",
            "net_income": f"{self.net_income:,}",
            "unit": self.unit,
        }

    def rows(self) -> list[tuple[str, int, str | None]]:
        """(label, value, field key) in display order; costs are shown as negative numbers."""
        return [
            ("Revenue", self.revenue, "revenue"),
            ("Cost of sales", -self.cost_of_sales, None),
            ("Gross profit", self.gross_profit, None),
            ("Operating expenses", -self.operating_expenses, None),
            ("Operating profit", self.operating_profit, None),
            ("Income tax", -self.income_tax, None),
            ("Net income", self.net_income, "net_income"),
        ]


@dataclass(frozen=True)
class Template:
    template_id: str
    family: str
    width: int = 1240
    height: int = 1754
    header_left: bool = True
    font_scale: float = 1.0
    accent: tuple[int, int, int] = (40, 50, 120)
    shaded_rows: bool = False


TEMPLATES = {
    "fs_classic": Template("fs_classic", "statement_a"),
    "fs_banded": Template(
        "fs_banded", "statement_b", header_left=False, font_scale=1.1, accent=(120, 40, 60), shaded_rows=True
    ),
}
TEST_FAMILY = "statement_b"


def _company(rng: random.Random) -> str:
    return f"{rng.choice(_NAME_A)} {rng.choice(_NAME_B)} plc"


def random_spec(rng: random.Random, spec_id: str) -> StatementSpec:
    revenue = rng.randint(2_000, 90_000)
    cost = round(revenue * rng.uniform(0.45, 0.70))
    opex = round(revenue * rng.uniform(0.08, 0.22))
    tax = max(1, round((revenue - cost - opex) * rng.uniform(0.15, 0.30)))
    return StatementSpec(
        spec_id=spec_id,
        company=_company(rng),
        year=rng.choice([2021, 2022, 2023, 2024, 2025]),
        unit=rng.choice(_UNITS),
        revenue=revenue,
        cost_of_sales=cost,
        operating_expenses=opex,
        income_tax=tax,
    )


def edit_name(attribute: str, kind: str | None) -> str:
    return attribute if kind is None else f"{attribute}@{kind}"


def counterfactual(spec: StatementSpec, attribute: str, rng: random.Random, kind: str | None = None) -> StatementSpec:
    """Change exactly ``attribute`` (its rendered value is guaranteed to differ; arithmetic stays consistent)."""
    if kind is not None:
        raise ValueError(f"unknown edit {attribute}@{kind}")
    old = spec.field_text()[attribute]
    for _ in range(100):
        if attribute == "company":
            new = replace(spec, company=_company(rng))
        elif attribute == "period":
            new = replace(spec, year=spec.year + rng.choice([-1, 1]))
        elif attribute == "revenue":
            delta = rng.choice([-1, 1]) * rng.randint(1, max(1, spec.revenue // 20))
            new = replace(spec, revenue=spec.revenue + delta, cost_of_sales=spec.cost_of_sales + delta)
            if new.cost_of_sales <= 0:
                continue
        elif attribute == "net_income":
            delta = rng.randint(1, max(1, spec.income_tax - 1))
            sign = rng.choice([-1, 1]) if spec.income_tax > 1 else -1
            new = replace(spec, income_tax=spec.income_tax - sign * delta)
            if new.income_tax <= 0:
                continue
        elif attribute == "unit":
            new = replace(spec, unit=rng.choice([u for u in _UNITS if u != spec.unit]))
        else:
            raise ValueError(attribute)
        if new.field_text()[attribute] != old:
            return replace(new, spec_id=f"{spec.spec_id}__{attribute}")
    raise RuntimeError(f"could not change {attribute}")


QUERY_TEMPLATES = {
    "company": "Find the income statement of {company}.",
    "period": "What was the net income of {company} in {period}?",
    "revenue": "Which company reported revenue of {revenue} {unit}?",
    "net_income": "Which company reported net income of {net_income} {unit} in {period}?",
    "unit": "Which {company} income statement reports figures in {unit}?",
}
ANSWER_ATTRIBUTES = {
    "company": ("revenue", "unit"),
    "period": ("net_income", "unit"),
    "revenue": ("company",),
    "net_income": ("company",),
    "unit": ("period",),
}


def query_attributes(attribute: str) -> tuple[str, ...]:
    return tuple(k for k in ATTRIBUTES if "{" + k + "}" in QUERY_TEMPLATES[attribute])


def make_query(spec: StatementSpec, attribute: str) -> str:
    return QUERY_TEMPLATES[attribute].format(**spec.field_text())


def make_answer(spec: StatementSpec, attribute: str) -> str:
    f = spec.field_text()
    return " ".join(f[k] for k in ANSWER_ATTRIBUTES[attribute])


def relevance(query_spec: StatementSpec, attribute: str, candidate: StatementSpec) -> str:
    """Three-way label, same semantics as :func:`formalens.synth.invoices.relevance`."""
    q, c = query_spec.field_text(), candidate.field_text()
    if any(q[k] != c[k] for k in query_attributes(attribute)):
        return IRRELEVANT
    if all(q[k] == c[k] for k in ANSWER_ATTRIBUTES[attribute]):
        return STILL_RELEVANT
    return CONFLICTING


def render(spec: StatementSpec, tpl: Template) -> Rendered:
    W, H, s = tpl.width, tpl.height, tpl.font_scale
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    boxes: dict[str, Box] = {}

    def text(xy: tuple[float, float], t: str, size: float, key: str | None = None, fill=(0, 0, 0)) -> float:
        f = _font(size * s)
        d.text(xy, t, font=f, fill=fill)
        x0, y0, x1, y1 = d.textbbox(xy, t, font=f)
        if key:
            boxes[key] = (x0 / W, y0 / H, x1 / W, y1 / H)
        return x1

    def right(x_right: float, y: float, t: str, size: float, key: str | None = None) -> None:
        w = d.textlength(t, font=_font(size * s))
        text((x_right - w, y), t, size, key)

    m = 90
    d.rectangle([0, 0, W, 18], fill=tpl.accent)
    hx = m if tpl.header_left else W - m - 560 * s
    text((hx, 60), spec.company, 34, "company", fill=tpl.accent)
    text((hx, 115), "Consolidated income statement", 24)
    x = text((hx, 155), "Fiscal year ", 20, fill=(90, 90, 90))
    text((x, 155), spec.period, 20, "period")
    x = text((hx, 190), "Figures in ", 20, fill=(90, 90, 90))
    text((x, 190), spec.unit, 20, "unit")

    y = 320
    col = W - m - 40
    d.line([m, y - 14, W - m, y - 14], fill=(60, 60, 60), width=2)
    text((m, y), "Line item", 20, fill=(90, 90, 90))
    right(col, y, spec.period, 20)
    y += 60
    for i, (label, value, key) in enumerate(spec.rows()):
        bold_row = label in ("Gross profit", "Operating profit", "Net income")
        if tpl.shaded_rows and i % 2 == 0:
            d.rectangle([m - 10, y - 8, W - m + 10, y + 34], fill=(242, 238, 240))
        text((m, y), label, 22 if bold_row else 20)
        shown = f"({abs(value):,})" if value < 0 else f"{value:,}"
        right(col, y, shown, 22 if bold_row else 20, key)
        if bold_row:
            d.line([col - 220, y - 6, col, y - 6], fill=(150, 150, 150), width=1)
        y += 56
    d.line([m, y, W - m, y], fill=(60, 60, 60), width=2)
    text(
        (m, H - 120),
        "All names and figures on this document are fictitious (FormaLens synthetic data).",
        16,
        fill=(120, 120, 120),
    )
    return Rendered(img, boxes)
