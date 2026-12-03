"""Registry of synthetic document types for FormaLens-HardNegatives.

Each type module provides the same functions (``random_spec``, ``counterfactual``, ``make_query``, ``make_answer``,
``query_attributes``, ``relevance``, ``render``) and constants (``ATTRIBUTES``, ``EDIT_KINDS``, ``TEMPLATES``).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType

from formalens.schemas.common import Domain
from formalens.schemas.training import NegativeType
from formalens.synth import invoices, statements


@dataclass(frozen=True)
class DocType:
    name: str
    module: ModuleType
    id_prefix: str  # spec ids are f"{id_prefix}{i:05d}"
    domain: Domain
    test_family: str  # template family held out entirely for test
    neg_type: dict[str, NegativeType]
    record_edit_always: bool  # new types always record each negative's edit name


DOC_TYPES: dict[str, DocType] = {
    "invoice": DocType(
        "invoice",
        invoices,
        "inv",
        Domain.INVOICE,
        "invoice_b",
        {
            "invoice_id": NegativeType.INVOICE_ID_CHANGE,
            "issue_date": NegativeType.REPORTING_PERIOD_MISMATCH,
            "vendor": NegativeType.ENTITY_SUBSTITUTION,
            "total": NegativeType.NUMERIC_VALUE_CHANGE,
            "currency": NegativeType.UNIT_CHANGE,
            "payment_terms": NegativeType.FORM_VALUE_CHANGE,
        },
        record_edit_always=False,  # keeps the 0.1.0 manifests byte-identical
    ),
    "statement": DocType(
        "statement",
        statements,
        "fs",
        Domain.FINANCIAL,
        statements.TEST_FAMILY,
        {
            "company": NegativeType.ENTITY_SUBSTITUTION,
            "period": NegativeType.REPORTING_PERIOD_MISMATCH,
            "revenue": NegativeType.NUMERIC_VALUE_CHANGE,
            "net_income": NegativeType.NUMERIC_VALUE_CHANGE,
            "unit": NegativeType.UNIT_CHANGE,
        },
        record_edit_always=True,
    ),
}
