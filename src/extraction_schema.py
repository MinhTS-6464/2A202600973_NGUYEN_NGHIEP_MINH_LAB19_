"""LangExtract schema, prompt, and few-shot examples for LAB19.

This module intentionally contains no API call. It defines the extraction
contract used later by ``extract_langextract.py``:

* ``entity``: a named or meaningful graph node.
* ``relationship``: a grounded subject-predicate-object graph edge.

Run this file directly to validate that every few-shot ``extraction_text``
appears exactly in its source example:

    python src/extraction_schema.py
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final

import langextract as lx
from langextract import prompt_validation


ENTITY_CLASS: Final = "entity"
RELATIONSHIP_CLASS: Final = "relationship"

# Keep the ontology compact. A small controlled vocabulary produces a cleaner
# graph than allowing the model to invent a new type for every document.
ENTITY_TYPES: Final[tuple[str, ...]] = (
    "COMPANY",
    "ORGANIZATION",
    "PERSON",
    "PRODUCT",
    "TECHNOLOGY",
    "LOCATION",
    "POLICY",
    "FINANCIAL_METRIC",
    "MARKET_METRIC",
    "MARKET_CONCEPT",
    "DATE",
)

RELATIONSHIP_TYPES: Final[tuple[str, ...]] = (
    "OPERATES_IN",
    "LOCATED_IN",
    "MANUFACTURES",
    "COMPETES_WITH",
    "INVESTS_IN",
    "DEVELOPS",
    "USES",
    "SUPPORTED_BY",
    "REGULATED_BY",
    "AFFECTS",
    "INCREASES",
    "DECREASES",
    "REPORTED_REVENUE",
    "REPORTED_SALES",
    "REPORTED_DELIVERIES",
    "HAS_MARKET_SHARE",
    "HAS_GROWTH_RATE",
    "HAS_AVAILABILITY",
    "HAS_CHARGING_DENSITY",
    "HAS_INCENTIVE",
    "HAS_SENTIMENT",
    "HAS_CONCERN",
    "REQUIRES",
)

ENTITY_TYPE_TEXT: Final = ", ".join(ENTITY_TYPES)
RELATIONSHIP_TYPE_TEXT: Final = ", ".join(RELATIONSHIP_TYPES)


PROMPT_DESCRIPTION: Final = f"""
Extract grounded entities and explicit relationships from documents about the
electric-vehicle industry, companies, products, technologies, policies,
financial performance, markets, infrastructure, and consumer or investor
sentiment.

Return extractions in source-text order. Use only these extraction classes:

1. "entity"
   - extraction_text: the shortest exact source span that names the entity.
   - attributes:
     - canonical_name: normalized name without changing its meaning.
     - entity_type: exactly one of: {ENTITY_TYPE_TEXT}.

2. "relationship"
   - extraction_text: the shortest exact sentence or clause that directly
     supports the relationship.
   - attributes:
     - subject: canonical name of the source entity.
     - predicate: exactly one of: {RELATIONSHIP_TYPE_TEXT}.
     - object: canonical name or literal value of the target.
     - subject_type: exactly one entity type from the allowed list.
     - object_type: exactly one entity type from the allowed list.

Rules:
- Copy extraction_text verbatim from the input. Never paraphrase it.
- Use only facts explicitly stated in the input; do not use outside knowledge.
- Every relationship must have a clear subject, predicate, and object.
- Preserve dates, currencies, percentages, quantities, and geographic scope.
- Use FINANCIAL_METRIC for revenue, profit, loss, cost, or financial amounts.
- Use MARKET_METRIC for sales, deliveries, market share, adoption, or growth.
- Use MARKET_CONCEPT for sentiment, demand, adoption, availability, concern,
  market conditions, and other non-numeric market concepts.
- Use HAS_CHARGING_DENSITY for charger or charging-port counts normalized by
  population, and HAS_AVAILABILITY for non-market-share availability levels.
- Use HAS_INCENTIVE for a stated subsidy, tax credit, rebate, or other consumer
  incentive. Do not label charger counts or incentive amounts as market share.
- Predicate names such as HAS_AVAILABILITY and HAS_CHARGING_DENSITY are edge
  labels only. They must never be used as entity_type, subject_type, or
  object_type. Numeric charger counts use entity type MARKET_METRIC; a
  non-numeric availability concept uses MARKET_CONCEPT.
- Prefer a listed predicate. Use AFFECTS only when no more specific predicate
  accurately describes the explicit statement.
- Do not infer causation from correlation or nearby sentences.
- Do not create relationships from navigation, cookie notices, advertisements,
  author biographies, or unrelated page content.
- Do not emit duplicates.
- If the text contains no relevant grounded information, return no extractions.
""".strip()


EXAMPLES: Final[list[lx.data.ExampleData]] = [
    lx.data.ExampleData(
        text=(
            "States with zero-emission vehicle (ZEV) regulations had a "
            "combined new electric vehicle share of 5%, while states without "
            "such regulations had a 1.3% average electric vehicle share."
        ),
        extractions=[
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text="zero-emission vehicle (ZEV) regulations",
                attributes={
                    "canonical_name": "zero-emission vehicle regulations",
                    "entity_type": "POLICY",
                },
            ),
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text="5%",
                attributes={
                    "canonical_name": "5% EV market share",
                    "entity_type": "MARKET_METRIC",
                },
            ),
            lx.data.Extraction(
                extraction_class=RELATIONSHIP_CLASS,
                extraction_text=(
                    "States with zero-emission vehicle (ZEV) regulations had "
                    "a combined new electric vehicle share of 5%"
                ),
                attributes={
                    "subject": "zero-emission vehicle regulations",
                    "predicate": "HAS_MARKET_SHARE",
                    "object": "5% EV market share",
                    "subject_type": "POLICY",
                    "object_type": "MARKET_METRIC",
                },
            ),
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text="1.3% average electric vehicle share",
                attributes={
                    "canonical_name": "1.3% average EV market share",
                    "entity_type": "MARKET_METRIC",
                },
            ),
        ],
    ),
    lx.data.ExampleData(
        text=(
            "ZEEKR reported vehicle sales revenue of RMB8,174.1 million in "
            "the first quarter of 2024 and delivered 33,059 vehicles."
        ),
        extractions=[
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text="ZEEKR",
                attributes={
                    "canonical_name": "ZEEKR",
                    "entity_type": "COMPANY",
                },
            ),
            lx.data.Extraction(
                extraction_class=RELATIONSHIP_CLASS,
                extraction_text=(
                    "ZEEKR reported vehicle sales revenue of RMB8,174.1 "
                    "million in the first quarter of 2024"
                ),
                attributes={
                    "subject": "ZEEKR",
                    "predicate": "REPORTED_REVENUE",
                    "object": "RMB8,174.1 million vehicle sales revenue",
                    "subject_type": "COMPANY",
                    "object_type": "FINANCIAL_METRIC",
                },
            ),
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text="RMB8,174.1 million",
                attributes={
                    "canonical_name": (
                        "RMB8,174.1 million vehicle sales revenue"
                    ),
                    "entity_type": "FINANCIAL_METRIC",
                },
            ),
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text="the first quarter of 2024",
                attributes={
                    "canonical_name": "Q1 2024",
                    "entity_type": "DATE",
                },
            ),
            lx.data.Extraction(
                extraction_class=RELATIONSHIP_CLASS,
                extraction_text="delivered 33,059 vehicles",
                attributes={
                    "subject": "ZEEKR",
                    "predicate": "REPORTED_DELIVERIES",
                    "object": "33,059 vehicles",
                    "subject_type": "COMPANY",
                    "object_type": "MARKET_METRIC",
                },
            ),
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text="33,059 vehicles",
                attributes={
                    "canonical_name": "33,059 vehicle deliveries",
                    "entity_type": "MARKET_METRIC",
                },
            ),
        ],
    ),
    lx.data.ExampleData(
        text=(
            "This analysis confirms that electric vehicle growth is linked "
            "to greater availability of public and workplace charging. "
            "Seventy percent of current EV owners said they were dissatisfied "
            "with the current charging infrastructure."
        ),
        extractions=[
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text="electric vehicle growth",
                attributes={
                    "canonical_name": "electric vehicle growth",
                    "entity_type": "MARKET_CONCEPT",
                },
            ),
            lx.data.Extraction(
                extraction_class=RELATIONSHIP_CLASS,
                extraction_text=(
                    "electric vehicle growth is linked to greater "
                    "availability of public and workplace charging"
                ),
                attributes={
                    "subject": "public and workplace charging availability",
                    "predicate": "AFFECTS",
                    "object": "electric vehicle growth",
                    "subject_type": "MARKET_CONCEPT",
                    "object_type": "MARKET_CONCEPT",
                },
            ),
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text=(
                    "availability of public and workplace charging"
                ),
                attributes={
                    "canonical_name": (
                        "public and workplace charging availability"
                    ),
                    "entity_type": "MARKET_CONCEPT",
                },
            ),
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text="current EV owners",
                attributes={
                    "canonical_name": "current EV owners",
                    "entity_type": "MARKET_CONCEPT",
                },
            ),
            lx.data.Extraction(
                extraction_class=RELATIONSHIP_CLASS,
                extraction_text=(
                    "Seventy percent of current EV owners said they were "
                    "dissatisfied with the current charging infrastructure"
                ),
                attributes={
                    "subject": "current EV owners",
                    "predicate": "HAS_SENTIMENT",
                    "object": (
                        "70% dissatisfied with current charging infrastructure"
                    ),
                    "subject_type": "MARKET_CONCEPT",
                    "object_type": "MARKET_CONCEPT",
                },
            ),
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text=(
                    "dissatisfied with the current charging infrastructure"
                ),
                attributes={
                    "canonical_name": (
                        "70% dissatisfied with current charging infrastructure"
                    ),
                    "entity_type": "MARKET_CONCEPT",
                },
            ),
        ],
    ),
    lx.data.ExampleData(
        text=(
            "The ten metropolitan areas with the highest uptake averaged "
            "935 public chargers per million population."
        ),
        extractions=[
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text=(
                    "ten metropolitan areas with the highest uptake"
                ),
                attributes={
                    "canonical_name": (
                        "ten metropolitan areas with highest EV uptake"
                    ),
                    "entity_type": "LOCATION",
                },
            ),
            lx.data.Extraction(
                extraction_class=RELATIONSHIP_CLASS,
                extraction_text=(
                    "The ten metropolitan areas with the highest uptake "
                    "averaged 935 public chargers per million population"
                ),
                attributes={
                    "subject": (
                        "ten metropolitan areas with highest EV uptake"
                    ),
                    "predicate": "HAS_CHARGING_DENSITY",
                    "object": "935 public chargers per million population",
                    "subject_type": "LOCATION",
                    "object_type": "MARKET_METRIC",
                },
            ),
            lx.data.Extraction(
                extraction_class=ENTITY_CLASS,
                extraction_text=(
                    "935 public chargers per million population"
                ),
                attributes={
                    "canonical_name": (
                        "935 public chargers per million population"
                    ),
                    "entity_type": "MARKET_METRIC",
                },
            ),
        ],
    ),
]


def validate_example_values(
    examples: Iterable[lx.data.ExampleData] = EXAMPLES,
) -> list[str]:
    """Validate controlled-vocabulary values used by few-shot examples."""
    errors: list[str] = []

    for example_index, example in enumerate(examples, start=1):
        for extraction_index, extraction in enumerate(
            example.extractions, start=1
        ):
            location = (
                f"example {example_index}, extraction {extraction_index}"
            )
            attributes = extraction.attributes or {}

            if extraction.extraction_class == ENTITY_CLASS:
                entity_type = attributes.get("entity_type")
                if entity_type not in ENTITY_TYPES:
                    errors.append(
                        f"{location}: invalid entity_type {entity_type!r}"
                    )
            elif extraction.extraction_class == RELATIONSHIP_CLASS:
                predicate = attributes.get("predicate")
                if predicate not in RELATIONSHIP_TYPES:
                    errors.append(
                        f"{location}: invalid predicate {predicate!r}"
                    )
                for key in ("subject_type", "object_type"):
                    entity_type = attributes.get(key)
                    if entity_type not in ENTITY_TYPES:
                        errors.append(
                            f"{location}: invalid {key} {entity_type!r}"
                        )
            else:
                errors.append(
                    f"{location}: invalid extraction class "
                    f"{extraction.extraction_class!r}"
                )

    return errors


def validate_schema() -> list[str]:
    """Return all local schema and source-alignment errors."""
    errors = validate_example_values()
    alignment_report = prompt_validation.validate_prompt_alignment(EXAMPLES)

    for example_index, example in enumerate(EXAMPLES, start=1):
        for extraction_index, extraction in enumerate(
            example.extractions, start=1
        ):
            if extraction.extraction_text not in example.text:
                errors.append(
                    f"example {example_index}, extraction "
                    f"{extraction_index}: extraction_text is not an exact "
                    "literal substring of the example text"
                )

    for issue in alignment_report.issues:
        if issue.issue_kind is prompt_validation.IssueKind.FAILED:
            errors.append(f"alignment: {issue.short_msg()}")

    return errors


def main() -> int:
    errors = validate_schema()
    if errors:
        print(f"Schema validation failed with {len(errors)} issue(s):")
        for error in errors:
            print(f"  - {error}")
        return 1

    entity_count = sum(
        extraction.extraction_class == ENTITY_CLASS
        for example in EXAMPLES
        for extraction in example.extractions
    )
    relationship_count = sum(
        extraction.extraction_class == RELATIONSHIP_CLASS
        for example in EXAMPLES
        for extraction in example.extractions
    )
    alignment_report = prompt_validation.validate_prompt_alignment(EXAMPLES)
    non_exact_count = sum(
        issue.issue_kind is prompt_validation.IssueKind.NON_EXACT
        for issue in alignment_report.issues
    )

    print("LangExtract schema is valid.")
    print(f"Entity types          : {len(ENTITY_TYPES)}")
    print(f"Relationship types    : {len(RELATIONSHIP_TYPES)}")
    print(f"Few-shot examples     : {len(EXAMPLES)}")
    print(f"Example entities      : {entity_count}")
    print(f"Example relationships : {relationship_count}")
    print(f"Aligner fuzzy matches : {non_exact_count} (accepted literal spans)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
