from __future__ import annotations

from decimal import Decimal

from invoice_schema.models import UnifiedExtractionResult, ValidationWarning
from invoice_schema.normalize import parse_date_obj, parse_decimal

REQUIRED_FIELDS: tuple[str, ...] = ("document_id", "date_issue", "amount_due")
AMOUNT_TOLERANCE = Decimal("0.01")
LOW_CONFIDENCE_THRESHOLD = 0.50


def validate_extraction(result: UnifiedExtractionResult) -> list[ValidationWarning]:
    """Run FR-4.5 arithmetic, date, required-field, and confidence checks."""
    warnings: list[ValidationWarning] = []
    field_map = {f.label: f for f in result.fields}

    # 1. Required fields missing
    for req in REQUIRED_FIELDS:
        item = field_map.get(req)
        if item is None or not item.text.strip():
            warnings.append(
                ValidationWarning(
                    rule="required_field_missing",
                    severity="error",
                    field=req,
                    message=f"Required field '{req}' is missing.",
                )
            )

    # 2. Low confidence warnings (< 0.5)
    for f in result.fields:
        if f.confidence is not None and f.confidence < LOW_CONFIDENCE_THRESHOLD:
            warnings.append(
                ValidationWarning(
                    rule="low_confidence",
                    severity="warning",
                    field=f.label,
                    message=f"Low confidence ({f.confidence:.2f}) on '{f.label}'.",
                )
            )

    # 3. Date ordering: date_due >= date_issue
    issue_dt = parse_date_obj(field_map["date_issue"].text) if "date_issue" in field_map else None
    due_dt = parse_date_obj(field_map["date_due"].text) if "date_due" in field_map else None
    if issue_dt is not None and due_dt is not None and due_dt < issue_dt:
        warnings.append(
            ValidationWarning(
                rule="date_order_invalid",
                severity="warning",
                field="date_due",
                message=(
                    f"Due date ({due_dt.date()}) is earlier than issue date ({issue_dt.date()})."
                ),
            )
        )

    # 4. Grand total check: amount_total_base + amount_total_tax ≈ amount_due
    base = (
        parse_decimal(field_map["amount_total_base"].text)
        if "amount_total_base" in field_map
        else None
    )
    tax = (
        parse_decimal(field_map["amount_total_tax"].text)
        if "amount_total_tax" in field_map
        else None
    )
    due = parse_decimal(field_map["amount_due"].text) if "amount_due" in field_map else None
    if base is not None and tax is not None and due is not None:
        expected_due = base + tax
        diff = abs(expected_due - due)
        if diff > AMOUNT_TOLERANCE:
            warnings.append(
                ValidationWarning(
                    rule="total_mismatch",
                    severity="warning",
                    field="amount_due",
                    message=(
                        f"amount_total_base ({base}) + amount_total_tax ({tax}) = {expected_due}, "
                        f"which differs from amount_due ({due}) by {diff} "
                        "(check admin fee or rounding)."
                    ),
                )
            )

    # 5. Per-line-item arithmetic: item_quantity * item_amount ≈ item_amount_total
    line_totals: list[Decimal] = []
    for row in result.line_items:
        qty = parse_decimal(row.item_quantity.text) if row.item_quantity else None
        unit = parse_decimal(row.item_amount.text) if row.item_amount else None
        total = parse_decimal(row.item_amount_total.text) if row.item_amount_total else None
        if total is not None:
            line_totals.append(total)
        if qty is not None and unit is not None and total is not None:
            expected_line = qty * unit
            diff = abs(expected_line - total)
            if diff > AMOUNT_TOLERANCE:
                warnings.append(
                    ValidationWarning(
                        rule="line_item_math_mismatch",
                        severity="warning",
                        field=f"line_items[{row.row}].item_amount_total",
                        message=(
                            f"Row {row.row}: qty ({qty}) * unit ({unit}) = {expected_line}, "
                            f"but item_amount_total is {total}."
                        ),
                    )
                )

    # 6. Line items sum check: sum(item_amount_total) ≈ amount_total_base
    if base is not None and line_totals:
        sum_lines = sum(line_totals, Decimal("0"))
        diff = abs(sum_lines - base)
        if diff > AMOUNT_TOLERANCE:
            warnings.append(
                ValidationWarning(
                    rule="line_items_sum_mismatch",
                    severity="warning",
                    field="amount_total_base",
                    message=(
                        f"Sum of line item totals ({sum_lines}) differs from "
                        f"amount_total_base ({base}) by {diff}."
                    ),
                )
            )

    return warnings
