from __future__ import annotations

GENERAL_FIELDS: tuple[str, ...] = (
    "date_due",
    "date_issue",
    "purchase_order_id",
    "document_id",
    "terms",
    "tax_amount",
    "sender_vat_id",
    "tax_name",
    "amount_due",
    "amount_total_tax",
    "amount_total_base",
    "recipient_delivery_address",
    "recipient_delivery_name",
    "recipient_address",
    "recipient_name",
    "vendor_phone",
    "sender_address",
    "sender_name",
)

LINE_ITEM_FIELDS: tuple[str, ...] = (
    "item_code",
    "item_description",
    "item_quantity",
    "item_uom",
    "item_amount",
    "item_amount_total",
)

GENERAL_FIELD_SET: frozenset[str] = frozenset(GENERAL_FIELDS)
LINE_ITEM_FIELD_SET: frozenset[str] = frozenset(LINE_ITEM_FIELDS)
ALL_CANONICAL_FIELDS: frozenset[str] = GENERAL_FIELD_SET | LINE_ITEM_FIELD_SET

LABEL_ALIASES: dict[str, str] = {
    "sender_phone": "vendor_phone",
    "vendor_name": "sender_name",
    "vendor_address": "sender_address",
    "vendor_vat_id": "sender_vat_id",
}


def clean_label(raw_label: str | None) -> str | None:
    """Strip BIO prefix, resolve model aliases, and keep only the 18+6 canonical fields."""
    if not raw_label:
        return None
    label = raw_label.strip()
    if label.startswith(("B-", "I-")):
        label = label[2:]
    label = LABEL_ALIASES.get(label, label)
    return label if label in ALL_CANONICAL_FIELDS else None
