export const GENERAL_FIELDS = [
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
] as const;

export const LINE_ITEM_FIELDS = [
  "item_code",
  "item_description",
  "item_quantity",
  "item_uom",
  "item_amount",
  "item_amount_total",
] as const;

export type GeneralFieldLabel = (typeof GENERAL_FIELDS)[number];
export type LineItemFieldLabel = (typeof LINE_ITEM_FIELDS)[number];
export type ModelName = "gemma4" | "qwen3vl" | "layoutlmv3" | "yolov8x";
export type WarningSeverity = "warning" | "error";

/** Normalized [x0, y0, x1, y1] floats in [0, 1] relative to the rendered page image. */
export type NormalizedBBox = [number, number, number, number];

export interface FieldExtraction {
  label: GeneralFieldLabel;
  text: string;
  normalized_value?: string | null;
  confidence?: number | null;
  bbox?: NormalizedBBox | null;
  page: number;
}

export interface LineItemCell {
  text: string;
  normalized_value?: string | null;
  confidence?: number | null;
  bbox?: NormalizedBBox | null;
}

export interface LineItemRow {
  row: number;
  page: number;
  item_code?: LineItemCell | null;
  item_description?: LineItemCell | null;
  item_quantity?: LineItemCell | null;
  item_uom?: LineItemCell | null;
  item_amount?: LineItemCell | null;
  item_amount_total?: LineItemCell | null;
  bbox?: NormalizedBBox | null;
}

export interface ValidationWarning {
  rule: string;
  severity: WarningSeverity;
  field: string;
  message: string;
}

export interface TraceSpan {
  step: string;
  duration_ms: number;
  detail?: Record<string, unknown>;
}

export interface ExtractionMeta {
  latency_ms?: number | null;
  pages: number;
  cold_start?: boolean | null;
  timings?: TraceSpan[];
}

export interface UnifiedExtractionResult {
  document_id: string;
  model: ModelName;
  model_version: string;
  fields: FieldExtraction[];
  line_items: LineItemRow[];
  warnings: ValidationWarning[];
  meta: ExtractionMeta;
}
