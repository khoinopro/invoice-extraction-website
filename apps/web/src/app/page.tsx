import { GENERAL_FIELDS, LINE_ITEM_FIELDS } from "@invoice/schema";

export default function HomePage() {
  return (
    <main style={{ maxWidth: 720, margin: "0 auto" }}>
      <h1>Invoice Intelligence System</h1>
      <p>
        Upload an invoice PDF to extract {GENERAL_FIELDS.length} general fields and{" "}
        {LINE_ITEM_FIELDS.length} line-item fields using Gemma4, Qwen3-VL, LayoutLMv3, or YOLOv8x.
      </p>
      <p>M0 skeleton ready — upload &amp; overlay UI coming in M3.</p>
    </main>
  );
}
