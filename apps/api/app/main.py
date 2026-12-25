from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from invoice_schema import GENERAL_FIELDS, LINE_ITEM_FIELDS

from app.config import settings
from app.routes import router as invoice_router

app = FastAPI(title=settings.app_name, version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(invoice_router)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "models": ["gemma4", "qwen3vl", "layoutlmv3", "yolov8x"],
        "general_fields_count": len(GENERAL_FIELDS),
        "line_item_fields_count": len(LINE_ITEM_FIELDS),
    }
