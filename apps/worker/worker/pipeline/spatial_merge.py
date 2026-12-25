from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from invoice_schema import clean_label


@dataclass
class RawDetection:
    label: str
    text: str
    bbox: list[float]  # [x0, y0, x1, y1] in 0-1000 space (LayoutLMv3) or pixel space
    confidence: float
    page: int = 1


def should_merge(item1: RawDetection, item2: RawDetection, label: str) -> bool:
    """Spatial merge rule from evaluate/layoutlmv3-eval.py (0-1000 grid coordinates)."""
    b1 = item1.bbox
    b2 = item2.bbox
    w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
    w2, h2 = b2[2] - b2[0], b2[3] - b2[1]

    overlap_x = max(0.0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    overlap_y = max(0.0, min(b1[3], b2[3]) - max(b1[1], b2[1]))

    # 1. Horizontally adjacent on the same line
    same_line = overlap_y > 0.3 * min(h1, h2)
    horiz_close = max(b1[0], b2[0]) - min(b1[2], b2[2]) <= 60.0
    if same_line and horiz_close:
        return True

    # Vertical merging is only allowed for address fields to prevent merging separate rows
    if not label.endswith("address"):
        return False

    # 2. Vertically stacked lines in the same address block
    vert_stack = overlap_x > 0.2 * min(w1, w2)
    vert_close = max(b1[1], b2[1]) - min(b1[3], b2[3]) <= 40.0

    # 3. Left-aligned consecutive lines
    left_aligned = abs(b1[0] - b2[0]) <= 50.0
    vert_close_any = max(b1[1], b2[1]) - min(b1[3], b2[3]) <= 35.0

    return (vert_stack and vert_close) or (left_aligned and vert_close_any)


def merge_spatial_tokens(
    detections: list[RawDetection],
    *,
    conf_threshold: float = 0.25,
) -> list[RawDetection]:
    """Filter low-confidence tokens, strip BIO tags, and merge spatially adjacent tokens."""
    label_groups: dict[tuple[int, str], list[RawDetection]] = defaultdict(list)
    for det in detections:
        if det.confidence <= conf_threshold:
            continue
        canonical = clean_label(det.label)
        if canonical is None:
            continue
        label_groups[(det.page, canonical)].append(
            RawDetection(
                label=canonical,
                text=det.text,
                bbox=list(det.bbox),
                confidence=det.confidence,
                page=det.page,
            )
        )

    merged: list[RawDetection] = []
    for (page, label), items in label_groups.items():
        clusters: list[list[RawDetection]] = [[item] for item in items]
        merged_any = True
        while merged_any:
            merged_any = False
            new_clusters: list[list[RawDetection]] = []
            used: set[int] = set()
            for i in range(len(clusters)):
                if i in used:
                    continue
                current = clusters[i]
                for j in range(i + 1, len(clusters)):
                    if j in used:
                        continue
                    if any(should_merge(a, b, label) for a in current for b in clusters[j]):
                        current.extend(clusters[j])
                        used.add(j)
                        merged_any = True
                new_clusters.append(current)
            clusters = new_clusters

        for cluster in clusters:
            ordered = sorted(cluster, key=lambda x: (x.bbox[1], x.bbox[0]))
            text = " ".join(item.text.strip() for item in ordered if item.text.strip())
            bbox = [
                min(item.bbox[0] for item in ordered),
                min(item.bbox[1] for item in ordered),
                max(item.bbox[2] for item in ordered),
                max(item.bbox[3] for item in ordered),
            ]
            mean_conf = sum(item.confidence for item in ordered) / len(ordered)
            merged.append(
                RawDetection(
                    label=label,
                    text=text,
                    bbox=bbox,
                    confidence=mean_conf,
                    page=page,
                )
            )

    return merged
