import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()

import cv2
import numpy as np

from src.ocr.engine import OCREngine, OCRResult
from src.preprocessing import GeometricProcessor, QualityProcessor, LayoutProcessor
from src.validation.output_validator import OutputValidator

PROCESSED_DIR = Path("data/processed")

# ------------------------------------------------------------------ #
# Comparison grid helpers                                              #
# ------------------------------------------------------------------ #

_CELL_W, _CELL_H = 480, 620
_COLS = 4
_STEP_LABELS = [
    "1. Original",
    "2. Geometric\n(perspective+deskew+crop)",
    "3. Grayscale",
    "4. Shadow Removal",
    "5. Contrast (CLAHE)",
    "6. Denoise\n(bilateral filter)",
    "7. Binary\n(adaptive threshold)",
    "8. OCR Detection\n(PaddleOCR bboxes)",
]


def _to_bgr(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def _make_cell(image: np.ndarray, label: str) -> np.ndarray:
    bgr = cv2.resize(_to_bgr(image), (_CELL_W, _CELL_H))
    bar_h = 56
    overlay = bgr.copy()
    cv2.rectangle(overlay, (0, 0), (_CELL_W, bar_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.80, bgr, 0.20, 0, bgr)
    for i, line in enumerate(label.split("\n")):
        cv2.putText(bgr, line, (8, 22 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 240, 255), 1, cv2.LINE_AA)
    cv2.rectangle(bgr, (0, 0), (_CELL_W - 1, _CELL_H - 1), (60, 60, 60), 1)
    return bgr


def _draw_ocr_vis(image: np.ndarray, results: List[OCRResult]) -> np.ndarray:
    vis = _to_bgr(image).copy()
    for r in results:
        pts = np.array(r.bbox, dtype=np.int32)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 220, 60), thickness=2)
        x0, y0 = int(r.bbox[0][0]), max(int(r.bbox[0][1]) - 4, 0)
        cv2.putText(vis, f"{r.confidence:.2f}", (x0, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 100, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, f"{len(results)} text regions detected",
                (8, vis.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 60), 2, cv2.LINE_AA)
    return vis


def _save_comparison(image_path: str, panels: List[Tuple[str, np.ndarray]]) -> Path:
    cells = [_make_cell(img, label) for label, img in panels]
    rows = []
    for i in range(0, len(cells), _COLS):
        chunk = cells[i : i + _COLS]
        while len(chunk) < _COLS:
            chunk.append(np.full((_CELL_H, _CELL_W, 3), 30, dtype=np.uint8))
        rows.append(np.hstack(chunk))
    grid = np.vstack(rows)
    title_bar = np.full((64, grid.shape[1], 3), 25, dtype=np.uint8)
    cv2.putText(title_bar, "Invoice Preprocessing Pipeline: step by step",
                (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.20, (190, 225, 255), 2, cv2.LINE_AA)
    grid = np.vstack([title_bar, grid])

    stem = Path(image_path).stem
    out = PROCESSED_DIR / stem / "comparison.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), grid)
    return out


# ------------------------------------------------------------------ #
# Pipeline                                                             #
# ------------------------------------------------------------------ #

def run_pipeline(
    image_path: str,
    save_debug: Optional[str] = None,
    engine: Optional[OCREngine] = None,
) -> dict:
    original = cv2.imread(image_path)
    if original is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    # --- Geometric corrections (BGR → BGR) ---
    geometric = GeometricProcessor().process(original)

    # --- Quality enhancement — each step captured for comparison grid ---
    qual = QualityProcessor()
    gray     = qual.to_grayscale(geometric)
    shadow   = qual.remove_shadow(gray.copy())
    contrast = qual.enhance_contrast(shadow.copy())
    denoised = qual.denoise(contrast.copy())
    binary   = qual.binarize(denoised.copy())

    # --- Layout analysis ---
    regions = LayoutProcessor().detect_regions(binary)

    # --- OCR on cleaned grayscale ---
    _owner = engine is None
    if _owner:
        engine = OCREngine()
        engine.load()

    results = engine.run(denoised)

    # --- Always save comparison grid to data/processed/<stem>/comparison.jpg ---
    ocr_vis = _draw_ocr_vis(geometric, results)
    panels  = list(zip(_STEP_LABELS, [
        original, geometric, gray, shadow,
        contrast, denoised, binary, ocr_vis,
    ]))
    out = _save_comparison(image_path, panels)
    print(f"Comparison   → {out}  ({len(results)} OCR regions, {len(regions)} layout regions)")

    # --- Save OCR bbox debug image (optional) ---
    if save_debug:
        vis = engine.visualize(denoised, results)
        cv2.imwrite(save_debug, vis)
        print(f"Debug        → {save_debug}")

    # --- Field extraction via Gemini LLM ---
    from src.extraction.llm_extractor import LLMExtractor
    record = LLMExtractor().extract(results)

    return OutputValidator().normalize(record)


# ------------------------------------------------------------------ #
# CLI                                                                  #
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract invoice info from image")
    parser.add_argument("image", help="Path to invoice image")
    parser.add_argument("--output", default=None, help="Save JSON result to file")
    parser.add_argument("--save-debug", default=None, metavar="PATH",
                        help="Save OCR bbox visualization to image file")
    args = parser.parse_args()

    result = run_pipeline(args.image, save_debug=args.save_debug)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.output:
        Path(args.output).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"JSON saved   → {args.output}")
