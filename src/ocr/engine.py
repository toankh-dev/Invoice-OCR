import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class OCRResult:
    text: str
    bbox: List[List[float]]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    confidence: float

    @property
    def center_y(self) -> float:
        return (self.bbox[0][1] + self.bbox[2][1]) / 2

    @property
    def center_x(self) -> float:
        return (self.bbox[0][0] + self.bbox[2][0]) / 2


class OCREngine:
    """PaddleOCR 3.x wrapper — primary engine for invoice text extraction."""

    def __init__(self, lang: str = "en", use_gpu: bool = False):
        self.lang = lang
        self.use_gpu = use_gpu
        self._model = None

    def load(self) -> None:
        from paddleocr import PaddleOCR
        # Disable built-in orientation/unwarping — GeometricProcessor handles these.
        # Speeds up inference and avoids double preprocessing.
        self._model = PaddleOCR(
            lang=self.lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def run(self, image: np.ndarray) -> List[OCRResult]:
        """Run OCR on image, return results sorted top→bottom."""
        if self._model is None:
            raise RuntimeError("Call load() before run()")

        # PaddleOCR 3.x requires a 3-channel image
        inp = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        raw = self._model.ocr(inp)
        if not raw:
            return []

        page = raw[0]
        if page is None:
            return []

        texts = page.get("rec_texts", [])
        scores = page.get("rec_scores", [])
        polys = page.get("dt_polys", [])

        results = []
        for text, conf, poly in zip(texts, scores, polys):
            # poly is np.ndarray shape (N,2); normalise to 4-point [[x,y],...]
            pts = np.array(poly, dtype=np.float32)
            if len(pts) > 4:
                # reduce to bounding 4 corners
                x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
                pts = np.array(
                    [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                    dtype=np.float32,
                )
            bbox = pts.tolist()
            results.append(OCRResult(text=text, bbox=bbox, confidence=conf))

        results.sort(key=lambda r: r.center_y)
        return results

    def visualize(self, image: np.ndarray, results: List[OCRResult]) -> np.ndarray:
        """Draw bboxes and text on a copy of the image for debugging."""
        vis = image.copy()
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
        for r in results:
            pts = np.array(r.bbox, dtype=np.int32)
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            origin = (int(r.bbox[0][0]), max(int(r.bbox[0][1]) - 5, 0))
            cv2.putText(
                vis, f"{r.text} ({r.confidence:.2f})", origin,
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1,
            )
        return vis
