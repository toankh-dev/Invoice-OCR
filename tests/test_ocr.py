"""Smoke tests — require a real image, skip in CI if image not present."""
import argparse
import sys
from pathlib import Path
from typing import Optional

import cv2
import pytest

from src.ocr.engine import OCREngine, OCRResult


def _find_sample_image() -> Optional[Path]:
    data_dir = Path(__file__).parent.parent / "data" / "raw"
    jpgs = list(data_dir.rglob("*.jpg"))
    return jpgs[0] if jpgs else None


SAMPLE = _find_sample_image()
needs_image = pytest.mark.skipif(SAMPLE is None, reason="no sample image found")


class TestOCREngine:
    def test_ocr_result_center_y(self):
        bbox = [[0, 10], [100, 10], [100, 30], [0, 30]]
        r = OCRResult(text="test", bbox=bbox, confidence=0.9)
        assert r.center_y == 20.0

    def test_ocr_result_center_x(self):
        bbox = [[20, 0], [80, 0], [80, 20], [20, 20]]
        r = OCRResult(text="test", bbox=bbox, confidence=0.9)
        assert r.center_x == 50.0

    def test_load_raises_without_paddleocr(self):
        """Verify graceful failure when paddleocr is not installed."""
        import importlib
        import sys
        paddle_installed = importlib.util.find_spec("paddleocr") is not None
        if paddle_installed:
            pytest.skip("paddleocr is installed")
        engine = OCREngine()
        with pytest.raises(ImportError):
            engine.load()

    def test_run_raises_before_load(self):
        import numpy as np
        engine = OCREngine()
        with pytest.raises(RuntimeError, match="load()"):
            engine.run(np.zeros((100, 100, 3), dtype="uint8"))

    @needs_image
    def test_smoke_run_on_real_image(self):
        image = cv2.imread(str(SAMPLE))
        assert image is not None, f"Could not open {SAMPLE}"

        engine = OCREngine()
        engine.load()
        results = engine.run(image)

        assert isinstance(results, list)
        assert len(results) > 0, "OCR returned no results on sample image"
        assert all(isinstance(r, OCRResult) for r in results)
        # Results sorted top→bottom
        ys = [r.center_y for r in results]
        assert ys == sorted(ys)

    @needs_image
    def test_smoke_visualize(self, tmp_path):
        import numpy as np
        image = cv2.imread(str(SAMPLE))
        engine = OCREngine()
        engine.load()
        results = engine.run(image)
        vis = engine.visualize(image, results)
        assert vis.shape == image.shape
        out = tmp_path / "debug.jpg"
        cv2.imwrite(str(out), vis)
        assert out.exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR smoke test")
    parser.add_argument("image", help="Path to invoice image")
    parser.add_argument("--save", default=None, help="Save debug visualization")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"Cannot open: {args.image}", file=sys.stderr)
        sys.exit(1)

    engine = OCREngine()
    engine.load()
    results = engine.run(img)
    print(f"Found {len(results)} text regions:")
    for r in results:
        print(f"  [{r.confidence:.2f}] {r.text}")

    if args.save:
        vis = engine.visualize(img, results)
        cv2.imwrite(args.save, vis)
        print(f"Saved debug image → {args.save}")
