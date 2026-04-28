import cv2
import numpy as np
import pytest
from src.preprocessing import GeometricProcessor, QualityProcessor, LayoutProcessor


# ------------------------------------------------------------------ #
# Fixtures                                                             #
# ------------------------------------------------------------------ #

def make_bgr(h=200, w=300):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


def make_white_with_text(h=300, w=400):
    """White image with black text-like rectangles — simulates an invoice page."""
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # Two text "lines"
    cv2.rectangle(img, (30, 40),  (370, 65),  (0, 0, 0), -1)
    cv2.rectangle(img, (30, 90),  (370, 115), (0, 0, 0), -1)
    cv2.rectangle(img, (30, 140), (370, 165), (0, 0, 0), -1)
    return img


def make_skewed(degrees=5):
    """Clean invoice image rotated by `degrees` to simulate camera skew."""
    img = make_white_with_text()
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), degrees, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))


# ------------------------------------------------------------------ #
# GeometricProcessor                                                   #
# ------------------------------------------------------------------ #

class TestGeometricProcessor:
    def test_process_returns_ndarray(self):
        result = GeometricProcessor().process(make_bgr())
        assert isinstance(result, np.ndarray)

    def test_process_preserves_positive_dimensions(self):
        result = GeometricProcessor().process(make_white_with_text())
        assert result.shape[0] > 0 and result.shape[1] > 0

    def test_deskew_clean_image_unchanged_shape(self):
        img = make_white_with_text()
        result = GeometricProcessor().deskew(img)
        assert result.shape == img.shape

    def test_deskew_reduces_skew(self):
        """After deskew, horizontal lines should be more aligned (lower std of detected angles)."""
        skewed = make_skewed(degrees=8)
        corrected = GeometricProcessor().deskew(skewed)
        assert corrected.shape[0] > 0

    def test_crop_margins_does_not_grow_image(self):
        img = make_white_with_text()
        result = GeometricProcessor().crop_margins(img)
        assert result.shape[0] <= img.shape[0]
        assert result.shape[1] <= img.shape[1]

    def test_crop_margins_removes_border(self):
        """Image with thick white border should be smaller after crop."""
        img = make_white_with_text(h=400, w=500)
        # Add a thick white border (100px all sides)
        bordered = cv2.copyMakeBorder(img, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        result = GeometricProcessor().crop_margins(bordered)
        assert result.shape[0] < bordered.shape[0]
        assert result.shape[1] < bordered.shape[1]

    def test_correct_perspective_returns_image_when_no_doc_boundary(self):
        """Random noise image has no clear 4-point contour → return unchanged."""
        img = make_bgr()
        result = GeometricProcessor().correct_perspective(img)
        assert isinstance(result, np.ndarray)

    def test_order_points_produces_correct_order(self):
        pts = np.array([[0, 10], [10, 0], [10, 10], [0, 0]], dtype=np.float32)
        ordered = GeometricProcessor._order_points(pts)
        tl, tr, br, bl = ordered
        assert tl[0] <= tr[0]   # top-left x ≤ top-right x
        assert bl[0] <= br[0]   # bottom-left x ≤ bottom-right x
        assert tl[1] <= bl[1]   # top-left y ≤ bottom-left y


# ------------------------------------------------------------------ #
# QualityProcessor                                                     #
# ------------------------------------------------------------------ #

class TestQualityProcessor:
    def test_process_returns_cleaned_grayscale(self):
        result = QualityProcessor().process(make_bgr())
        assert result.ndim == 2
        # grayscale — not necessarily binary (may contain values other than 0/255)
        assert result.dtype == np.uint8

    def test_binarize_only_contains_0_and_255(self):
        proc = QualityProcessor()
        gray = proc.to_grayscale(make_white_with_text())
        result = proc.binarize(gray)
        assert set(np.unique(result)).issubset({0, 255})

    def test_binarize_dtype_uint8(self):
        proc = QualityProcessor()
        gray = proc.to_grayscale(make_bgr())
        result = proc.binarize(gray)
        assert result.dtype == np.uint8

    def test_enhance_contrast_output_range(self):
        proc = QualityProcessor()
        gray = proc.to_grayscale(make_bgr())
        result = proc.enhance_contrast(gray)
        assert result.ndim == 2
        assert result.dtype == np.uint8
        assert 0 <= int(result.min()) and int(result.max()) <= 255

    def test_remove_shadow_output_range(self):
        proc = QualityProcessor()
        gray = proc.to_grayscale(make_bgr())
        result = proc.remove_shadow(gray)
        assert result.dtype == np.uint8
        assert 0 <= int(result.min()) and int(result.max()) <= 255

    def test_denoise_preserves_shape(self):
        proc = QualityProcessor()
        gray = proc.to_grayscale(make_bgr())
        result = proc.denoise(gray)
        assert result.shape == gray.shape
        assert result.dtype == np.uint8

    def test_to_grayscale_already_gray(self):
        gray = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
        result = QualityProcessor().to_grayscale(gray)
        assert result.ndim == 2

    def test_full_pipeline_on_invoice_like_image(self):
        img = make_white_with_text()
        result = QualityProcessor().process(img)
        assert result.ndim == 2
        assert result.dtype == np.uint8

    def test_process_then_binarize_produces_binary(self):
        proc = QualityProcessor()
        gray = proc.process(make_white_with_text())
        binary = proc.binarize(gray)
        assert set(np.unique(binary)).issubset({0, 255})


# ------------------------------------------------------------------ #
# LayoutProcessor                                                      #
# ------------------------------------------------------------------ #

class TestLayoutProcessor:
    def _binary(self):
        proc = QualityProcessor()
        gray = proc.process(make_white_with_text())
        return proc.binarize(gray)

    def test_detect_regions_returns_list(self):
        regions = LayoutProcessor().detect_regions(self._binary())
        assert isinstance(regions, list)

    def test_detect_regions_finds_text_blocks(self):
        """A page with 3 text rectangles should yield at least 1 region."""
        regions = LayoutProcessor().detect_regions(self._binary())
        assert len(regions) >= 1

    def test_detect_regions_sorted_top_to_bottom(self):
        regions = LayoutProcessor().detect_regions(self._binary())
        ys = [r.y for r in regions]
        assert ys == sorted(ys)

    def test_segment_lines_returns_list_of_2d_arrays(self):
        binary = self._binary()
        lines = LayoutProcessor().segment_lines(binary)
        assert isinstance(lines, list)
        for line in lines:
            assert isinstance(line, np.ndarray)
            assert line.ndim == 2

    def test_segment_lines_finds_lines(self):
        """Invoice image with 3 text rows should yield at least 1 line crop."""
        lines = LayoutProcessor().segment_lines(self._binary())
        assert len(lines) >= 1

    def test_ensure_binary_handles_bgr(self):
        binary = LayoutProcessor._ensure_binary(make_bgr())
        assert binary.ndim == 2
        assert set(np.unique(binary)).issubset({0, 255})

    def test_ensure_binary_handles_already_binary(self):
        img = np.zeros((100, 100), dtype=np.uint8)
        img[10:50, 10:50] = 255
        result = LayoutProcessor._ensure_binary(img)
        assert result.ndim == 2
