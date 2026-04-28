import cv2
import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class Region:
    label: str
    x: int
    y: int
    w: int
    h: int


class LayoutProcessor:
    """Detect and segment text regions from a preprocessed (binary) document image."""

    # ------------------------------------------------------------------ #
    # Region detection via connected components                           #
    # ------------------------------------------------------------------ #

    def detect_regions(self, image: np.ndarray) -> List[Region]:
        """Dilate to merge nearby glyphs, then label connected components.

        Returns regions sorted top-to-bottom, skipping noise components
        smaller than 100px² or spanning nearly the full image width.
        """
        binary = self._ensure_binary(image)
        # Invert so text pixels are white (255), then dilate to merge characters
        inv = cv2.bitwise_not(binary)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 5))
        dilated = cv2.dilate(inv, kernel)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            dilated, connectivity=8
        )

        h_img, w_img = image.shape[:2]
        regions = []
        for i in range(1, num_labels):           # label 0 = background
            x, y, w, h, area = (int(v) for v in stats[i, :5])
            if area < 100:
                continue
            if w > w_img * 0.95 or h > h_img * 0.95:
                continue
            regions.append(Region(label=f"region_{i}", x=x, y=y, w=w, h=h))

        regions.sort(key=lambda r: r.y)
        return regions

    # ------------------------------------------------------------------ #
    # Line segmentation via horizontal projection                         #
    # ------------------------------------------------------------------ #

    def segment_lines(self, image: np.ndarray) -> List[np.ndarray]:
        """Horizontal projection profile: count dark pixels per row.

        Rows with enough dark pixels belong to a text line; gaps between
        groups become the split points.  Returns a crop per text line.
        """
        binary = self._ensure_binary(image)
        inv = cv2.bitwise_not(binary)
        row_sums = np.sum(inv, axis=1) // 255

        # A row is "active" if it contains at least 1% of the image width in dark pixels
        threshold = max(1, image.shape[1] // 100)
        pad = 2

        in_line = False
        start = 0
        lines: List[np.ndarray] = []

        for i, val in enumerate(row_sums):
            if not in_line and val > threshold:
                in_line = True
                start = i
            elif in_line and val <= threshold:
                in_line = False
                y1 = max(0, start - pad)
                y2 = min(image.shape[0], i + pad)
                if y2 - y1 > 4:
                    lines.append(image[y1:y2, :])

        if in_line:
            y1 = max(0, start - pad)
            lines.append(image[y1:, :])

        return lines

    # ------------------------------------------------------------------ #
    # Internal helper                                                      #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _ensure_binary(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        unique = np.unique(gray)
        if len(unique) <= 2 and unique.max() <= 255:
            return gray
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
