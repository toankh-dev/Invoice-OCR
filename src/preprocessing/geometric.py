import cv2
import numpy as np


class GeometricProcessor:
    """Geometric corrections: perspective, deskew, margin crop."""

    def process(self, image: np.ndarray) -> np.ndarray:
        image = self.correct_perspective(image)
        image = self.deskew(image)
        image = self.crop_margins(image)
        return image

    # ------------------------------------------------------------------ #
    # Perspective correction                                               #
    # ------------------------------------------------------------------ #

    def correct_perspective(self, image: np.ndarray) -> np.ndarray:
        """4-point perspective transform when a clear document boundary is found.

        Conservative: skipped if no 4-sided contour covers ≥25% of the image,
        so clean scans are never warped unnecessarily.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 75, 200)

        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        h, w = image.shape[:2]
        min_area = 0.25 * h * w

        for c in contours[:5]:
            if cv2.contourArea(c) < min_area:
                break
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                return self._four_point_transform(image, approx.reshape(4, 2))

        return image

    def _four_point_transform(self, image: np.ndarray, pts: np.ndarray) -> np.ndarray:
        rect = self._order_points(pts.astype(np.float32))
        tl, tr, br, bl = rect

        dst_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        dst_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

        dst = np.array(
            [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(image, M, (dst_w, dst_h))

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]   # top-left  (smallest x+y)
        rect[2] = pts[np.argmax(s)]   # bottom-right (largest x+y)
        d = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(d)]   # top-right  (smallest y-x)
        rect[3] = pts[np.argmax(d)]   # bottom-left (largest y-x)
        return rect

    # ------------------------------------------------------------------ #
    # Deskew                                                               #
    # ------------------------------------------------------------------ #

    def deskew(self, image: np.ndarray) -> np.ndarray:
        """Detect skew via minAreaRect on text pixels and rotate to correct it.

        Skips rotation when |angle| < 0.5° (no visible skew) or > 45°
        (likely not a text skew — would flip the document).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # np.where returns (rows, cols) = (y, x); minAreaRect expects (x, y)
        yx = np.where(binary > 0)
        coords = np.column_stack((yx[1], yx[0])).astype(np.float32)
        if len(coords) < 10:
            return image

        angle = cv2.minAreaRect(coords)[-1]
        # minAreaRect returns angles in [-90, 0); adjust to [-45, 45)
        if angle < -45:
            angle = 90 + angle

        if abs(angle) < 0.5:
            return image

        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )

    # ------------------------------------------------------------------ #
    # Margin crop                                                          #
    # ------------------------------------------------------------------ #

    def crop_margins(self, image: np.ndarray) -> np.ndarray:
        """Crop to the bounding box of content, removing excess white borders."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(binary)
        if coords is None:
            return image

        x, y, w, h = cv2.boundingRect(coords)
        pad = 10
        h_img, w_img = image.shape[:2]
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad)
        y2 = min(h_img, y + h + pad)
        return image[y1:y2, x1:x2]
