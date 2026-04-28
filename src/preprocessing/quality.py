import cv2
import numpy as np


class QualityProcessor:
    """Quality enhancement pipeline: shadow removal → contrast → denoise → binarize."""

    def process(self, image: np.ndarray) -> np.ndarray:
        """Return cleaned grayscale — optimal input for PaddleOCR.

        Binarization is intentionally excluded here: PaddleOCR was trained on
        natural grayscale/color images and loses gradient/texture cues on binary
        input.  Call binarize() separately when LayoutProcessor needs it.
        """
        image = self.to_grayscale(image)
        image = self.remove_shadow(image)
        image = self.enhance_contrast(image)
        image = self.denoise(image)
        return image

    # ------------------------------------------------------------------ #
    # Step 1 — Grayscale                                                   #
    # ------------------------------------------------------------------ #

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    # ------------------------------------------------------------------ #
    # Step 2 — Shadow / uneven lighting removal                           #
    # ------------------------------------------------------------------ #

    def remove_shadow(self, image: np.ndarray) -> np.ndarray:
        """Estimate background via dilate+blur, subtract to flatten lighting.

        Effective for photos taken under non-uniform light or with shadow cast
        across the document surface.
        """
        kernel = np.ones((7, 7), np.uint8)
        dilated = cv2.dilate(image, kernel)
        # Large median blur → smooth background estimate
        bg = cv2.medianBlur(dilated, 21)
        diff = 255 - cv2.absdiff(image, bg)
        result = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
        return result.astype(np.uint8)

    # ------------------------------------------------------------------ #
    # Step 3 — Contrast enhancement                                        #
    # ------------------------------------------------------------------ #

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """CLAHE (Contrast Limited Adaptive Histogram Equalization).

        Splits image into tiles and equalises each independently so faint text
        on light backgrounds becomes readable without over-brightening clean areas.
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)

    # ------------------------------------------------------------------ #
    # Step 4 — Noise reduction                                            #
    # ------------------------------------------------------------------ #

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """Bilateral filter: smooths noise while preserving text edges.

        d=5 keeps kernel small for speed; sigmaColor/sigmaSpace=75 are safe
        defaults that reduce scanner grain without blurring character strokes.
        """
        return cv2.bilateralFilter(image, d=5, sigmaColor=75, sigmaSpace=75)

    # ------------------------------------------------------------------ #
    # Step 5 — Binarization                                               #
    # ------------------------------------------------------------------ #

    def binarize(self, image: np.ndarray) -> np.ndarray:
        """Adaptive Gaussian thresholding → clean black-on-white binary image.

        Adaptive (per-region) thresholding handles residual shading after shadow
        removal better than global Otsu for real-world invoice photos.
        blockSize=15 and C=10 are tuned for typical invoice font sizes.
        """
        return cv2.adaptiveThreshold(
            image, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=10,
        )
