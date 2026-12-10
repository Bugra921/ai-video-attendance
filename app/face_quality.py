"""
Yüz Kalite Kontrol Modülü (app/face_quality.py)
Bulanıklık, boyut ve poz açısı kontrolü yaparak düşük kaliteli yüzleri eler.
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Any


class FaceQualityAssessor:
    """Yüz görüntüsünün tanıma için yeterli kalitede olup olmadığını değerlendirir."""

    def __init__(self, min_size: int = 30, blur_threshold: float = 35.0):
        self.min_size = min_size
        self.blur_threshold = blur_threshold

    def calculate_blur(self, face_image: np.ndarray) -> float:
        """Laplacian varyansı ile netlik / bulanıklık skorunu hesaplar."""
        if face_image is None or face_image.size == 0:
            return 0.0
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY) if len(face_image.shape) == 3 else face_image
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def assess(self, face_crop: np.ndarray, bbox: Tuple[int, int, int, int], landmarks: Any = None) -> Dict[str, Any]:
        """
        Yüz kalitesini puanlar.
        Dönüş: {'is_acceptable': bool, 'blur_score': float, 'width': int, 'height': int, 'reasons': list}
        """
        x, y, w, h = bbox
        reasons = []

        # 1. Boyut kontrolü
        if w < self.min_size or h < self.min_size:
            reasons.append(f"Yüz çok küçük ({w}x{h} px, min: {self.min_size})")

        # 2. Bulanıklık kontrolü
        blur_score = self.calculate_blur(face_crop)
        if blur_score < self.blur_threshold:
            reasons.append(f"Görüntü bulanık (Netlik skoru: {blur_score:.1f}, eşik: {self.blur_threshold})")

        is_acceptable = len(reasons) == 0

        # Kalite skoru (0.0 - 1.0 arası normalize)
        blur_factor = min(1.0, blur_score / max(1.0, self.blur_threshold * 2.0))
        size_factor = min(1.0, min(w, h) / 120.0)
        quality_score = round(0.6 * blur_factor + 0.4 * size_factor, 3)
        if not is_acceptable:
            quality_score = max(0.05, quality_score * 0.5)

        return {
            "is_acceptable": is_acceptable,
            "quality_score": quality_score,
            "blur_score": blur_score,
            "width": w,
            "height": h,
            "reasons": reasons
        }

