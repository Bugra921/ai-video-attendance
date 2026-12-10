"""
Yüz Tespit Modülü (app/face_detector.py)
YuNet ONNX modelini kullanarak yüzleri ve 5 temel yüz noktasını tespit eder.
"""

import cv2
import numpy as np
import os
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)


class FaceDetector:
    """YuNet tabanlı yüksek hızlı CPU yüz tespit sınıfı."""

    def __init__(
        self,
        model_path: str = "models/face_detection_yunet_2023mar.onnx",
        input_size: Tuple[int, int] = (320, 320),
        score_threshold: float = 0.60,
        nms_threshold: float = 0.30,
        top_k: int = 5000
    ):
        self.model_path = model_path
        self.input_size = input_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.detector = None

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"YuNet model dosyası bulunamadı: {self.model_path}")

        self._load_model()

    def _load_model(self):
        """OpenCV FaceDetectorYN modelini belleğe yükler."""
        self.detector = cv2.FaceDetectorYN.create(
            model=self.model_path,
            config="",
            input_size=self.input_size,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=self.top_k,
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU
        )
        logger.info(f"YuNet yüz tespit modeli başarıyla yüklendi: {self.model_path}")

    def detect(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Görüntüdeki yüzleri tespit eder.
        Dönüş: [{'bbox': (x, y, w, h), 'landmarks': [(x,y)*5], 'score': float}, ...]
        """
        if image is None or image.size == 0:
            return []

        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))

        _, faces = self.detector.detect(image)
        if faces is None or len(faces) == 0:
            return []

        results = []
        for face in faces:
            # YuNet çıktı formatı: [x1, y1, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]
            x, y, fw, fh = map(int, face[:4])
            score = float(face[-1])
            landmarks = [(int(face[i]), int(face[i + 1])) for i in range(4, 14, 2)]

            # Sınırları görüntü boyutuna göre güvenli aralığa sınırla
            x_safe = max(0, min(x, w - 1))
            y_safe = max(0, min(y, h - 1))
            fw_safe = max(1, min(fw, w - x_safe))
            fh_safe = max(1, min(fh, h - y_safe))

            results.append({
                "bbox": (x_safe, y_safe, fw_safe, fh_safe),
                "landmarks": landmarks,
                "score": score,
                "raw_face": face
            })

        return results

    def detect_faces(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """detect() fonksiyonunun takma adıdır."""
        return self.detect(image)

    def crop_face(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        margin_ratio: float = 0.0
    ) -> np.ndarray:
        """
        Tespit edilen sınır kutusundan yüz bölgesini güvenli şekilde kırpar.
        """
        if image is None or image.size == 0:
            return np.zeros((0, 0, 3), dtype=np.uint8)

        h, w = image.shape[:2]
        x, y, fw, fh = bbox

        if margin_ratio > 0:
            mx = int(fw * margin_ratio)
            my = int(fh * margin_ratio)
            x1 = max(0, x - mx)
            y1 = max(0, y - my)
            x2 = min(w, x + fw + mx)
            y2 = min(h, y + fh + my)
        else:
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + fw)
            y2 = min(h, y + fh)

        if x2 <= x1 or y2 <= y1:
            return np.zeros((0, 0, 3), dtype=np.uint8)

        return image[y1:y2, x1:x2].copy()

    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        draw_landmarks: bool = True
    ) -> np.ndarray:
        """
        Görüntü üzerine tespit kutularını, güven skorunu ve nirengi noktalarını modern stille çizer.
        """
        if image is None or image.size == 0:
            return image

        annotated = image.copy()
        color_box = (0, 220, 100)       # Canlı yeşil (BGR)
        color_landmark = (255, 120, 0)   # Turuncu/mavi vurgular
        color_text_bg = (15, 23, 42)     # Koyu slate arka plan

        for det in detections:
            x, y, w, h = det["bbox"]
            score = det.get("score", 0.0)

            # Tanıma bilgisi varsa renk ve etiketi ayarla
            rec = det.get("recognition")
            if rec:
                rec_status = rec.get("status", "")
                st_name = rec.get("student_name")
                match_sc = rec.get("match_score", 0.0)

                if rec_status == "Eşleşti" and st_name:
                    color_box = (0, 220, 100)  # Yeşil: Doğrulanmış öğrenci
                    label = f"{st_name} (%{int(match_sc * 100)})"
                elif rec_status == "Belirsiz Eşleşme":
                    color_box = (0, 180, 255)  # Turuncu/Sarı: İnceleme gerekli
                    label = f"? Belirsiz (%{int(match_sc * 100)})"
                elif rec_status == "Tanınmadı":
                    color_box = (50, 50, 240)  # Kırmızı: Tanınmayan kişi
                    label = f"Taninmayan (%{int(match_sc * 100)})"
                elif rec_status == "Düşük Kalite":
                    color_box = (140, 140, 140)  # Gri: Düşük kalite
                    label = "Dusuk Kalite"
                else:
                    color_box = (0, 220, 100)
                    label = f"Yuz: %{int(score * 100)}"
            else:
                color_box = (0, 220, 100)
                label = f"Yuz: %{int(score * 100)}"

            # Ana sınır kutusu
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color_box, 2)

            # Köşe vurguları (Corner brackets)
            corner_len = max(8, min(w, h) // 5)
            cv2.line(annotated, (x, y), (x + corner_len, y), (255, 255, 255), 3)
            cv2.line(annotated, (x, y), (x, y + corner_len), (255, 255, 255), 3)
            cv2.line(annotated, (x + w, y), (x + w - corner_len, y), (255, 255, 255), 3)
            cv2.line(annotated, (x + w, y), (x + w, y + corner_len), (255, 255, 255), 3)
            cv2.line(annotated, (x, y + h), (x + corner_len, y + h), (255, 255, 255), 3)
            cv2.line(annotated, (x, y + h), (x, y + h - corner_len), (255, 255, 255), 3)
            cv2.line(annotated, (x + w, y + h), (x + w - corner_len, y + h), (255, 255, 255), 3)
            cv2.line(annotated, (x + w, y + h), (x + w, y + h - corner_len), (255, 255, 255), 3)

            # Skor etiketi
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            ty = max(y - 6, th + 4)
            cv2.rectangle(annotated, (x, ty - th - 3), (x + tw + 6, ty + 3), color_text_bg, -1)
            cv2.rectangle(annotated, (x, ty - th - 3), (x + tw + 6, ty + 3), color_box, 1)
            cv2.putText(annotated, label, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            # Nirengi noktaları (Landmarks: sağ göz, sol göz, burun, ağız köşeleri)
            if draw_landmarks and det.get("landmarks"):
                landmark_colors = [
                    (255, 100, 0),   # Sağ göz - mavi/turkuaz
                    (255, 100, 0),   # Sol göz
                    (0, 255, 255),   # Burun - sarı
                    (50, 50, 255),   # Sağ ağız köşesi - kırmızı
                    (50, 50, 255),   # Sol ağız köşesi
                ]
                for idx, (lx, ly) in enumerate(det["landmarks"][:5]):
                    c = landmark_colors[idx] if idx < len(landmark_colors) else color_landmark
                    cv2.circle(annotated, (lx, ly), 3, c, -1, cv2.LINE_AA)
                    cv2.circle(annotated, (lx, ly), 4, (255, 255, 255), 1, cv2.LINE_AA)

        return annotated

