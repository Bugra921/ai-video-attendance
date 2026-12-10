"""
Yüz Tanıma Modülü (app/face_recognizer.py)
SFace ONNX modelini kullanarak yüz hizalama ve 128 boyutlu özellik vektörü çıkarımı yapar.
"""

import cv2
import numpy as np
import os
import logging
from typing import Optional, Tuple, List, Dict, Any

from app.database import Database

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """SFace tabanlı 128-boyutlu yüz tanıma ve karşılaştırma sınıfı."""

    def __init__(
        self,
        model_path: str = "models/face_recognition_sface_2021dec.onnx",
        cosine_threshold: float = 0.363,
        l2_threshold: float = 1.128
    ):
        self.model_path = model_path
        self.cosine_threshold = cosine_threshold
        self.l2_threshold = l2_threshold
        self.recognizer = None

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"SFace model dosyası bulunamadı: {self.model_path}")

        self._load_model()

    def _load_model(self):
        """OpenCV FaceRecognizerSF modelini yükler."""
        self.recognizer = cv2.FaceRecognizerSF.create(
            model=self.model_path,
            config="",
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU
        )
        logger.info(f"SFace yüz tanıma modeli başarıyla yüklendi: {self.model_path}")

    def align_and_crop(self, image: np.ndarray, raw_face: np.ndarray) -> np.ndarray:
        """Yüzü referans 5 noktaya göre hizalar ve 112x112 kırpar."""
        return self.recognizer.alignCrop(image, raw_face)

    def extract_feature(self, aligned_face_or_image: np.ndarray, raw_face: Optional[np.ndarray] = None) -> np.ndarray:
        """Hizalanmış yüzden veya (görüntü + raw_face) parametrelerinden 128 boyutlu özellik vektörü çıkarır."""
        if raw_face is not None:
            aligned = self.align_and_crop(aligned_face_or_image, raw_face)
        else:
            aligned = aligned_face_or_image
        return self.recognizer.feature(aligned)

    def match(self, feat1: np.ndarray, feat2: np.ndarray, mode: str = "cosine") -> float:
        """İki özellik vektörü arasındaki benzerlik skorunu hesaplar."""
        f1 = feat1.reshape(1, -1) if feat1.ndim == 1 else feat1
        f2 = feat2.reshape(1, -1) if feat2.ndim == 1 else feat2
        if mode == "cosine":
            # Cosine similarity (1.0 = tam eşleşme, eşik: ~0.363)
            return float(self.recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_COSINE))
        else:
            # L2 distance (0.0 = tam eşleşme, eşik: ~1.128)
            return float(self.recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_NORM_L2))

    def compute_cosine_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """İki 128D özellik vektörü arasındaki kosinüs benzerliğini hesaplar."""
        return self.match(feat1, feat2, mode="cosine")


class FaceMatcher:
    """
    Kayıtlı öğrenci yüz vektörlerini bellekte önbelleğe alan,
    kosinüs benzerliği ile hızlı eşleştirme ve belirsizlik kontrolü yapan sınıf.
    """

    def __init__(
        self,
        recognizer: FaceRecognizer,
        db: Optional[Database] = None,
        cosine_threshold: float = 0.363,
        ambiguity_margin: float = 0.05
    ):
        self.recognizer = recognizer
        self.db = db
        self.cosine_threshold = cosine_threshold
        self.ambiguity_margin = ambiguity_margin

        # Bellek içi önbellek
        self.known_students: List[Dict[str, Any]] = []
        if db:
            self.reload_known_faces()

    def reload_known_faces(self):
        """SQLite veritabanından tüm kayıtlı yüz vektörlerini belleğe çeker."""
        if not self.db:
            return
        encodings = self.db.get_all_student_encodings()
        self.known_students = encodings
        logger.info(f"Yüz eşleştirici önbelleği yüklendi: {len(self.known_students)} yüz vektörü.")

    def match_feature(self, query_feat: np.ndarray) -> Dict[str, Any]:
        """
        128D özellik vektörünü kayıtlı tüm öğrencilerle karşılaştırır.
        En yüksek skoru ve ikinci en yüksek skoru tespit eder.
        Belirsizlik marjını (ambiguity_margin) kontrol eder.
        """
        if not self.known_students or query_feat is None:
            return {
                "matched": False,
                "status": "Tanınmadı",
                "student_id": None,
                "student_name": None,
                "full_name": None,
                "student_no": None,
                "match_score": 0.0,
                "score": 0.0,
                "is_ambiguous": False,
                "candidate_matches": [],
                "reason": "Kayıtlı öğrenci yok veya özellik çıkarılamadı"
            }

        # Öğrenci bazında en yüksek benzerliği topla
        student_bests: Dict[int, Dict[str, Any]] = {}

        for entry in self.known_students:
            s_id = entry["student_id"]
            ref_feat = entry["encoding"]
            score = self.recognizer.match(query_feat, ref_feat, mode="cosine")

            if s_id not in student_bests or score > student_bests[s_id]["score"]:
                student_bests[s_id] = {
                    "student_id": s_id,
                    "full_name": entry["full_name"],
                    "student_no": entry.get("student_no"),
                    "score": score
                }

        # Skorlara göre azalan sırala
        candidates = sorted(student_bests.values(), key=lambda x: x["score"], reverse=True)
        top1 = candidates[0]
        top1_score = top1["score"]
        top2_score = candidates[1]["score"] if len(candidates) > 1 else -1.0

        # 1. Eşik altı kontrolü: hiçbir öğrenciyle eşleşmiyor
        if top1_score < self.cosine_threshold:
            return {
                "matched": False,
                "status": "Tanınmadı",
                "student_id": None,
                "student_name": None,
                "full_name": None,
                "student_no": None,
                "match_score": top1_score,
                "score": top1_score,
                "is_ambiguous": False,
                "candidate_matches": candidates,
                "top_candidate": top1["full_name"],
                "reason": f"Eşik değerinin altında ({top1_score:.3f} < {self.cosine_threshold})"
            }

        # 2. Belirsizlik kontrolü (Ambiguity Margin):
        # Eğer en iyi iki aday arasındaki fark ambiguity_margin'den az ise otomatik isim atama!
        if len(candidates) > 1 and (top1_score - top2_score) < self.ambiguity_margin:
            top2 = candidates[1]
            return {
                "matched": False,
                "status": "Belirsiz Eşleşme",
                "student_id": None,  # Otomatik isim atanmaz
                "candidate_id": top1["student_id"],
                "student_name": None,
                "full_name": None,
                "match_score": top1_score,
                "score": top1_score,
                "second_score": top2_score,
                "is_ambiguous": True,
                "candidate_matches": candidates,
                "top_candidates": [
                    {"student_id": top1["student_id"], "name": top1["full_name"], "score": top1_score},
                    {"student_id": top2["student_id"], "name": top2["full_name"], "score": top2_score}
                ],
                "reason": (
                    f"Adaylar birbirine çok yakın skor aldı ({top1['full_name']}: {top1_score:.3f} "
                    f"vs {top2['full_name']}: {top2_score:.3f}, fark: {top1_score - top2_score:.3f} < {self.ambiguity_margin})"
                )
            }

        # 3. Başarılı tekil eşleşme
        return {
            "matched": True,
            "status": "Eşleşti",
            "student_id": top1["student_id"],
            "student_name": top1["full_name"],
            "full_name": top1["full_name"],
            "student_no": top1.get("student_no"),
            "match_score": top1_score,
            "score": top1_score,
            "is_ambiguous": False,
            "candidate_matches": candidates,
            "margin": top1_score - top2_score if len(candidates) > 1 else 1.0,
            "reason": f"Net eşleşme ({top1['full_name']}, skor: {top1_score:.3f})"
        }

    def identify_face(
        self,
        image_or_info: Any,
        raw_face_or_feat: Any = None,
        quality_assessment: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Görüntü ve YuNet raw_face çıktısı (veya face info sözlüğü ve vektör) verildiğinde
        kalite kontrolü yapar, yüzü hizalayıp 128D vektör çıkarır ve eşleştirme sonucunu döner.
        """
        # Sözlük olarak verilmişse (face_info tarzı)
        if isinstance(image_or_info, dict):
            quality = image_or_info.get("quality") or quality_assessment
            if quality and (quality.get("is_acceptable") is False or quality.get("is_usable") is False):
                return {
                    "matched": False,
                    "status": "Düşük Kalite",
                    "student_id": None,
                    "student_name": None,
                    "full_name": None,
                    "match_score": 0.0,
                    "score": 0.0,
                    "is_ambiguous": False,
                    "reason": "Yüz kalite kontrolünü geçemedi"
                }
            if isinstance(raw_face_or_feat, np.ndarray) and raw_face_or_feat.size == 128:
                return self.match_feature(raw_face_or_feat)

        # Standart çağrı: identify_face(image, raw_face, quality_assessment)
        if quality_assessment and (quality_assessment.get("is_acceptable") is False or quality_assessment.get("is_usable") is False):
            reasons = ", ".join(quality_assessment.get("reasons", ["Düşük kalite"]))
            return {
                "matched": False,
                "status": "Düşük Kalite",
                "student_id": None,
                "student_name": None,
                "full_name": None,
                "student_no": None,
                "match_score": 0.0,
                "score": 0.0,
                "is_ambiguous": False,
                "reason": f"Yüz kalite kontrolünü geçemedi: {reasons}"
            }

        aligned_face = self.recognizer.align_and_crop(image_or_info, raw_face_or_feat)
        feature = self.recognizer.extract_feature(aligned_face)
        result = self.match_feature(feature)
        result["feature"] = feature
        result["aligned_face"] = aligned_face
        return result

