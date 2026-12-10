"""
Tanınmayan Kişiler ve Kümeleme Yöneticisi (app/unknown_manager.py)
Tanınmayan veya belirsiz yüzleri 128D özellik vektörleriyle kümeleyerek
aynı kişileri tek bir 'Bilinmeyen Kişi' grubu altında toplar ve
kullanıcı inceleme paneline sunar.
"""

import os
import cv2
import uuid
import logging
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any, List

from app.database import Database
from app.face_recognizer import FaceRecognizer

logger = logging.getLogger(__name__)


def write_image_safe(path: str, img: np.ndarray) -> bool:
    """Türkçe ve özel karakter içeren Windows dosya yollarına güvenli resim kaydeder."""
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        ext = os.path.splitext(path)[1]
        success, encoded = cv2.imencode(ext if ext else ".jpg", img)
        if success:
            with open(path, "wb") as f:
                f.write(encoded)
            return True
        return False
    except Exception as e:
        logger.error(f"Resim kaydedilemedi ({path}): {e}")
        return False


class UnknownManager:
    """
    Tanınmayan yüzlerin kümelenmesi, diskte saklanması ve
    veritabanı eşleştirmelerini yöneten sınıf.
    """

    def __init__(
        self,
        output_dir: str = "unknown_faces",
        db: Optional[Database] = None,
        recognizer: Optional[FaceRecognizer] = None,
        cluster_threshold: float = 0.38
    ):
        self.output_dir = output_dir
        self.db = db
        self.recognizer = recognizer
        self.cluster_threshold = cluster_threshold
        os.makedirs(self.output_dir, exist_ok=True)

        self.clusters: List[Dict[str, Any]] = []
        if self.db:
            self.reload_clusters()

    def reload_clusters(self):
        """SQLite veritabanında kayıtlı mevcut bilinmeyen kişi kümelerini belleğe çeker."""
        if not self.db:
            return
        self.clusters = self.db.get_all_unknown_encodings()
        logger.info(f"Bilinmeyen kişi kümeleri yüklendi: {len(self.clusters)} kişi.")

    def process_unknown_face(
        self,
        face_crop: np.ndarray,
        feature: Optional[np.ndarray],
        video_id: int,
        timestamp_sec: float,
        quality_score: float = 1.0,
        temp_name_prefix: str = "Bilinmeyen Kişi"
    ) -> Optional[int]:
        """
        Tanınmayan bir yüz tespit edildiğinde:
        1. Vektör benzerliğini mevcut bilinmeyen kişi kümeleriyle karşılaştırır.
        2. Eşik değerini aşan benzer bir küme varsa onun unknown_id'sini döner.
        3. Benzer küme yoksa yeni bir bilinmeyen kişi kaydı ve yüz resmi oluşturur.
        """
        if feature is None or (isinstance(feature, np.ndarray) and feature.size == 0):
            return None

        # 1. Mevcut kümelerle kosinüs benzerliği karşılaştırması
        if self.recognizer and self.clusters:
            best_cluster_id = None
            best_score = -1.0

            for c in self.clusters:
                c_feat = c["encoding"]
                sim = self.recognizer.match(feature, c_feat, mode="cosine")
                if sim > best_score:
                    best_score = sim
                    best_cluster_id = c["id"]

            # Eğer mevcut bir bilinmeyen kişiyle eşleşiyorsa o kümeye dahil et
            if best_score >= self.cluster_threshold:
                logger.debug(f"Yüz mevcut bilinmeyen kümeye dahil edildi (ID: {best_cluster_id}, Skor: {best_score:.3f}).")
                return best_cluster_id

        # 2. Eşleşme yok -> Yeni bir küme ve bilinmeyen kişi oluştur
        if not self.db:
            return None

        # Resmi kaydet
        filename = f"unknown_{video_id}_{int(timestamp_sec)}_{uuid.uuid4().hex[:6]}.jpg"
        save_path = os.path.join(self.output_dir, filename)
        if face_crop is not None and face_crop.size > 0:
            write_image_safe(save_path, face_crop)
        else:
            save_path = ""

        # Geçici isim üret
        cluster_num = len(self.clusters) + 1
        temp_name = f"{temp_name_prefix} #{cluster_num}"

        # Zaman damgası formatla
        mins, secs = divmod(int(timestamp_sec), 60)
        time_str = f"{mins:02d}:{secs:02d}"

        new_id = self.db.save_unknown_person(
            temp_name=temp_name,
            face_image_path=save_path,
            first_seen_video_id=video_id if (video_id and video_id > 0) else None,
            first_seen_timestamp=time_str,
            encoding=feature,
            review_status="Bekliyor"
        )

        # Bellek önbelleğine yeni kümeyi ekle
        self.clusters.append({
            "id": new_id,
            "temp_name": temp_name,
            "face_image_path": save_path,
            "review_status": "Bekliyor",
            "encoding": feature.flatten() if isinstance(feature, np.ndarray) else feature
        })

        logger.info(f"Yeni bilinmeyen kişi kümesi oluşturuldu: {temp_name} (ID: {new_id}).")
        return new_id
