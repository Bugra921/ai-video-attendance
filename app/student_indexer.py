"""
Öğrenci Fotoğraf İndeksleme Modülü (app/student_indexer.py)
Öğrenci klasörlerini tarar, yüz tespiti ve kalite kontrolü yapar,
referans yüz vektörlerini (128D) çıkararak veritabanına kaydeder.
Birden fazla yüz veya 0 yüz içeren fotoğrafları kullanıcıya bildirir.
"""

import os
import re
import cv2
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from PySide6.QtCore import QThread, Signal

from app.database import Database
from app.face_detector import FaceDetector
from app.face_recognizer import FaceRecognizer
from app.face_quality import FaceQualityAssessor

logger = logging.getLogger(__name__)

SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def read_image_safe(file_path: str) -> Optional[np.ndarray]:
    """
    Windows üzerinde Türkçe ve Unicode karakter içeren dosya yollarını
    güvenli ve hatasız okumak için bellek baytlarından imdecode kullanır.
    """
    if not os.path.exists(file_path):
        return None
    try:
        with open(file_path, "rb") as f:
            file_bytes = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        logger.warning(f"Görüntü okunamadı ({file_path}): {e}")
        return None


def parse_student_folder_name(folder_name: str) -> Tuple[str, Optional[str]]:
    """
    Klasör adından öğrenci adı ve numarasını ayrıştırır.
    Örnekler:
    - 'Ahmet_Yilmaz' -> ('Ahmet Yilmaz', None)
    - '101_Ahmet_Yilmaz' -> ('Ahmet Yilmaz', '101')
    - '101 - Ayse Demir' -> ('Ayse Demir', '101')
    """
    folder_name = folder_name.strip()

    # Numara + Ad Soyad deseni (örn. '123_Ahmet_Yilmaz' veya '123 - Ahmet Yılmaz')
    match = re.match(r"^(\d+)[_\-\s]+(.*)$", folder_name)
    if match:
        student_no = match.group(1).strip()
        raw_name = match.group(2).strip().replace("_", " ")
        return raw_name, student_no

    # Sadece Ad_Soyad
    full_name = folder_name.replace("_", " ")
    return full_name, None


class StudentIndexer:
    """Öğrenci fotoğraflarını tarayan, yüzleri doğrulayan ve indeksleyen motor."""

    def __init__(
        self,
        db: Database,
        face_detector: Optional[FaceDetector] = None,
        face_recognizer: Optional[FaceRecognizer] = None,
        quality_assessor: Optional[FaceQualityAssessor] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        self.db = db
        self.config = config or {}

        # Modelleri başlat veya mevcut örnekleri kullan
        models_dir = self.config.get("paths", {}).get("models_dir", "models")
        yunet_path = self.config.get("paths", {}).get("yunet_model", os.path.join(models_dir, "face_detection_yunet_2023mar.onnx"))
        sface_path = self.config.get("paths", {}).get("sface_model", os.path.join(models_dir, "face_recognition_sface_2021dec.onnx"))

        det_score_th = self.config.get("detection", {}).get("score_threshold", 0.60)
        min_size = self.config.get("detection", {}).get("min_face_size_pixels", 30)
        blur_th = self.config.get("detection", {}).get("blur_threshold", 35.0)

        self.detector = face_detector or FaceDetector(model_path=yunet_path, score_threshold=det_score_th)
        self.recognizer = face_recognizer or FaceRecognizer(model_path=sface_path)
        self.quality_assessor = quality_assessor or FaceQualityAssessor(min_size=min_size, blur_threshold=blur_th)

    def index_student_folder(
        self,
        student_folder_path: str,
        clear_existing: bool = True
    ) -> Dict[str, Any]:
        """
        Tek bir öğrenci klasörünü indeksler.
        Dönüş: {
            'student_id': int, 'student_name': str, 'student_no': str,
            'photos_processed': int, 'successful_encodings': int,
            'warnings': list
        }
        """
        folder_name = os.path.basename(os.path.normpath(student_folder_path))
        full_name, student_no = parse_student_folder_name(folder_name)

        student_id = self.db.add_student(full_name=full_name, student_no=student_no)
        if clear_existing:
            self.db.delete_student_encodings(student_id)

        warnings = []
        successful_encodings = 0
        photos_processed = 0

        # Klasördeki resim dosyalarını bul
        image_files = []
        if os.path.exists(student_folder_path):
            for f in sorted(os.listdir(student_folder_path)):
                if f.lower().endswith(SUPPORTED_IMAGE_EXTS):
                    image_files.append(os.path.join(student_folder_path, f))

        if not image_files:
            msg = f"'{full_name}' klasöründe geçerli fotoğraf bulunamadı."
            warnings.append({
                "student": full_name,
                "file": folder_name,
                "type": "no_photos",
                "message": msg
            })
            return {
                "student_id": student_id,
                "student_name": full_name,
                "student_no": student_no,
                "photos_processed": 0,
                "successful_encodings": 0,
                "warnings": warnings
            }

        for photo_path in image_files:
            photos_processed += 1
            file_name = os.path.basename(photo_path)
            img = read_image_safe(photo_path)

            if img is None or img.size == 0:
                warnings.append({
                    "student": full_name,
                    "file": file_name,
                    "type": "read_error",
                    "message": f"'{file_name}' dosyası okunamadı veya bozuk."
                })
                continue

            # YuNet yüz tespiti
            detections = self.detector.detect(img)
            face_count = len(detections)

            # 1. Hiç yüz tespit edilemediyse
            if face_count == 0:
                msg = f"'{file_name}' fotoğrafında hiç yüz tespit edilemedi."
                warnings.append({
                    "student": full_name,
                    "file": file_name,
                    "type": "zero_faces",
                    "message": msg
                })
                logger.warning(f"[{full_name}] {msg}")
                continue

            # 2. Birden fazla yüz tespit edildiyse (referans için tek kişi olmalı)
            if face_count > 1:
                msg = f"'{file_name}' fotoğrafında birden fazla yüz ({face_count} adet) tespit edildi. Referans fotoğraflarında yalnızca tek kişi bulunmalıdır."
                warnings.append({
                    "student": full_name,
                    "file": file_name,
                    "type": "multi_faces",
                    "message": msg
                })
                logger.warning(f"[{full_name}] {msg}")
                continue

            # 3. Tam 1 yüz bulundu -> Kalite kontrolü
            det = detections[0]
            bbox = det["bbox"]
            face_crop = self.detector.crop_face(img, bbox)
            quality = self.quality_assessor.assess(face_crop, bbox, det.get("landmarks"))

            if not quality["is_acceptable"]:
                reasons_str = ", ".join(quality["reasons"])
                msg = f"'{file_name}' fotoğrafı kalite kontrolünü geçemedi: {reasons_str}"
                warnings.append({
                    "student": full_name,
                    "file": file_name,
                    "type": "low_quality",
                    "message": msg
                })
                logger.warning(f"[{full_name}] {msg}")
                continue

            # 4. Yüz hizalama ve SFace 128D özellik vektörü çıkarımı
            aligned_face = self.recognizer.align_and_crop(img, det["raw_face"])
            feature_vector = self.recognizer.extract_feature(aligned_face)

            # Veritabanına kaydet
            self.db.save_face_encoding(
                student_id=student_id,
                photo_path=photo_path,
                encoding=feature_vector,
                quality_score=quality["quality_score"]
            )
            successful_encodings += 1
            logger.info(f"[{full_name}] '{file_name}' başarıyla indekslendi (Kalite: {quality['quality_score']:.2f}).")

        return {
            "student_id": student_id,
            "student_name": full_name,
            "student_no": student_no,
            "photos_processed": photos_processed,
            "successful_encodings": successful_encodings,
            "warnings": warnings
        }

    def index_all_students(
        self,
        base_folder_path: str,
        clear_existing: bool = True
    ) -> Dict[str, Any]:
        """
        Öğrenci yüzleri ana klasöründeki tüm öğrenci klasörlerini sırayla tarar.
        """
        if not os.path.exists(base_folder_path):
            raise FileNotFoundError(f"Öğrenci yüzleri klasörü bulunamadı: {base_folder_path}")

        subdirs = [
            os.path.join(base_folder_path, d)
            for d in sorted(os.listdir(base_folder_path))
            if os.path.isdir(os.path.join(base_folder_path, d))
        ]

        total_students_found = len(subdirs)
        total_photos_processed = 0
        total_encodings = 0
        all_warnings = []
        indexed_students_list = []

        for folder_path in subdirs:
            res = self.index_student_folder(folder_path, clear_existing=clear_existing)
            total_photos_processed += res["photos_processed"]
            total_encodings += res["successful_encodings"]
            all_warnings.extend(res["warnings"])
            if res["successful_encodings"] > 0:
                indexed_students_list.append(res["student_name"])

        return {
            "total_students_found": total_students_found,
            "indexed_students_count": len(indexed_students_list),
            "indexed_students": indexed_students_list,
            "total_photos_processed": total_photos_processed,
            "successful_encodings": total_encodings,
            "warnings": all_warnings
        }


class StudentIndexWorker(QThread):
    """
    Arka planda öğrenci fotoğraflarını indeksleyen ve arayüzü kilitlemeyen
    PySide6 QThread iş parçacığı.
    """

    progress_signal = Signal(int, int, str)       # current, total, item_name
    student_indexed_signal = Signal(str, int)     # student_name, encodings_count
    warning_signal = Signal(str, str, str)        # student_name, file_name, reason
    finished_signal = Signal(dict)                # summary report
    error_signal = Signal(str)

    def __init__(
        self,
        base_folder_path: str,
        db: Database,
        config: Optional[Dict[str, Any]] = None,
        parent=None
    ):
        super().__init__(parent)
        self.base_folder_path = base_folder_path
        self.db = db
        self.config = config or {}
        self._is_cancelled = False

    def cancel(self):
        self._is_cancelled = True

    def run(self):
        try:
            if not os.path.exists(self.base_folder_path):
                self.error_signal.emit(f"Klasör bulunamadı: {self.base_folder_path}")
                return

            indexer = StudentIndexer(db=self.db, config=self.config)

            subdirs = [
                os.path.join(self.base_folder_path, d)
                for d in sorted(os.listdir(self.base_folder_path))
                if os.path.isdir(os.path.join(self.base_folder_path, d))
            ]

            total_students = len(subdirs)
            total_photos = 0
            total_encodings = 0
            all_warnings = []
            indexed_students = []

            for idx, student_dir in enumerate(subdirs, start=1):
                if self._is_cancelled:
                    break

                folder_name = os.path.basename(student_dir)
                self.progress_signal.emit(idx, total_students, folder_name)

                res = indexer.index_student_folder(student_dir)
                total_photos += res["photos_processed"]
                total_encodings += res["successful_encodings"]
                all_warnings.extend(res["warnings"])

                for w in res["warnings"]:
                    self.warning_signal.emit(w["student"], w.get("file", "-"), w["message"])

                if res["successful_encodings"] > 0:
                    indexed_students.append(res["student_name"])

                self.student_indexed_signal.emit(res["student_name"], res["successful_encodings"])

            summary = {
                "total_students_found": total_students,
                "indexed_students_count": len(indexed_students),
                "indexed_students": indexed_students,
                "total_photos_processed": total_photos,
                "successful_encodings": total_encodings,
                "warnings": all_warnings,
                "cancelled": self._is_cancelled
            }
            self.finished_signal.emit(summary)

        except Exception as e:
            logger.error(f"Öğrenci indeksleme worker hatası: {e}", exc_info=True)
            self.error_signal.emit(str(e))
