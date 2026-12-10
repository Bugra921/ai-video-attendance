"""
Video Tarayıcı Modülü (app/video_scanner.py)
Video dosyalarından kare örnekleme, tarih/saat ayrıştırma, hash hesaplama
ve arka plan iş parçacığında güvenli tarama işlemlerini yürütür.
"""

import os
import re
import cv2
import time
import hashlib
import logging
from datetime import datetime, timedelta
from typing import Generator, Tuple, Optional, Dict, Any, List
from PySide6.QtCore import QThread, Signal

from app.face_detector import FaceDetector
from app.face_quality import FaceQualityAssessor
from app.face_recognizer import FaceRecognizer, FaceMatcher
from app.unknown_manager import UnknownManager
from app.face_tracker import FaceTracker
from app.attendance_service import AttendanceService

logger = logging.getLogger(__name__)


def calculate_file_hash(file_path: str, chunk_size: int = 65536) -> str:
    """Büyük video dosyaları için bellek dostu SHA-256 hash hesaplayıcı."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def format_duration(seconds: float) -> str:
    """Saniyeyi kullanıcı dostu mm:ss veya hh:mm:ss formatına dönüştürür."""
    if seconds <= 0:
        return "00:00"
    total_sec = int(round(seconds))
    hours, remainder = divmod(total_sec, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d} ({total_sec} sn)"


def get_video_duration_fast(file_path: str) -> float:
    """Video süresini OpenCV başlığından kareleri çözmeden hızlıca okur."""
    try:
        if not os.path.exists(file_path):
            return 0.0
        cap = cv2.VideoCapture(file_path)
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
            cap.release()
            if fps > 0 and total_frames > 0:
                return float(total_frames / fps)
    except Exception as e:
        logger.debug(f"Hızlı video süresi okunamadı ({file_path}): {e}")
    return 0.0


def parse_video_datetime(file_path: str) -> Tuple[datetime, str]:
    """
    Video tarih ve saatini öncelik sırasına göre belirler:
    1. Güvenilir video metadata bilgisi
    2. Dosya adındaki tarih ve saat deseni
    3. Dosya sistemi (oluşturulma/değiştirilme) zamanı
    """
    file_name = os.path.basename(file_path)

    # 1. Öncelik: Dosya adında tarih-saat desenleri
    # Örnekler: 2026-10-22_09-15-00, 20261022_091500, 22.10.2026_09-15-00
    patterns = [
        # YYYY-MM-DD HH:MM:SS veya YYYY_MM_DD_HH_MM_SS
        (r"(\d{4})[-_](\d{2})[-_](\d{2})[-_T ](\d{2})[-_:](\d{2})[-_:](\d{2})", "ymd_hms"),
        # YYYYMMDD HHMMSS (örn: 20261022_091500)
        (r"(\d{4})(\d{2})(\d{2})[-_T ](\d{2})(\d{2})(\d{2})", "ymd_hms"),
        # YYYY.MM.DD HH.MM.SS
        (r"(\d{4})\.(\d{2})\.(\d{2})[-_ ](\d{2})\.(\d{2})\.(\d{2})", "ymd_hms"),
        # DD-MM-YYYY veya DD.MM.YYYY HH:MM:SS (Türkiye yaygın formatı)
        (r"(\d{2})[-_.](\d{2})[-_.](\d{4})[-_T ](\d{2})[-_:](\d{2})[-_:](\d{2})", "dmy_hms"),
        # YYYY-MM-DD veya YYYY.MM.DD
        (r"(\d{4})[-_.](\d{2})[-_.](\d{2})", "ymd"),
        # DD-MM-YYYY veya DD.MM.YYYY (Türkiye yaygın formatı)
        (r"(\d{2})[-_.](\d{2})[-_.](\d{4})", "dmy"),
        # 8 haneli YYYYMMDD
        (r"(20\d{2})(\d{2})(\d{2})", "ymd"),
    ]

    for regex, mode in patterns:
        match = re.search(regex, file_name)
        if match:
            try:
                groups = match.groups()
                if mode == "ymd_hms" and len(groups) == 6:
                    y, m, d, H, M, S = groups
                    return datetime(int(y), int(m), int(d), int(H), int(M), int(S)), "filename"
                elif mode == "dmy_hms" and len(groups) == 6:
                    d, m, y, H, M, S = groups
                    return datetime(int(y), int(m), int(d), int(H), int(M), int(S)), "filename"
                elif mode == "ymd" and len(groups) == 3:
                    y, m, d = groups
                    return datetime(int(y), int(m), int(d), 0, 0, 0), "filename_date_only"
                elif mode == "dmy" and len(groups) == 3:
                    d, m, y = groups
                    return datetime(int(y), int(m), int(d), 0, 0, 0), "filename_date_only"
            except Exception as e:
                logger.debug(f"Dosya adı tarih ayrıştırma hatası ({file_name}): {e}")

    # 2. Öncelik: Dosya metadata (cv2 CAP_PROP_POS_MSEC veya dosya başlığı)
    try:
        cap = cv2.VideoCapture(file_path)
        if cap.isOpened():
            cap.release()
    except Exception as e:
        logger.debug(f"Metadata okunamadı: {e}")

    # 3. Öncelik: Dosya sistemi zamanı (st_mtime son değiştirilme / kameranın kayıt bitiş anıdır)
    try:
        stat = os.stat(file_path)
        timestamp = min(stat.st_mtime, getattr(stat, "st_ctime", stat.st_mtime))
        dt = datetime.fromtimestamp(timestamp)
        return dt, "filesystem"
    except Exception as e:
        logger.warning(f"Dosya sistemi zamanı alınamadı: {e}")
        return datetime.now(), "fallback_current_time"


class VideoReader:
    """
    Tek bir video dosyasını bellek dostu şekilde kare kare örnekleyen sınıf.
    Kareleri RAM'de biriktirmez; generator olarak sunar.
    """

    def __init__(self, file_path: str, sample_interval_sec: float = 1.0):
        self.file_path = file_path
        self.sample_interval_sec = max(0.1, sample_interval_sec)
        self.cap: Optional[cv2.VideoCapture] = None
        self.fps: float = 0.0
        self.total_frames: int = 0
        self.duration_sec: float = 0.0
        self.width: int = 0
        self.height: int = 0
        self._inspect_video()

    def _inspect_video(self):
        """Video özelliklerini (fps, süre, çözünürlük) açar ve inceler."""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Video dosyası bulunamadı: {self.file_path}")

        cap = cv2.VideoCapture(self.file_path)
        if not cap.isOpened():
            raise IOError(f"Video dosyası OpenCV tarafından açılamadı (bozuk veya desteklenmeyen format): {self.file_path}")

        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        if self.fps > 0 and self.total_frames > 0:
            self.duration_sec = self.total_frames / self.fps
        else:
            self.duration_sec = 0.0

        cap.release()

    def sample_frames(self) -> Generator[Tuple[int, float, Any], None, None]:
        """
        Kareleri örnekleme aralığına göre (varsayılan 1 saniyede 1 kare) tek tek üretir.
        Dönüş: (kare_indeksi, video_ici_saniye, bgr_kare)
        """
        cap = cv2.VideoCapture(self.file_path)
        if not cap.isOpened():
            raise IOError(f"Video akışı başlatılamadı: {self.file_path}")

        try:
            fps = self.fps if self.fps > 0 else 25.0
            frame_step = max(1, int(round(fps * self.sample_interval_sec)))
            current_frame_idx = 0

            while cap.isOpened():
                # Doğrudan istenen kareye atlama
                cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
                ret, frame = cap.read()

                if not ret or frame is None:
                    break

                timestamp_sec = current_frame_idx / fps
                yield (current_frame_idx, timestamp_sec, frame)

                current_frame_idx += frame_step
                if self.total_frames > 0 and current_frame_idx >= self.total_frames:
                    break
        finally:
            cap.release()


class VideoScanWorker(QThread):
    """
    Arka planda video taramalarını yürüten PySide6 iş parçacığı.
    Arayüzün kilitlenmesini önler; ilerleme sinyalleri fırlatır.
    """

    progress_signal = Signal(dict)
    video_started_signal = Signal(str, int, int)  # file_name, current_index, total_count
    frame_preview_signal = Signal(object, str, float)  # frame, video_name, timestamp_sec
    video_finished_signal = Signal(str, dict)
    all_completed_signal = Signal(dict)
    error_signal = Signal(str, str)

    def __init__(self, video_files: List[str], db, config: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.video_files = list(video_files)
        self.db = db
        self.config = config
        self._is_paused = False
        self._is_cancelled = False

        scanner_cfg = config.get("video_scanner", {})
        if scanner_cfg.get("high_frequency_mode", False):
            self.sample_interval_sec = scanner_cfg.get("high_frequency_interval_sec", 0.5)
        else:
            self.sample_interval_sec = scanner_cfg.get("sample_interval_sec", 1.0)

        # Modelleri yapılandırmadan yükle (bellekte tek sefer yüklenir)
        models_dir = self.config.get("paths", {}).get("models_dir", "models")
        yunet_path = self.config.get("paths", {}).get("yunet_model", os.path.join(models_dir, "face_detection_yunet_2023mar.onnx"))
        sface_path = self.config.get("paths", {}).get("sface_model", os.path.join(models_dir, "face_recognition_sface_2021dec.onnx"))
        det_score_th = self.config.get("detection", {}).get("score_threshold", 0.60)
        min_size = self.config.get("detection", {}).get("min_face_size_pixels", 30)
        blur_th = self.config.get("detection", {}).get("blur_threshold", 35.0)
        cosine_th = self.config.get("recognition", {}).get("cosine_threshold", 0.363)
        ambiguity_margin = self.config.get("recognition", {}).get("ambiguity_margin", 0.05)

        self.face_detector = FaceDetector(model_path=yunet_path, score_threshold=det_score_th)
        self.quality_assessor = FaceQualityAssessor(min_size=min_size, blur_threshold=blur_th)
        self.face_recognizer = FaceRecognizer(model_path=sface_path, cosine_threshold=cosine_th)
        self.face_matcher = FaceMatcher(
            recognizer=self.face_recognizer,
            db=self.db,
            cosine_threshold=cosine_th,
            ambiguity_margin=ambiguity_margin
        )
        unknown_dir = self.config.get("paths", {}).get("unknown_faces_dir", "unknown_faces")
        cluster_th = self.config.get("recognition", {}).get("cluster_threshold", 0.38)
        self.unknown_manager = UnknownManager(
            output_dir=unknown_dir,
            db=self.db,
            recognizer=self.face_recognizer,
            cluster_threshold=cluster_th
        )
        consec_gap = self.config.get("attendance", {}).get("consecutive_gap_sec", 2.0)
        late_th = self.config.get("attendance", {}).get("late_threshold", "09:00:00")
        self.face_tracker = FaceTracker(max_gap_sec=consec_gap)
        self.attendance_service = AttendanceService(db=self.db, late_threshold=late_th)

    def pause(self):
        """Taramayı duraklatır."""
        self._is_paused = True

    def resume(self):
        """Duraklatılan taramaya devam eder."""
        self._is_paused = False

    def cancel(self):
        """Taramayı tamamen iptal eder."""
        self._is_cancelled = True
        self._is_paused = False

    def is_paused(self) -> bool:
        return self._is_paused

    def is_cancelled(self) -> bool:
        return self._is_cancelled

    def run(self):
        """İş parçacığı ana çalışma döngüsü."""
        total_videos = len(self.video_files)
        processed_count = 0
        error_count = 0
        start_time = time.time()

        # Kayıtlı yüz önbelleğini tazele
        self.face_matcher.reload_known_faces()
        self.unknown_manager.reload_clusters()

        job_id = self.db.create_scan_job(
            folder_path=os.path.dirname(self.video_files[0]) if self.video_files else "",
            total_videos=total_videos
        )

        for idx, video_path in enumerate(self.video_files, start=1):
            if self._is_cancelled:
                self.db.update_scan_job(job_id, processed_count, error_count, status="Durduruldu")
                break

            # Duraklatma kontrolü
            while self._is_paused and not self._is_cancelled:
                time.sleep(0.2)

            if self._is_cancelled:
                break

            file_name = os.path.basename(video_path)
            self.video_started_signal.emit(file_name, idx, total_videos)

            try:
                # 1. Dosya hash'i ve önceden tamamlanma kontrolü
                file_hash = calculate_file_hash(video_path)
                if self.db.is_video_completed(file_hash):
                    logger.info(f"Video daha önce taranmış, atlanıyor: {file_name}")
                    processed_count += 1
                    rec = self.db.get_video_by_hash(file_hash) or {}
                    dur = rec.get("duration_sec", 0.0)
                    faces = rec.get("detected_faces_count", 0)
                    rec_ts = rec.get("record_timestamp", "")
                    self.video_finished_signal.emit(file_name, {
                        "video_path": video_path,
                        "processed_frames": rec.get("processed_frames", 0),
                        "detected_faces": faces,
                        "matched_faces": faces,
                        "ambiguous_faces": 0,
                        "unknown_faces": 0,
                        "duration_sec": dur,
                        "record_timestamp": rec_ts,
                        "already_completed": True
                    })
                    self._emit_progress(processed_count, total_videos, error_count, file_name, start_time)
                    continue

                # 2. Tarih ve video özelliklerini incele
                rec_dt, date_src = parse_video_datetime(video_path)
                reader = VideoReader(video_path, sample_interval_sec=self.sample_interval_sec)

                video_record = self.db.register_or_get_video(
                    file_path=video_path,
                    file_name=file_name,
                    file_hash=file_hash,
                    duration_sec=reader.duration_sec,
                    total_frames=reader.total_frames,
                    fps=reader.fps,
                    record_timestamp=rec_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    date_source=date_src
                )
                video_id = video_record["id"]
                self.db.update_video_status(video_id, "İşleniyor")

                # 3. Kareleri örnekle ve işle
                processed_frames_in_video = 0
                detected_faces_in_video = 0
                matched_faces_in_video = 0
                ambiguous_faces_in_video = 0
                unknown_faces_in_video = 0

                for frame_idx, timestamp_sec, frame in reader.sample_frames():
                    if self._is_cancelled:
                        self.db.update_video_status(video_id, "İptal edildi")
                        break

                    while self._is_paused and not self._is_cancelled:
                        time.sleep(0.2)

                    processed_frames_in_video += 1

                    # Yüz Tespiti (YuNet)
                    faces = self.face_detector.detect(frame)
                    face_count = len(faces)
                    detected_faces_in_video += face_count

                    # Yüz Tanıma ve Eşleştirme (SFace + FaceMatcher)
                    for f in faces:
                        bbox = f["bbox"]
                        score = f["score"]
                        crop = self.face_detector.crop_face(frame, bbox)
                        quality = self.quality_assessor.assess(crop, bbox, f.get("landmarks"))

                        # Tanıma motorunu çalıştır
                        rec = self.face_matcher.identify_face(frame, f["raw_face"], quality)
                        f["recognition"] = rec

                        st_id = rec.get("student_id")
                        match_sc = rec.get("match_score", 0.0)
                        status = rec.get("status", "Otomatik")

                        if rec.get("matched", False):
                            matched_faces_in_video += 1
                        elif status == "Belirsiz Eşleşme":
                            ambiguous_faces_in_video += 1
                        elif status == "Tanınmadı":
                            unknown_faces_in_video += 1

                        unknown_id = None
                        if status in ("Tanınmadı", "Belirsiz Eşleşme") and quality.get("is_acceptable", True):
                            unknown_crop = self.face_detector.crop_face(frame, bbox, margin_ratio=0.15)
                            unknown_id = self.unknown_manager.process_unknown_face(
                                face_crop=unknown_crop,
                                feature=rec.get("feature"),
                                video_id=video_id,
                                timestamp_sec=timestamp_sec,
                                quality_score=quality["quality_score"]
                            )

                        # Yüz Takipçi ile ardışık kare birleştirme ve yoklama kaydı
                        is_consec_merged = 0
                        if st_id is not None:
                            is_consec_bool, _ = self.face_tracker.update(
                                person_id=st_id,
                                is_student=True,
                                timestamp_sec=timestamp_sec,
                                frame_idx=frame_idx,
                                score=match_sc
                            )
                            is_consec_merged = 1 if is_consec_bool else 0

                            # Gerçek zamanlı günlük yoklama kaydı
                            try:
                                if rec_dt:
                                    exact_dt = rec_dt + timedelta(seconds=timestamp_sec)
                                    d_str = exact_dt.strftime("%Y-%m-%d")
                                    t_str = exact_dt.strftime("%H:%M:%S")
                                else:
                                    d_str = datetime.now().strftime("%Y-%m-%d")
                                    mins, secs = divmod(int(timestamp_sec), 60)
                                    hours, mins = divmod(mins, 60)
                                    t_str = f"{hours:02d}:{mins:02d}:{secs:02d}"

                                self.attendance_service.record_sighting(
                                    student_id=st_id,
                                    date_str=d_str,
                                    time_str=t_str,
                                    video_id=video_id,
                                    match_score=match_sc
                                )
                            except Exception as att_err:
                                logger.debug(f"Yoklama kayıt hatası: {att_err}")

                        elif unknown_id is not None:
                            is_consec_bool, _ = self.face_tracker.update(
                                person_id=unknown_id,
                                is_student=False,
                                timestamp_sec=timestamp_sec,
                                frame_idx=frame_idx,
                                score=score
                            )
                            is_consec_merged = 1 if is_consec_bool else 0

                        # Tespit kaydını SQLite'a yaz
                        self.db.save_detection(
                            video_id=video_id,
                            timestamp_sec=timestamp_sec,
                            frame_idx=frame_idx,
                            bbox=bbox,
                            confidence=score,
                            quality_score=quality["quality_score"],
                            student_id=st_id,
                            unknown_id=unknown_id,
                            match_score=match_sc,
                            review_status=status,
                            is_consecutive_merged=is_consec_merged
                        )

                    # Canlı Kare Önizleme (Yüz ve öğrenci adı çizili olarak UI'a gönder)
                    if processed_frames_in_video % 3 == 0 or face_count > 0:
                        preview_img = self.face_detector.draw_detections(frame, faces) if face_count > 0 else frame
                        self.frame_preview_signal.emit(preview_img, file_name, timestamp_sec)

                if not self._is_cancelled:
                    self.face_tracker.finish_video()
                    self.db.update_video_status(
                        video_id=video_id,
                        status="Tamamlandı",
                        processed_frames=processed_frames_in_video,
                        detected_faces=detected_faces_in_video
                    )
                    processed_count += 1
                    self.video_finished_signal.emit(file_name, {
                        "video_path": video_path,
                        "processed_frames": processed_frames_in_video,
                        "detected_faces": detected_faces_in_video,
                        "matched_faces": matched_faces_in_video,
                        "ambiguous_faces": ambiguous_faces_in_video,
                        "unknown_faces": unknown_faces_in_video,
                        "duration_sec": reader.duration_sec,
                        "record_timestamp": rec_dt.strftime("%Y-%m-%d %H:%M:%S") if rec_dt else "",
                        "already_completed": False
                    })

            except Exception as e:
                error_count += 1
                logger.error(f"Video işleme hatası ({file_name}): {e}", exc_info=True)
                self.error_signal.emit(file_name, str(e))
                try:
                    # Hatalı video için veritabanına hata kaydı düş
                    broken_hash = f"err_{idx}_{int(time.time())}"
                    rec = self.db.register_or_get_video(
                        file_path=video_path,
                        file_name=file_name,
                        file_hash=broken_hash
                    )
                    self.db.update_video_status(rec["id"], "Hata oluştu", error_message=str(e))
                except Exception as db_err:
                    logger.error(f"Hata veritabanına kaydedilemedi: {db_err}")

            self._emit_progress(processed_count, total_videos, error_count, file_name, start_time)

        final_status = "Tamamlandı" if not self._is_cancelled else "Durduruldu"
        self.db.update_scan_job(job_id, processed_count, error_count, status=final_status)
        self.all_completed_signal.emit({
            "total_videos": total_videos,
            "processed_videos": processed_count,
            "error_videos": error_count,
            "elapsed_sec": time.time() - start_time
        })

    def _emit_progress(self, processed: int, total: int, errors: int, current_name: str, start_time: float):
        elapsed = time.time() - start_time
        pct = int((processed / total) * 100) if total > 0 else 0
        self.progress_signal.emit({
            "percentage": pct,
            "processed_count": processed,
            "total_count": total,
            "error_count": errors,
            "current_video": current_name,
            "elapsed_sec": elapsed
        })
