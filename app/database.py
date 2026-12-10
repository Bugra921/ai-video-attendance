"""
Veritabanı Katmanı (app/database.py)
SQLite üzerinde yoklama, öğrenci, video ve yüz tespit verilerini yönetir.
"""

import sqlite3
import os
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

STATUS_PENDING = "Bekliyor"
STATUS_PROCESSING = "İşleniyor"
STATUS_COMPLETED = "Tamamlandı"
STATUS_ERROR = "Hata oluştu"
STATUS_CANCELLED = "İptal edildi"

VALID_VIDEO_STATUSES = {
    STATUS_PENDING,
    STATUS_PROCESSING,
    STATUS_COMPLETED,
    STATUS_ERROR,
    STATUS_CANCELLED,
}


class Database:
    """Yoklama sistemi için SQLite veritabanı yöneticisi."""

    def __init__(self, db_path: str = "data/yoklama.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        """Yeni bir veritabanı bağlantısı açar ve WAL modunu aktif eder."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def init_db(self):
        """Tüm gerekli tabloları ve indeksleri oluşturur."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Students tablosu
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_no TEXT UNIQUE,
                full_name TEXT NOT NULL,
                class_name TEXT DEFAULT '',
                notes TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)

            # 2. Face Encodings tablosu (Öğrenci referans yüz vektörleri)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS face_encodings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                photo_path TEXT NOT NULL,
                encoding BLOB NOT NULL,
                quality_score REAL DEFAULT 1.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );
            """)

            # 3. Videos tablosu
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                file_path TEXT NOT NULL UNIQUE,
                file_hash TEXT UNIQUE,
                duration_sec REAL DEFAULT 0.0,
                total_frames INTEGER DEFAULT 0,
                fps REAL DEFAULT 0.0,
                record_timestamp TIMESTAMP,
                date_source TEXT DEFAULT 'unknown',
                scan_status TEXT DEFAULT 'Bekliyor',
                error_message TEXT,
                processed_frames INTEGER DEFAULT 0,
                detected_faces_count INTEGER DEFAULT 0,
                last_scanned_at TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)

            # 4. Unknown People tablosu (Tanınmayan kişiler)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS unknown_people (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                temp_name TEXT NOT NULL,
                face_image_path TEXT NOT NULL,
                first_seen_video_id INTEGER,
                first_seen_timestamp TIMESTAMP,
                encoding BLOB,
                review_status TEXT DEFAULT 'Bekliyor',
                assigned_student_id INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (first_seen_video_id) REFERENCES videos(id) ON DELETE SET NULL,
                FOREIGN KEY (assigned_student_id) REFERENCES students(id) ON DELETE SET NULL
            );
            """)

            # 5. Detections tablosu (Kare bazlı veya birleştirilmiş tespitler)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id INTEGER NOT NULL,
                timestamp_sec REAL NOT NULL,
                frame_idx INTEGER NOT NULL,
                bbox_x INTEGER NOT NULL,
                bbox_y INTEGER NOT NULL,
                bbox_w INTEGER NOT NULL,
                bbox_h INTEGER NOT NULL,
                confidence REAL NOT NULL,
                quality_score REAL DEFAULT 1.0,
                student_id INTEGER,
                unknown_id INTEGER,
                match_score REAL DEFAULT 0.0,
                is_consecutive_merged INTEGER DEFAULT 0,
                review_status TEXT DEFAULT 'Otomatik',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE SET NULL,
                FOREIGN KEY (unknown_id) REFERENCES unknown_people(id) ON DELETE SET NULL
            );
            """)

            # 6. Attendance tablosu (Günlük öğrenci yoklama kaydı)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                date TEXT NOT NULL, -- YYYY-MM-DD
                first_seen_time TEXT NOT NULL, -- HH:MM:SS
                last_seen_time TEXT NOT NULL, -- HH:MM:SS
                first_video_id INTEGER,
                total_sightings INTEGER DEFAULT 1,
                average_match_score REAL DEFAULT 0.0,
                review_status TEXT DEFAULT 'Otomatik',
                notes TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                FOREIGN KEY (first_video_id) REFERENCES videos(id) ON DELETE SET NULL,
                UNIQUE (student_id, date)
            );
            """)

            # 7. Scan Jobs tablosu (Tarama oturumları)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS scan_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                folder_path TEXT NOT NULL,
                total_videos INTEGER DEFAULT 0,
                processed_videos INTEGER DEFAULT 0,
                error_videos INTEGER DEFAULT 0,
                status TEXT DEFAULT 'Başlatıldı',
                started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                finished_at TIMESTAMP
            );
            """)

            # İndeksler (Sorgu performansı için)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_videos_hash ON videos(file_hash);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_videos_status ON videos(scan_status);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_detections_video ON detections(video_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_detections_student ON detections(student_id);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_attendance_student_date ON attendance(student_id, date);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_face_encodings_student ON face_encodings(student_id);")

            conn.commit()
            logger.info("SQLite veritabanı şeması başarıyla doğrulandı/oluşturuldu.")

    # ------------------ VİDEO YÖNETİMİ ------------------

    def register_or_get_video(
        self,
        file_path: str,
        file_name: str,
        file_hash: str,
        duration_sec: float = 0.0,
        total_frames: int = 0,
        fps: float = 0.0,
        record_timestamp: Optional[str] = None,
        date_source: str = "unknown"
    ) -> Dict[str, Any]:
        """Videoyu kaydeder veya varsa mevcut kaydını döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM videos WHERE file_hash = ? OR file_path = ?", (file_hash, file_path))
            row = cursor.fetchone()
            if row:
                return dict(row)

            cursor.execute("""
                INSERT INTO videos (
                    file_name, file_path, file_hash, duration_sec, total_frames,
                    fps, record_timestamp, date_source, scan_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                file_name, file_path, file_hash, duration_sec, total_frames,
                fps, record_timestamp, date_source, STATUS_PENDING
            ))
            conn.commit()
            new_id = cursor.lastrowid
            cursor.execute("SELECT * FROM videos WHERE id = ?", (new_id,))
            return dict(cursor.fetchone())

    def update_video_status(
        self,
        video_id: int,
        status: str,
        processed_frames: Optional[int] = None,
        detected_faces: Optional[int] = None,
        error_message: Optional[str] = None
    ):
        """Video tarama durumunu günceller."""
        if status not in VALID_VIDEO_STATUSES:
            raise ValueError(f"Geçersiz video durumu: {status}")

        with self.get_connection() as conn:
            cursor = conn.cursor()
            updates = ["scan_status = ?", "last_scanned_at = CURRENT_TIMESTAMP"]
            params: List[Any] = [status]

            if processed_frames is not None:
                updates.append("processed_frames = ?")
                params.append(processed_frames)
            if detected_faces is not None:
                updates.append("detected_faces_count = ?")
                params.append(detected_faces)
            if error_message is not None:
                updates.append("error_message = ?")
                params.append(error_message)

            params.append(video_id)
            query = f"UPDATE videos SET {', '.join(updates)} WHERE id = ?"
            cursor.execute(query, params)
            conn.commit()

    def is_video_completed(self, file_hash: str) -> bool:
        """Hash değerine göre videonun daha önce tamamlanıp tamamlanmadığını kontrol eder."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT scan_status FROM videos WHERE file_hash = ?", (file_hash,))
            row = cursor.fetchone()
            if row and row["scan_status"] == STATUS_COMPLETED:
                return True
            return False

    def get_video_by_path(self, file_path: str) -> Optional[Dict[str, Any]]:
        """Dosya yoluna göre video kaydını döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM videos WHERE file_path = ?", (file_path,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_video_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """Dosya hash değerine göre video kaydını döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM videos WHERE file_hash = ?", (file_hash,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def list_videos(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Tüm videoları veya belirli durumdaki videoları listeler."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if status:
                cursor.execute("SELECT * FROM videos WHERE scan_status = ? ORDER BY id DESC", (status,))
            else:
                cursor.execute("SELECT * FROM videos ORDER BY id DESC")
            return [dict(row) for row in cursor.fetchall()]

    # ------------------ ÖĞRENCİ YÖNETİMİ ------------------

    def add_student(self, full_name: str, student_no: Optional[str] = None, class_name: str = "", notes: str = "") -> int:
        """Yeni öğrenci ekler veya mevcut öğrencinin id'sini döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if student_no:
                cursor.execute("SELECT id FROM students WHERE student_no = ?", (student_no,))
                row = cursor.fetchone()
                if row:
                    return row["id"]

            cursor.execute("SELECT id FROM students WHERE full_name = ?", (full_name,))
            row = cursor.fetchone()
            if row:
                return row["id"]

            cursor.execute("""
                INSERT INTO students (full_name, student_no, class_name, notes)
                VALUES (?, ?, ?, ?)
            """, (full_name, student_no, class_name, notes))
            conn.commit()
            return cursor.lastrowid

    def get_student(self, student_id: int) -> Optional[Dict[str, Any]]:
        """ID'ye göre öğrenci bilgilerini döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM students WHERE id = ?", (student_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_student_by_name(self, full_name: str) -> Optional[Dict[str, Any]]:
        """İsme göre öğrenci bilgilerini döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM students WHERE full_name = ?", (full_name,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def delete_student(self, student_id: int) -> bool:
        """Öğrenciyi ve ilişkili yüz vektörlerini siler."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM students WHERE id = ?", (student_id,))
            conn.commit()
            return cursor.rowcount > 0

    def list_students(self) -> List[Dict[str, Any]]:
        """Öğrencileri ve kayıtlı yüz kodlama sayılarını listeler."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT s.*, COUNT(f.id) as encoding_count
                FROM students s
                LEFT JOIN face_encodings f ON s.id = f.student_id
                GROUP BY s.id
                ORDER BY s.full_name ASC
            """)
            return [dict(row) for row in cursor.fetchall()]

    # ------------------ YÜZ VEKTÖRLERİ (FACE ENCODINGS) ------------------

    def save_face_encoding(
        self,
        student_id: int,
        photo_path: str,
        encoding: np.ndarray,
        quality_score: float = 1.0
    ) -> int:
        """Öğrenciye ait 128D yüz öznitelik vektörünü BLOB olarak kaydeder."""
        # 128D float32 array olarak serileştir
        enc_bytes = encoding.astype(np.float32).tobytes()
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO face_encodings (student_id, photo_path, encoding, quality_score)
                VALUES (?, ?, ?, ?)
            """, (student_id, photo_path, sqlite3.Binary(enc_bytes), float(quality_score)))
            cursor.execute("""
                UPDATE students SET updated_at = CURRENT_TIMESTAMP WHERE id = ?
            """, (student_id,))
            conn.commit()
            return cursor.lastrowid

    def get_student_encodings(self, student_id: int) -> List[Dict[str, Any]]:
        """Belirtilen öğrencinin tüm yüz vektörlerini döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, student_id, photo_path, encoding, quality_score, created_at
                FROM face_encodings
                WHERE student_id = ?
            """, (student_id,))
            rows = cursor.fetchall()

            results = []
            for row in rows:
                r_dict = dict(row)
                r_dict["encoding"] = np.frombuffer(r_dict["encoding"], dtype=np.float32).reshape(1, -1)
                results.append(r_dict)
            return results

    def get_all_student_encodings(self) -> List[Dict[str, Any]]:
        """Tüm kayıtlı öğrencilerin yüz vektörlerini ve öğrenci bilgilerini döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT f.id, f.student_id, f.photo_path, f.encoding, f.quality_score,
                       s.full_name, s.student_no, s.class_name
                FROM face_encodings f
                JOIN students s ON f.student_id = s.id
                ORDER BY s.id ASC
            """)
            rows = cursor.fetchall()

            results = []
            for row in rows:
                r_dict = dict(row)
                r_dict["encoding"] = np.frombuffer(r_dict["encoding"], dtype=np.float32).reshape(1, -1)
                results.append(r_dict)
            return results

    def delete_student_encodings(self, student_id: int):
        """Bir öğrencinin tüm yüz vektörlerini siler (yeniden indeksleme için)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM face_encodings WHERE student_id = ?", (student_id,))
            conn.commit()

    # ------------------ TESPİTLER (DETECTIONS) ------------------

    def save_detection(
        self,
        video_id: int,
        timestamp_sec: float,
        frame_idx: int,
        bbox: Tuple[int, int, int, int],
        confidence: float,
        quality_score: float = 1.0,
        student_id: Optional[int] = None,
        unknown_id: Optional[int] = None,
        match_score: float = 0.0,
        review_status: str = "Otomatik",
        is_consecutive_merged: int = 0
    ) -> int:
        """Kare veya zaman aralığında tespit edilen yüz kaydını yazar."""
        bx, by, bw, bh = bbox
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO detections (
                    video_id, timestamp_sec, frame_idx,
                    bbox_x, bbox_y, bbox_w, bbox_h,
                    confidence, quality_score, student_id, unknown_id,
                    match_score, review_status, is_consecutive_merged
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                video_id, timestamp_sec, frame_idx,
                bx, by, bw, bh,
                float(confidence), float(quality_score), student_id, unknown_id,
                float(match_score), review_status, int(is_consecutive_merged)
            ))
            conn.commit()
            return cursor.lastrowid

    def list_detections(self, video_id: Optional[int] = None, limit: int = 100) -> List[Dict[str, Any]]:
        """Tespit kayıtlarını listeler."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if video_id is not None:
                cursor.execute("""
                    SELECT d.*, s.full_name as student_name
                    FROM detections d
                    LEFT JOIN students s ON d.student_id = s.id
                    WHERE d.video_id = ?
                    ORDER BY d.timestamp_sec ASC
                    LIMIT ?
                """, (video_id, limit))
            else:
                cursor.execute("""
                    SELECT d.*, s.full_name as student_name
                    FROM detections d
                    LEFT JOIN students s ON d.student_id = s.id
                    ORDER BY d.id DESC
                    LIMIT ?
                """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    # ------------------ TARAMA OTURUMLARI (SCAN JOBS) ------------------

    def create_scan_job(self, folder_path: str, total_videos: int) -> int:
        """Yeni bir tarama oturumu başlatır."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO scan_jobs (folder_path, total_videos, status)
                VALUES (?, ?, 'Devam Ediyor')
            """, (folder_path, total_videos))
            conn.commit()
            return cursor.lastrowid

    def update_scan_job(self, job_id: int, processed: int, errors: int, status: str = "Devam Ediyor"):
        """Tarama oturumunun ilerlemesini günceller."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE scan_jobs
                SET processed_videos = ?, error_videos = ?, status = ?,
                    finished_at = CASE WHEN ? IN ('Tamamlandı', 'Durduruldu') THEN CURRENT_TIMESTAMP ELSE finished_at END
                WHERE id = ?
            """, (processed, errors, status, status, job_id))
            conn.commit()

    # ------------------ TANINMAYAN KİŞİLER (UNKNOWN PEOPLE) ------------------

    def save_unknown_person(
        self,
        temp_name: str,
        face_image_path: str,
        first_seen_video_id: Optional[int],
        first_seen_timestamp: Optional[str],
        encoding: Optional[np.ndarray],
        review_status: str = "Bekliyor"
    ) -> int:
        """Yeni bir bilinmeyen kişi kümesi kaydeder."""
        enc_blob = encoding.astype(np.float32).tobytes() if encoding is not None else None
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO unknown_people (
                    temp_name, face_image_path, first_seen_video_id,
                    first_seen_timestamp, encoding, review_status
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                temp_name, face_image_path, first_seen_video_id,
                first_seen_timestamp, enc_blob, review_status
            ))
            conn.commit()
            return cursor.lastrowid

    def get_unknown_person(self, unknown_id: int) -> Optional[Dict[str, Any]]:
        """Belirtilen ID'ye sahip bilinmeyen kişi kaydını döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT u.*, v.file_name as video_name, s.full_name as assigned_student_name,
                       (SELECT COUNT(*) FROM detections d WHERE d.unknown_id = u.id) as sighting_count
                FROM unknown_people u
                LEFT JOIN videos v ON u.first_seen_video_id = v.id
                LEFT JOIN students s ON u.assigned_student_id = s.id
                WHERE u.id = ?
            """, (unknown_id,))
            row = cursor.fetchone()
            if not row:
                return None
            data = dict(row)
            if data.get("encoding"):
                data["encoding"] = np.frombuffer(data["encoding"], dtype=np.float32)
            return data

    def list_unknown_people(self, review_status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Bilinmeyen kişileri filtreye göre listeler."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            query = """
                SELECT u.id, u.temp_name, u.face_image_path, u.first_seen_video_id,
                       u.first_seen_timestamp, u.review_status, u.assigned_student_id, u.created_at,
                       v.file_name as video_name, s.full_name as assigned_student_name,
                       (SELECT COUNT(*) FROM detections d WHERE d.unknown_id = u.id) as sighting_count
                FROM unknown_people u
                LEFT JOIN videos v ON u.first_seen_video_id = v.id
                LEFT JOIN students s ON u.assigned_student_id = s.id
            """
            params = []
            if review_status and review_status != "Tümü":
                query += " WHERE u.review_status = ?"
                params.append(review_status)

            query += " ORDER BY u.id DESC"
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def get_all_unknown_encodings(self, only_pending: bool = False) -> List[Dict[str, Any]]:
        """Bellek içi kümeleme için tüm bilinmeyen kişilerin vektörlerini döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if only_pending:
                cursor.execute("""
                    SELECT id, temp_name, face_image_path, review_status, encoding
                    FROM unknown_people
                    WHERE encoding IS NOT NULL AND review_status = 'Bekliyor'
                """)
            else:
                cursor.execute("""
                    SELECT id, temp_name, face_image_path, review_status, encoding
                    FROM unknown_people
                    WHERE encoding IS NOT NULL
                """)
            results = []
            for row in cursor.fetchall():
                results.append({
                    "id": row["id"],
                    "temp_name": row["temp_name"],
                    "face_image_path": row["face_image_path"],
                    "review_status": row["review_status"],
                    "encoding": np.frombuffer(row["encoding"], dtype=np.float32)
                })
            return results

    def update_unknown_status(
        self,
        unknown_id: int,
        review_status: str,
        assigned_student_id: Optional[int] = None
    ):
        """Bilinmeyen kişinin inceleme durumunu günceller."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE unknown_people
                SET review_status = ?, assigned_student_id = ?
                WHERE id = ?
            """, (review_status, assigned_student_id, unknown_id))
            conn.commit()

    def assign_unknown_to_student(
        self,
        unknown_id: int,
        student_id: int,
        add_to_encodings: bool = True
    ) -> bool:
        """
        Bilinmeyen kişiyi mevcut bir öğrenciye atar.
        İlgili detections kayıtlarını günceller ve opsiyonel olarak yüz vektörünü öğrenciye ekler.
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            # 1. Bilinmeyen kişi kaydını güncelle
            cursor.execute("""
                UPDATE unknown_people
                SET review_status = 'Onaylandı', assigned_student_id = ?
                WHERE id = ?
            """, (student_id, unknown_id))

            # 2. Bu kişiye ait tüm tespitleri öğrenciye ata
            cursor.execute("""
                UPDATE detections
                SET student_id = ?, review_status = 'Eşleşti'
                WHERE unknown_id = ?
            """, (student_id, unknown_id))

            # 3. Yüz vektörünü öğrencinin tanıma havuzuna ekle
            if add_to_encodings:
                cursor.execute("SELECT face_image_path, encoding FROM unknown_people WHERE id = ?", (unknown_id,))
                row = cursor.fetchone()
                if row and row["encoding"]:
                    cursor.execute("""
                        INSERT INTO face_encodings (student_id, photo_path, encoding, quality_score)
                        VALUES (?, ?, ?, 0.90)
                    """, (student_id, row["face_image_path"] or "unknown_assigned", row["encoding"]))

            conn.commit()
            return True

    def mark_unknown_as_visitor(self, unknown_id: int):
        """Bilinmeyen kişiyi ziyaretçi olarak onaylar."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE unknown_people SET review_status = 'Ziyaretçi' WHERE id = ?", (unknown_id,))
            cursor.execute("UPDATE detections SET review_status = 'Ziyaretçi' WHERE unknown_id = ?", (unknown_id,))
            conn.commit()

    def mark_unknown_as_ignored(self, unknown_id: int):
        """Bilinmeyen kişiyi yoksayıldı / yanlış tespit olarak işaretler."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE unknown_people SET review_status = 'Yoksayıldı' WHERE id = ?", (unknown_id,))
            cursor.execute("UPDATE detections SET review_status = 'Yoksayıldı' WHERE unknown_id = ?", (unknown_id,))
            conn.commit()

    # ------------------ SINIFLAR VE YOKLAMA (ATTENDANCE) ------------------

    def list_classes(self) -> List[str]:
        """Kayıtlı öğrencilerin ait olduğu tüm sınıfları tekil olarak listeler."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT DISTINCT class_name
                FROM students
                WHERE class_name IS NOT NULL AND TRIM(class_name) != ''
                ORDER BY class_name ASC
            """)
            return [row["class_name"] for row in cursor.fetchall()]

    def save_or_update_attendance(
        self,
        student_id: int,
        date_str: str,
        first_seen_time: str,
        last_seen_time: str,
        total_sightings: int = 1,
        average_match_score: float = 0.0,
        review_status: str = "Geldi",
        notes: str = "",
        first_video_id: Optional[int] = None
    ) -> int:
        """Günlük yoklama kaydını ekler veya günceller (student_id + date benzersizdir)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, review_status, notes FROM attendance WHERE student_id = ? AND date = ?",
                (student_id, date_str)
            )
            row = cursor.fetchone()

            if row:
                att_id = row["id"]
                # Eğer öğretmen daha önce manuel not girmiş veya İzinli yapmışsa durumu ezme
                current_status = row["review_status"]
                final_status = review_status
                if current_status in ("İzinli", "Manuel") and review_status not in ("İzinli", "Manuel"):
                    final_status = current_status

                current_notes = row["notes"] or ""
                final_notes = notes if notes else current_notes

                cursor.execute("""
                    UPDATE attendance
                    SET first_seen_time = ?,
                        last_seen_time = ?,
                        total_sightings = ?,
                        average_match_score = ?,
                        review_status = ?,
                        notes = ?,
                        first_video_id = COALESCE(?, first_video_id),
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (
                    first_seen_time, last_seen_time, total_sightings,
                    float(average_match_score), final_status, final_notes,
                    first_video_id, att_id
                ))
                conn.commit()
                return att_id
            else:
                cursor.execute("""
                    INSERT INTO attendance (
                        student_id, date, first_seen_time, last_seen_time,
                        first_video_id, total_sightings, average_match_score,
                        review_status, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    student_id, date_str, first_seen_time, last_seen_time,
                    first_video_id, total_sightings, float(average_match_score),
                    review_status, notes
                ))
                conn.commit()
                return cursor.lastrowid

    def get_attendance_record(self, student_id: int, date_str: str) -> Optional[Dict[str, Any]]:
        """Öğrencinin belirli bir gündeki yoklama kaydını döner."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT a.*, s.student_no, s.full_name, s.class_name
                FROM attendance a
                JOIN students s ON a.student_id = s.id
                WHERE a.student_id = ? AND a.date = ?
            """, (student_id, date_str))
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_attendance_status(
        self,
        student_id: int,
        date_str: str,
        review_status: str,
        notes: Optional[str] = None
    ) -> bool:
        """Öğretmenin manuel olarak öğrenci yoklama durumunu değiştirmesini sağlar."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id FROM attendance WHERE student_id = ? AND date = ?",
                (student_id, date_str)
            )
            row = cursor.fetchone()
            if row:
                if notes is not None:
                    cursor.execute("""
                        UPDATE attendance
                        SET review_status = ?, notes = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                    """, (review_status, notes, row["id"]))
                else:
                    cursor.execute("""
                        UPDATE attendance
                        SET review_status = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                    """, (review_status, row["id"]))
                conn.commit()
                return True
            else:
                # Henüz yoklama kaydı yoksa oluştur
                cursor.execute("""
                    INSERT INTO attendance (
                        student_id, date, first_seen_time, last_seen_time,
                        total_sightings, average_match_score, review_status, notes
                    ) VALUES (?, ?, '--:--:--', '--:--:--', 0, 0.0, ?, ?)
                """, (student_id, date_str, review_status, notes or ""))
                conn.commit()
                return True

    def list_attendance(
        self,
        date_str: Optional[str] = None,
        class_name: Optional[str] = None,
        status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Yoklama kayıtlarını filtreli şekilde listeler."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            query = """
                SELECT a.*, s.student_no, s.full_name, s.class_name
                FROM attendance a
                JOIN students s ON a.student_id = s.id
                WHERE 1=1
            """
            params: List[Any] = []

            if date_str:
                query += " AND a.date = ?"
                params.append(date_str)
            if class_name and class_name != "Tüm Sınıflar":
                query += " AND s.class_name = ?"
                params.append(class_name)
            if status and status != "Tümü":
                query += " AND a.review_status = ?"
                params.append(status)

            query += " ORDER BY s.class_name ASC, s.student_no ASC, s.full_name ASC"
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]

    def list_attendance_range(
        self,
        start_date: str,
        end_date: str,
        class_name: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Tarih aralığındaki yoklama kayıtlarını listeler (Raporlar için)."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            query = """
                SELECT a.*, s.student_no, s.full_name, s.class_name
                FROM attendance a
                JOIN students s ON a.student_id = s.id
                WHERE a.date >= ? AND a.date <= ?
            """
            params: List[Any] = [start_date, end_date]

            if class_name and class_name != "Tüm Sınıflar":
                query += " AND s.class_name = ?"
                params.append(class_name)

            query += " ORDER BY a.date ASC, s.class_name ASC, s.student_no ASC, s.full_name ASC"
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
