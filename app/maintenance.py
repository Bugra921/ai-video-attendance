"""
Bakım ve KVKK Veri Saklama Yönetimi Modülü (app/maintenance.py)
Belirlenen saklama süresi (data_retention_days) dolan biyometrik tespit kayıtlarının
ve artık bilinmeyen yüz fotoğraflarının güvenli şekilde silinmesini,
veritabanı bütünlük kontrolünü ve disk optimizasyonunu (VACUUM) yürütür.
"""

import os
import sqlite3
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class MaintenanceManager:
    """Veri saklama süresi (retention) ve veritabanı bakım işlemlerini yöneten sınıf."""

    def __init__(self, db, config: Dict[str, Any]):
        self.db = db
        self.config = config
        self.retention_days = int(self.config.get("security", {}).get("data_retention_days", 180))
        self.unknown_dir = self.config.get("paths", {}).get("unknown_faces_dir", "unknown_faces")

    def run_retention_cleanup(self, days: Optional[int] = None) -> Dict[str, Any]:
        """
        Belirtilen günden (varsayılan: config'deki gün) eski tespit kayıtlarını ve
        onaylanmamış/artık olan bilinmeyen yüz fotoğraflarını siler.
        """
        limit_days = days if days is not None else self.retention_days
        cutoff_date = (datetime.now() - timedelta(days=limit_days)).strftime("%Y-%m-%d %H:%M:%S")

        deleted_detections = 0
        deleted_unknowns = 0
        deleted_face_files = 0

        with self.db.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Eski tespitleri (detections) sil
            cursor.execute("""
                DELETE FROM detections
                WHERE created_at < ?
            """, (cutoff_date,))
            deleted_detections = cursor.rowcount

            # 2. Eski ve onaylanmamış bilinmeyen kişileri bul ve fotoğraflarını sil
            cursor.execute("""
                SELECT id, face_image_path
                FROM unknown_people
                WHERE created_at < ? AND review_status != 'Onaylandı'
            """, (cutoff_date,))
            old_unknowns = cursor.fetchall()

            for u in old_unknowns:
                img_path = u["face_image_path"]
                if img_path and os.path.exists(img_path):
                    try:
                        os.remove(img_path)
                        deleted_face_files += 1
                    except Exception as err:
                        logger.warning(f"Bilinmeyen yüz fotoğrafı silinemedi ({img_path}): {err}")

            cursor.execute("""
                DELETE FROM unknown_people
                WHERE created_at < ? AND review_status != 'Onaylandı'
            """, (cutoff_date,))
            deleted_unknowns = cursor.rowcount

            conn.commit()

        # 3. Veritabanını optimize et (VACUUM)
        db_size_before = self.get_database_size()
        self.optimize_database()
        db_size_after = self.get_database_size()

        result = {
            "retention_days": limit_days,
            "cutoff_date": cutoff_date,
            "deleted_detections": deleted_detections,
            "deleted_unknowns": deleted_unknowns,
            "deleted_face_files": deleted_face_files,
            "db_size_before_bytes": db_size_before,
            "db_size_after_bytes": db_size_after,
            "space_saved_bytes": max(0, db_size_before - db_size_after)
        }
        logger.info(f"KVKK Bakım Temizliği tamamlandı: {result}")
        return result

    def clean_orphaned_face_images(self) -> int:
        """
        unknown_faces/ dizininde olup veritabanında kaydı bulunmayan
        artık resim dosyalarını temizler.
        """
        if not os.path.exists(self.unknown_dir):
            return 0

        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT face_image_path FROM unknown_people WHERE face_image_path IS NOT NULL")
            registered_paths = {os.path.abspath(row["face_image_path"]) for row in cursor.fetchall()}

        removed_count = 0
        for fname in os.listdir(self.unknown_dir):
            fpath = os.path.abspath(os.path.join(self.unknown_dir, fname))
            if os.path.isfile(fpath) and fpath not in registered_paths:
                try:
                    os.remove(fpath)
                    removed_count += 1
                except Exception as e:
                    logger.warning(f"Artık dosya silinemedi ({fpath}): {e}")

        logger.info(f"Artık bilinmeyen yüz dosyası temizlendi: {removed_count} adet")
        return removed_count

    def check_integrity(self) -> Dict[str, Any]:
        """SQLite veritabanı bütünlük kontrolü (PRAGMA integrity_check) yapar."""
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA integrity_check;")
            rows = cursor.fetchall()
            messages = [list(row)[0] for row in rows]
            is_ok = len(messages) == 1 and messages[0] == "ok"
            return {
                "is_ok": is_ok,
                "messages": messages
            }

    def optimize_database(self):
        """Veritabanını sıkıştırıp sayfaları yeniden düzenler (VACUUM)."""
        try:
            with self.db.get_connection() as conn:
                conn.execute("VACUUM;")
        except Exception as e:
            logger.error(f"VACUUM işlemi başarısız: {e}")

    def get_database_size(self) -> int:
        """Veritabanı dosyasının bayt cinsinden boyutunu döner."""
        if os.path.exists(self.db.db_path):
            return os.path.getsize(self.db.db_path)
        return 0
