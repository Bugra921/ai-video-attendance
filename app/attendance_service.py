"""
Yoklama Servisi (app/attendance_service.py)
Günlük yoklama kayıtlarının oluşturulması, ardışık tespitlerin işlenmesi,
mükerrer kayıtların engellenmesi, devamsızların belirlenmesi ve özet istatistikleri yönetir.
"""

import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class AttendanceService:
    """Yoklama kayıtlarını SQLite ile senkronize ve tutarlı şekilde yönetir."""

    def __init__(self, db, late_threshold: str = "09:00:00"):
        self.db = db
        # "09:00" -> "09:00:00" format standardizasyonu
        if len(late_threshold) == 5:
            late_threshold += ":00"
        self.late_threshold = late_threshold

    def record_sighting(
        self,
        student_id: int,
        date_str: str,
        time_str: str,
        video_id: Optional[int] = None,
        match_score: float = 0.0,
        late_threshold: Optional[str] = None
    ) -> int:
        """
        Öğrencinin görülme olayını günlük yoklama tablosuna işler.
        Mevcut kayıt varsa ilk/son görülme saatini ve sayıyı günceller.
        """
        threshold = late_threshold or self.late_threshold
        if len(threshold) == 5:
            threshold += ":00"

        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM attendance WHERE student_id = ? AND date = ?",
                (student_id, date_str)
            )
            row = cursor.fetchone()

            if row:
                att_id = row["id"]
                current_first = row["first_seen_time"]
                current_last = row["last_seen_time"]

                # Geçerli zaman karşılaştırması
                if current_first in ("", "--:--:--"):
                    first_time = time_str
                else:
                    first_time = min(current_first, time_str)

                if current_last in ("", "--:--:--"):
                    last_time = time_str
                else:
                    last_time = max(current_last, time_str)

                prev_count = row["total_sightings"]
                count = prev_count + 1
                prev_avg = row["average_match_score"]
                avg_score = ((prev_avg * prev_count) + float(match_score)) / count

                # Mevcut durum İzinli ise bozma, değilse saate göre belirle
                current_status = row["review_status"]
                if current_status in ("İzinli", "Manuel"):
                    status = current_status
                else:
                    status = "Geç Kaldı" if first_time > threshold else "Geldi"

                cursor.execute("""
                    UPDATE attendance
                    SET first_seen_time = ?,
                        last_seen_time = ?,
                        total_sightings = ?,
                        average_match_score = ?,
                        review_status = ?,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (first_time, last_time, count, avg_score, status, att_id))
                conn.commit()
                return att_id
            else:
                status = "Geç Kaldı" if time_str > threshold else "Geldi"
                cursor.execute("""
                    INSERT INTO attendance (
                        student_id, date, first_seen_time, last_seen_time,
                        first_video_id, total_sightings, average_match_score,
                        review_status, notes
                    ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, '')
                """, (student_id, date_str, time_str, time_str, video_id, float(match_score), status))
                conn.commit()
                return cursor.lastrowid

    def generate_daily_attendance(
        self,
        date_str: str,
        class_filter: Optional[str] = None,
        late_threshold: Optional[str] = None,
        force_recalculate: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Belirtilen tarih için tam sınıf yoklamasını hesaplar.
        1. O günkü videolara ait öğrenci tespitlerini toplar (ilk/son saat, tespit sayısı, ortalama skor).
        2. Tespiti olan öğrencileri 'Geldi' veya 'Geç Kaldı' olarak kaydeder.
        3. Tespiti OLMAYAN öğrencileri 'Gelmeyen' olarak kaydeder.
        """
        threshold = late_threshold or self.late_threshold
        if len(threshold) == 5:
            threshold += ":00"

        all_students = self.db.list_students()
        if class_filter and class_filter != "Tüm Sınıflar":
            all_students = [s for s in all_students if s.get("class_name") == class_filter]

        # O güne ait tüm tespitleri çek
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT d.student_id, d.timestamp_sec, d.match_score, d.video_id, v.record_timestamp
                FROM detections d
                JOIN videos v ON d.video_id = v.id
                WHERE d.student_id IS NOT NULL
                  AND v.record_timestamp LIKE ?
                ORDER BY d.student_id, d.timestamp_sec ASC
            """, (f"{date_str}%",))
            detection_rows = cursor.fetchall()

        # Öğrenci bazlı tespitleri grupla
        student_detections: Dict[int, List[Dict[str, Any]]] = {}
        for row in detection_rows:
            st_id = row["student_id"]
            student_detections.setdefault(st_id, []).append(row)

        for student in all_students:
            st_id = student["id"]
            existing = self.db.get_attendance_record(st_id, date_str)

            # Öğretmen manuel durum/not girdiyse ve zorunlu yeniden hesaplama değilse koru
            if existing and existing["review_status"] in ("İzinli", "Manuel") and not force_recalculate:
                continue

            if st_id in student_detections:
                dets = student_detections[st_id]
                first_vid_id = dets[0]["video_id"]

                # Saatleri hesapla
                times = []
                scores = []
                for d in dets:
                    scores.append(float(d["match_score"]))
                    rec_ts_str = d["record_timestamp"]
                    t_sec = float(d["timestamp_sec"])
                    try:
                        dt = datetime.strptime(rec_ts_str, "%Y-%m-%d %H:%M:%S") + timedelta(seconds=t_sec)
                        times.append(dt.strftime("%H:%M:%S"))
                    except Exception:
                        mins, secs = divmod(int(t_sec), 60)
                        hours, mins = divmod(mins, 60)
                        times.append(f"{hours:02d}:{mins:02d}:{secs:02d}")

                first_time = min(times) if times else "08:30:00"
                last_time = max(times) if times else first_time
                avg_score = sum(scores) / len(scores) if scores else 0.0
                total_count = len(dets)

                status = "Geç Kaldı" if first_time > threshold else "Geldi"

                self.db.save_or_update_attendance(
                    student_id=st_id,
                    date_str=date_str,
                    first_seen_time=first_time,
                    last_seen_time=last_time,
                    total_sightings=total_count,
                    average_match_score=avg_score,
                    review_status=status,
                    first_video_id=first_vid_id
                )
            else:
                # O gün hiç görülmemiş öğrenci -> Gelmeyen
                self.db.save_or_update_attendance(
                    student_id=st_id,
                    date_str=date_str,
                    first_seen_time="--:--:--",
                    last_seen_time="--:--:--",
                    total_sightings=0,
                    average_match_score=0.0,
                    review_status="Gelmeyen"
                )

        return self.db.list_attendance(date_str=date_str, class_name=class_filter)

    def get_daily_attendance(
        self,
        date_str: str,
        class_filter: Optional[str] = None,
        status_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Kayıtlı günlük yoklamayı filtreli olarak döner."""
        return self.db.list_attendance(
            date_str=date_str,
            class_name=class_filter,
            status=status_filter
        )

    def get_attendance_summary(
        self,
        date_str: str,
        class_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        """Belirtilen gün için özet katılım istatistiklerini hesaplar."""
        records = self.db.list_attendance(date_str=date_str, class_name=class_filter)

        total_students = len(records)
        present_count = 0
        late_count = 0
        absent_count = 0
        excused_count = 0

        for r in records:
            st = r.get("review_status", "")
            if st == "Geldi":
                present_count += 1
            elif st == "Geç Kaldı":
                late_count += 1
            elif st == "Gelmeyen":
                absent_count += 1
            elif st in ("İzinli", "Manuel"):
                excused_count += 1
            else:
                # Varsayılan kontrol
                if r.get("total_sightings", 0) > 0:
                    present_count += 1
                else:
                    absent_count += 1

        attended = present_count + late_count
        attendance_rate = (attended / total_students * 100.0) if total_students > 0 else 0.0

        return {
            "date": date_str,
            "class_name": class_filter or "Tüm Sınıflar",
            "total_students": total_students,
            "present_count": present_count,
            "late_count": late_count,
            "absent_count": absent_count,
            "excused_count": excused_count,
            "attendance_rate": round(attendance_rate, 1)
        }

    def update_attendance_manual(
        self,
        student_id: int,
        date_str: str,
        review_status: str,
        notes: Optional[str] = None
    ) -> bool:
        """Öğretmen tarafından durumun elle değiştirilmesi."""
        return self.db.update_attendance_status(
            student_id=student_id,
            date_str=date_str,
            review_status=review_status,
            notes=notes
        )

    def get_date_range_attendance(
        self,
        start_date: str,
        end_date: str,
        class_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Tarih aralığındaki yoklama kayıtlarını döner."""
        return self.db.list_attendance_range(
            start_date=start_date,
            end_date=end_date,
            class_name=class_filter
        )
