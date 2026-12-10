"""
Yüz Takip ve Ardışık Tespit Birleştirme Modülü (app/face_tracker.py)
Aynı kişinin ardışık karelerdeki tespitlerini zamansal yakınlığa göre gruplayıp
tek bir kesintisiz görülme olayı (SightingEvent) olarak birleştirir.
"""

from typing import List, Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class SightingEvent:
    """Bir kişinin videoda kesintisiz görüldüğü zaman aralığı."""

    def __init__(self, person_id: Any, is_student: bool, start_time: float, start_frame: int):
        self.person_id = person_id
        self.is_student = is_student
        self.start_time = start_time
        self.end_time = start_time
        self.start_frame = start_frame
        self.end_frame = start_frame
        self.detections_count = 1
        self.best_score = 0.0

    @property
    def duration_sec(self) -> float:
        """Görülme olayının saniye cinsinden süresi."""
        return max(0.0, self.end_time - self.start_time)

    def update(self, current_time: float, current_frame: int, score: float = 0.0):
        """Mevcut görülme olayına yeni bir kare ekler."""
        self.end_time = current_time
        self.end_frame = current_frame
        self.detections_count += 1
        if score > self.best_score:
            self.best_score = score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "person_id": self.person_id,
            "is_student": self.is_student,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_sec": self.duration_sec,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "detections_count": self.detections_count,
            "best_score": self.best_score
        }


class FaceTracker:
    """
    Ardışık karelerdeki yüzleri zamansal yakınlığa göre birleştiren takipçi.
    Örn: 2 saniye içinde tekrar görülen aynı yüz, tek bir kesintisiz görülme olayı sayılır.
    """

    def __init__(self, max_gap_sec: float = 2.0):
        self.max_gap_sec = float(max_gap_sec)
        self.active_sightings: Dict[Tuple[Any, bool], SightingEvent] = {}
        self.completed_sightings: List[SightingEvent] = []

    def update(
        self,
        person_id: Any,
        is_student: bool,
        timestamp_sec: float,
        frame_idx: int,
        score: float = 0.0
    ) -> Tuple[bool, SightingEvent]:
        """
        Tespit geldiğinde mevcut görülme olayını günceller veya yeni başlatır.

        Dönüş:
            (is_consecutive, event):
            - is_consecutive: True ise bu tespit önceki kesintisiz olaya dahil edildi (merged).
                             False ise yeni bir olay başlatıldı (ilk tespit).
            - event: İlgili SightingEvent nesnesi.
        """
        key = (person_id, is_student)
        if key in self.active_sightings:
            event = self.active_sightings[key]
            # Zaman aralığı max_gap_sec içindeyse aynı olayda devam et
            if (timestamp_sec - event.end_time) <= self.max_gap_sec:
                event.update(timestamp_sec, frame_idx, score)
                return True, event
            else:
                # Önceki olay bitti, tamamlananlara ekle
                self.completed_sightings.append(event)

        # Yeni bir görülme olayı başlat
        new_event = SightingEvent(person_id, is_student, timestamp_sec, frame_idx)
        new_event.best_score = score
        self.active_sightings[key] = new_event
        return False, new_event

    def finish_video(self) -> List[SightingEvent]:
        """Video bitiminde aktif tüm görülme olaylarını tamamlar ve tüm listeyi döner."""
        for event in self.active_sightings.values():
            self.completed_sightings.append(event)
        self.active_sightings.clear()
        results = list(self.completed_sightings)
        self.completed_sightings.clear()
        return results

    def reset(self):
        """Takipçiyi sıfırlar."""
        self.active_sightings.clear()
        self.completed_sightings.clear()

    @staticmethod
    def merge_detections_in_db(db, video_id: int, max_gap_sec: float = 2.0) -> int:
        """
        SQLite'taki mevcut bir videoya ait tespitleri geriye dönük tarayarak
        ardışık karelerde olanların 'is_consecutive_merged' alanını 1 yapar.
        Dönüş: Birleştirilen (ardışık işaretlenen) tespit sayısı.
        """
        merged_count = 0
        with db.get_connection() as conn:
            cursor = conn.cursor()
            # Hem öğrenci hem bilinmeyen tespitlerini al
            cursor.execute("""
                SELECT id, student_id, unknown_id, timestamp_sec
                FROM detections
                WHERE video_id = ?
                ORDER BY timestamp_sec ASC
            """, (video_id,))
            rows = cursor.fetchall()

            # Kişi bazlı son görülme zamanlarını takip et
            last_times: Dict[Tuple[str, int], float] = {}

            for row in rows:
                det_id = row["id"]
                t_sec = float(row["timestamp_sec"])

                key = None
                if row["student_id"] is not None:
                    key = ("student", row["student_id"])
                elif row["unknown_id"] is not None:
                    key = ("unknown", row["unknown_id"])

                if key:
                    if key in last_times and (t_sec - last_times[key]) <= max_gap_sec:
                        cursor.execute(
                            "UPDATE detections SET is_consecutive_merged = 1 WHERE id = ?",
                            (det_id,)
                        )
                        merged_count += 1
                    else:
                        cursor.execute(
                            "UPDATE detections SET is_consecutive_merged = 0 WHERE id = ?",
                            (det_id,)
                        )
                    last_times[key] = t_sec

            conn.commit()
        return merged_count
