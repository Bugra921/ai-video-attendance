"""
Aşama 5 Testleri: Yoklama Mantığı, Ardışık Tespit Birleştirme ve Raporlama
(tests/test_attendance_and_reports.py)
"""

import os
import openpyxl
import pytest
from datetime import datetime

from app.database import Database
from app.face_tracker import FaceTracker, SightingEvent
from app.attendance_service import AttendanceService
from app.report_exporter import ReportExporter


@pytest.fixture
def temp_db(tmp_path):
    db_path = str(tmp_path / "test_attendance.db")
    db = Database(db_path)
    return db


def test_face_tracker_consecutive_detection_merging():
    """Ardışık karelerde görülen aynı kişinin tek bir görülme olayı olarak birleştirildiğini doğrular."""
    tracker = FaceTracker(max_gap_sec=2.0)

    # 1. İlk tespit (t=0.0s, frame=0) -> Yeni olay
    is_consec1, event1 = tracker.update(person_id=1, is_student=True, timestamp_sec=0.0, frame_idx=0, score=0.85)
    assert is_consec1 is False
    assert event1.detections_count == 1
    assert event1.start_time == 0.0
    assert event1.end_time == 0.0
    assert event1.best_score == 0.85

    # 2. İkinci tespit (t=0.5s, frame=15) -> Birleştirilmeli (gap = 0.5s <= 2.0s)
    is_consec2, event2 = tracker.update(person_id=1, is_student=True, timestamp_sec=0.5, frame_idx=15, score=0.92)
    assert is_consec2 is True
    assert event2.detections_count == 2
    assert event2.start_time == 0.0
    assert event2.end_time == 0.5
    assert event2.best_score == 0.92
    assert event2.duration_sec == 0.5

    # 3. Üçüncü tespit (t=1.8s, frame=54) -> Yine birleştirilmeli (gap = 1.3s <= 2.0s)
    is_consec3, event3 = tracker.update(person_id=1, is_student=True, timestamp_sec=1.8, frame_idx=54, score=0.88)
    assert is_consec3 is True
    assert event3.detections_count == 3
    assert event3.start_time == 0.0
    assert event3.end_time == 1.8
    assert event3.best_score == 0.92

    # Video bitimi
    completed = tracker.finish_video()
    assert len(completed) == 1
    assert completed[0].detections_count == 3
    assert completed[0].duration_sec == 1.8


def test_face_tracker_gap_breaks_sighting():
    """Zaman farkı max_gap_sec'ten büyük olduğunda yeni bir görülme olayı başladığını doğrular."""
    tracker = FaceTracker(max_gap_sec=2.0)

    # İlk görülme (t=1.0s)
    tracker.update(person_id=2, is_student=True, timestamp_sec=1.0, frame_idx=30, score=0.80)

    # İkinci görülme (t=5.0s, gap = 4.0s > 2.0s) -> Önceki kapanmalı, yeni başlamalı
    is_consec, new_event = tracker.update(person_id=2, is_student=True, timestamp_sec=5.0, frame_idx=150, score=0.85)
    assert is_consec is False
    assert new_event.start_time == 5.0
    assert new_event.detections_count == 1

    events = tracker.finish_video()
    assert len(events) == 2
    assert events[0].end_time == 1.0
    assert events[1].start_time == 5.0


def test_face_tracker_merge_detections_in_db(temp_db):
    """Veritabanındaki mevcut ardışık tespitlerin geriye dönük birleştirilmesini doğrular."""
    v = temp_db.register_or_get_video("vid_merge.mp4", "vid_merge.mp4", "hash_merge")
    vid_id = v["id"]
    s_id = temp_db.add_student("Ahmet Test", "101", "10-A")

    # t=1.0s, t=2.0s, t=5.0s, t=6.0s tespitleri ekle
    temp_db.save_detection(vid_id, 1.0, 30, (10, 10, 50, 50), 0.9, student_id=s_id)
    temp_db.save_detection(vid_id, 2.0, 60, (10, 10, 50, 50), 0.9, student_id=s_id)
    temp_db.save_detection(vid_id, 5.0, 150, (10, 10, 50, 50), 0.9, student_id=s_id)
    temp_db.save_detection(vid_id, 6.0, 180, (10, 10, 50, 50), 0.9, student_id=s_id)

    merged_count = FaceTracker.merge_detections_in_db(temp_db, vid_id, max_gap_sec=1.5)
    assert merged_count == 2  # t=2.0s ve t=6.0s birleştirildi

    with temp_db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT timestamp_sec, is_consecutive_merged FROM detections WHERE video_id = ? ORDER BY timestamp_sec", (vid_id,))
        rows = cursor.fetchall()
        assert rows[0]["is_consecutive_merged"] == 0
        assert rows[1]["is_consecutive_merged"] == 1
        assert rows[2]["is_consecutive_merged"] == 0
        assert rows[3]["is_consecutive_merged"] == 1


def test_attendance_service_record_sighting(temp_db):
    """Görülme kaydının saat bazlı 'Geldi' veya 'Geç Kaldı' olarak işlendiğini doğrular."""
    service = AttendanceService(db=temp_db, late_threshold="09:00:00")
    s_id = temp_db.add_student("Ali Veli", "102", "9-B")

    # 1. Zamanında gelen öğrenci (08:45:00)
    service.record_sighting(s_id, "2026-10-23", "08:45:00", match_score=0.80)
    rec = temp_db.get_attendance_record(s_id, "2026-10-23")
    assert rec is not None
    assert rec["review_status"] == "Geldi"
    assert rec["first_seen_time"] == "08:45:00"
    assert rec["total_sightings"] == 1

    # İkinci tespit (09:30:00) -> ilk görülme 08:45 olduğu için durumu 'Geldi' kalmalı, son görülme güncellenmeli
    service.record_sighting(s_id, "2026-10-23", "09:30:00", match_score=0.90)
    rec2 = temp_db.get_attendance_record(s_id, "2026-10-23")
    assert rec2["review_status"] == "Geldi"
    assert rec2["first_seen_time"] == "08:45:00"
    assert rec2["last_seen_time"] == "09:30:00"
    assert rec2["total_sightings"] == 2
    assert pytest.approx(rec2["average_match_score"], 0.01) == 0.85

    # 2. Geç kalan öğrenci (09:15:00)
    s2_id = temp_db.add_student("Zeynep Kaya", "103", "9-B")
    service.record_sighting(s2_id, "2026-10-23", "09:15:00", match_score=0.88)
    rec_late = temp_db.get_attendance_record(s2_id, "2026-10-23")
    assert rec_late["review_status"] == "Geç Kaldı"


def test_attendance_service_generate_daily_with_absent_students(temp_db):
    """
    Tüm sınıf için yoklama oluşturulduğunda tespiti olmayanların
    'Gelmeyen' olarak kaydedildiğini doğrular.
    """
    service = AttendanceService(db=temp_db, late_threshold="09:00:00")
    s1 = temp_db.add_student("Öğrenci Bir", "201", "11-A")
    s2 = temp_db.add_student("Öğrenci İki", "202", "11-A")
    s3 = temp_db.add_student("Öğrenci Üç", "203", "11-A")

    # Video ve tespit: Sadece Öğrenci Bir ve Öğrenci İki tespit edilsin
    v = temp_db.register_or_get_video("rec.mp4", "rec.mp4", "hash_rec_1", record_timestamp="2026-10-23 08:30:00")
    temp_db.save_detection(v["id"], 60.0, 1800, (10, 10, 50, 50), 0.95, student_id=s1, match_score=0.85)
    temp_db.save_detection(v["id"], 2400.0, 72000, (10, 10, 50, 50), 0.95, student_id=s2, match_score=0.82)  # +40dk = 09:10 (Geç)

    # Günlük yoklamayı hesapla
    records = service.generate_daily_attendance("2026-10-23", class_filter="11-A")
    assert len(records) == 3

    statuses = {r["full_name"]: r["review_status"] for r in records}
    assert statuses["Öğrenci Bir"] == "Geldi"
    assert statuses["Öğrenci İki"] == "Geç Kaldı"
    assert statuses["Öğrenci Üç"] == "Gelmeyen"

    # Özet istatistik kontrolü
    summary = service.get_attendance_summary("2026-10-23", class_filter="11-A")
    assert summary["total_students"] == 3
    assert summary["present_count"] == 1
    assert summary["late_count"] == 1
    assert summary["absent_count"] == 1
    assert summary["attendance_rate"] == round((2 / 3) * 100, 1)  # %66.7


def test_attendance_service_manual_update(temp_db):
    """Öğretmenin yoklama durumunu elle 'İzinli' yapıp mazeret notu ekleyebildiğini doğrular."""
    service = AttendanceService(db=temp_db)
    s_id = temp_db.add_student("Can Canan", "301", "12-C")

    # İlk başta Gelmeyen
    service.generate_daily_attendance("2026-10-23")
    rec = temp_db.get_attendance_record(s_id, "2026-10-23")
    assert rec["review_status"] == "Gelmeyen"

    # Öğretmen mazeretli izinli olarak günceller
    ok = service.update_attendance_manual(s_id, "2026-10-23", "İzinli", "Veli dilekçesi ile izinli")
    assert ok is True

    updated_rec = temp_db.get_attendance_record(s_id, "2026-10-23")
    assert updated_rec["review_status"] == "İzinli"
    assert "Veli dilekçesi" in updated_rec["notes"]

    # Tekrar generate_daily_attendance çağrıldığında İzinli durumu ezilmemeli
    service.generate_daily_attendance("2026-10-23", force_recalculate=False)
    rec_after = temp_db.get_attendance_record(s_id, "2026-10-23")
    assert rec_after["review_status"] == "İzinli"


def test_report_exporter_excel_and_csv(tmp_path):
    """Excel (.xlsx) ve UTF-8-BOM CSV dışa aktarımlarının biçim ve içerik doğruluğunu test eder."""
    reports_dir = str(tmp_path / "reports_out")
    exporter = ReportExporter(output_dir=reports_dir)

    sample_records = [
        {
            "student_no": "1001",
            "full_name": "Ahmet Şahin",
            "class_name": "10-A",
            "date": "2026-10-23",
            "review_status": "Geldi",
            "first_seen_time": "08:42:15",
            "last_seen_time": "09:12:00",
            "total_sightings": 12,
            "average_match_score": 0.884,
            "notes": ""
        },
        {
            "student_no": "1002",
            "full_name": "Şule Çağlar",
            "class_name": "10-A",
            "date": "2026-10-23",
            "review_status": "Geç Kaldı",
            "first_seen_time": "09:15:30",
            "last_seen_time": "09:45:00",
            "total_sightings": 6,
            "average_match_score": 0.792,
            "notes": "Trafik gecikmesi"
        },
        {
            "student_no": "1003",
            "full_name": "Ömer Özgür",
            "class_name": "10-A",
            "date": "2026-10-23",
            "review_status": "Gelmeyen",
            "first_seen_time": "--:--:--",
            "last_seen_time": "--:--:--",
            "total_sightings": 0,
            "average_match_score": 0.0,
            "notes": "Raporlu"
        }
    ]

    summary = {
        "total_students": 3,
        "present_count": 1,
        "late_count": 1,
        "absent_count": 1,
        "excused_count": 0,
        "attendance_rate": 66.7,
        "class_name": "10-A"
    }

    # 1. Excel Aktarımı Testi
    excel_path = exporter.export_attendance_to_excel(
        records=sample_records,
        filename_or_path="test_yoklama.xlsx",
        summary_stats=summary,
        title="10-A SINIFI GÜNLÜK YOKLAMA RAPORU"
    )
    assert os.path.exists(excel_path)
    wb = openpyxl.load_workbook(excel_path)
    ws = wb.active
    assert "10-A SINIFI" in ws.cell(row=1, column=1).value
    assert "Toplam: 3" in ws.cell(row=2, column=1).value
    # Sütun başlıkları kontrolü
    assert ws.cell(row=4, column=2).value == "Adı Soyadı"
    assert ws.cell(row=4, column=5).value == "Durum"
    # İlk öğrenci kontrolü
    assert ws.cell(row=5, column=2).value == "Ahmet Şahin"
    assert ws.cell(row=5, column=5).value == "Geldi"
    # Renk dolgusunun uygulandığını doğrula
    assert ws.cell(row=5, column=5).fill.start_color.rgb in ("00DCFCE7", "DCFCE7")
    wb.close()

    # 2. CSV Aktarımı Testi (UTF-8 BOM doğrulaması)
    csv_path = exporter.export_attendance_to_csv(
        records=sample_records,
        filename_or_path="test_yoklama.csv"
    )
    assert os.path.exists(csv_path)

    # Dosyanın ilk 3 baytının UTF-8 BOM olduğunu doğrula
    with open(csv_path, "rb") as f:
        bom = f.read(3)
        assert bom == b"\xef\xbb\xbf", "CSV dosyası Excel uyumlu UTF-8 BOM (utf-8-sig) ile başlamalı!"

    # Türkçe karakterlerin bozulmadığını metin olarak oku ve doğrula
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        content = f.read()
        assert "Ahmet Şahin" in content
        assert "Şule Çağlar" in content
        assert "Ömer Özgür" in content
        assert "Geç Kaldı" in content
