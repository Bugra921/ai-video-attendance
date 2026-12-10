"""
Veritabanı Testleri (tests/test_database.py)
SQLite tablolarının oluşturulması, video durumları ve mükerrerlik kontrollerini doğrular.
"""

import os
import pytest
import tempfile
from app.database import Database, STATUS_PENDING, STATUS_PROCESSING, STATUS_COMPLETED, STATUS_ERROR


@pytest.fixture
def temp_db(tmp_path):
    """Geçici test veritabanı oluşturur."""
    db_path = str(tmp_path / "test.db")
    db = Database(db_path=db_path)
    return db


def test_schema_creation(temp_db):
    """Tüm 7 tablonun başarıyla oluşturulduğunu doğrular."""
    tables = ["students", "face_encodings", "videos", "unknown_people", "detections", "attendance", "scan_jobs"]
    with temp_db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        created_tables = [row["name"] for row in cursor.fetchall()]

    for table in tables:
        assert table in created_tables, f"Tablo eksik: {table}"


def test_video_registration_and_status(temp_db):
    """Video kaydı ve durum güncellemelerini test eder."""
    video = temp_db.register_or_get_video(
        file_path="/videos/test_vid.mp4",
        file_name="test_vid.mp4",
        file_hash="hash12345",
        duration_sec=300.0,
        total_frames=7500,
        fps=25.0,
        record_timestamp="2026-10-22 09:15:00",
        date_source="filename"
    )
    assert video["id"] is not None
    assert video["scan_status"] == STATUS_PENDING
    assert not temp_db.is_video_completed("hash12345")

    # Durumu güncelle: İşleniyor -> Tamamlandı
    temp_db.update_video_status(video["id"], STATUS_PROCESSING)
    temp_db.update_video_status(video["id"], STATUS_COMPLETED, processed_frames=300, detected_faces=5)

    assert temp_db.is_video_completed("hash12345")


def test_student_registration(temp_db):
    """Öğrenci ekleme ve listeleme işlevlerini test eder."""
    s_id = temp_db.add_student("Ahmet Yılmaz", student_no="101", class_name="10-A")
    assert s_id > 0

    # Aynı öğrenci tekrar eklendiğinde aynı ID'yi dönmeli
    s_id2 = temp_db.add_student("Ahmet Yılmaz", student_no="101")
    assert s_id == s_id2

    students = temp_db.list_students()
    assert len(students) == 1
    assert students[0]["full_name"] == "Ahmet Yılmaz"
