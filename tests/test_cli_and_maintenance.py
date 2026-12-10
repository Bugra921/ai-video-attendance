"""
Aşama 6 Testleri: CLI Çalıştırıcı, KVKK Bakım Yönetimi ve Paketleme
(tests/test_cli_and_maintenance.py)
"""

import os
import shutil
import pytest
from datetime import datetime, timedelta

from app.database import Database
from app.maintenance import MaintenanceManager
from app.cli import build_cli_parser, cmd_index_faces, cmd_attendance, cmd_export, cmd_maintenance
from app.report_exporter import ReportExporter


@pytest.fixture
def temp_env(tmp_path):
    """Geçici test ortamı (db, klasörler ve mock veriler)."""
    db_path = str(tmp_path / "test_maint.db")
    db = Database(db_path)

    unknown_dir = str(tmp_path / "unknown_faces")
    reports_dir = str(tmp_path / "reports")
    faces_dir = str(tmp_path / "ogrenci_yuzleri")

    os.makedirs(unknown_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(faces_dir, exist_ok=True)

    cfg = {
        "paths": {
            "database_path": db_path,
            "unknown_faces_dir": unknown_dir,
            "reports_dir": reports_dir,
            "student_faces_dir": faces_dir,
            "yunet_model": "models/face_detection_yunet_2023mar.onnx",
            "sface_model": "models/face_recognition_sface_2021dec.onnx"
        },
        "detection": {
            "score_threshold": 0.60,
            "min_face_size_pixels": 30,
            "blur_threshold": 35.0
        },
        "attendance": {
            "late_threshold": "09:00:00",
            "consecutive_gap_sec": 2.0
        },
        "security": {
            "data_retention_days": 180
        }
    }

    return {
        "db": db,
        "config": cfg,
        "unknown_dir": unknown_dir,
        "reports_dir": reports_dir,
        "faces_dir": faces_dir
    }


def test_cli_parser_subcommands():
    """CLI komut satırı ayrıştırıcısının tüm alt komutları ve argümanları tanıdığını doğrular."""
    parser = build_cli_parser()

    # 1. index-faces
    args_idx = parser.parse_args(["index-faces", "--dir", "custom/faces"])
    assert args_idx.command == "index-faces"
    assert args_idx.dir == "custom/faces"

    # 2. scan
    args_scan = parser.parse_args(["scan", "videos/test.mp4", "--interval", "0.5"])
    assert args_scan.command == "scan"
    assert args_scan.path == "videos/test.mp4"
    assert args_scan.interval == 0.5

    # 3. attendance
    args_att = parser.parse_args(["attendance", "--date", "2026-10-23", "--class-name", "10-A", "--recalculate"])
    assert args_att.command == "attendance"
    assert args_att.date == "2026-10-23"
    assert args_att.class_name == "10-A"
    assert args_att.recalculate is True

    # 4. export
    args_exp = parser.parse_args(["export", "--date", "2026-10-23", "--excel", "out.xlsx", "--csv", "out.csv"])
    assert args_exp.command == "export"
    assert args_exp.excel == "out.xlsx"
    assert args_exp.csv == "out.csv"

    # 5. maintenance
    args_maint = parser.parse_args(["maintenance", "--days", "90", "--clean-orphans", "--check-integrity"])
    assert args_maint.command == "maintenance"
    assert args_maint.days == 90
    assert args_maint.clean_orphans is True
    assert args_maint.check_integrity is True


def test_maintenance_retention_cleanup(temp_env):
    """KVKK saklama süresi (retention) dolan eski tespitlerin ve onaylanmamış kişilerin silinmesini doğrular."""
    db = temp_env["db"]
    cfg = temp_env["config"]
    manager = MaintenanceManager(db=db, config=cfg)

    # 1. Eski bir video ve öğrenci ekle
    v = db.register_or_get_video("old_video.mp4", "old_video.mp4", "hash_old")
    vid_id = v["id"]
    s_id = db.add_student("Eski Öğrenci", "999", "12-A")

    # 2. 200 gün önceki tarih
    old_date = (datetime.now() - timedelta(days=200)).strftime("%Y-%m-%d %H:%M:%S")
    recent_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 3. Eski ve yeni tespitler ekle
    with db.get_connection() as conn:
        cursor = conn.cursor()
        # Eski tespit (silinmeli)
        cursor.execute("""
            INSERT INTO detections (video_id, timestamp_sec, frame_idx, bbox_x, bbox_y, bbox_w, bbox_h, confidence, student_id, created_at)
            VALUES (?, 1.0, 30, 0, 0, 50, 50, 0.9, ?, ?)
        """, (vid_id, s_id, old_date))

        # Yeni tespit (korunmalı)
        cursor.execute("""
            INSERT INTO detections (video_id, timestamp_sec, frame_idx, bbox_x, bbox_y, bbox_w, bbox_h, confidence, student_id, created_at)
            VALUES (?, 2.0, 60, 0, 0, 50, 50, 0.9, ?, ?)
        """, (vid_id, s_id, recent_date))

        # Eski onaylanmamış bilinmeyen kişi (ve sahte fotoğrafı)
        old_face_file = os.path.join(temp_env["unknown_dir"], "old_unknown.jpg")
        with open(old_face_file, "w") as f:
            f.write("dummy image")

        cursor.execute("""
            INSERT INTO unknown_people (temp_name, face_image_path, review_status, created_at)
            VALUES ('Bilinmeyen #1', ?, 'Bekliyor', ?)
        """, (old_face_file, old_date))

        # Eski onaylanmış kişi (öğrenciye atanmış -> korunmalı)
        cursor.execute("""
            INSERT INTO unknown_people (temp_name, face_image_path, review_status, assigned_student_id, created_at)
            VALUES ('Onaylanan #2', '', 'Onaylandı', ?, ?)
        """, (s_id, old_date))

        conn.commit()

    # Bakım temizliğini çalıştır (180 gün)
    stats = manager.run_retention_cleanup(days=180)

    assert stats["deleted_detections"] == 1
    assert stats["deleted_unknowns"] == 1
    assert stats["deleted_face_files"] == 1
    assert not os.path.exists(old_face_file)  # Dosya silindi

    # Veritabanında kalan kayıtları doğrula
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as cnt FROM detections")
        assert cursor.fetchone()["cnt"] == 1

        cursor.execute("SELECT COUNT(*) as cnt FROM unknown_people WHERE review_status = 'Onaylandı'")
        assert cursor.fetchone()["cnt"] == 1


def test_maintenance_clean_orphans_and_integrity(temp_env):
    """Artık dosya temizliği ve bütünlük kontrolünü test eder."""
    db = temp_env["db"]
    cfg = temp_env["config"]
    manager = MaintenanceManager(db=db, config=cfg)

    # 1. Bütünlük kontrolü
    integ = manager.check_integrity()
    assert integ["is_ok"] is True
    assert "ok" in integ["messages"]

    # 2. Artık dosya testi: Bir kayıtlı dosya, bir de artık (kayıtsız) dosya oluştur
    registered_file = os.path.join(temp_env["unknown_dir"], "registered.jpg")
    orphan_file = os.path.join(temp_env["unknown_dir"], "orphan.jpg")

    with open(registered_file, "w") as f:
        f.write("registered")
    with open(orphan_file, "w") as f:
        f.write("orphan")

    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO unknown_people (temp_name, face_image_path)
            VALUES ('Kayıtlı', ?)
        """, (registered_file,))
        conn.commit()

    cleaned = manager.clean_orphaned_face_images()
    assert cleaned == 1
    assert os.path.exists(registered_file)
    assert not os.path.exists(orphan_file)


def test_cli_attendance_and_export_execution(temp_env, capsys):
    """CLI attendance ve export komutlarının uçtan uca çalıştığını doğrular."""
    db = temp_env["db"]
    cfg = temp_env["config"]

    s_id = db.add_student("CLI Test Öğrenci", "555", "10-B")
    db.save_or_update_attendance(
        student_id=s_id,
        date_str="2026-10-23",
        first_seen_time="08:45:00",
        last_seen_time="08:50:00",
        total_sightings=5,
        average_match_score=0.91,
        review_status="Geldi"
    )

    # 1. Attendance komutu testi
    parser = build_cli_parser()
    args_att = parser.parse_args(["attendance", "--date", "2026-10-23"])
    cmd_attendance(args_att, cfg, db)

    captured = capsys.readouterr()
    assert "CLI Test Öğrenci" in captured.out
    assert "Geldi" in captured.out

    # 2. Export komutu testi
    out_xl = os.path.join(temp_env["reports_dir"], "cli_report.xlsx")
    out_csv = os.path.join(temp_env["reports_dir"], "cli_report.csv")
    args_exp = parser.parse_args(["export", "--date", "2026-10-23", "--excel", out_xl, "--csv", out_csv])
    cmd_export(args_exp, cfg, db)

    assert os.path.exists(out_xl)
    assert os.path.exists(out_csv)


def test_pyinstaller_spec_and_packaging_structure():
    """PyInstaller spesifikasyonu ve paketleme dosyalarının varlığını ve geçerliliğini doğrular."""
    spec_path = "yoklama.spec"
    build_path = "build_exe.py"
    bat_path = "baslat.bat"

    assert os.path.exists(spec_path), "yoklama.spec bulunmalıdır."
    assert os.path.exists(build_path), "build_exe.py bulunmalıdır."
    assert os.path.exists(bat_path), "baslat.bat bulunmalıdır."

    with open(spec_path, "r", encoding="utf-8") as f:
        spec_content = f.read()
        assert "models" in spec_content
        assert "config.json" in spec_content
        assert "onnxruntime" in spec_content
        assert "PySide6" in spec_content
        assert "openpyxl" in spec_content
