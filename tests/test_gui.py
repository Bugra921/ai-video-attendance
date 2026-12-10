"""
Arayüz Testi (tests/test_gui.py)
PySide6 MainWindow bileşenlerinin ve sekmelerinin doğru başlatıldığını test eder.
"""

import os
import pytest
from PySide6.QtWidgets import QApplication

# Headless / offscreen test ortamı
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from app.database import Database
from app.main_window import MainWindow


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_main_window_init(qapp, tmp_path):
    """Ana pencerenin ve tüm sekmelerin hatasız yüklendiğini test eder."""
    db_path = str(tmp_path / "test_gui.db")
    db = Database(db_path=db_path)
    window = MainWindow(db=db, config_path="config.json")

    assert window.windowTitle() == "AI Destekli Video Tabanlı Yoklama Sistemi"
    assert window.tabs.count() == 6

    # Sekme başlıklarını kontrol et
    tab_titles = [window.tabs.tabText(i) for i in range(window.tabs.count())]
    assert "📹 Video ve Tarama" in tab_titles
    assert "📋 Günlük Yoklama" in tab_titles
    assert "❓ Tanınmayan Kişiler" in tab_titles
    assert "👥 Öğrenci Yönetimi" in tab_titles
    assert "📊 Raporlar" in tab_titles
    assert "⚙️ Ayarlar" in tab_titles

    window.close()


def test_tables_column_resizable(qapp, tmp_path):
    """Tüm tabloların sütun genişliklerinin kullanıcı tarafından değiştirilebilir olduğunu (Interactive) test eder."""
    from PySide6.QtWidgets import QHeaderView
    db_path = str(tmp_path / "test_gui_resize.db")
    db = Database(db_path=db_path)
    window = MainWindow(db=db, config_path="config.json")

    for tbl in [
        window.table_videos,
        window.table_attendance,
        window.table_unknown,
        window.table_students,
        window.table_reports_preview
    ]:
        mode = tbl.horizontalHeader().sectionResizeMode(0)
        assert mode == QHeaderView.Interactive, f"Tablo sütunları serbestçe yeniden boyutlandırılabilir olmalı: {tbl}"

    window.close()


def test_saved_video_folder_and_table_population(qapp, tmp_path):
    """Kayıtlı video klasörünün config'den okunup otomatik doldurulduğunu ve tarih/süre gösterildiğini test eder."""
    import json
    import cv2
    import numpy as np

    # Sahte video klasörü ve video oluştur
    video_dir = tmp_path / "kayitlar"
    video_dir.mkdir()
    video_file = video_dir / "2026-10-27_09-15-00.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_file), fourcc, 10.0, (160, 120))
    for _ in range(30):
        out.write(np.zeros((120, 160, 3), dtype=np.uint8))
    out.release()

    # config dosyası oluştur
    cfg = {
        "paths": {
            "video_dir": str(video_dir),
            "student_faces_dir": "data/ogrenci_yuzleri"
        }
    }
    cfg_file = tmp_path / "config.json"
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    db_path = str(tmp_path / "test_gui_folder.db")
    db = Database(db_path=db_path)
    window = MainWindow(db=db, config_path=str(cfg_file))

    assert window.video_folder_path == str(video_dir)
    assert window.table_videos.rowCount() == 1
    assert window.table_videos.item(0, 0).text() == "2026-10-27_09-15-00.mp4"
    # Süre ve Tarih alanları boş veya "-" olmamalı
    assert window.table_videos.item(0, 1).text() != "-"
    assert "2026-10-27" in window.table_videos.item(0, 2).text()
    assert window.table_videos.item(0, 3).text() == "Bekliyor"

    window.close()


def test_scan_today_warning_when_no_today_videos(qapp, tmp_path, monkeypatch):
    """Bugüne ait video yoksa uyarı mesajı gösterildiğini ve taramanın başlatılmadığını test eder."""
    import json
    from PySide6.QtWidgets import QMessageBox

    video_dir = tmp_path / "eski_kayitlar"
    video_dir.mkdir()
    old_video = video_dir / "2020-01-01_10-00-00.mp4"
    old_video.write_bytes(b"dummy")

    cfg = {"paths": {"video_dir": str(video_dir)}}
    cfg_file = tmp_path / "config_old.json"
    with open(cfg_file, "w", encoding="utf-8") as f:
        json.dump(cfg, f)

    db_path = str(tmp_path / "test_gui_warn.db")
    db = Database(db_path=db_path)
    window = MainWindow(db=db, config_path=str(cfg_file))

    warn_called = []
    def mock_warning(parent, title, text):
        warn_called.append((title, text))
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "warning", mock_warning)

    window._on_start_scan_today()

    assert len(warn_called) == 1
    assert "Bugüne Ait Kayıt Yok" in warn_called[0][0]
    assert window.scan_worker is None or not window.scan_worker.isRunning()

    window.close()


def test_previously_completed_video_status_not_stuck(qapp, tmp_path):
    """Önceden tamamlanmış videoların 'İşleniyor...' olarak asılı kalmadığını test eder."""
    db_path = str(tmp_path / "test_gui_stuck.db")
    db = Database(db_path=db_path)
    window = MainWindow(db=db, config_path="config.json")

    window.table_videos.setRowCount(1)
    from PySide6.QtWidgets import QTableWidgetItem
    window.table_videos.setItem(0, 0, QTableWidgetItem("cam_video1.mp4"))
    window.table_videos.setItem(0, 1, QTableWidgetItem("-"))
    window.table_videos.setItem(0, 2, QTableWidgetItem("-"))
    window.table_videos.setItem(0, 3, QTableWidgetItem("Bekliyor"))
    window.table_videos.setItem(0, 4, QTableWidgetItem("c:/dummy/cam_video1.mp4"))

    # Simüle et: video başladı
    window._on_video_started("cam_video1.mp4", 1, 1)
    assert window.table_videos.item(0, 3).text() == "İşleniyor..."

    # Simüle et: video_finished_signal önceden tamamlanmış meta ile tetiklendi
    window._on_video_finished("cam_video1.mp4", {
        "video_path": "c:/dummy/cam_video1.mp4",
        "duration_sec": 120.0,
        "record_timestamp": "2026-10-27 10:00:00",
        "already_completed": True,
        "detected_faces": 5
    })

    status_text = window.table_videos.item(0, 3).text()
    assert "Tamamlandı" in status_text
    assert "İşleniyor" not in status_text
    assert window.table_videos.item(0, 1).text() != "-"
    assert window.table_videos.item(0, 2).text() == "2026-10-27 10:00:00"

    window.close()

