"""
Video Tarayıcı ve Yüz Tespiti Entegrasyon Testi (tests/test_video_scanner_with_detector.py)
Aşama 2 kapsamında taranan videolardaki karelerde YuNet yüz tespitinin çalışmasını
ve sonuçların veritabanındaki detections ve videos tablolarına kaydedilmesini doğrular.
"""

import os
import time
import pytest
import numpy as np
import cv2

from app.database import Database
from app.video_scanner import VideoScanWorker


@pytest.fixture
def sample_video_with_face(tmp_path):
    """3 saniyelik sentetik video oluşturur (bazı karelerde yüz bulunur)."""
    video_path = str(tmp_path / "2026-10-23_10-00-00.mp4")
    face_img = cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "person_a.jpg"))
    assert face_img is not None, "Referans yüz resmi bulunamadı!"
    face_resized = cv2.resize(face_img, (640, 480))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, 10.0, (640, 480))

    # 30 kare (3 saniye): 15 kare yüz, 15 kare boş
    blank_frame = np.full((480, 640, 3), 100, dtype=np.uint8)

    for i in range(30):
        if i < 15:
            out.write(face_resized)
        else:
            out.write(blank_frame)

    out.release()
    assert os.path.exists(video_path)
    return video_path


def test_video_scan_worker_detects_and_saves_faces(tmp_path, sample_video_with_face):
    """VideoScanWorker'ın karelerde yüz tespiti yaparak veritabanına kaydettiğini doğrular."""
    db_file = str(tmp_path / "test_scan_det.db")
    db = Database(db_file)

    config = {
        "paths": {
            "models_dir": "models",
            "yunet_model": "models/face_detection_yunet_2023mar.onnx"
        },
        "video_scanner": {
            "sample_interval_sec": 0.5,
            "high_frequency_mode": False
        },
        "detection": {
            "score_threshold": 0.60,
            "min_face_size_pixels": 30,
            "blur_threshold": 35.0
        }
    }

    worker = VideoScanWorker(
        video_files=[sample_video_with_face],
        db=db,
        config=config
    )

    # Worker döngüsünü doğrudan çalıştır
    worker.run()

    # 1. Video tablosu kontrolü
    videos = db.list_videos()
    assert len(videos) == 1
    v = videos[0]
    assert v["scan_status"] == "Tamamlandı"
    assert v["processed_frames"] > 0
    assert v["detected_faces_count"] > 0, f"Yüz tespit edilmiş olmalıydı: {v['detected_faces_count']}"

    # 2. Detections tablosu kontrolü
    detections = db.list_detections(video_id=v["id"])
    assert len(detections) == v["detected_faces_count"]
    assert len(detections) > 0

    first_det = detections[0]
    assert first_det["confidence"] > 0.60
    assert first_det["bbox_w"] > 0
    assert first_det["bbox_h"] > 0
    assert first_det["quality_score"] > 0.0
