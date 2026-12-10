"""
Bilinmeyen Kişileri Gruplama ve İnceleme Paneli Testleri (tests/test_unknown_manager.py)
Aşama 4 kapsamında tanınmayan yüzlerin 128D kosinüs benzerliğiyle kümelenmesini,
aynı kişinin tekrar tekrar küme oluşturmamasını, veritabanı işlemlerini ve
öğrenciye atama / ziyaretçi işaretleme mekanizmalarını doğrular.
"""

import os
import pytest
import numpy as np
import cv2

from app.database import Database
from app.face_recognizer import FaceRecognizer
from app.unknown_manager import UnknownManager
from app.video_scanner import VideoScanWorker


@pytest.fixture
def test_db(tmp_path):
    """Geçici test veritabanı oluşturur."""
    db_file = str(tmp_path / "test_unknown.db")
    return Database(db_file)


@pytest.fixture
def recognizer():
    """SFace modelini yükler."""
    return FaceRecognizer(model_path="models/face_recognition_sface_2021dec.onnx")


@pytest.fixture
def unknown_manager(tmp_path, test_db, recognizer):
    """Geçici çıktı klasörüne sahip UnknownManager oluşturur."""
    out_dir = str(tmp_path / "unknown_faces")
    return UnknownManager(output_dir=out_dir, db=test_db, recognizer=recognizer, cluster_threshold=0.38)


@pytest.fixture
def test_video_id(test_db):
    """Testler için veritabanına kayıtlı bir video ID'si sağlar."""
    rec = test_db.register_or_get_video("test_vid.mp4", "test_vid.mp4", "test_hash_unique_1")
    return rec["id"]


def test_unknown_clustering_same_person(unknown_manager, test_db, test_video_id):
    """Aynı kişiye ait iki yüz tespitinin tek bir bilinmeyen kümesinde toplandığını doğrular."""
    # Sentetik bir 128D baz vektör
    np.random.seed(42)
    v1 = np.random.randn(128).astype(np.float32)
    v1 /= np.linalg.norm(v1)

    # v2: v1'e çok yakın (aynı kişi, kosinüs benzerliği ~0.95)
    v2 = v1 + np.random.randn(128).astype(np.float32) * 0.05
    v2 /= np.linalg.norm(v2)

    dummy_crop = np.full((100, 100, 3), 150, dtype=np.uint8)

    # 1. İlk tespit -> Yeni küme oluşturulmalı
    uid1 = unknown_manager.process_unknown_face(dummy_crop, v1, video_id=test_video_id, timestamp_sec=10.0)
    assert uid1 is not None

    # 2. İkinci tespit (aynı kişi) -> Mevcut kümeye dahil edilmeli (yeni küme açılmamalı)
    uid2 = unknown_manager.process_unknown_face(dummy_crop, v2, video_id=test_video_id, timestamp_sec=11.0)
    assert uid2 == uid1

    # Veritabanında toplam yalnızca 1 küme olmalı
    clusters = test_db.list_unknown_people()
    assert len(clusters) == 1
    assert clusters[0]["id"] == uid1
    assert clusters[0]["review_status"] == "Bekliyor"


def test_unknown_clustering_different_persons(unknown_manager, test_db, test_video_id):
    """Farklı iki kişinin iki ayrı bilinmeyen kümesi oluşturduğunu doğrular."""
    # İki ortogonal / farklı vektör (benzerlik ~0.0)
    v1 = np.zeros(128, dtype=np.float32)
    v1[0] = 1.0

    v2 = np.zeros(128, dtype=np.float32)
    v2[1] = 1.0

    dummy_crop = np.full((100, 100, 3), 120, dtype=np.uint8)

    uid1 = unknown_manager.process_unknown_face(dummy_crop, v1, video_id=test_video_id, timestamp_sec=5.0)
    uid2 = unknown_manager.process_unknown_face(dummy_crop, v2, video_id=test_video_id, timestamp_sec=15.0)

    assert uid1 != uid2

    clusters = test_db.list_unknown_people()
    assert len(clusters) == 2


def test_unknown_crop_saved_to_disk(unknown_manager, test_db, test_video_id):
    """Bilinmeyen yüz kırpıntısının diskte güvenle saklandığını ve okunabildiğini doğrular."""
    v1 = np.ones(128, dtype=np.float32)
    v1 /= np.linalg.norm(v1)

    crop = np.zeros((80, 80, 3), dtype=np.uint8)
    crop[:, :] = (0, 150, 255)  # Turuncu

    uid = unknown_manager.process_unknown_face(crop, v1, video_id=test_video_id, timestamp_sec=20.0)
    person = test_db.get_unknown_person(uid)

    assert person is not None
    img_path = person["face_image_path"]
    assert os.path.exists(img_path)

    loaded = cv2.imread(img_path)
    assert loaded is not None
    assert loaded.shape == (80, 80, 3)


def test_assign_unknown_to_existing_student(test_db, test_video_id):
    """Bilinmeyen kişinin mevcut bir öğrenciye atanıp tespitlerinin güncellendiğini doğrular."""
    # 1. Öğrenci oluştur
    st_id = test_db.add_student(full_name="Mehmet Can", student_no="1055", class_name="10-B")

    # 2. Bilinmeyen kişi ve 2 adet tespit kaydet
    feat = np.random.randn(128).astype(np.float32)
    uid = test_db.save_unknown_person(
        temp_name="Bilinmeyen Kişi #1",
        face_image_path="test_crop.jpg",
        first_seen_video_id=test_video_id,
        first_seen_timestamp="00:15",
        encoding=feat,
        review_status="Bekliyor"
    )

    det1_id = test_db.save_detection(
        video_id=test_video_id, timestamp_sec=15.0, frame_idx=150,
        bbox=(50, 50, 60, 60), confidence=0.88, quality_score=0.90,
        student_id=None, unknown_id=uid, match_score=0.20, review_status="Tanınmadı"
    )
    det2_id = test_db.save_detection(
        video_id=test_video_id, timestamp_sec=16.0, frame_idx=160,
        bbox=(52, 52, 60, 60), confidence=0.89, quality_score=0.91,
        student_id=None, unknown_id=uid, match_score=0.22, review_status="Tanınmadı"
    )

    # 3. Öğrenciye ata
    success = test_db.assign_unknown_to_student(unknown_id=uid, student_id=st_id, add_to_encodings=True)
    assert success is True

    # 4. Bilinmeyen kişi durumunu doğrula
    person = test_db.get_unknown_person(uid)
    assert person["review_status"] == "Onaylandı"
    assert person["assigned_student_id"] == st_id

    # 5. İlgili tespitlerin öğrenciye geçtiğini doğrula
    dets = test_db.list_detections(video_id=test_video_id)
    for d in dets:
        if d["unknown_id"] == uid:
            assert d["student_id"] == st_id
            assert d["review_status"] == "Eşleşti"

    # 6. Yüz vektörünün öğrenci havuzuna eklendiğini doğrula
    encodings = test_db.get_all_student_encodings()
    mehmet_encs = [e for e in encodings if e["student_id"] == st_id]
    assert len(mehmet_encs) == 1


def test_mark_unknown_visitor_and_ignored(test_db, test_video_id):
    """Ziyaretçi ve Yoksayıldı işaretlemelerinin doğru çalıştığını doğrular."""
    feat = np.zeros(128, dtype=np.float32)
    uid = test_db.save_unknown_person("Bilinmeyen #1", "crop.jpg", test_video_id, "00:05", feat)

    # Ziyaretçi yap
    test_db.mark_unknown_as_visitor(uid)
    p1 = test_db.get_unknown_person(uid)
    assert p1["review_status"] == "Ziyaretçi"

    # Yoksayıldı yap
    test_db.mark_unknown_as_ignored(uid)
    p2 = test_db.get_unknown_person(uid)
    assert p2["review_status"] == "Yoksayıldı"


def test_video_scan_worker_clusters_unregistered_face(tmp_path):
    """Kayıtlı olmayan bir yüzün video taramasında otomatik kümelenip unknown_id aldığını doğrular."""
    db_file = str(tmp_path / "test_unregistered_scan.db")
    db = Database(db_file)
    unknown_dir = str(tmp_path / "unknown_faces")

    # DB'de kayıtlı öğrenci YOK (sıfır öğrenci)
    # Sentetik test portresi ile video oluştur
    ayse_img = cv2.imread(os.path.join(os.path.dirname(__file__), "fixtures", "person_b.jpg"))
    assert ayse_img is not None, "Sentetik test portre resmi bulunamadı!"

    video_path = str(tmp_path / "2026-10-23_11-00-00.mp4")
    face_resized = cv2.resize(ayse_img, (640, 480))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, 10.0, (640, 480))
    for _ in range(12):  # 12 kare aynı kayıtlı olmayan yüz
        out.write(face_resized)
    out.release()

    config = {
        "paths": {
            "models_dir": "models",
            "yunet_model": "models/face_detection_yunet_2023mar.onnx",
            "sface_model": "models/face_recognition_sface_2021dec.onnx",
            "unknown_faces_dir": unknown_dir
        },
        "video_scanner": {
            "sample_interval_sec": 0.5,
            "high_frequency_mode": False
        },
        "detection": {
            "score_threshold": 0.60,
            "min_face_size_pixels": 30,
            "blur_threshold": 35.0
        },
        "recognition": {
            "cosine_threshold": 0.363,
            "ambiguity_margin": 0.05,
            "cluster_threshold": 0.38
        }
    }

    worker = VideoScanWorker(
        video_files=[video_path],
        db=db,
        config=config
    )
    worker.run()

    # 1. unknown_people tablosunda tek bir küme oluşmuş olmalı
    unknowns = db.list_unknown_people()
    assert len(unknowns) == 1, f"Tüm 12 kare aynı kişi olduğu için tek küme olmalıydı, bulunan: {len(unknowns)}"

    u = unknowns[0]
    assert u["review_status"] == "Bekliyor"
    assert u["sighting_count"] > 0

    # 2. Detections tablosundaki kayıtların unknown_id'si bu kümeye bağlı olmalı
    dets = db.list_detections(video_id=1)
    assert len(dets) > 0
    for d in dets:
        assert d["unknown_id"] == u["id"]
        assert d["student_id"] is None
        assert d["review_status"] == "Tanınmadı"
