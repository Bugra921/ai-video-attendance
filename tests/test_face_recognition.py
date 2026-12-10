"""
Yüz Tanıma ve Eşleşme Skoru Birim ve Entegrasyon Testleri (tests/test_face_recognition.py)
Aşama 3 kapsamında SFace 128D özellik vektörü çıkarımı, kosinüs benzerliği,
öğrenci eşleştirme mantığı, belirsizlik marjı ve VideoScanWorker tanıma entegrasyonunu doğrular.
"""

import os
import pytest
import numpy as np
import cv2

from app.database import Database
from app.face_detector import FaceDetector
from app.face_recognizer import FaceRecognizer, FaceMatcher
from app.video_scanner import VideoScanWorker


FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
PERSON_A_PATH = os.path.join(FIXTURES_DIR, "person_a.jpg")
PERSON_B_PATH = os.path.join(FIXTURES_DIR, "person_b.jpg")


@pytest.fixture
def test_db(tmp_path):
    """Geçici test veritabanı oluşturur."""
    db_file = str(tmp_path / "test_rec.db")
    return Database(db_file)


@pytest.fixture
def recognizer():
    """SFace yüz tanıyıcı nesnesini yükler."""
    model_path = "models/face_recognition_sface_2021dec.onnx"
    assert os.path.exists(model_path), f"SFace modeli bulunamadı: {model_path}"
    return FaceRecognizer(model_path=model_path, cosine_threshold=0.363)


@pytest.fixture
def detector():
    """YuNet yüz tespit nesnesini yükler."""
    model_path = "models/face_detection_yunet_2023mar.onnx"
    assert os.path.exists(model_path), f"YuNet modeli bulunamadı: {model_path}"
    return FaceDetector(model_path=model_path, score_threshold=0.60)


def test_sface_feature_extraction(recognizer, detector):
    """SFace modelinin 128 boyutlu L2-normalize özellik vektörü çıkardığını doğrular."""
    ahmet_img = cv2.imread(PERSON_A_PATH)
    assert ahmet_img is not None, "Referans Ahmet resmi bulunamadı!"

    faces = detector.detect_faces(ahmet_img)
    assert len(faces) == 1, "Ahmet resminde tam 1 yüz tespit edilmeli."

    face_raw = faces[0]["raw_face"]
    feat = recognizer.extract_feature(ahmet_img, face_raw)

    assert feat is not None
    assert feat.size == 128
    assert feat.dtype == np.float32

    # Vektörün geçerli ve sıfırdan farklı olduğunu doğrula
    norm = np.linalg.norm(feat)
    assert norm > 1.0


def test_cosine_similarity_calculation(recognizer):
    """Kosinüs benzerliği hesabının beklenen değerleri ürettiğini doğrular."""
    # Birim vektörler
    v1 = np.zeros(128, dtype=np.float32)
    v1[0] = 1.0

    # Tam özdeş vektör
    sim_ident = recognizer.compute_cosine_similarity(v1, v1)
    assert pytest.approx(sim_ident, abs=1e-5) == 1.0

    # Dik (ortogonal) vektör
    v2 = np.zeros(128, dtype=np.float32)
    v2[1] = 1.0
    sim_ortho = recognizer.compute_cosine_similarity(v1, v2)
    assert pytest.approx(sim_ortho, abs=1e-5) == 0.0

    # Zıt vektör
    v3 = -v1
    sim_opp = recognizer.compute_cosine_similarity(v1, v3)
    assert pytest.approx(sim_opp, abs=1e-5) == -1.0


def test_cross_person_similarity(recognizer, detector):
    """Ahmet ve Ayşe arasındaki benzerliğin kosinüs eşiğinin (0.363) altında kaldığını doğrular."""
    ahmet_img = cv2.imread(PERSON_A_PATH)
    ayse_img = cv2.imread(PERSON_B_PATH)
    assert ahmet_img is not None and ayse_img is not None

    faces_ahmet = detector.detect_faces(ahmet_img)
    faces_ayse = detector.detect_faces(ayse_img)

    feat_ahmet = recognizer.extract_feature(ahmet_img, faces_ahmet[0]["raw_face"])
    feat_ayse = recognizer.extract_feature(ayse_img, faces_ayse[0]["raw_face"])

    sim = recognizer.compute_cosine_similarity(feat_ahmet, feat_ayse)
    # Farklı kişiler için benzerlik 0.363 altında olmalı (tipik olarak 0.15 - 0.25 civarı)
    assert sim < 0.363, f"Farklı kişiler için benzerlik skoru beklenenden yüksek: {sim}"


def test_face_matcher_clear_match(test_db, recognizer, detector):
    """Öğrenci veritabanında kayıtlıyken net bir eşleşme sağlandığını doğrular."""
    # 1. Ahmet'i ekle ve vektörünü kaydet
    st_id = test_db.add_student(full_name="Ahmet Yilmaz", student_no="101", class_name="10-A")
    ahmet_img = cv2.imread(PERSON_A_PATH)
    faces = detector.detect_faces(ahmet_img)
    feat_ahmet = recognizer.extract_feature(ahmet_img, faces[0]["raw_face"])
    test_db.save_face_encoding(st_id, "ahmet1.jpg", feat_ahmet, quality_score=0.95)

    # 2. Matcher başlat ve önbelleği doldur
    matcher = FaceMatcher(recognizer=recognizer, db=test_db, cosine_threshold=0.363, ambiguity_margin=0.05)
    matcher.reload_known_faces()
    assert len(matcher.known_students) == 1

    # 3. Ahmet'in yüzü ile eşleştirme sorgusu yap
    res = matcher.match_feature(feat_ahmet)
    assert res["status"] == "Eşleşti"
    assert res["student_id"] == st_id
    assert res["full_name"] == "Ahmet Yilmaz"
    assert res["score"] > 0.90


def test_face_matcher_unknown_face(test_db, recognizer, detector):
    """Veritabanında eşleşmeyen bir yüz için 'Tanınmadı' durumunun üretildiğini doğrular."""
    # Sadece Ahmet kayıtlı olsun
    st_id = test_db.add_student(full_name="Ahmet Yilmaz", student_no="101", class_name="10-A")
    ahmet_img = cv2.imread(PERSON_A_PATH)
    faces_ahmet = detector.detect_faces(ahmet_img)
    feat_ahmet = recognizer.extract_feature(ahmet_img, faces_ahmet[0]["raw_face"])
    test_db.save_face_encoding(st_id, "ahmet1.jpg", feat_ahmet, quality_score=0.95)

    matcher = FaceMatcher(recognizer=recognizer, db=test_db, cosine_threshold=0.363, ambiguity_margin=0.05)
    matcher.reload_known_faces()

    # Ayşe'nin yüzü ile sorgula (Ayşe DB'de yok)
    ayse_img = cv2.imread(PERSON_B_PATH)
    faces_ayse = detector.detect_faces(ayse_img)
    feat_ayse = recognizer.extract_feature(ayse_img, faces_ayse[0]["raw_face"])

    res = matcher.match_feature(feat_ayse)
    assert res["status"] == "Tanınmadı"
    assert res["student_id"] is None
    assert res["score"] < 0.363


def test_face_matcher_ambiguity_margin(test_db, recognizer):
    """İki öğrenci skoru birbirine çok yakınsa (< 0.05) 'Belirsiz Eşleşme' üretildiğini doğrular."""
    # 2 öğrenci ekle
    s1_id = test_db.add_student(full_name="Ogrenci Bir", student_no="101", class_name="10-A")
    s2_id = test_db.add_student(full_name="Ogrenci Iki", student_no="102", class_name="10-A")


    # Birbirine çok yakın iki sentetik normalize vektör oluştur
    v_base = np.random.randn(128).astype(np.float32)
    v_base /= np.linalg.norm(v_base)

    # v1 = v_base
    v1 = v_base.copy()
    # v2 = v_base'e çok yakın küçük bir gürültü eklenmiş
    v2 = v_base + (np.random.randn(128).astype(np.float32) * 0.02)
    v2 /= np.linalg.norm(v2)

    test_db.save_face_encoding(s1_id, "v1.jpg", v1, quality_score=0.90)
    test_db.save_face_encoding(s2_id, "v2.jpg", v2, quality_score=0.90)

    matcher = FaceMatcher(recognizer=recognizer, db=test_db, cosine_threshold=0.363, ambiguity_margin=0.05)
    matcher.reload_known_faces()

    # Sorgu vektörü olarak v_base kullan (her iki adaya da benzerlik ~0.999 ve fark < 0.05)
    res = matcher.match_feature(v_base)
    assert res["status"] == "Belirsiz Eşleşme"
    assert res["student_id"] is None
    assert res["is_ambiguous"] is True
    assert res["score"] >= 0.363
    assert len(res["candidate_matches"]) >= 2
    diff = res["candidate_matches"][0]["score"] - res["candidate_matches"][1]["score"]
    assert diff < 0.05


def test_face_matcher_low_quality_bypassed(test_db, recognizer):
    """Düşük kaliteli veya kullanılamaz yüzlerin tanıma yapılmadan 'Düşük Kalite' olarak işaretlendiğini doğrular."""
    matcher = FaceMatcher(recognizer=recognizer, db=test_db)
    dummy_face_info = {
        "quality": {
            "is_usable": False,
            "quality_score": 0.20
        }
    }
    dummy_feat = np.zeros(128, dtype=np.float32)

    res = matcher.identify_face(dummy_face_info, dummy_feat)
    assert res["status"] == "Düşük Kalite"
    assert res["student_id"] is None
    assert res["score"] == 0.0


def test_video_scan_worker_end_to_end_recognition(tmp_path, detector, recognizer):
    """VideoScanWorker'ın video karelerindeki yüzleri tanıyıp veritabanına student_id ve match_score ile kaydettiğini doğrular."""
    db_file = str(tmp_path / "test_rec_scan.db")
    db = Database(db_file)

    # 1. Ahmet'i veritabanına ekle ve referans yüzünü kaydet
    st_id = db.add_student(full_name="Ahmet Yilmaz", student_no="101", class_name="10-A")
    ahmet_img = cv2.imread(PERSON_A_PATH)
    faces = detector.detect_faces(ahmet_img)
    feat_ahmet = recognizer.extract_feature(ahmet_img, faces[0]["raw_face"])
    db.save_face_encoding(st_id, "ahmet1.jpg", feat_ahmet, quality_score=0.95)

    # 2. Ahmet'in yüzünü içeren sentetik test videosu oluştur
    video_path = str(tmp_path / "2026-10-23_09-00-00.mp4")
    face_resized = cv2.resize(ahmet_img, (640, 480))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, 10.0, (640, 480))
    for _ in range(15):  # 1.5 saniye Ahmet'in yüzü
        out.write(face_resized)
    out.release()

    config = {
        "paths": {
            "models_dir": "models",
            "yunet_model": "models/face_detection_yunet_2023mar.onnx",
            "sface_model": "models/face_recognition_sface_2021dec.onnx"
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
            "ambiguity_margin": 0.05
        }
    }

    worker = VideoScanWorker(
        video_files=[video_path],
        db=db,
        config=config
    )
    worker.run()

    # Detections tablosunu doğrula
    videos = db.list_videos()
    assert len(videos) == 1
    v = videos[0]
    detections = db.list_detections(video_id=v["id"])
    assert len(detections) > 0

    # Her tespit edilen Ahmet yüzü doğru student_id ve Eşleşti durumu ile kaydedilmiş olmalı
    matched_dets = [d for d in detections if d["student_id"] == st_id]
    assert len(matched_dets) > 0, "En az bir tespit Ahmet ile eşleşmiş olmalı!"

    first_matched = matched_dets[0]
    assert first_matched["review_status"] == "Eşleşti"
    assert first_matched["match_score"] > 0.80


def test_draw_detections_with_recognition_labels(detector):
    """FaceDetector.draw_detections fonksiyonunun tanıma durumuna göre doğru renk ve etiketleri çizdiğini doğrular."""
    img = np.zeros((400, 400, 3), dtype=np.uint8)

    detections = [
        {
            "bbox": (50, 50, 80, 80),
            "confidence": 0.95,
            "landmarks": [(70, 70), (100, 70), (85, 90), (75, 110), (95, 110)],
            "recognition": {
                "status": "Eşleşti",
                "full_name": "Ahmet Yılmaz",
                "score": 0.89
            }
        },
        {
            "bbox": (180, 50, 80, 80),
            "confidence": 0.85,
            "landmarks": None,
            "recognition": {
                "status": "Belirsiz Eşleşme",
                "score": 0.64
            }
        },
        {
            "bbox": (50, 200, 80, 80),
            "confidence": 0.80,
            "landmarks": None,
            "recognition": {
                "status": "Tanınmadı",
                "score": 0.22
            }
        },
        {
            "bbox": (180, 200, 80, 80),
            "confidence": 0.70,
            "landmarks": None,
            "recognition": {
                "status": "Düşük Kalite",
                "score": 0.0
            }
        }
    ]

    out_img = detector.draw_detections(img, detections)
    assert out_img is not None
    assert out_img.shape == (400, 400, 3)
    # Resimde piksellerin renklendiğini (siyah kalmadığını) doğrula
    assert np.any(out_img > 0)
