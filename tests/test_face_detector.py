"""
Yüz Tespiti ve Kalite Kontrolü Testleri (tests/test_face_detector.py)
Aşama 2 kapsamında YuNet tespiti, sınır kutusu kırpma, kalite kontrolü ve çizim testleri.
"""

import os
import pytest
import numpy as np
import cv2

from app.face_detector import FaceDetector
from app.face_quality import FaceQualityAssessor


@pytest.fixture
def detector():
    return FaceDetector(
        model_path="models/face_detection_yunet_2023mar.onnx",
        score_threshold=0.60
    )


@pytest.fixture
def quality_assessor():
    return FaceQualityAssessor(min_size=30, blur_threshold=35.0)


@pytest.fixture
def sample_face_image():
    """Sentetik test portre fotoğrafını yükler."""
    path = os.path.join(os.path.dirname(__file__), "fixtures", "person_a.jpg")
    assert os.path.exists(path), f"Örnek fotoğraf bulunamadı: {path}"
    with open(path, "rb") as f:
        file_bytes = np.frombuffer(f.read(), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def test_face_detection_on_sample_portrait(detector, sample_face_image):
    """Gerçek portre fotoğrafında tam 1 yüz tespit edildiğini ve 5 nirengi noktası çıktığını doğrular."""
    faces = detector.detect(sample_face_image)
    assert len(faces) == 1, f"Beklenen yüz sayısı 1, bulunan: {len(faces)}"

    face = faces[0]
    bbox = face["bbox"]
    x, y, w, h = bbox
    assert w >= 50 and h >= 50, f"Yüz sınır kutusu çok küçük: {w}x{h}"
    assert face["score"] > 0.70, f"Yüz tespit güven skoru düşük: {face['score']}"
    assert len(face["landmarks"]) == 5, f"5 nirengi noktası bekleniyordu, bulunan: {len(face['landmarks'])}"


def test_face_detection_on_blank_image(detector):
    """Düz beyaz veya siyah görselde yüz tespit edilmediğini (0 yüz) doğrular."""
    blank = np.full((320, 320, 3), 240, dtype=np.uint8)
    faces = detector.detect(blank)
    assert len(faces) == 0, "Düz arka planda yüz tespit edilmemelidir."


def test_face_crop_and_drawing(detector, sample_face_image):
    """Yüz bölgesinin kırpılması ve çizim fonksiyonunun çalıştığını test eder."""
    faces = detector.detect(sample_face_image)
    assert len(faces) >= 1

    bbox = faces[0]["bbox"]
    crop = detector.crop_face(sample_face_image, bbox)
    assert crop.shape[0] == bbox[3] and crop.shape[1] == bbox[2]
    assert crop.size > 0

    annotated = detector.draw_detections(sample_face_image, faces)
    assert annotated.shape == sample_face_image.shape
    assert annotated.dtype == sample_face_image.dtype


def test_quality_assessor_acceptable_face(detector, quality_assessor, sample_face_image):
    """Net bir portre fotoğrafının kalite kontrolünden başarıyla geçtiğini doğrular."""
    faces = detector.detect(sample_face_image)
    bbox = faces[0]["bbox"]
    crop = detector.crop_face(sample_face_image, bbox)

    res = quality_assessor.assess(crop, bbox, faces[0].get("landmarks"))
    assert res["is_acceptable"] is True
    assert res["quality_score"] > 0.50
    assert len(res["reasons"]) == 0
    assert res["blur_score"] > 35.0


def test_quality_assessor_blurry_face(quality_assessor, sample_face_image):
    """Aşırı bulanıklaştırılmış bir yüzün kalite kontrolüne takıldığını doğrular."""
    # Sentetik aşırı bulanıklaştırma
    blurry = cv2.GaussianBlur(sample_face_image, (35, 35), 15.0)
    crop = blurry[100:200, 100:200]
    res = quality_assessor.assess(crop, (100, 100, 100, 100))

    assert res["is_acceptable"] is False
    assert any("bulanık" in r.lower() for r in res["reasons"])


def test_quality_assessor_tiny_face(quality_assessor):
    """30 pikselden küçük bir yüz sınır kutusunun boyut kontrolüne takıldığını doğrular."""
    tiny_crop = np.zeros((20, 20, 3), dtype=np.uint8)
    res = quality_assessor.assess(tiny_crop, (50, 50, 20, 20))

    assert res["is_acceptable"] is False
    assert any("küçük" in r.lower() for r in res["reasons"])
