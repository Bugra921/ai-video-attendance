"""
Model Doğrulama Testi (tests/test_models.py)
YuNet ve SFace ONNX modellerinin indirilme, yüklenme ve çıkarım testlerini doğrular.
"""

import os
import pytest
import numpy as np
import cv2
import onnxruntime as ort

from app.face_detector import FaceDetector
from app.face_recognizer import FaceRecognizer


def test_model_files_exist():
    """Model dosyalarının diskte mevcut olduğunu doğrular."""
    yunet_path = "models/face_detection_yunet_2023mar.onnx"
    sface_path = "models/face_recognition_sface_2021dec.onnx"

    assert os.path.exists(yunet_path), f"YuNet modeli bulunamadı: {yunet_path}"
    assert os.path.exists(sface_path), f"SFace modeli bulunamadı: {sface_path}"
    assert os.path.getsize(yunet_path) > 100_000, "YuNet model dosyası boyutu beklenenden küçük!"
    assert os.path.getsize(sface_path) > 30_000_000, "SFace model dosyası boyutu beklenenden küçük!"


def test_yunet_face_detector():
    """YuNet OpenCV FaceDetectorYN sarmalayıcısının çalıştığını test eder."""
    detector = FaceDetector(model_path="models/face_detection_yunet_2023mar.onnx")

    # Sentetik yüz görüntüsü oluştur
    img = np.zeros((320, 320, 3), dtype=np.uint8)
    cv2.circle(img, (160, 160), 60, (200, 200, 200), -1)

    results = detector.detect(img)
    # Hata fırlatmadan liste dönmeli
    assert isinstance(results, list)


def test_sface_face_recognizer():
    """SFace OpenCV FaceRecognizerSF sarmalayıcısının çalıştığını test eder."""
    recognizer = FaceRecognizer(model_path="models/face_recognition_sface_2021dec.onnx")

    # Mock yüz formatı: [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]
    dummy_img = np.zeros((320, 320, 3), dtype=np.uint8)
    mock_face = np.array([100, 80, 120, 160, 130, 120, 190, 120, 160, 150, 140, 190, 180, 190, 0.95], dtype=np.float32)

    aligned = recognizer.align_and_crop(dummy_img, mock_face)
    assert aligned.shape == (112, 112, 3), f"Hizalanmış yüz boyutu hatalı: {aligned.shape}"

    feat = recognizer.extract_feature(aligned)
    assert feat.shape == (1, 128), f"Özellik vektörü boyutu hatalı: {feat.shape}"

    # Kendi kendine eşleşme skoru kosinüs benzerliğinde ~1.0 olmalıdır
    self_score = recognizer.match(feat, feat, mode="cosine")
    assert pytest.approx(self_score, 0.01) == 1.0


def test_onnxruntime_cpu_providers():
    """ONNX Runtime CPU sağlayıcısının her iki modeli de çalıştırabildiğini doğrular."""
    yunet_sess = ort.InferenceSession("models/face_detection_yunet_2023mar.onnx", providers=["CPUExecutionProvider"])
    assert "CPUExecutionProvider" in yunet_sess.get_providers()

    sface_sess = ort.InferenceSession("models/face_recognition_sface_2021dec.onnx", providers=["CPUExecutionProvider"])
    assert "CPUExecutionProvider" in sface_sess.get_providers()
