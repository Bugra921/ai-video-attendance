"""
Video Okuyucu ve Örnekleme Testleri (tests/test_video_reader.py)
5 dakikalık video oluşturur, 1 saniyelik örnekleme ile ~300 kare okunduğunu doğrular.
"""

import os
import cv2
import pytest
import numpy as np
import tempfile
import time
from datetime import datetime
from app.video_scanner import VideoReader, parse_video_datetime, calculate_file_hash


@pytest.fixture(scope="module")
def sample_5min_video():
    """
    Test amaçlı 5 dakikalık (300 saniyelik) sentetik bir video dosyası üretir.
    Hızlı yazım için 10 FPS ve 160x120 çözünürlük kullanılır (300 sn x 10 fps = 3000 kare).
    """
    temp_dir = tempfile.mkdtemp()
    video_name = "2026-10-22_09-15-00.mp4"
    video_path = os.path.join(temp_dir, video_name)

    fps = 10.0
    duration_sec = 300.0
    total_frames = int(fps * duration_sec)  # 3000 kare
    width, height = 160, 120

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    # Temel test karesi
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(frame, "TEST 5MIN", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    for _ in range(total_frames):
        out.write(frame)
    out.release()

    yield video_path

    if os.path.exists(video_path):
        os.remove(video_path)
    if os.path.exists(temp_dir):
        os.rmdir(temp_dir)


def test_parse_video_datetime(sample_5min_video):
    """Dosya adındaki '2026-10-22_09-15-00.mp4' deseninin doğru ayrıştırıldığını test eder."""
    dt, source = parse_video_datetime(sample_5min_video)
    assert source == "filename"
    assert dt.year == 2026
    assert dt.month == 10
    assert dt.day == 22
    assert dt.hour == 9
    assert dt.minute == 15
    assert dt.second == 0


def test_video_reader_metadata(sample_5min_video):
    """Video süresi ve kare sayısının doğru tespit edildiğini test eder."""
    reader = VideoReader(sample_5min_video, sample_interval_sec=1.0)
    assert reader.total_frames == 3000
    assert pytest.approx(reader.fps, 0.1) == 10.0
    assert pytest.approx(reader.duration_sec, 0.5) == 300.0


def test_5min_video_frame_sampling(sample_5min_video):
    """
    5 dakikalık (300 saniye) videodan 1 saniye aralıkla yaklaşık 300 kare
    örneklendiğini ve generator olarak bellek şişirmeden aktarıldığını doğrular.
    """
    reader = VideoReader(sample_5min_video, sample_interval_sec=1.0)

    sampled_count = 0
    timestamps = []
    t0 = time.time()

    for frame_idx, timestamp_sec, frame in reader.sample_frames():
        assert frame is not None
        assert frame.shape == (120, 160, 3)
        timestamps.append(timestamp_sec)
        sampled_count += 1

    sampling_duration = time.time() - t0

    # 300 saniyelik videodan 1'er saniye arayla 300 kare alınmalıdır
    assert 298 <= sampled_count <= 302, f"Örneklenen kare sayısı beklenenden farklı: {sampled_count}"
    assert timestamps[0] == 0.0
    assert pytest.approx(timestamps[-1], 2.0) == 299.0
    print(f"\n[PERFORMANS] 5 dakikalık (300 sn) videodan {sampled_count} kare {sampling_duration:.2f} saniyede örneklendi.")


def test_corrupt_video_handling():
    """Bozuk veya var olmayan video dosyası için uygun hata fırlatıldığını doğrular."""
    with pytest.raises(FileNotFoundError):
        VideoReader("var_olmayan_video.mp4")

    # Sıfır baytlık sahte/bozuk video dosyası
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(b"NOT A REAL VIDEO CONTENT")
        corrupt_path = f.name

    try:
        with pytest.raises(IOError):
            VideoReader(corrupt_path)
    finally:
        if os.path.exists(corrupt_path):
            os.remove(corrupt_path)


def test_calculate_file_hash(sample_5min_video):
    """Dosya hash hesaplamasının tutarlı olduğunu test eder."""
    hash1 = calculate_file_hash(sample_5min_video)
    hash2 = calculate_file_hash(sample_5min_video)
    assert len(hash1) == 64
    assert hash1 == hash2
