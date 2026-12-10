"""
OpenCV Zoo ONNX Model İndirme ve Doğrulama Betiği (scripts/download_models.py)

YuNet (yüz tespiti) ve SFace (yüz tanıma) ONNX modellerini resmi OpenCV Zoo
deposundan indirir ve SHA-256 özet (checksum) doğrulaması yapar.

Kullanım:
    python scripts/download_models.py
    python scripts/download_models.py --check
    python scripts/download_models.py --force
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Dict

import requests

MODELS: Dict[str, Dict[str, str]] = {
    "face_detection_yunet_2023mar.onnx": {
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "description": "YuNet Face Detection (March 2023, Apache 2.0)",
    },
    "face_recognition_sface_2021dec.onnx": {
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "description": "SFace Face Recognition (December 2021, Apache 2.0)",
    },
}


def compute_sha256(file_path: Path) -> str:
    """Dosyanın SHA-256 özetini hesaplar."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower()


def verify_model(file_path: Path, expected_sha256: str) -> bool:
    """Model dosyasının varlığını ve SHA-256 bütünlüğünü doğrular."""
    if not file_path.is_file():
        return False
    actual = compute_sha256(file_path)
    return actual == expected_sha256.lower()


def download_file(url: str, dest: Path, timeout: int = 120) -> None:
    """Dosyayı akış (streaming) yöntemiyle güvenli şekilde indirir."""
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    response = requests.get(url, stream=True, timeout=timeout, allow_redirects=True)
    response.raise_for_status()

    total_bytes = int(response.headers.get("content-length", 0))
    downloaded = 0

    with open(tmp_dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=1024 * 256):
            if not chunk:
                continue
            f.write(chunk)
            downloaded += len(chunk)
            if total_bytes > 0:
                pct = downloaded / total_bytes * 100
                mb_done = downloaded / (1024 * 1024)
                mb_total = total_bytes / (1024 * 1024)
                print(
                    f"\r  İndiriliyor: {mb_done:.2f} / {mb_total:.2f} MB ({pct:.1f}%)",
                    end="",
                    flush=True,
                )

    if total_bytes > 0:
        print()

    os.replace(tmp_dest, dest)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="OpenCV Zoo YuNet ve SFace ONNX modellerini indirir ve doğrular."
    )
    parser.add_argument(
        "--models-dir",
        default="models",
        help="Modellerin kaydedileceği klasör (varsayılan: models)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="İndirme yapmadan yalnızca mevcut modellerin bütünlüğünü kontrol eder.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Mevcut modeller geçerli olsa bile yeniden indirir.",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    all_ok = True
    for filename, meta in MODELS.items():
        target_path = models_dir / filename
        expected_sha = meta["sha256"]

        print(f"[MODEL] {filename} — {meta['description']}")

        if not args.force and verify_model(target_path, expected_sha):
            print(f"  [OK] Mevcut ve SHA-256 doğrulandı: {target_path}")
            continue

        if args.check:
            if not target_path.exists():
                print(f"  [EKSİK] Dosya bulunamadı: {target_path}")
            else:
                print(f"  [HATALI] SHA-256 uyuşmuyor: {target_path}")
            all_ok = False
            continue

        try:
            download_file(meta["url"], target_path)
        except Exception as exc:
            print(f"\n  [HATA] İndirme başarısız: {exc}")
            all_ok = False
            continue

        if verify_model(target_path, expected_sha):
            print(f"  [OK] İndirildi ve SHA-256 doğrulandı: {target_path}")
        else:
            print(f"  [HATA] İndirilen dosyanın SHA-256 özeti beklenen değerle eşleşmiyor!")
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
