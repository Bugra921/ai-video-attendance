"""
Bağımsız Windows Paketleme Betiği (build_exe.py)
PyInstaller kullanarak projeyi harici Python kurulumu gerektirmeyen
bağımsız bir Windows uygulamasına (.exe) dönüştürür.
"""

import os
import sys
import shutil
import subprocess


def prepare_environment():
    """Gerekli klasörlerin varlığını garanti altına alır."""
    folders = ["models", "data/ogrenci_yuzleri", "unknown_faces", "reports", "logs"]
    for f in folders:
        os.makedirs(f, exist_ok=True)


def check_models():
    """ONNX modellerinin varlığını kontrol eder."""
    yunet = "models/face_detection_yunet_2023mar.onnx"
    sface = "models/face_recognition_sface_2021dec.onnx"
    if not os.path.exists(yunet) or not os.path.exists(sface):
        print("HATA: Model dosyaları eksik! 'models/' klasöründe YuNet ve SFace modelleri bulunmalıdır.")
        return False
    return True


def run_build():
    """PyInstaller derlemesini çalıştırır."""
    print("=" * 60)
    print("AI Destekli Video Yoklama Sistemi - Windows EXE Paketleyici")
    print("=" * 60)

    prepare_environment()

    if not check_models():
        sys.exit(1)

    try:
        import PyInstaller
        print(f"PyInstaller sürümü: {PyInstaller.__version__}")
    except ImportError:
        print("PyInstaller bulunamadı, yükleniyor: pip install pyinstaller...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "yoklama.spec",
        "--clean",
        "-y"
    ]

    print(f"\nDerleme komutu çalıştırılıyor: {' '.join(cmd)}")
    ret = subprocess.call(cmd)

    if ret == 0:
        dist_dir = os.path.abspath("dist/AIVideoYoklama")
        internal_dir = os.path.join(dist_dir, "_internal")

        # PyInstaller 6+ datas klasörlerini _internal içine koyar;
        # models ve config.json'ı tek kopya olarak .exe yanına taşı
        if os.path.isdir(internal_dir):
            internal_models = os.path.join(internal_dir, "models")
            target_models = os.path.join(dist_dir, "models")
            if os.path.isdir(internal_models):
                if os.path.isdir(target_models):
                    shutil.rmtree(target_models)
                shutil.move(internal_models, target_models)

            internal_cfg = os.path.join(internal_dir, "config.json")
            target_cfg = os.path.join(dist_dir, "config.json")
            if os.path.isfile(internal_cfg):
                shutil.move(internal_cfg, target_cfg)

        # Kullanıcı belgelerini ve boş çalışma klasörlerini dağıtım paketine ekle
        for doc_name in ("README.md", "LICENSE", "SECURITY.md"):
            if os.path.isfile(doc_name):
                shutil.copy2(doc_name, os.path.join(dist_dir, doc_name))

        for runtime_dir in ("data/ogrenci_yuzleri", "unknown_faces", "reports", "logs"):
            os.makedirs(os.path.join(dist_dir, runtime_dir), exist_ok=True)

        print("\n" + "=" * 60)
        print("DERLEME BAŞARILI!")
        print(f"Paket dizini: {dist_dir}")
        print(f"Çalıştırılabilir dosya: {os.path.join(dist_dir, 'AIVideoYoklama.exe')}")
        print("=" * 60)

        # Kullanıcı dostu baslat.bat oluştur
        bat_path = os.path.join(dist_dir, "baslat.bat")
        with open(bat_path, "w", encoding="utf-8") as f:
            f.write("@echo off\n")
            f.write("chcp 65001 > nul\n")
            f.write("cd /d \"%~dp0\"\n")
            f.write("echo AI Destekli Video Yoklama Sistemi Baslatiliyor...\n")
            f.write("start \"\" \"%~dp0AIVideoYoklama.exe\"\n")
        print(f"Başlatıcı oluşturuldu: {bat_path}")
    else:
        print("\nDERLEME SIRASINDA HATA OLUŞTU!")
        sys.exit(ret)


if __name__ == "__main__":
    run_build()
