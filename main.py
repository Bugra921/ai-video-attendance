"""
Uygulama Giriş Noktası (main.py)
AI Destekli Video Tabanlı Yoklama Sistemi
Hem PySide6 grafik arayüzünü (GUI) hem de komut satırı (CLI) modunu destekler.
"""

import sys
import os
import logging
from logging.handlers import RotatingFileHandler

# PyInstaller ile paketlendiğinde çalışma dizinini çalıştırılabilir dosyanın klasörüne sabitle
if getattr(sys, "frozen", False):
    os.chdir(os.path.dirname(os.path.abspath(sys.executable)))

# Loglama dizini ve döner dosya (Rotating File) ayarları (max 10MB, 3 yedek)
os.makedirs("logs", exist_ok=True)
log_file = os.path.join("logs", "yoklama.log")

log_handler = RotatingFileHandler(log_file, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8")
log_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))

stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))

logging.basicConfig(
    level=logging.INFO,
    handlers=[log_handler, stream_handler]
)
logger = logging.getLogger("main")


def main():
    cli_commands = {"index-faces", "scan", "attendance", "export", "maintenance"}

    # 1. Komut Satırı (CLI) Modu Kontrolü
    if len(sys.argv) > 1:
        first_arg = sys.argv[1].lower()
        if first_arg in cli_commands or first_arg in ("--cli", "-c"):
            from app.cli import run_cli
            args_to_pass = sys.argv[2:] if first_arg in ("--cli", "-c") else sys.argv[1:]
            run_cli(args_to_pass)
            return

    # 2. Grafik Kullanıcı Arayüzü (PySide6 GUI) Modu
    logger.info("AI Video Yoklama grafik arayüzü başlatılıyor...")
    from PySide6.QtWidgets import QApplication
    from app.database import Database
    from app.main_window import MainWindow

    # Temel klasörleri doğrula
    os.makedirs("data", exist_ok=True)
    os.makedirs("unknown_faces", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    db = Database(db_path="data/yoklama.db")

    app = QApplication(sys.argv)
    app.setApplicationName("AI Video Yoklama")

    window = MainWindow(db=db, config_path="config.json")
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
