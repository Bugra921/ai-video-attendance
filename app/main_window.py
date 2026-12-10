"""
Ana Pencere Modülü (app/main_window.py)
PySide6 tabanlı modern ve duyarlı Türkçe kullanıcı arayüzü.
"""

import os
import sys
import json
import shutil
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFileDialog, QProgressBar, QTabWidget, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QSpinBox, QDoubleSpinBox,
    QCheckBox, QGroupBox, QLineEdit, QSplitter, QFrame, QDialog,
    QFormLayout, QProgressDialog, QTextEdit, QComboBox, QDialogButtonBox,
    QDateEdit
)
from PySide6.QtCore import Qt, QSize, QDate, QUrl
from PySide6.QtGui import QImage, QPixmap, QFont, QIcon, QDesktopServices, QColor

from app.video_scanner import (
    VideoScanWorker, parse_video_datetime, format_duration, get_video_duration_fast
)
from app.database import Database
from app.student_indexer import StudentIndexer, StudentIndexWorker, read_image_safe
from app.face_detector import FaceDetector
from app.face_recognizer import FaceRecognizer
from app.face_quality import FaceQualityAssessor
from app.attendance_service import AttendanceService
from app.report_exporter import ReportExporter

logger = logging.getLogger(__name__)


class AddStudentDialog(QDialog):
    """Yeni öğrenci ekleme ve opsiyonel yüz fotoğrafı kaydetme iletişim kutusu."""

    def __init__(self, db: Database, student_faces_dir: str, config: dict, parent=None):
        super().__init__(parent)
        self.db = db
        self.student_faces_dir = student_faces_dir
        self.config = config
        self.selected_photo_path = ""

        self.setWindowTitle("Yeni Öğrenci Ekle")
        self.resize(460, 380)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)

        self.txt_name = QLineEdit()
        self.txt_name.setPlaceholderText("Örn: Ahmet Yılmaz")
        form.addRow("Ad Soyad (*):", self.txt_name)

        self.txt_no = QLineEdit()
        self.txt_no.setPlaceholderText("Örn: 1042")
        form.addRow("Öğrenci No:", self.txt_no)

        self.txt_class = QLineEdit()
        self.txt_class.setPlaceholderText("Örn: 11-A")
        form.addRow("Sınıf / Şube:", self.txt_class)

        layout.addLayout(form)

        # Fotoğraf Seçim Grubu
        grp_photo = QGroupBox("Referans Yüz Fotoğrafı (İsteğe Bağlı)")
        photo_layout = QVBoxLayout(grp_photo)

        btn_row = QHBoxLayout()
        self.btn_browse = QPushButton("📁 Fotoğraf Seç")
        self.btn_browse.clicked.connect(self._on_browse_photo)
        btn_row.addWidget(self.btn_browse)

        self.lbl_photo_status = QLabel("Seçilmedi")
        self.lbl_photo_status.setStyleSheet("color: #94a3b8;")
        btn_row.addWidget(self.lbl_photo_status, 1)
        photo_layout.addLayout(btn_row)

        self.lbl_photo_preview = QLabel()
        self.lbl_photo_preview.setAlignment(Qt.AlignCenter)
        self.lbl_photo_preview.setMaximumHeight(90)
        photo_layout.addWidget(self.lbl_photo_preview)

        layout.addWidget(grp_photo)

        # Alt Butonlar
        btn_box = QHBoxLayout()
        btn_box.addStretch()

        self.btn_cancel = QPushButton("İptal")
        self.btn_cancel.setStyleSheet("background-color: #475569;")
        self.btn_cancel.clicked.connect(self.reject)
        btn_box.addWidget(self.btn_cancel)

        self.btn_save = QPushButton("💾 Kaydet")
        self.btn_save.setStyleSheet("background-color: #16a34a;")
        self.btn_save.clicked.connect(self._on_save)
        btn_box.addWidget(self.btn_save)

        layout.addLayout(btn_box)

    def _on_browse_photo(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Öğrenci Fotoğrafı Seç", "", "Resim Dosyaları (*.jpg *.jpeg *.png *.bmp *.webp)"
        )
        if file_path:
            img = read_image_safe(file_path)
            if img is None:
                QMessageBox.warning(self, "Hata", "Seçilen resim dosyası açılamadı!")
                return

            detector = FaceDetector(
                model_path=self.config.get("paths", {}).get("yunet_model", "models/face_detection_yunet_2023mar.onnx")
            )
            faces = detector.detect(img)
            if len(faces) == 0:
                QMessageBox.warning(self, "Yüz Bulunamadı", "Seçilen fotoğrafta hiç yüz tespit edilemedi. Lütfen net bir vesikalık/portre fotoğrafı seçin.")
                return
            elif len(faces) > 1:
                QMessageBox.warning(self, "Birden Fazla Yüz", f"Fotoğrafta {len(faces)} adet yüz tespit edildi. Referans fotoğraflarında yalnızca tek kişi bulunmalıdır.")
                return

            self.selected_photo_path = file_path
            self.lbl_photo_status.setText(f"✓ 1 Yüz Tespit Edildi (Güven: %{int(faces[0]['score']*100)})")
            self.lbl_photo_status.setStyleSheet("color: #10b981; font-weight: bold;")

            # Küçük thumbnail
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            q_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
            pix = QPixmap.fromImage(q_img).scaled(80, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.lbl_photo_preview.setPixmap(pix)

    def _on_save(self):
        name = self.txt_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Eksik Bilgi", "Lütfen öğrenci ad ve soyadını girin.")
            return

        student_no = self.txt_no.text().strip() or None
        class_name = self.txt_class.text().strip()

        student_id = self.db.add_student(full_name=name, student_no=student_no, class_name=class_name)

        if self.selected_photo_path and os.path.exists(self.selected_photo_path):
            folder_name = f"{student_no}_{name.replace(' ', '_')}" if student_no else name.replace(" ", "_")
            target_dir = os.path.join(self.student_faces_dir, folder_name)
            os.makedirs(target_dir, exist_ok=True)

            ext = os.path.splitext(self.selected_photo_path)[1]
            dest_file = os.path.join(target_dir, f"foto_1{ext}")
            shutil.copy2(self.selected_photo_path, dest_file)

            indexer = StudentIndexer(db=self.db, config=self.config)
            indexer.index_student_folder(target_dir, clear_existing=False)

        self.accept()


class AssignUnknownDialog(QDialog):
    """Bilinmeyen kişiyi mevcut bir öğrenciye atama iletişim kutusu."""

    def __init__(self, db: Database, unknown_data: dict, parent=None):
        super().__init__(parent)
        self.db = db
        self.unknown_data = unknown_data
        self.setWindowTitle("Mevcut Öğrenciye Ata")
        self.resize(420, 320)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        info_lbl = QLabel(f"Seçilen: <b>{self.unknown_data.get('temp_name', 'Bilinmeyen')}</b>")
        info_lbl.setStyleSheet("color: #38bdf8; font-size: 13px;")
        layout.addWidget(info_lbl)

        # Önizleme resmi
        photo_path = self.unknown_data.get("face_image_path", "")
        if photo_path and os.path.exists(photo_path):
            pix = QPixmap(photo_path)
            if not pix.isNull():
                lbl_img = QLabel()
                lbl_img.setAlignment(Qt.AlignCenter)
                lbl_img.setPixmap(pix.scaled(110, 110, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                lbl_img.setStyleSheet("border: 1px solid #334155; border-radius: 6px; padding: 2px;")
                layout.addWidget(lbl_img)

        # Öğrenci seçici
        lbl_select = QLabel("Eşleştirilecek Öğrenciyi Seçin:")
        layout.addWidget(lbl_select)

        self.cmb_students = QComboBox()
        self.students_list = self.db.list_students()
        for s in self.students_list:
            no_str = f" ({s['student_no']})" if s.get('student_no') else ""
            cls_str = f" - {s['class_name']}" if s.get('class_name') else ""
            self.cmb_students.addItem(f"{s['full_name']}{no_str}{cls_str}", s["id"])

        layout.addWidget(self.cmb_students)

        self.chk_add_encoding = QCheckBox("Bu yüzü öğrencinin tanıma modeline (vektör havuzuna) ekle")
        self.chk_add_encoding.setChecked(True)
        layout.addWidget(self.chk_add_encoding)

        # Butonlar
        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.button(QDialogButtonBox.Ok).setText("Eşleştirmeyi Onayla")
        btn_box.button(QDialogButtonBox.Cancel).setText("İptal")
        btn_box.accepted.connect(self._on_accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

    def _on_accept(self):
        if self.cmb_students.currentIndex() < 0:
            QMessageBox.warning(self, "Uyarı", "Lütfen bir öğrenci seçin.")
            return
        student_id = self.cmb_students.currentData()
        add_enc = self.chk_add_encoding.isChecked()
        self.db.assign_unknown_to_student(self.unknown_data["id"], student_id, add_to_encodings=add_enc)
        self.accept()


class AddStudentFromUnknownDialog(QDialog):
    """Bilinmeyen kişiyi doğrudan yeni bir öğrenci olarak sisteme kaydetme dialogu."""

    def __init__(self, db: Database, unknown_data: dict, student_faces_dir: str, config: dict, parent=None):
        super().__init__(parent)
        self.db = db
        self.unknown_data = unknown_data
        self.student_faces_dir = student_faces_dir
        self.config = config

        self.setWindowTitle("Bilinmeyen Kişiyi Yeni Öğrenci Olarak Kaydet")
        self.resize(440, 360)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        top_row = QHBoxLayout()
        photo_path = self.unknown_data.get("face_image_path", "")
        if photo_path and os.path.exists(photo_path):
            pix = QPixmap(photo_path)
            if not pix.isNull():
                lbl_img = QLabel()
                lbl_img.setPixmap(pix.scaled(90, 90, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                lbl_img.setStyleSheet("border: 1px solid #334155; border-radius: 4px;")
                top_row.addWidget(lbl_img)

        desc_lbl = QLabel(
            "Bu tespit edilen yüz, yeni bir öğrenci olarak kaydedilecek ve geçmiş "
            "tespitler bu öğrenciyle ilişkilendirilecektir."
        )
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        top_row.addWidget(desc_lbl, 1)
        layout.addLayout(top_row)

        form = QFormLayout()
        form.setSpacing(8)

        self.txt_name = QLineEdit()
        self.txt_name.setPlaceholderText("Örn: Mehmet Can")
        form.addRow("Ad Soyad (*):", self.txt_name)

        self.txt_no = QLineEdit()
        self.txt_no.setPlaceholderText("Örn: 1055")
        form.addRow("Öğrenci No:", self.txt_no)

        self.txt_class = QLineEdit()
        self.txt_class.setPlaceholderText("Örn: 10-B")
        form.addRow("Sınıf / Şube:", self.txt_class)

        layout.addLayout(form)

        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.button(QDialogButtonBox.Ok).setText("Öğrenciyi Kaydet ve Ata")
        btn_box.button(QDialogButtonBox.Cancel).setText("İptal")
        btn_box.accepted.connect(self._on_save)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

    def _on_save(self):
        name = self.txt_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Eksik Bilgi", "Lütfen öğrenci ad ve soyadını girin.")
            return

        student_no = self.txt_no.text().strip() or None
        class_name = self.txt_class.text().strip() or None

        st_id = self.db.add_student(full_name=name, student_no=student_no, class_name=class_name)

        photo_path = self.unknown_data.get("face_image_path", "")
        if photo_path and os.path.exists(photo_path):
            folder_name = f"{student_no}_{name.replace(' ', '_')}" if student_no else name.replace(" ", "_")
            target_dir = os.path.join(self.student_faces_dir, folder_name)
            os.makedirs(target_dir, exist_ok=True)
            ext = os.path.splitext(photo_path)[1]
            dest_file = os.path.join(target_dir, f"yuz_video{ext}")
            try:
                shutil.copy2(photo_path, dest_file)
            except Exception as e:
                logger.error(f"Fotoğraf kopyalanamadı: {e}")

        self.db.assign_unknown_to_student(self.unknown_data["id"], st_id, add_to_encodings=True)
        self.accept()


class EditAttendanceDialog(QDialog):
    """Öğretmenin öğrenci yoklama durumunu elle değiştirmesi için iletişim kutusu."""

    def __init__(self, full_name: str, date_str: str, current_status: str, current_notes: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Yoklama Durumunu Düzenle - {full_name}")
        self.resize(380, 240)
        self.selected_status = current_status
        self.entered_notes = current_notes

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        lbl_info = QLabel(f"<b>Öğrenci:</b> {full_name}<br><b>Tarih:</b> {date_str}")
        lbl_info.setStyleSheet("color: #38bdf8;")
        layout.addWidget(lbl_info)

        form = QFormLayout()
        self.cmb_status = QComboBox()
        self.cmb_status.addItems(["Geldi", "Geç Kaldı", "Gelmeyen", "İzinli", "Manuel"])
        idx = self.cmb_status.findText(current_status)
        if idx >= 0:
            self.cmb_status.setCurrentIndex(idx)
        form.addRow("Yeni Durum:", self.cmb_status)

        self.txt_notes = QLineEdit(current_notes)
        self.txt_notes.setPlaceholderText("Açıklama / Mazeret notu (opsiyonel)")
        form.addRow("Not / Mazeret:", self.txt_notes)
        layout.addLayout(form)

        btn_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btn_box.button(QDialogButtonBox.Ok).setText("Kaydet")
        btn_box.button(QDialogButtonBox.Cancel).setText("İptal")
        btn_box.accepted.connect(self._on_accept)
        btn_box.rejected.connect(self.reject)
        layout.addWidget(btn_box)

    def _on_accept(self):
        self.selected_status = self.cmb_status.currentText()
        self.entered_notes = self.txt_notes.text().strip()
        self.accept()



class MainWindow(QMainWindow):
    """Video Tabanlı Yoklama Sistemi Ana Kullanıcı Arayüzü."""

    def __init__(self, db: Database, config_path: str = "config.json"):
        super().__init__()
        self.db = db
        self.config_path = config_path
        self.config = self._load_config()
        self.scan_worker: VideoScanWorker = None
        self.index_worker: Optional[StudentIndexWorker] = None

        self.video_folder_path = self.config.get("paths", {}).get("video_dir", "")
        self.student_faces_folder_path = self.config.get("paths", {}).get("student_faces_dir", "data/ogrenci_yuzleri")
        self.video_files_list = []

        # Yoklama ve Raporlama Servisleri
        late_th = self.config.get("attendance", {}).get("late_threshold", "09:00:00")
        self.attendance_service = AttendanceService(db=self.db, late_threshold=late_th)
        reports_dir = self.config.get("paths", {}).get("reports_dir", "reports")
        self.report_exporter = ReportExporter(output_dir=reports_dir)

        self.setWindowTitle("AI Destekli Video Tabanlı Yoklama Sistemi")
        self.resize(1180, 780)
        self.setMinimumSize(960, 640)

        self._setup_style()
        self._init_ui()
        self._load_initial_data()

    def _load_config(self) -> dict:
        """Yapılandırma dosyasını yükler."""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Yapılandırma dosyası okunamadı: {e}")
        return {}

    def _save_config(self):
        """Mevcut ayarları config.json dosyasına kaydeder."""
        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
        except Exception as e:
            logger.error(f"Yapılandırma kaydedilemedi: {e}")

    def _setup_style(self):
        """Modern, göz yormayan arayüz stilini tanımlar."""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #0f172a;
                color: #f8fafc;
            }
            QWidget {
                color: #f1f5f9;
                font-family: 'Segoe UI', Tahoma, sans-serif;
                font-size: 13px;
            }
            QTabWidget::pane {
                border: 1px solid #334155;
                background: #1e293b;
                border-radius: 8px;
            }
            QTabBar::tab {
                background: #0f172a;
                color: #94a3b8;
                padding: 10px 20px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 4px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background: #1e293b;
                color: #38bdf8;
                border-bottom: 2px solid #38bdf8;
            }
            QTabBar::tab:hover {
                color: #e2e8f0;
            }
            QGroupBox {
                border: 1px solid #334155;
                border-radius: 8px;
                margin-top: 14px;
                padding: 12px;
                background-color: #1e293b;
                font-weight: bold;
                color: #38bdf8;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 14px;
                padding: 0 6px;
            }
            QPushButton {
                background-color: #2563eb;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 6px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #1d4ed8;
            }
            QPushButton:pressed {
                background-color: #1e40af;
            }
            QPushButton:disabled {
                background-color: #475569;
                color: #94a3b8;
            }
            QPushButton#btn-pause {
                background-color: #f59e0b;
            }
            QPushButton#btn-pause:hover {
                background-color: #d97706;
            }
            QPushButton#btn-stop {
                background-color: #ef4444;
            }
            QPushButton#btn-stop:hover {
                background-color: #dc2626;
            }
            QProgressBar {
                border: 1px solid #334155;
                border-radius: 6px;
                text-align: center;
                background-color: #0f172a;
                color: #f8fafc;
                font-weight: bold;
                height: 22px;
            }
            QProgressBar::chunk {
                background-color: #0ea5e9;
                border-radius: 5px;
            }
            QTableWidget {
                background-color: #0f172a;
                border: 1px solid #334155;
                gridline-color: #1e293b;
                border-radius: 6px;
            }
            QHeaderView::section {
                background-color: #1e293b;
                color: #94a3b8;
                padding: 6px;
                border: 1px solid #334155;
                font-weight: bold;
            }
            QLineEdit, QSpinBox, QDoubleSpinBox {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 6px;
                color: #f8fafc;
            }
            QLabel {
                color: #e2e8f0;
            }
        """)

    def _init_ui(self):
        """Arayüz sekmelerini ve bileşenlerini kurar."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(14, 14, 14, 14)
        main_layout.setSpacing(12)

        # Üst Bilgi Başlığı
        header_layout = QHBoxLayout()
        title_label = QLabel("📷 AI Destekli Video Yoklama Sistemi")
        title_font = QFont("Segoe UI", 16, QFont.Bold)
        title_label.setFont(title_font)
        title_label.setStyleSheet("color: #38bdf8;")
        header_layout.addWidget(title_label)

        header_layout.addStretch()
        self.lbl_cpu_status = QLabel("İşlemci: CPU (YuNet & SFace ONNX)")
        self.lbl_cpu_status.setStyleSheet("color: #10b981; font-weight: bold; padding: 4px 10px; background: #064e3b; border-radius: 4px;")
        header_layout.addWidget(self.lbl_cpu_status)
        main_layout.addLayout(header_layout)

        # Sekme Yöneticisi
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        # 6 Ana Sekme
        self.tab_scan = QWidget()
        self.tab_attendance = QWidget()
        self.tab_unknown = QWidget()
        self.tab_students = QWidget()
        self.tab_reports = QWidget()
        self.tab_settings = QWidget()

        self.tabs.addTab(self.tab_scan, "📹 Video ve Tarama")
        self.tabs.addTab(self.tab_attendance, "📋 Günlük Yoklama")
        self.tabs.addTab(self.tab_unknown, "❓ Tanınmayan Kişiler")
        self.tabs.addTab(self.tab_students, "👥 Öğrenci Yönetimi")
        self.tabs.addTab(self.tab_reports, "📊 Raporlar")
        self.tabs.addTab(self.tab_settings, "⚙️ Ayarlar")

        self._build_scan_tab()
        self._build_attendance_tab()
        self._build_unknown_tab()
        self._build_students_tab()
        self._build_reports_tab()
        self._build_settings_tab()

        # Alt Durum Çubuğu
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Sistem hazır. Lütfen video klasörünü seçin.")

    # ==================== 1. VİDEO VE TARAMA SEKMESİ ====================
    def _build_scan_tab(self):
        layout = QVBoxLayout(self.tab_scan)
        layout.setSpacing(10)
        layout.setContentsMargins(12, 12, 12, 12)

        # 1. Klasör Seçim Grubu
        grp_folders = QGroupBox("Klasör Seçimi")
        folders_layout = QHBoxLayout(grp_folders)
        folders_layout.setContentsMargins(10, 8, 10, 8)

        self.btn_select_video_dir = QPushButton("📁 Video Klasörü Seç")
        self.btn_select_video_dir.clicked.connect(self._on_select_video_folder)
        folders_layout.addWidget(self.btn_select_video_dir)

        folder_text = self.video_folder_path if self.video_folder_path else "Seçilmedi"
        self.lbl_video_folder = QLabel(f"Video Klasörü: {folder_text}")
        self.lbl_video_folder.setStyleSheet("color: #94a3b8;")
        folders_layout.addWidget(self.lbl_video_folder, 1)

        self.btn_select_faces_dir = QPushButton("👤 Öğrenci Klasörü Seç")
        self.btn_select_faces_dir.clicked.connect(self._on_select_student_faces_folder)
        folders_layout.addWidget(self.btn_select_faces_dir)

        self.lbl_faces_folder = QLabel(f"Öğrenci Yüzleri: {self.student_faces_folder_path}")
        self.lbl_faces_folder.setStyleSheet("color: #94a3b8;")
        folders_layout.addWidget(self.lbl_faces_folder, 1)

        layout.addWidget(grp_folders)

        # 2. Üst Bölüm: Tarama Kontrolleri (Sol) ve Canlı Kare Önizleme (Sağ) Yan Yana
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        # Sol: Tarama Kontrolleri ve İlerleme
        grp_controls = QGroupBox("Tarama Kontrolü ve İlerleme")
        ctrl_layout = QVBoxLayout(grp_controls)
        ctrl_layout.setSpacing(8)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        # 1. Buton: Bugünkü Kayıtları Tara (Birincil / Yeşil)
        self.btn_start_today = QPushButton("▶ Bugünkü Kayıtları Tara")
        self.btn_start_today.setStyleSheet("background-color: #16a34a; color: white; font-weight: bold; font-size: 13px; padding: 8px 14px;")
        self.btn_start_today.setToolTip("Yalnızca bugünün tarihine ait kamera kayıtlarını tespit eder ve tarar.")
        self.btn_start_today.clicked.connect(self._on_start_scan_today)
        btn_row.addWidget(self.btn_start_today)

        # 2. Buton: Tüm Kayıtları Tara (Mavi)
        self.btn_start_all = QPushButton("🔍 Tüm Kayıtları Tara")
        self.btn_start_all.setStyleSheet("background-color: #0284c7; color: white; font-weight: bold; font-size: 13px; padding: 8px 14px;")
        self.btn_start_all.setToolTip("Klasördeki tüm tarihli ve geçmiş video kayıtlarını tarar.")
        self.btn_start_all.clicked.connect(self._on_start_scan_all)
        btn_row.addWidget(self.btn_start_all)

        # Geriye dönük uyumluluk takma adı
        self.btn_start_scan = self.btn_start_today

        # Duraklat / Devam Ettir
        self.btn_pause_scan = QPushButton("⏸ Duraklat")
        self.btn_pause_scan.setObjectName("btn-pause")
        self.btn_pause_scan.setEnabled(False)
        self.btn_pause_scan.clicked.connect(self._on_pause_resume_scan)
        btn_row.addWidget(self.btn_pause_scan)

        # Durdur
        self.btn_stop_scan = QPushButton("⏹ Durdur")
        self.btn_stop_scan.setObjectName("btn-stop")
        self.btn_stop_scan.setEnabled(False)
        self.btn_stop_scan.clicked.connect(self._on_stop_scan)
        btn_row.addWidget(self.btn_stop_scan)

        btn_row.addStretch()
        ctrl_layout.addLayout(btn_row)

        # İlerleme Çubuğu
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        ctrl_layout.addWidget(self.progress_bar)

        # İstatistik Kartları Satırı
        stats_layout = QHBoxLayout()
        stats_layout.setSpacing(6)

        self.lbl_stat_processed = QLabel("İşlenen / Toplam: 0 / 0")
        self.lbl_stat_current = QLabel("Mevcut Video: -")
        self.lbl_stat_time = QLabel("Geçen Süre: 00:00")
        self.lbl_stat_errors = QLabel("Hata Sayısı: 0")

        for lbl in [self.lbl_stat_processed, self.lbl_stat_current, self.lbl_stat_time, self.lbl_stat_errors]:
            lbl.setStyleSheet("background: #0f172a; padding: 5px 10px; border-radius: 4px; border: 1px solid #334155; font-weight: bold; font-size: 11px;")
            stats_layout.addWidget(lbl)

        ctrl_layout.addLayout(stats_layout)
        top_row.addWidget(grp_controls, 1)

        # Sağ: Canlı Kare Önizleme Çerçevesi (Tabloyu daraltmaması için yukarı alındı)
        preview_frame = QFrame()
        preview_frame.setStyleSheet("background: #0f172a; border: 1px solid #334155; border-radius: 6px;")
        preview_frame.setFixedWidth(290)
        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(8, 6, 8, 6)
        preview_layout.setSpacing(4)

        preview_title = QLabel("📷 Canlı Kare Önizleme")
        preview_title.setStyleSheet("font-weight: bold; color: #38bdf8; font-size: 11px;")
        preview_layout.addWidget(preview_title)

        self.lbl_preview = QLabel("Önizleme Yok")
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setFixedHeight(120)
        self.lbl_preview.setStyleSheet("border: 1px dashed #475569; color: #64748b; font-size: 11px;")
        preview_layout.addWidget(self.lbl_preview)

        self.lbl_preview_info = QLabel("Zaman: - | Kare: -")
        self.lbl_preview_info.setStyleSheet("color: #94a3b8; font-size: 10px;")
        preview_layout.addWidget(self.lbl_preview_info)

        top_row.addWidget(preview_frame)
        layout.addLayout(top_row)

        # 3. Alt Bölüm: Tam Genişlikte Video Tablosu
        grp_table = QGroupBox("Bulunan Video Dosyaları ve Tarama Durumu")
        table_layout = QVBoxLayout(grp_table)
        table_layout.setContentsMargins(8, 8, 8, 8)
        table_layout.setSpacing(6)

        # Tablo Üst Araç Çubuğu: Filtre ve Yenileme
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Tablo Görünümü:"))

        self.cmb_filter = QComboBox()
        self.cmb_filter.addItems(["Tüm Videoları Göster", "Yalnızca Bugünkü Videoları Göster"])
        self.cmb_filter.currentIndexChanged.connect(self._on_table_filter_changed)
        filter_row.addWidget(self.cmb_filter)

        self.btn_refresh_videos = QPushButton("🔄 Listeyi Yenile")
        self.btn_refresh_videos.setStyleSheet("padding: 4px 10px;")
        self.btn_refresh_videos.clicked.connect(self._on_refresh_video_list)
        filter_row.addWidget(self.btn_refresh_videos)

        filter_row.addStretch()

        self.lbl_table_info = QLabel("0 video listeleniyor")
        self.lbl_table_info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        filter_row.addWidget(self.lbl_table_info)

        table_layout.addLayout(filter_row)

        # Video Listesi Tablosu
        self.table_videos = QTableWidget()
        self.table_videos.setColumnCount(5)
        self.table_videos.setHorizontalHeaderLabels(["Video Adı", "Süre", "Kayıt Tarihi", "Durum", "Dosya Yolu"])

        # Sütun genişliklerinin kullanıcı tarafından serbestçe değiştirilebilmesi (Interactive mode)
        header = self.table_videos.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        self.table_videos.setColumnWidth(0, 240)
        self.table_videos.setColumnWidth(1, 110)
        self.table_videos.setColumnWidth(2, 160)
        self.table_videos.setColumnWidth(3, 240)
        self.table_videos.setColumnWidth(4, 280)
        self.table_videos.setAlternatingRowColors(True)

        table_layout.addWidget(self.table_videos, 1)
        layout.addWidget(grp_table, 1)

    # ==================== 2. GÜNLÜK YOKLAMA SEKMESİ ====================
    def _build_attendance_tab(self):
        layout = QVBoxLayout(self.tab_attendance)
        layout.setSpacing(10)

        # Üst Filtreleme Araç Çubuğu
        top_bar = QHBoxLayout()

        top_bar.addWidget(QLabel("Tarih:"))
        self.date_att_filter = QDateEdit()
        self.date_att_filter.setCalendarPopup(True)
        self.date_att_filter.setDate(QDate.currentDate())
        self.date_att_filter.dateChanged.connect(self._refresh_attendance_table)
        top_bar.addWidget(self.date_att_filter)

        top_bar.addWidget(QLabel("Sınıf:"))
        self.cmb_att_class = QComboBox()
        self.cmb_att_class.addItem("Tüm Sınıflar")
        self.cmb_att_class.currentTextChanged.connect(self._refresh_attendance_table)
        top_bar.addWidget(self.cmb_att_class)

        top_bar.addWidget(QLabel("Durum:"))
        self.cmb_att_status = QComboBox()
        self.cmb_att_status.addItems(["Tümü", "Geldi", "Geç Kaldı", "Gelmeyen", "İzinli"])
        self.cmb_att_status.currentTextChanged.connect(self._refresh_attendance_table)
        top_bar.addWidget(self.cmb_att_status)

        btn_recalc = QPushButton("🔄 Yoklamayı Yeniden Hesapla")
        btn_recalc.setStyleSheet("background-color: #0284c7; font-weight: bold;")
        btn_recalc.clicked.connect(self._on_recalculate_attendance)
        top_bar.addWidget(btn_recalc)

        btn_edit = QPushButton("✏️ Durumu Düzenle")
        btn_edit.setStyleSheet("background-color: #d97706; font-weight: bold;")
        btn_edit.clicked.connect(self._on_edit_attendance_status)
        top_bar.addWidget(btn_edit)

        top_bar.addStretch()

        btn_quick_excel = QPushButton("📊 Excel")
        btn_quick_excel.setStyleSheet("background-color: #15803d; font-size: 12px; padding: 6px 12px;")
        btn_quick_excel.clicked.connect(self._on_export_excel_current)
        top_bar.addWidget(btn_quick_excel)

        btn_quick_csv = QPushButton("📄 CSV")
        btn_quick_csv.setStyleSheet("background-color: #334155; font-size: 12px; padding: 6px 12px;")
        btn_quick_csv.clicked.connect(self._on_export_csv_current)
        top_bar.addWidget(btn_quick_csv)

        layout.addLayout(top_bar)

        # İstatistik Özet Kartları Satırı
        stats_layout = QHBoxLayout()
        self.lbl_att_stat_total = QLabel("Toplam Öğrenci: 0")
        self.lbl_att_stat_present = QLabel("Geldi: 0")
        self.lbl_att_stat_late = QLabel("Geç Kaldı: 0")
        self.lbl_att_stat_absent = QLabel("Gelmeyen: 0")
        self.lbl_att_stat_rate = QLabel("Katılım Oranı: %0.0")

        self.lbl_att_stat_total.setStyleSheet("background: #0f172a; padding: 6px 12px; border-radius: 4px; border: 1px solid #334155; font-weight: bold;")
        self.lbl_att_stat_present.setStyleSheet("background: #064e3b; color: #34d399; padding: 6px 12px; border-radius: 4px; border: 1px solid #059669; font-weight: bold;")
        self.lbl_att_stat_late.setStyleSheet("background: #451a03; color: #fbbf24; padding: 6px 12px; border-radius: 4px; border: 1px solid #d97706; font-weight: bold;")
        self.lbl_att_stat_absent.setStyleSheet("background: #450a0a; color: #f87171; padding: 6px 12px; border-radius: 4px; border: 1px solid #dc2626; font-weight: bold;")
        self.lbl_att_stat_rate.setStyleSheet("background: #0c4a6e; color: #38bdf8; padding: 6px 12px; border-radius: 4px; border: 1px solid #0284c7; font-weight: bold;")

        for lbl in [self.lbl_att_stat_total, self.lbl_att_stat_present, self.lbl_att_stat_late, self.lbl_att_stat_absent, self.lbl_att_stat_rate]:
            stats_layout.addWidget(lbl)
        stats_layout.addStretch()
        layout.addLayout(stats_layout)

        # Yoklama Tablosu
        self.table_attendance = QTableWidget()
        self.table_attendance.setColumnCount(10)
        self.table_attendance.setHorizontalHeaderLabels([
            "No", "Adı Soyadı", "Sınıf", "Tarih", "Durum",
            "İlk Görülme", "Son Görülme", "Görülme Sayısı", "Ort. Skor", "Notlar"
        ])
        header_att = self.table_attendance.horizontalHeader()
        header_att.setSectionResizeMode(QHeaderView.Interactive)
        header_att.setStretchLastSection(True)
        self.table_attendance.setColumnWidth(0, 60)
        self.table_attendance.setColumnWidth(1, 160)
        self.table_attendance.setColumnWidth(2, 80)
        self.table_attendance.setColumnWidth(3, 100)
        self.table_attendance.setColumnWidth(4, 90)
        self.table_attendance.setColumnWidth(5, 100)
        self.table_attendance.setColumnWidth(6, 100)
        self.table_attendance.setColumnWidth(7, 100)
        self.table_attendance.setColumnWidth(8, 80)
        self.table_attendance.setColumnWidth(9, 150)
        self.table_attendance.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_attendance.setSelectionMode(QTableWidget.SingleSelection)
        self.table_attendance.doubleClicked.connect(self._on_edit_attendance_status)
        layout.addWidget(self.table_attendance)

    # ==================== 3. TANINMAYAN KİŞİLER SEKMESİ ====================
    def _build_unknown_tab(self):
        layout = QVBoxLayout(self.tab_unknown)

        # Üst Araç Çubuğu
        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("İnceleme Durumu Filtresi:"))
        self.cmb_unknown_filter = QComboBox()
        self.cmb_unknown_filter.addItems(["Tümü", "Bekliyor", "Onaylandı", "Ziyaretçi", "Yoksayıldı"])
        self.cmb_unknown_filter.currentTextChanged.connect(self._refresh_unknown_table)
        top_bar.addWidget(self.cmb_unknown_filter)

        self.btn_refresh_unknown = QPushButton("🔄 Listeyi Yenile")
        self.btn_refresh_unknown.clicked.connect(self._refresh_unknown_table)
        top_bar.addWidget(self.btn_refresh_unknown)
        top_bar.addStretch()
        layout.addLayout(top_bar)

        splitter = QSplitter(Qt.Horizontal)

        # Sol Panel: Bilinmeyen Kişiler Tablosu
        self.table_unknown = QTableWidget()
        self.table_unknown.setColumnCount(6)
        self.table_unknown.setHorizontalHeaderLabels([
            "ID", "Geçici İsim", "Kaynak Video", "İlk Görülme", "Tespit Sayısı", "Durum"
        ])
        header_unk = self.table_unknown.horizontalHeader()
        header_unk.setSectionResizeMode(QHeaderView.Interactive)
        header_unk.setStretchLastSection(True)
        self.table_unknown.setColumnWidth(0, 50)
        self.table_unknown.setColumnWidth(1, 140)
        self.table_unknown.setColumnWidth(2, 180)
        self.table_unknown.setColumnWidth(3, 140)
        self.table_unknown.setColumnWidth(4, 100)
        self.table_unknown.setColumnWidth(5, 100)
        self.table_unknown.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_unknown.setSelectionMode(QTableWidget.SingleSelection)
        self.table_unknown.itemSelectionChanged.connect(self._on_unknown_selected)
        splitter.addWidget(self.table_unknown)

        # Sağ Panel: Önizleme ve Karar Kartı
        card_frame = QFrame()
        card_frame.setStyleSheet("background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 12px;")
        card_layout = QVBoxLayout(card_frame)

        card_title = QLabel("Kişi İnceleme ve Karar Kartı")
        card_title.setStyleSheet("font-weight: bold; color: #38bdf8; font-size: 14px;")
        card_layout.addWidget(card_title)

        # Yüz Önizleme
        self.lbl_unknown_preview = QLabel("Yüz Fotoğrafı Yok")
        self.lbl_unknown_preview.setAlignment(Qt.AlignCenter)
        self.lbl_unknown_preview.setFixedSize(180, 180)
        self.lbl_unknown_preview.setStyleSheet(
            "border: 2px dashed #475569; border-radius: 8px; background-color: #1e293b; color: #64748b;"
        )
        preview_container = QHBoxLayout()
        preview_container.addStretch()
        preview_container.addWidget(self.lbl_unknown_preview)
        preview_container.addStretch()
        card_layout.addLayout(preview_container)

        self.lbl_unknown_info = QLabel("Tablodan incelenecek bir kişi seçin.")
        self.lbl_unknown_info.setStyleSheet("color: #cbd5e1; font-size: 12px; margin-top: 8px;")
        self.lbl_unknown_info.setWordWrap(True)
        card_layout.addWidget(self.lbl_unknown_info)

        card_layout.addSpacing(10)

        # Eylem Butonları
        self.btn_assign_to_student = QPushButton("🎓 Mevcut Öğrenciye Ata")
        self.btn_assign_to_student.setStyleSheet("background-color: #15803d; font-weight: bold; padding: 8px;")
        self.btn_assign_to_student.clicked.connect(self._on_assign_unknown_to_student)
        self.btn_assign_to_student.setEnabled(False)
        card_layout.addWidget(self.btn_assign_to_student)

        self.btn_create_student_from_unknown = QPushButton("➕ Yeni Öğrenci Olarak Kaydet")
        self.btn_create_student_from_unknown.setStyleSheet("background-color: #0369a1; font-weight: bold; padding: 8px;")
        self.btn_create_student_from_unknown.clicked.connect(self._on_create_student_from_unknown)
        self.btn_create_student_from_unknown.setEnabled(False)
        card_layout.addWidget(self.btn_create_student_from_unknown)

        self.btn_mark_visitor = QPushButton("👤 Ziyaretçi Olarak Onayla")
        self.btn_mark_visitor.setStyleSheet("background-color: #b45309; padding: 8px;")
        self.btn_mark_visitor.clicked.connect(self._on_mark_unknown_visitor)
        self.btn_mark_visitor.setEnabled(False)
        card_layout.addWidget(self.btn_mark_visitor)

        self.btn_mark_ignored = QPushButton("🚫 Yoksay / Yanlış Tespit")
        self.btn_mark_ignored.setStyleSheet("background-color: #475569; padding: 8px;")
        self.btn_mark_ignored.clicked.connect(self._on_mark_unknown_ignored)
        self.btn_mark_ignored.setEnabled(False)
        card_layout.addWidget(self.btn_mark_ignored)

        card_layout.addStretch()
        splitter.addWidget(card_frame)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        layout.addWidget(splitter)

    # ==================== 4. ÖĞRENCİ YÖNETİMİ SEKMESİ ====================
    def _build_students_tab(self):
        layout = QVBoxLayout(self.tab_students)
        top_row = QHBoxLayout()

        self.btn_add_student = QPushButton("➕ Yeni Öğrenci Ekle")
        self.btn_add_student.clicked.connect(self._on_add_student)

        self.btn_reindex_faces = QPushButton("🔄 Yüz Fotoğraflarını İndeksle")
        self.btn_reindex_faces.setStyleSheet("background-color: #0284c7;")
        self.btn_reindex_faces.clicked.connect(self._on_reindex_faces)

        self.btn_delete_student = QPushButton("🗑️ Seçileni Sil")
        self.btn_delete_student.setStyleSheet("background-color: #ef4444;")
        self.btn_delete_student.clicked.connect(self._on_delete_student)

        self.btn_open_faces_folder = QPushButton("📂 Fotoğraf Klasörünü Aç")
        self.btn_open_faces_folder.setStyleSheet("background-color: #475569;")
        self.btn_open_faces_folder.clicked.connect(self._on_open_faces_folder)

        top_row.addWidget(self.btn_add_student)
        top_row.addWidget(self.btn_reindex_faces)
        top_row.addWidget(self.btn_delete_student)
        top_row.addWidget(self.btn_open_faces_folder)
        top_row.addStretch()
        layout.addLayout(top_row)

        self.table_students = QTableWidget()
        self.table_students.setColumnCount(5)
        self.table_students.setHorizontalHeaderLabels(["ID", "Numara", "Ad Soyad", "Sınıf", "Yüz Vektörü Sayısı"])
        header_stu = self.table_students.horizontalHeader()
        header_stu.setSectionResizeMode(QHeaderView.Interactive)
        header_stu.setStretchLastSection(True)
        self.table_students.setColumnWidth(0, 60)
        self.table_students.setColumnWidth(1, 120)
        self.table_students.setColumnWidth(2, 220)
        self.table_students.setColumnWidth(3, 120)
        self.table_students.setColumnWidth(4, 160)
        self.table_students.setSelectionBehavior(QTableWidget.SelectRows)
        self.table_students.setSelectionMode(QTableWidget.SingleSelection)
        layout.addWidget(self.table_students)

    # ==================== 5. RAPORLAR SEKMESİ ====================
    def _build_reports_tab(self):
        layout = QVBoxLayout(self.tab_reports)
        layout.setSpacing(12)

        grp_params = QGroupBox("Rapor Kapsamı ve Filtreler")
        params_layout = QHBoxLayout(grp_params)

        params_layout.addWidget(QLabel("Başlangıç Tarihi:"))
        self.rep_start_date = QDateEdit()
        self.rep_start_date.setCalendarPopup(True)
        self.rep_start_date.setDate(QDate.currentDate().addDays(-7))
        params_layout.addWidget(self.rep_start_date)

        params_layout.addWidget(QLabel("Bitiş Tarihi:"))
        self.rep_end_date = QDateEdit()
        self.rep_end_date.setCalendarPopup(True)
        self.rep_end_date.setDate(QDate.currentDate())
        params_layout.addWidget(self.rep_end_date)

        params_layout.addWidget(QLabel("Sınıf:"))
        self.rep_cmb_class = QComboBox()
        self.rep_cmb_class.addItem("Tüm Sınıflar")
        params_layout.addWidget(self.rep_cmb_class)

        btn_preview_report = QPushButton("👁️ Raporu Önizle")
        btn_preview_report.clicked.connect(self._on_preview_report)
        params_layout.addWidget(btn_preview_report)

        params_layout.addStretch()

        self.btn_export_excel = QPushButton("📊 Excel (.xlsx) Olarak İndir")
        self.btn_export_excel.setStyleSheet("background-color: #15803d; font-weight: bold; padding: 9px 18px;")
        self.btn_export_excel.clicked.connect(self._on_export_excel)
        params_layout.addWidget(self.btn_export_excel)

        self.btn_export_csv = QPushButton("📄 CSV (.csv) Olarak İndir")
        self.btn_export_csv.setStyleSheet("background-color: #0369a1; font-weight: bold; padding: 9px 18px;")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        params_layout.addWidget(self.btn_export_csv)

        layout.addWidget(grp_params)

        # Rapor Önizleme Tablosu
        self.table_reports_preview = QTableWidget()
        self.table_reports_preview.setColumnCount(10)
        self.table_reports_preview.setHorizontalHeaderLabels([
            "No", "Adı Soyadı", "Sınıf", "Tarih", "Durum",
            "İlk Görülme", "Son Görülme", "Görülme Sayısı", "Ort. Skor", "Notlar"
        ])
        header_rep = self.table_reports_preview.horizontalHeader()
        header_rep.setSectionResizeMode(QHeaderView.Interactive)
        header_rep.setStretchLastSection(True)
        self.table_reports_preview.setColumnWidth(0, 60)
        self.table_reports_preview.setColumnWidth(1, 160)
        self.table_reports_preview.setColumnWidth(2, 80)
        self.table_reports_preview.setColumnWidth(3, 100)
        self.table_reports_preview.setColumnWidth(4, 90)
        self.table_reports_preview.setColumnWidth(5, 100)
        self.table_reports_preview.setColumnWidth(6, 100)
        self.table_reports_preview.setColumnWidth(7, 100)
        self.table_reports_preview.setColumnWidth(8, 80)
        self.table_reports_preview.setColumnWidth(9, 150)
        self.table_reports_preview.setSelectionBehavior(QTableWidget.SelectRows)
        layout.addWidget(self.table_reports_preview)

    # ==================== 6. AYARLAR SEKMESİ ====================
    def _build_settings_tab(self):
        layout = QVBoxLayout(self.tab_settings)

        grp_scan_settings = QGroupBox("Video Tarama Ayarları")
        scan_layout = QVBoxLayout(grp_scan_settings)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Varsayılan Örnekleme Aralığı (Saniye):"))
        self.spn_sample_interval = QDoubleSpinBox()
        self.spn_sample_interval.setRange(0.2, 10.0)
        self.spn_sample_interval.setSingleStep(0.5)
        self.spn_sample_interval.setValue(self.config.get("video_scanner", {}).get("sample_interval_sec", 1.0))
        row1.addWidget(self.spn_sample_interval)
        row1.addStretch()
        scan_layout.addLayout(row1)

        self.chk_high_freq = QCheckBox("Sık Örnekleme Modu (0.5 saniye - Hızlı hareketler için)")
        self.chk_high_freq.setChecked(self.config.get("video_scanner", {}).get("high_frequency_mode", False))
        scan_layout.addWidget(self.chk_high_freq)

        layout.addWidget(grp_scan_settings)

        # Model ve Eşik Değerleri
        grp_model_settings = QGroupBox("Model ve Eşleşme Eşikleri")
        model_layout = QVBoxLayout(grp_model_settings)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("YuNet Yüz Tespit Güven Eşiği (0.1 - 1.0):"))
        self.spn_det_thresh = QDoubleSpinBox()
        self.spn_det_thresh.setRange(0.1, 1.0)
        self.spn_det_thresh.setSingleStep(0.05)
        self.spn_det_thresh.setValue(self.config.get("detection", {}).get("score_threshold", 0.60))
        row2.addWidget(self.spn_det_thresh)
        row2.addStretch()
        model_layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("SFace Kosinüs Eşleşme Eşiği (Varsayılan: 0.363):"))
        self.spn_rec_thresh = QDoubleSpinBox()
        self.spn_rec_thresh.setRange(0.1, 1.0)
        self.spn_rec_thresh.setSingleStep(0.02)
        self.spn_rec_thresh.setValue(self.config.get("recognition", {}).get("cosine_threshold", 0.363))
        row3.addWidget(self.spn_rec_thresh)
        row3.addStretch()
        model_layout.addLayout(row3)

        row4 = QHBoxLayout()
        row4.addWidget(QLabel("Belirsizlik Emniyet Marjı (0.01 - 0.20, Varsayılan: 0.05):"))
        self.spn_ambiguity = QDoubleSpinBox()
        self.spn_ambiguity.setRange(0.01, 0.20)
        self.spn_ambiguity.setSingleStep(0.01)
        self.spn_ambiguity.setDecimals(3)
        self.spn_ambiguity.setValue(self.config.get("recognition", {}).get("ambiguity_margin", 0.05))
        row4.addWidget(self.spn_ambiguity)
        row4.addStretch()
        model_layout.addLayout(row4)

        layout.addWidget(grp_model_settings)


        # KVKK ve Güvenlik Bildirimi
        grp_security = QGroupBox("Güvenlik ve KVKK Bilgilendirmesi")
        sec_layout = QVBoxLayout(grp_security)
        lbl_kvkk = QLabel(
            "ÖNEMLİ HUKUKİ BİLGİLENDİRME:\n"
            "Bu yazılım kapsamında işlenen yüz görüntüleri ve biyometrik veriler, 6698 sayılı Kişisel Verilerin Korunması Kanunu (KVKK) "
            "uyarınca özel nitelikli kişisel veri kapsamındadır.\n"
            "- Veriler yalnızca okul ortamında yoklama amacıyla işlenmeli ve yetkisiz üçüncü şahıslarla paylaşılmamalıdır.\n"
            "- İlgili kişilerin (öğrenci ve velilerin) aydınlatılması ve gerekli yasal izinlerin alınması okul yönetiminin sorumluluğundadır.\n"
            "- Veriler yerel olarak saklanmakta olup harici bir bulut sunucusuna gönderilmemektedir."
        )
        lbl_kvkk.setWordWrap(True)
        lbl_kvkk.setStyleSheet("color: #facc15; font-size: 12px; line-height: 1.4;")
        sec_layout.addWidget(lbl_kvkk)
        layout.addWidget(grp_security)

        btn_save_settings = QPushButton("💾 Ayarları Kaydet")
        btn_save_settings.clicked.connect(self._on_save_settings)
        layout.addWidget(btn_save_settings)
        layout.addStretch()

    # ==================== OLAY DİNLEYİCİLERİ VE EYLEMLER ====================
    def _on_select_video_folder(self):
        start_dir = self.video_folder_path if (self.video_folder_path and os.path.exists(self.video_folder_path)) else ""
        folder = QFileDialog.getExistingDirectory(self, "Taranacak Video Klasörünü Seç", start_dir)
        if folder:
            self.video_folder_path = folder
            self.lbl_video_folder.setText(f"Video Klasörü: {folder}")
            self.config.setdefault("paths", {})["video_dir"] = folder
            self._save_config()
            self._scan_folder_for_videos(folder)

    def _on_select_student_faces_folder(self):
        start_dir = self.student_faces_folder_path if (self.student_faces_folder_path and os.path.exists(self.student_faces_folder_path)) else ""
        folder = QFileDialog.getExistingDirectory(self, "Öğrenci Yüz Fotoğrafları Klasörünü Seç", start_dir)
        if folder:
            self.student_faces_folder_path = folder
            self.lbl_faces_folder.setText(f"Öğrenci Yüzleri: {folder}")
            self.config.setdefault("paths", {})["student_faces_dir"] = folder
            self._save_config()

    def _scan_folder_for_videos(self, folder: str):
        """Klasördeki desteklenen video dosyalarını bulur ve tabloya listeler."""
        if not folder or not os.path.exists(folder):
            self.video_files_list = []
            if hasattr(self, "table_videos"):
                self.table_videos.setRowCount(0)
            if hasattr(self, "lbl_table_info"):
                self.lbl_table_info.setText("0 video listeleniyor")
            return

        supported_exts = tuple(self.config.get("video_scanner", {}).get("supported_extensions", [".mp4", ".avi", ".mkv", ".mov", ".wmv", ".m4v"]))
        found_videos = []

        for root, _, files in os.walk(folder):
            for file in sorted(files):
                if file.lower().endswith(supported_exts):
                    found_videos.append(os.path.normpath(os.path.join(root, file)))

        self.video_files_list = found_videos
        self._populate_video_table()

    def _on_refresh_video_list(self):
        """Video klasörünü yeniden tarayarak listeyi günceller."""
        if self.video_folder_path and os.path.exists(self.video_folder_path):
            self._scan_folder_for_videos(self.video_folder_path)
            self.status_bar.showMessage("Video listesi yenilendi.")
        else:
            QMessageBox.information(self, "Bilgi", "Lütfen önce geçerli bir video klasörü seçin.")

    def _on_table_filter_changed(self):
        """Tablo filtre seçimi değiştiğinde listeyi filtreye göre günceller."""
        self._populate_video_table()

    def _populate_video_table(self):
        """Mevcut video listesini filtreye göre tabloya yazar ve tarih/süre bilgilerini doldurur."""
        if not hasattr(self, "table_videos"):
            return

        filter_today_only = False
        if hasattr(self, "cmb_filter") and self.cmb_filter.currentIndex() == 1:
            filter_today_only = True

        today = datetime.now().date()
        videos_to_show = []

        for path in self.video_files_list:
            dt, _ = parse_video_datetime(path)
            db_v = self.db.get_video_by_path(path)
            if db_v and db_v.get("record_timestamp"):
                try:
                    dt = datetime.strptime(str(db_v["record_timestamp"])[:10], "%Y-%m-%d")
                except Exception:
                    pass

            if filter_today_only:
                if dt.date() == today:
                    videos_to_show.append((path, dt, db_v))
            else:
                videos_to_show.append((path, dt, db_v))

        self.table_videos.setRowCount(len(videos_to_show))

        for row, (path, dt, db_v) in enumerate(videos_to_show):
            name = os.path.basename(path)

            # 1. Süre Hesaplama / Getirme
            dur_str = "-"
            if db_v and db_v.get("duration_sec", 0) > 0:
                dur_str = format_duration(db_v["duration_sec"])
            else:
                fast_dur = get_video_duration_fast(path)
                if fast_dur > 0:
                    dur_str = format_duration(fast_dur)

            # 2. Kayıt Tarihi
            date_str = dt.strftime("%Y-%m-%d %H:%M:%S") if dt else "-"
            if db_v and db_v.get("record_timestamp"):
                date_str = str(db_v["record_timestamp"])

            # 3. Durum
            status_str = "Bekliyor"
            if db_v and db_v.get("scan_status") == "Tamamlandı":
                faces = db_v.get("detected_faces_count", 0)
                status_str = f"Tamamlandı ({faces} yüz)"
            elif db_v and db_v.get("scan_status"):
                status_str = db_v.get("scan_status")

            item_name = QTableWidgetItem(name)
            item_dur = QTableWidgetItem(dur_str)
            item_date = QTableWidgetItem(date_str)
            item_status = QTableWidgetItem(status_str)
            item_path = QTableWidgetItem(path)

            # Renklendirme
            if "Tamamlandı" in status_str:
                item_status.setForeground(QColor("#4ade80"))
            elif "Hata" in status_str:
                item_status.setForeground(QColor("#f87171"))

            self.table_videos.setItem(row, 0, item_name)
            self.table_videos.setItem(row, 1, item_dur)
            self.table_videos.setItem(row, 2, item_date)
            self.table_videos.setItem(row, 3, item_status)
            self.table_videos.setItem(row, 4, item_path)

        if hasattr(self, "lbl_table_info"):
            filter_text = "bugünkü" if filter_today_only else "toplam"
            self.lbl_table_info.setText(f"{len(videos_to_show)} {filter_text} video listeleniyor")

        self.lbl_stat_processed.setText(f"İşlenen / Toplam: 0 / {len(videos_to_show)}")
        self.status_bar.showMessage(f"{len(self.video_files_list)} video bulundu ({len(videos_to_show)} gösteriliyor).")

    def _on_start_scan_today(self):
        """Sadece bugünün tarihine ait videoları bulur ve taramayı başlatır."""
        if not self.video_files_list:
            QMessageBox.warning(self, "Uyarı", "Lütfen önce taranacak video dosyalarının bulunduğu bir klasör seçin.")
            return

        today = datetime.now().date()
        today_videos = []

        for path in self.video_files_list:
            dt = None
            db_v = self.db.get_video_by_path(path)
            if db_v and db_v.get("record_timestamp"):
                try:
                    dt = datetime.strptime(str(db_v["record_timestamp"])[:10], "%Y-%m-%d").date()
                except Exception:
                    pass
            if dt is None:
                parsed_dt, _ = parse_video_datetime(path)
                dt = parsed_dt.date()
            if dt == today:
                today_videos.append(path)

        if not today_videos:
            today_str = datetime.now().strftime("%d.%m.%Y")
            QMessageBox.warning(
                self,
                "Bugüne Ait Kayıt Yok",
                f"Seçilen klasörde bugüne ({today_str}) ait video kaydı bulunamadı!\n\n"
                f"Geçmiş kayıtları incelemek isterseniz 'Tüm Kayıtları Tara' butonunu kullanabilirsiniz."
            )
            return

        self._start_scan_worker(today_videos, description=f"Bugünün videoları ({len(today_videos)} video)")

    def _on_start_scan_all(self):
        """Klasördeki tüm videolar için tarama başlatır."""
        if not self.video_files_list:
            QMessageBox.warning(self, "Uyarı", "Lütfen önce taranacak video dosyalarının bulunduğu bir klasör seçin.")
            return

        self._start_scan_worker(self.video_files_list, description=f"Tüm videolar ({len(self.video_files_list)} video)")

    def _on_start_scan(self):
        """Varsayılan başlat butonu eylemi: bugünkü videoları tarar."""
        self._on_start_scan_today()

    def _start_scan_worker(self, videos_to_scan: List[str], description: str = ""):
        """VideoScanWorker'ı seçilen video listesiyle çalıştırır."""
        if self.scan_worker and self.scan_worker.isRunning():
            QMessageBox.information(self, "Bilgi", "Tarama işlemi zaten devam ediyor.")
            return

        # Ayarları güncelle
        self.config["video_scanner"]["sample_interval_sec"] = self.spn_sample_interval.value()
        self.config["video_scanner"]["high_frequency_mode"] = self.chk_high_freq.isChecked()

        # Tablodaki taranacak satırların durumunu 'Bekliyor' olarak işaretle (eğer tamamlanmamışsa)
        for row in range(self.table_videos.rowCount()):
            path_item = self.table_videos.item(row, 4)
            if path_item and path_item.text() in videos_to_scan:
                status_item = self.table_videos.item(row, 3)
                if status_item and not ("Tamamlandı" in status_item.text()):
                    self.table_videos.setItem(row, 3, QTableWidgetItem("Bekliyor"))

        self.scan_worker = VideoScanWorker(
            video_files=videos_to_scan,
            db=self.db,
            config=self.config
        )

        self.scan_worker.progress_signal.connect(self._on_scan_progress)
        self.scan_worker.video_started_signal.connect(self._on_video_started)
        self.scan_worker.frame_preview_signal.connect(self._on_frame_preview)
        self.scan_worker.video_finished_signal.connect(self._on_video_finished)
        self.scan_worker.all_completed_signal.connect(self._on_scan_all_completed)
        self.scan_worker.error_signal.connect(self._on_scan_error)

        self.btn_start_today.setEnabled(False)
        self.btn_start_all.setEnabled(False)
        if hasattr(self, "btn_start_scan"):
            self.btn_start_scan.setEnabled(False)
        self.btn_pause_scan.setEnabled(True)
        self.btn_pause_scan.setText("⏸ Duraklat")
        self.btn_stop_scan.setEnabled(True)

        self.progress_bar.setValue(0)
        self.lbl_stat_processed.setText(f"İşlenen / Toplam: 0 / {len(videos_to_scan)}")
        self.status_bar.showMessage(f"Tarama başlatıldı: {description}...")
        self.scan_worker.start()

    def _on_pause_resume_scan(self):
        if not self.scan_worker:
            return

        if self.scan_worker.is_paused():
            self.scan_worker.resume()
            self.btn_pause_scan.setText("⏸ Duraklat")
            self.status_bar.showMessage("Tarama devam ediyor...")
        else:
            self.scan_worker.pause()
            self.btn_pause_scan.setText("▶ Devam Ettir")
            self.status_bar.showMessage("Tarama duraklatıldı.")

    def _on_stop_scan(self):
        if not self.scan_worker:
            return

        reply = QMessageBox.question(
            self, "Onay", "Taramayı durdurmak istediğinize emin misiniz?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.scan_worker.cancel()
            self.btn_pause_scan.setEnabled(False)
            self.btn_stop_scan.setEnabled(False)
            self.btn_start_today.setEnabled(True)
            self.btn_start_all.setEnabled(True)
            if hasattr(self, "btn_start_scan"):
                self.btn_start_scan.setEnabled(True)

            # Tabloda işlenmekte olan satırı durduruldu olarak güncelle
            for row in range(self.table_videos.rowCount()):
                status_item = self.table_videos.item(row, 3)
                if status_item and "İşleniyor" in status_item.text():
                    item = QTableWidgetItem("Durduruldu")
                    item.setForeground(QColor("#fbbf24"))
                    self.table_videos.setItem(row, 3, item)

            self.status_bar.showMessage("Tarama kullanıcı tarafından durduruldu.")

    def _on_scan_progress(self, data: dict):
        self.progress_bar.setValue(data.get("percentage", 0))
        self.lbl_stat_processed.setText(f"İşlenen / Toplam: {data.get('processed_count', 0)} / {data.get('total_count', 0)}")
        self.lbl_stat_errors.setText(f"Hata Sayısı: {data.get('error_count', 0)}")
        self.lbl_stat_current.setText(f"Mevcut Video: {data.get('current_video', '-')}")

        elapsed_sec = int(data.get("elapsed_sec", 0))
        mins, secs = divmod(elapsed_sec, 60)
        self.lbl_stat_time.setText(f"Geçen Süre: {mins:02d}:{secs:02d}")

    def _on_video_started(self, file_name: str, current_idx: int, total_count: int):
        self.status_bar.showMessage(f"İşleniyor ({current_idx}/{total_count}): {file_name}")
        for row in range(self.table_videos.rowCount()):
            row_file = self.table_videos.item(row, 0).text() if self.table_videos.item(row, 0) else ""
            if row_file == file_name:
                item = QTableWidgetItem("İşleniyor...")
                item.setForeground(QColor("#38bdf8"))
                self.table_videos.setItem(row, 3, item)
                break

    def _on_video_finished(self, file_name: str, meta: dict):
        v_path = meta.get("video_path", "")
        for row in range(self.table_videos.rowCount()):
            row_file = self.table_videos.item(row, 0).text() if self.table_videos.item(row, 0) else ""
            row_path = self.table_videos.item(row, 4).text() if self.table_videos.item(row, 4) else ""
            if (v_path and row_path == v_path) or (row_file == file_name):
                # Süre güncelle
                dur_sec = meta.get('duration_sec', 0)
                if dur_sec > 0:
                    self.table_videos.setItem(row, 1, QTableWidgetItem(format_duration(dur_sec)))

                # Tarih güncelle
                rec_ts = meta.get("record_timestamp")
                if rec_ts:
                    self.table_videos.setItem(row, 2, QTableWidgetItem(str(rec_ts)))

                faces_count = meta.get("detected_faces", 0)
                matched = meta.get("matched_faces", 0)
                ambig = meta.get("ambiguous_faces", 0)

                if meta.get("already_completed"):
                    status_str = f"Tamamlandı (Önceden taranmış - {faces_count} yüz)"
                elif matched > 0 or ambig > 0:
                    status_str = f"Tamamlandı ({matched} eşleşti, {ambig} belirsiz / {faces_count} yüz)"
                else:
                    status_str = f"Tamamlandı ({faces_count} yüz)"

                item_status = QTableWidgetItem(status_str)
                item_status.setForeground(QColor("#4ade80"))
                self.table_videos.setItem(row, 3, item_status)
                break

    def _on_scan_error(self, file_name: str, err_msg: str):
        for row in range(self.table_videos.rowCount()):
            row_file = self.table_videos.item(row, 0).text() if self.table_videos.item(row, 0) else ""
            if row_file == file_name:
                item = QTableWidgetItem("Hata Oluştu")
                item.setToolTip(err_msg)
                item.setForeground(QColor("#f87171"))
                self.table_videos.setItem(row, 3, item)
                break

    def _on_scan_all_completed(self, summary: dict):
        self.btn_start_today.setEnabled(True)
        self.btn_start_all.setEnabled(True)
        if hasattr(self, "btn_start_scan"):
            self.btn_start_scan.setEnabled(True)
        self.btn_pause_scan.setEnabled(False)
        self.btn_stop_scan.setEnabled(False)
        self.status_bar.showMessage(f"Tarama bitti! Toplam: {summary.get('processed_videos', 0)} video işlendi.")

        # Tabloda asılı kalan herhangi bir 'İşleniyor...' satırını temizle
        for row in range(self.table_videos.rowCount()):
            status_item = self.table_videos.item(row, 3)
            if status_item and "İşleniyor" in status_item.text():
                item = QTableWidgetItem("Tamamlandı")
                item.setForeground(QColor("#4ade80"))
                self.table_videos.setItem(row, 3, item)

        QMessageBox.information(
            self, "Tarama Tamamlandı",
            f"Tüm videolar başarıyla işlendi.\n"
            f"Toplam Video: {summary.get('total_videos', 0)}\n"
            f"Tamamlanan: {summary.get('processed_videos', 0)}\n"
            f"Hata Oluşan: {summary.get('error_videos', 0)}\n"
            f"Toplam Süre: {summary.get('elapsed_sec', 0):.1f} saniye"
        )
        self._refresh_attendance_table()
        self._refresh_unknown_table()

    def _on_frame_preview(self, frame, video_name: str, timestamp_sec: float):
        """Gelen OpenCV BGR karesini PySide6 QPixmap'e çevirip önizleme alanında gösterir."""
        try:
            import cv2
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img).scaled(
                self.lbl_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.lbl_preview.setPixmap(pixmap)
            mins, secs = divmod(int(timestamp_sec), 60)
            self.lbl_preview_info.setText(f"Video: {video_name} | Zaman: {mins:02d}:{secs:02d}")
        except Exception as e:
            logger.debug(f"Önizleme güncelleme hatası: {e}")

    def _on_save_settings(self):
        self.config.setdefault("paths", {})["video_dir"] = self.video_folder_path
        self.config.setdefault("video_scanner", {})["sample_interval_sec"] = self.spn_sample_interval.value()
        self.config["video_scanner"]["high_frequency_mode"] = self.chk_high_freq.isChecked()
        self.config.setdefault("detection", {})["score_threshold"] = self.spn_det_thresh.value()
        self.config.setdefault("recognition", {})["cosine_threshold"] = self.spn_rec_thresh.value()
        self.config.setdefault("recognition", {})["ambiguity_margin"] = self.spn_ambiguity.value()
        self._save_config()
        QMessageBox.information(self, "Başarılı", "Ayarlar başarıyla kaydedildi.")

    def _load_initial_data(self):
        self._refresh_class_dropdowns()
        self._refresh_students_table()
        self._refresh_attendance_table()
        self._refresh_unknown_table()
        self._on_preview_report()

        # Kayıtlı video klasörü varsa otomatik tara ve tabloyu doldur
        if self.video_folder_path and os.path.exists(self.video_folder_path):
            self.lbl_video_folder.setText(f"Video Klasörü: {self.video_folder_path}")
            self._scan_folder_for_videos(self.video_folder_path)

    def _refresh_class_dropdowns(self):
        """Sınıf filtre combo kutularını veritabanındaki sınıflarla doldurur."""
        classes = self.db.list_classes()
        current_att = self.cmb_att_class.currentText() if hasattr(self, "cmb_att_class") else "Tüm Sınıflar"
        current_rep = self.rep_cmb_class.currentText() if hasattr(self, "rep_cmb_class") else "Tüm Sınıflar"

        if hasattr(self, "cmb_att_class"):
            self.cmb_att_class.blockSignals(True)
            self.cmb_att_class.clear()
            self.cmb_att_class.addItem("Tüm Sınıflar")
            for c in classes:
                self.cmb_att_class.addItem(c)
            idx = self.cmb_att_class.findText(current_att)
            if idx >= 0:
                self.cmb_att_class.setCurrentIndex(idx)
            self.cmb_att_class.blockSignals(False)

        if hasattr(self, "rep_cmb_class"):
            self.rep_cmb_class.blockSignals(True)
            self.rep_cmb_class.clear()
            self.rep_cmb_class.addItem("Tüm Sınıflar")
            for c in classes:
                self.rep_cmb_class.addItem(c)
            idx = self.rep_cmb_class.findText(current_rep)
            if idx >= 0:
                self.rep_cmb_class.setCurrentIndex(idx)
            self.rep_cmb_class.blockSignals(False)

    def _refresh_students_table(self):
        students = self.db.list_students()
        self.table_students.setRowCount(len(students))
        for row, s in enumerate(students):
            self.table_students.setItem(row, 0, QTableWidgetItem(str(s["id"])))
            self.table_students.setItem(row, 1, QTableWidgetItem(s["student_no"] or "-"))
            self.table_students.setItem(row, 2, QTableWidgetItem(s["full_name"]))
            self.table_students.setItem(row, 3, QTableWidgetItem(s["class_name"] or "-"))
            self.table_students.setItem(row, 4, QTableWidgetItem(str(s.get("encoding_count", 0))))
        self._refresh_class_dropdowns()

    def _display_attendance_records(self, table: QTableWidget, records: List[dict]):
        """Yoklama kayıtlarını renk kodlu ve biçimlendirilmiş olarak tabloya yerleştirir."""
        table.setRowCount(len(records))
        status_colors = {
            "Geldi": ("#34d399", "#064e3b"),
            "Geç Kaldı": ("#fbbf24", "#451a03"),
            "Gelmeyen": ("#f87171", "#450a0a"),
            "İzinli": ("#60a5fa", "#1e3a8a"),
            "Manuel": ("#c084fc", "#3b0764")
        }

        for row, r in enumerate(records):
            table.setItem(row, 0, QTableWidgetItem(str(r.get("student_no") or "-")))
            table.setItem(row, 1, QTableWidgetItem(r.get("full_name") or "-"))
            table.setItem(row, 2, QTableWidgetItem(r.get("class_name") or "-"))
            table.setItem(row, 3, QTableWidgetItem(r.get("date") or "-"))

            status_str = r.get("review_status") or "Geldi"
            item_status = QTableWidgetItem(status_str)
            item_status.setTextAlignment(Qt.AlignCenter)
            if status_str in status_colors:
                fg, bg = status_colors[status_str]
                item_status.setForeground(QColor(fg))
                item_status.setBackground(QColor(bg))
            table.setItem(row, 4, item_status)

            table.setItem(row, 5, QTableWidgetItem(r.get("first_seen_time") or "--:--:--"))
            table.setItem(row, 6, QTableWidgetItem(r.get("last_seen_time") or "--:--:--"))
            table.setItem(row, 7, QTableWidgetItem(str(r.get("total_sightings", 0))))

            score = r.get("average_match_score", 0.0)
            score_str = f"{score:.3f}" if isinstance(score, (int, float)) and score > 0 else "-"
            table.setItem(row, 8, QTableWidgetItem(score_str))
            table.setItem(row, 9, QTableWidgetItem(r.get("notes") or ""))

    def _refresh_attendance_table(self):
        """Günlük yoklama tablosunu filtrelerle tazeleyip istatistik kartlarını günceller."""
        date_str = self.date_att_filter.date().toString("yyyy-MM-dd")
        cls_filter = self.cmb_att_class.currentText()
        st_filter = self.cmb_att_status.currentText()

        records = self.attendance_service.get_daily_attendance(
            date_str=date_str,
            class_filter=cls_filter if cls_filter != "Tüm Sınıflar" else None,
            status_filter=st_filter if st_filter != "Tümü" else None
        )

        self._display_attendance_records(self.table_attendance, records)

        # İstatistikleri güncelle
        summary = self.attendance_service.get_attendance_summary(
            date_str=date_str,
            class_filter=cls_filter if cls_filter != "Tüm Sınıflar" else None
        )
        self.lbl_att_stat_total.setText(f"Toplam Öğrenci: {summary['total_students']}")
        self.lbl_att_stat_present.setText(f"Geldi: {summary['present_count']}")
        self.lbl_att_stat_late.setText(f"Geç Kaldı: {summary['late_count']}")
        self.lbl_att_stat_absent.setText(f"Gelmeyen: {summary['absent_count']}")
        self.lbl_att_stat_rate.setText(f"Katılım: %{summary['attendance_rate']}")

    def _on_recalculate_attendance(self):
        """Belirtilen gün için yoklamayı tespit kayıtlarından yeniden hesaplar."""
        date_str = self.date_att_filter.date().toString("yyyy-MM-dd")
        cls_filter = self.cmb_att_class.currentText()
        self.attendance_service.generate_daily_attendance(
            date_str=date_str,
            class_filter=cls_filter if cls_filter != "Tüm Sınıflar" else None,
            force_recalculate=True
        )
        self._refresh_attendance_table()
        self.status_bar.showMessage(f"{date_str} tarihli yoklama başarıyla hesaplandı.", 4000)

    def _on_edit_attendance_status(self):
        """Seçili öğrencinin yoklama durumunu elle değiştirme iletişim kutusunu açar."""
        selected_row = self.table_attendance.currentRow()
        if selected_row < 0:
            QMessageBox.information(self, "Bilgi", "Lütfen tablodan durumu düzenlenecek bir öğrenci seçin.")
            return

        date_str = self.table_attendance.item(selected_row, 3).text()
        full_name = self.table_attendance.item(selected_row, 1).text()
        current_status = self.table_attendance.item(selected_row, 4).text()
        current_notes = self.table_attendance.item(selected_row, 9).text()

        student = self.db.get_student_by_name(full_name)
        if not student:
            QMessageBox.warning(self, "Hata", "Öğrenci kaydı bulunamadı.")
            return

        dlg = EditAttendanceDialog(
            full_name=full_name,
            date_str=date_str,
            current_status=current_status,
            current_notes=current_notes,
            parent=self
        )
        if dlg.exec() == QDialog.Accepted:
            self.attendance_service.update_attendance_manual(
                student_id=student["id"],
                date_str=date_str,
                review_status=dlg.selected_status,
                notes=dlg.entered_notes
            )
            self._refresh_attendance_table()
            self.status_bar.showMessage(f"{full_name} yoklama durumu güncellendi: {dlg.selected_status}", 4000)

    def _on_export_excel_current(self):
        """Mevcut günlük yoklama listesini hızlıca Excel'e aktarır."""
        date_str = self.date_att_filter.date().toString("yyyy-MM-dd")
        cls_filter = self.cmb_att_class.currentText()
        records = self.attendance_service.get_daily_attendance(
            date_str=date_str,
            class_filter=cls_filter if cls_filter != "Tüm Sınıflar" else None
        )
        if not records:
            QMessageBox.information(self, "Bilgi", "Dışa aktarılacak yoklama kaydı bulunamadı.")
            return

        default_name = f"yoklama_{date_str}.xlsx"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Excel Raporunu Kaydet",
            os.path.join(self.report_exporter.output_dir, default_name),
            "Excel Dosyaları (*.xlsx)"
        )
        if file_path:
            summary = self.attendance_service.get_attendance_summary(
                date_str=date_str,
                class_filter=cls_filter if cls_filter != "Tüm Sınıflar" else None
            )
            out_path = self.report_exporter.export_attendance_to_excel(
                records=records,
                filename_or_path=file_path,
                summary_stats=summary,
                title=f"GÜNLÜK YOKLAMA RAPORU ({date_str})"
            )
            QMessageBox.information(self, "Başarılı", f"Excel raporu oluşturuldu:\n\n{out_path}")

    def _on_export_csv_current(self):
        """Mevcut günlük yoklama listesini hızlıca CSV'ye aktarır."""
        date_str = self.date_att_filter.date().toString("yyyy-MM-dd")
        cls_filter = self.cmb_att_class.currentText()
        records = self.attendance_service.get_daily_attendance(
            date_str=date_str,
            class_filter=cls_filter if cls_filter != "Tüm Sınıflar" else None
        )
        if not records:
            QMessageBox.information(self, "Bilgi", "Dışa aktarılacak yoklama kaydı bulunamadı.")
            return

        default_name = f"yoklama_{date_str}.csv"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "CSV Raporunu Kaydet",
            os.path.join(self.report_exporter.output_dir, default_name),
            "CSV Dosyaları (*.csv)"
        )
        if file_path:
            out_path = self.report_exporter.export_attendance_to_csv(
                records=records,
                filename_or_path=file_path
            )
            QMessageBox.information(self, "Başarılı", f"CSV raporu oluşturuldu:\n\n{out_path}")

    def _on_preview_report(self):
        """Raporlar sekmesinde tarih aralığına göre kayıtları önizler."""
        start_date = self.rep_start_date.date().toString("yyyy-MM-dd")
        end_date = self.rep_end_date.date().toString("yyyy-MM-dd")
        cls_filter = self.rep_cmb_class.currentText()

        records = self.attendance_service.get_date_range_attendance(
            start_date=start_date,
            end_date=end_date,
            class_filter=cls_filter if cls_filter != "Tüm Sınıflar" else None
        )
        self._display_attendance_records(self.table_reports_preview, records)

    def _on_export_excel(self):
        """Raporlar sekmesinden seçilen tarih aralığını Excel'e aktarır."""
        start_date = self.rep_start_date.date().toString("yyyy-MM-dd")
        end_date = self.rep_end_date.date().toString("yyyy-MM-dd")
        cls_filter = self.rep_cmb_class.currentText()

        records = self.attendance_service.get_date_range_attendance(
            start_date=start_date,
            end_date=end_date,
            class_filter=cls_filter if cls_filter != "Tüm Sınıflar" else None
        )
        if not records:
            QMessageBox.information(self, "Bilgi", "Seçilen tarih aralığında kayıt bulunamadı.")
            return

        default_name = f"yoklama_raporu_{start_date}_{end_date}.xlsx"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Excel Raporunu Kaydet",
            os.path.join(self.report_exporter.output_dir, default_name),
            "Excel Dosyaları (*.xlsx)"
        )
        if file_path:
            summary = {
                "total_students": len(records),
                "present_count": sum(1 for r in records if r.get("review_status") == "Geldi"),
                "late_count": sum(1 for r in records if r.get("review_status") == "Geç Kaldı"),
                "absent_count": sum(1 for r in records if r.get("review_status") == "Gelmeyen"),
                "excused_count": sum(1 for r in records if r.get("review_status") in ("İzinli", "Manuel")),
                "class_name": cls_filter
            }
            att_cnt = summary["present_count"] + summary["late_count"]
            summary["attendance_rate"] = round((att_cnt / len(records) * 100.0), 1) if records else 0.0

            out_path = self.report_exporter.export_attendance_to_excel(
                records=records,
                filename_or_path=file_path,
                summary_stats=summary,
                title=f"YOKLAMA RAPORU ({start_date} - {end_date})"
            )
            QMessageBox.information(self, "Başarılı", f"Excel raporu kaydedildi:\n\n{out_path}")

    def _on_export_csv(self):
        """Raporlar sekmesinden seçilen tarih aralığını CSV'ye aktarır."""
        start_date = self.rep_start_date.date().toString("yyyy-MM-dd")
        end_date = self.rep_end_date.date().toString("yyyy-MM-dd")
        cls_filter = self.rep_cmb_class.currentText()

        records = self.attendance_service.get_date_range_attendance(
            start_date=start_date,
            end_date=end_date,
            class_filter=cls_filter if cls_filter != "Tüm Sınıflar" else None
        )
        if not records:
            QMessageBox.information(self, "Bilgi", "Seçilen tarih aralığında kayıt bulunamadı.")
            return

        default_name = f"yoklama_raporu_{start_date}_{end_date}.csv"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "CSV Raporunu Kaydet",
            os.path.join(self.report_exporter.output_dir, default_name),
            "CSV Dosyaları (*.csv)"
        )
        if file_path:
            out_path = self.report_exporter.export_attendance_to_csv(
                records=records,
                filename_or_path=file_path
            )
            QMessageBox.information(self, "Başarılı", f"CSV raporu kaydedildi:\n\n{out_path}")

    # ==================== ÖĞRENCİ YÖNETİMİ VE İNDEKSLEME EYLEMLERİ ====================

    def _on_add_student(self):
        """Yeni öğrenci ekleme dialogunu açar."""
        dlg = AddStudentDialog(
            db=self.db,
            student_faces_dir=self.student_faces_folder_path,
            config=self.config,
            parent=self
        )
        if dlg.exec() == QDialog.Accepted:
            self._refresh_students_table()
            self.status_bar.showMessage("Öğrenci başarıyla eklendi.")

    def _on_reindex_faces(self):
        """Öğrenci yüz fotoğraflarını arka planda tarayıp özellik vektörlerini SQLite'a yazar."""
        if not os.path.exists(self.student_faces_folder_path):
            folder = QFileDialog.getExistingDirectory(self, "Öğrenci Yüz Fotoğrafları Klasörünü Seç")
            if folder:
                self.student_faces_folder_path = folder
                self.lbl_faces_folder.setText(f"Öğrenci Yüzleri: {folder}")
            else:
                return

        if self.index_worker and self.index_worker.isRunning():
            QMessageBox.information(self, "Bilgi", "İndeksleme işlemi zaten devam ediyor.")
            return

        self.btn_reindex_faces.setEnabled(False)
        self.btn_reindex_faces.setText("⏳ İndeksleniyor...")
        self.status_bar.showMessage("Öğrenci fotoğrafları taranıyor ve yüz özellikleri çıkarılıyor...")

        self.index_worker = StudentIndexWorker(
            base_folder_path=self.student_faces_folder_path,
            db=self.db,
            config=self.config,
            parent=self
        )
        self.index_worker.progress_signal.connect(self._on_index_progress)
        self.index_worker.finished_signal.connect(self._on_index_finished)
        self.index_worker.error_signal.connect(self._on_index_error)
        self.index_worker.start()

    def _on_index_progress(self, current: int, total: int, student_name: str):
        self.status_bar.showMessage(f"İndeksleniyor ({current}/{total}): {student_name}")

    def _on_index_finished(self, summary: dict):
        self.btn_reindex_faces.setEnabled(True)
        self.btn_reindex_faces.setText("🔄 Yüz Fotoğraflarını İndeksle")
        self._refresh_students_table()

        total_st = summary.get("total_students_found", 0)
        indexed_st = summary.get("indexed_students_count", 0)
        total_photos = summary.get("total_photos_processed", 0)
        encodings = summary.get("successful_encodings", 0)
        warnings = summary.get("warnings", [])

        status_text = f"İndeksleme tamamlandı: {indexed_st}/{total_st} öğrenci, {encodings} yüz vektörü kaydedildi."
        self.status_bar.showMessage(status_text)

        msg = (
            f"Öğrenci Yüz Fotoğrafları İndekslendi!\n\n"
            f"• Taranan Öğrenci Klasörü: {total_st}\n"
            f"• Başarıyla İndekslenen Öğrenci: {indexed_st}\n"
            f"• İncelenen Fotoğraf Sayısı: {total_photos}\n"
            f"• Kaydedilen Yüz Vektörü: {encodings}\n"
        )

        if warnings:
            msg += f"\n⚠️ DİKKAT EDİLMESİ GEREKEN UYARILAR ({len(warnings)} Adet):\n"
            for w in warnings[:10]:
                msg += f" - [{w['student']}] {w['message']}\n"
            if len(warnings) > 10:
                msg += f" ... ve {len(warnings) - 10} adet daha uyarı.\n"

        QMessageBox.information(self, "İndeksleme Raporu", msg)

    def _on_index_error(self, err_msg: str):
        self.btn_reindex_faces.setEnabled(True)
        self.btn_reindex_faces.setText("🔄 Yüz Fotoğraflarını İndeksle")
        self.status_bar.showMessage("İndeksleme hatası oluştu.")
        QMessageBox.critical(self, "İndeksleme Hatası", f"İndeksleme sırasında bir hata oluştu:\n{err_msg}")

    def _on_delete_student(self):
        """Seçilen öğrenciyi veritabanından siler."""
        curr_row = self.table_students.currentRow()
        if curr_row < 0:
            QMessageBox.warning(self, "Uyarı", "Lütfen silmek istediğiniz öğrenciyi tablodan seçin.")
            return

        student_id = int(self.table_students.item(curr_row, 0).text())
        student_name = self.table_students.item(curr_row, 2).text()

        reply = QMessageBox.question(
            self, "Öğrenciyi Sil",
            f"'{student_name}' adlı öğrenciyi ve kayıtlı tüm yüz vektörlerini silmek istediğinize emin misiniz?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.db.delete_student(student_id)
            self._refresh_students_table()
            self.status_bar.showMessage(f"'{student_name}' silindi.")

    def _on_open_faces_folder(self):
        """Öğrenci fotoğrafları klasörünü Windows Gezgini'nde açar."""
        path = os.path.abspath(self.student_faces_folder_path)
        os.makedirs(path, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    # ==================== TANINMAYAN KİŞİLER İNCELEME EYLEMLERİ ====================

    def _refresh_unknown_table(self):
        """Bilinmeyen kişiler tablosunu seçilen filtreye göre günceller."""
        filter_status = self.cmb_unknown_filter.currentText()
        people = self.db.list_unknown_people(review_status=filter_status)
        self.table_unknown.setRowCount(len(people))

        for row, p in enumerate(people):
            self.table_unknown.setItem(row, 0, QTableWidgetItem(str(p["id"])))
            self.table_unknown.setItem(row, 1, QTableWidgetItem(p["temp_name"]))
            self.table_unknown.setItem(row, 2, QTableWidgetItem(p.get("video_name") or "-"))
            self.table_unknown.setItem(row, 3, QTableWidgetItem(p.get("first_seen_timestamp") or "-"))
            self.table_unknown.setItem(row, 4, QTableWidgetItem(str(p.get("sighting_count", 1))))

            status_item = QTableWidgetItem(p.get("review_status", "Bekliyor"))
            st = p.get("review_status", "Bekliyor")
            if st == "Bekliyor":
                status_item.setForeground(Qt.yellow)
            elif st == "Onaylandı":
                status_item.setForeground(Qt.green)
            elif st == "Ziyaretçi":
                status_item.setForeground(Qt.cyan)
            elif st == "Yoksayıldı":
                status_item.setForeground(Qt.gray)

            self.table_unknown.setItem(row, 5, status_item)

        # Kartı sıfırla
        self.lbl_unknown_preview.setText("Yüz Fotoğrafı Yok")
        self.lbl_unknown_preview.setPixmap(QPixmap())
        self.lbl_unknown_info.setText("Tablodan incelenecek bir kişi seçin.")
        self.btn_assign_to_student.setEnabled(False)
        self.btn_create_student_from_unknown.setEnabled(False)
        self.btn_mark_visitor.setEnabled(False)
        self.btn_mark_ignored.setEnabled(False)

    def _on_unknown_selected(self):
        """Tablodan bir bilinmeyen kişi seçildiğinde sağdaki önizleme kartını günceller."""
        curr_row = self.table_unknown.currentRow()
        if curr_row < 0:
            return

        unknown_id = int(self.table_unknown.item(curr_row, 0).text())
        person = self.db.get_unknown_person(unknown_id)
        if not person:
            return

        # Fotoğrafı yükle
        photo_path = person.get("face_image_path", "")
        if photo_path and os.path.exists(photo_path):
            pix = QPixmap(photo_path)
            if not pix.isNull():
                self.lbl_unknown_preview.setPixmap(
                    pix.scaled(self.lbl_unknown_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
            else:
                self.lbl_unknown_preview.setText("Resim Yüklenemedi")
        else:
            self.lbl_unknown_preview.setText("Dosya Bulunamadı")

        # Bilgi etiketini güncelle
        st = person.get("review_status", "Bekliyor")
        assigned = person.get("assigned_student_name")
        assigned_str = f"<br>• <b>Atanan Öğrenci:</b> {assigned}" if assigned else ""

        self.lbl_unknown_info.setText(
            f"<b>{person.get('temp_name')}</b><br>"
            f"• <b>İlk Tespit:</b> {person.get('first_seen_timestamp') or '-'} ({person.get('video_name') or 'Video'})<br>"
            f"• <b>Toplam Görülme:</b> {person.get('sighting_count', 1)} kare<br>"
            f"• <b>Durum:</b> {st}{assigned_str}"
        )

        # Butonları etkinleştir
        is_pending = (st == "Bekliyor")
        self.btn_assign_to_student.setEnabled(True)
        self.btn_create_student_from_unknown.setEnabled(True)
        self.btn_mark_visitor.setEnabled(is_pending)
        self.btn_mark_ignored.setEnabled(is_pending)

    def _on_assign_unknown_to_student(self):
        """Seçilen bilinmeyen kişiyi mevcut bir öğrenciye atar."""
        curr_row = self.table_unknown.currentRow()
        if curr_row < 0:
            return
        unknown_id = int(self.table_unknown.item(curr_row, 0).text())
        person = self.db.get_unknown_person(unknown_id)
        if not person:
            return

        dlg = AssignUnknownDialog(db=self.db, unknown_data=person, parent=self)
        if dlg.exec() == QDialog.Accepted:
            self._refresh_unknown_table()
            self._refresh_attendance_table()
            self._refresh_students_table()
            self.status_bar.showMessage(f"'{person['temp_name']}' başarıyla öğrenciye atandı.")

    def _on_create_student_from_unknown(self):
        """Seçilen bilinmeyen kişiyi yeni bir öğrenci olarak sisteme kaydeder."""
        curr_row = self.table_unknown.currentRow()
        if curr_row < 0:
            return
        unknown_id = int(self.table_unknown.item(curr_row, 0).text())
        person = self.db.get_unknown_person(unknown_id)
        if not person:
            return

        dlg = AddStudentFromUnknownDialog(
            db=self.db,
            unknown_data=person,
            student_faces_dir=self.student_faces_folder_path,
            config=self.config,
            parent=self
        )
        if dlg.exec() == QDialog.Accepted:
            self._refresh_unknown_table()
            self._refresh_students_table()
            self._refresh_attendance_table()
            self.status_bar.showMessage("Yeni öğrenci kaydedildi ve bilinmeyen kişi eşleştirildi.")

    def _on_mark_unknown_visitor(self):
        """Seçilen bilinmeyen kişiyi ziyaretçi olarak işaretler."""
        curr_row = self.table_unknown.currentRow()
        if curr_row < 0:
            return
        unknown_id = int(self.table_unknown.item(curr_row, 0).text())
        self.db.mark_unknown_as_visitor(unknown_id)
        self._refresh_unknown_table()
        self.status_bar.showMessage("Kişi ziyaretçi olarak kaydedildi.")

    def _on_mark_unknown_ignored(self):
        """Seçilen bilinmeyen kişiyi yoksayıldı / yanlış tespit olarak işaretler."""
        curr_row = self.table_unknown.currentRow()
        if curr_row < 0:
            return
        unknown_id = int(self.table_unknown.item(curr_row, 0).text())
        self.db.mark_unknown_as_ignored(unknown_id)
        self._refresh_unknown_table()
        self.status_bar.showMessage("Kişi yoksayıldı olarak işaretlendi.")

