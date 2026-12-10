# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller Spesifikasyon Dosyası (yoklama.spec)
AI Destekli Video Tabanlı Yoklama Sistemi için tek klasörlü (onedir) Windows dağıtım paketi.
"""

import sys
import os
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

block_cipher = None

# Proje ana dizini
project_dir = os.path.abspath(SPECPATH)

# Dahil edilecek veri dosyaları (Data files)
datas = [
    (os.path.join(project_dir, 'models'), 'models'),
    (os.path.join(project_dir, 'config.json'), '.'),
]

# Gizli importlar (Hidden imports)
hiddenimports = [
    'onnxruntime',
    'cv2',
    'numpy',
    'sqlite3',
    'openpyxl',
    'openpyxl.cell._writer',
    'openpyxl.styles.stylesheet',
    'pandas',
    'PySide6',
    'PySide6.QtCore',
    'PySide6.QtGui',
    'PySide6.QtWidgets',
    'app',
    'app.database',
    'app.face_detector',
    'app.face_quality',
    'app.face_recognizer',
    'app.face_tracker',
    'app.attendance_service',
    'app.report_exporter',
    'app.student_indexer',
    'app.unknown_manager',
    'app.video_scanner',
    'app.main_window',
    'app.maintenance',
    'app.cli'
]

# Gereksiz ağır kütüphaneleri dışla (Boyut optimizasyonu)
excludes = [
    'tkinter',
    'matplotlib',
    'scipy',
    'torch',
    'torchvision',
    'tensorflow',
    'keras',
    'tensorboard',
    'h5py',
    'grpc',
    'absl',
    'optree',
    'jax',
    'sklearn',
    'pygame',
    'PyQt5',
    'PyQt6',
    'pytest',
    'IPython',
    'jupyter',
    'notebook'
]

a = Analysis(
    ['main.py'],
    pathex=[project_dir],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='AIVideoYoklama',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,  # Hem konsol (CLI) hem GUI çıktılarını destekler
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='AIVideoYoklama',
)
