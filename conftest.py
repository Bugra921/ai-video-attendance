"""
Pytest Yapılandırması (conftest.py)
"""

import sys
import os

# Proje kök dizinini Python arama yoluna ekle
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
