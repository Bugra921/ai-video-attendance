"""
Öğrenci Fotoğraf İndeksleyici Testleri (tests/test_student_indexer.py)
Aşama 2 kapsamında klasör tarama, çoklu/sıfır yüz uyarıları,
vektör çıkarımı ve veritabanı kayıt testleri.
"""

import os
import shutil
import pytest
import numpy as np
import cv2

from app.database import Database
from app.student_indexer import StudentIndexer, parse_student_folder_name


FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")
PERSON_A_PATH = os.path.join(FIXTURES_DIR, "person_a.jpg")
TWO_PEOPLE_PATH = os.path.join(FIXTURES_DIR, "two_people.jpg")


@pytest.fixture
def temp_db(tmp_path):
    db_file = tmp_path / "test_indexing.db"
    return Database(str(db_file))


@pytest.fixture
def indexer(temp_db):
    return StudentIndexer(db=temp_db)


def test_parse_student_folder_name():
    """Farklı öğrenci klasörü isimlendirme formatlarının doğru ayrıştırıldığını doğrular."""
    name, no = parse_student_folder_name("Ahmet_Yilmaz")
    assert name == "Ahmet Yilmaz"
    assert no is None

    name, no = parse_student_folder_name("1042_Ayse_Demir")
    assert name == "Ayse Demir"
    assert no == "1042"

    name, no = parse_student_folder_name("505 - Mehmet Can Oz")
    assert name == "Mehmet Can Oz"
    assert no == "505"


def test_index_valid_student(temp_db, indexer, tmp_path):
    """Geçerli 1 yüz içeren öğrencinin başarıyla indekslendiğini ve 128D vektörün kaydedildiğini doğrular."""
    student_dir = tmp_path / "101_Ahmet_Yilmaz"
    student_dir.mkdir()

    # Sentetik örnek yüz fotoğrafını kopyala
    src_photo = PERSON_A_PATH
    shutil.copy(src_photo, str(student_dir / "vesikalik.jpg"))

    res = indexer.index_student_folder(str(student_dir))

    assert res["student_name"] == "Ahmet Yilmaz"
    assert res["student_no"] == "101"
    assert res["successful_encodings"] == 1
    assert len(res["warnings"]) == 0

    # Veritabanı doğrulaması
    students = temp_db.list_students()
    assert len(students) == 1
    assert students[0]["full_name"] == "Ahmet Yilmaz"
    assert students[0]["encoding_count"] == 1

    encodings = temp_db.get_student_encodings(res["student_id"])
    assert len(encodings) == 1
    feat = encodings[0]["encoding"]
    assert isinstance(feat, np.ndarray)
    assert feat.shape == (1, 128)
    assert feat.dtype == np.float32


def test_index_zero_faces_warning(temp_db, indexer, tmp_path):
    """Yüz bulunmayan fotoğrafta 'zero_faces' uyarısı üretildiğini doğrular."""
    student_dir = tmp_path / "Bos_Ogrenci"
    student_dir.mkdir()

    # Düz renk resim kaydet (yüz yok)
    blank_img = np.full((300, 300, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(student_dir / "manzara.jpg"), blank_img)

    res = indexer.index_student_folder(str(student_dir))

    assert res["successful_encodings"] == 0
    assert len(res["warnings"]) == 1
    assert res["warnings"][0]["type"] == "zero_faces"
    assert "hiç yüz tespit edilemedi" in res["warnings"][0]["message"].lower()


def test_index_multiple_faces_warning(temp_db, indexer, tmp_path):
    """Birden fazla kişi içeren fotoğrafta 'multi_faces' uyarısı üretildiğini doğrular."""
    student_dir = tmp_path / "Coklu_Yuz"
    student_dir.mkdir()

    # İki kişi içeren sentetik test fotoğrafı
    two_people_path = TWO_PEOPLE_PATH
    assert os.path.exists(two_people_path)
    shutil.copy(two_people_path, str(student_dir / "arkadaslar.jpg"))

    res = indexer.index_student_folder(str(student_dir))

    assert res["successful_encodings"] == 0
    assert len(res["warnings"]) == 1
    assert res["warnings"][0]["type"] == "multi_faces"
    assert "birden fazla yüz" in res["warnings"][0]["message"].lower()


def test_index_empty_folder_warning(temp_db, indexer, tmp_path):
    """Fotoğraf içermeyen boş bir klasörde 'no_photos' uyarısı verildiğini doğrular."""
    student_dir = tmp_path / "Fotografsiz_Ogrenci"
    student_dir.mkdir()

    res = indexer.index_student_folder(str(student_dir))

    assert res["photos_processed"] == 0
    assert res["successful_encodings"] == 0
    assert len(res["warnings"]) == 1
    assert res["warnings"][0]["type"] == "no_photos"


def test_reindex_does_not_duplicate_encodings(temp_db, indexer, tmp_path):
    """Tekrar indeksleme yapıldığında mükerrer kayıt oluşmadığını doğrular."""
    student_dir = tmp_path / "Tekrarlanan_Ogrenci"
    student_dir.mkdir()
    shutil.copy(PERSON_A_PATH, str(student_dir / "1.jpg"))

    res1 = indexer.index_student_folder(str(student_dir), clear_existing=True)
    assert res1["successful_encodings"] == 1

    res2 = indexer.index_student_folder(str(student_dir), clear_existing=True)
    assert res2["successful_encodings"] == 1

    # Öğrenciye ait yine sadece 1 vektör olmalı
    encs = temp_db.get_student_encodings(res2["student_id"])
    assert len(encs) == 1
