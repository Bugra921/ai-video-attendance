# AI Destekli Video Tabanlı Yoklama Sistemi

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PySide6](https://img.shields.io/badge/GUI-PySide6%20(Qt6)-41CD52?logo=qt&logoColor=white)](https://doc.qt.io/qtforpython-6/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV%20%2B%20ONNX-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Güvenlik kamerası veya harici kayıt cihazlarından elde edilen video arşivlerini **tamamen yerel ortamda (offline)** ve **harici GPU gerektirmeden (CPU-optimize)** analiz ederek öğrenci yoklaması çıkaran, modern Türkçe masaüstü arayüzüne (PySide6) ve başsız komut satırı (CLI) desteğine sahip açık kaynaklı Python uygulaması.

---

## Temel Özellikler

- **CPU-Optimize Yapay Zekâ Hattı:** OpenCV Zoo **YuNet** (yüz tespiti + 5 nirengi noktası) ve **SFace** (128 boyutlu yüz vektörü + kosinüs benzerliği) ONNX modelleri ile ekran kartı olmadan yüksek verimlilik.
- **Akıllı Karar ve Belirsizlik Emniyet Marjı:** Kalite kontrolü (minimum piksel boyutu ve Laplacian bulanıklık filtresi) ile bulanık yüzler elenir; en iyi iki aday arasındaki fark `ambiguity_margin` (varsayılan `0.05`) altındaysa hatalı otomatik atama engellenerek kayıt incelemeye düşürülür.
- **Tanınmayan Kişi Kümeleme ve İnceleme Paneli:** Sisteme kayıtlı olmayan yüzler 128D vektörlerle kümelenir; öğretmen tek tıkla mevcut öğrenciye atayabilir, yeni öğrenci olarak kaydedebilir, *Ziyaretçi* veya *Yoksayıldı* olarak işaretleyebilir.
- **Ardışık Tespit Birleştirme ve Otomatik Yoklama:** `FaceTracker` ardışık karelerdeki gürültüyü birleştirir; `AttendanceService` ilk/son görülme saatine ve geç kalma eşiğine (`09:00:00`) göre `Geldi`, `Geç Kaldı`, `Gelmeyen` veya manuel `İzinli` durumlarını yönetir.
- **Profesyonel Raporlama:** Renk kodlu ve otomatik sütun genişlikli **Excel (`.xlsx`)** ve Windows Türkçe Excel uyumlu **UTF-8-BOM CSV (`.csv`)** dışa aktarımı.
- **6 Sekmeli Modern Türkçe Arayüz (PySide6):** Arka planda donmadan çalışan `QThread` tarama motoru, duraklat/devam ettir/iptal kontrolleri, renk kodlu canlı kare önizlemesi ve tablo filtreleme.
- **Başsız Komut Satırı Arayüzü (CLI):** Sunucu veya Windows Görev Zamanlayıcı ile tam otomasyon (`index-faces`, `scan`, `attendance`, `export`, `maintenance`).
- **KVKK Uyumlu Bakım ve Bağımsız EXE Paketleme:** Süresi dolan kayıtların otomatik imhası (`VACUUM` + sahipsiz fotoğraf temizliği) ve PyInstaller ile tek tıkla bağımsız Windows `.exe` dağıtımı.

---

## Sistem Mimarisi

```mermaid
flowchart LR
    A[Video Arşivi<br/>.mp4 / .avi / .mkv] --> B[VideoReader<br/>Kare Örnekleme]
    B --> C[FaceDetector<br/>YuNet ONNX]
    C --> D[FaceQualityAssessor<br/>Boyut & Netlik]
    D --> E[FaceRecognizer & Matcher<br/>SFace 128D + Belirsizlik Marjı]
    E -->|Eşleşti| F[FaceTracker &<br/>AttendanceService]
    E -->|Tanınmadı / Belirsiz| G[UnknownManager<br/>128D Kümeleme]
    F --> H[(SQLite Veritabanı<br/>yoklama.db)]
    G --> H
    H --> I[PySide6 GUI / CLI]
    H --> J[ReportExporter<br/>.xlsx & .csv]
```

---

## Kullanılan Yapay Zekâ Modelleri

Modeller depo boyutunu küçük tutmak amacıyla Git geçmişine eklenmemiştir ve tek komutla resmi OpenCV Zoo deposundan SHA-256 doğrulaması ile indirilir.

| Model | Görev | Dosya Adı | Sürüm | Kaynak | Lisans |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **YuNet** | Yüz Tespiti (5 Landmark) | `face_detection_yunet_2023mar.onnx` | Mart 2023 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Apache 2.0 |
| **SFace** | Yüz Tanıma (128D Vektör) | `face_recognition_sface_2021dec.onnx` | Aralık 2021 | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) | Apache 2.0 |

---

## Hızlı Başlangıç

### Gereksinimler

- **Python 3.10 veya üzeri** (önerilen: Python 3.11)
- Windows 10/11 (GUI ve `.exe` paketleme Windows için optimize edilmiştir; CLI ve testler çapraz platformda çalışır)

### 1. Kurulum

```bash
# Depoyu klonlayın
git clone https://github.com/<kullanici-adi>/<repo-adi>.git
cd <repo-adi>

# Sanal ortam oluşturun ve etkinleştirin
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Windows (CMD):
.venv\Scripts\activate.bat

# Bağımlılıkları yükleyin
pip install -r requirements.txt
```

### 2. Yapay Zekâ Modellerini İndirin

```bash
python scripts/download_models.py
```

Mevcut modellerin bütünlüğünü kontrol etmek için:

```bash
python scripts/download_models.py --check
```

### 3. Uygulamayı Başlatın

```bash
python main.py
```

> Windows üzerinde doğrudan [`baslat.bat`](baslat.bat) dosyasına çift tıklayarak da başlatabilirsiniz.

---

## Kullanım Rehberi

### Öğrenci Referans Fotoğraflarının Hazırlanması

Öğrenci fotoğraflarını `data/ogrenci_yuzleri/` klasörü altında her öğrenci için ayrı bir klasör olacak şekilde yerleştirin (veya doğrudan arayüzdeki **Öğrenci Yönetimi → Yeni Öğrenci Ekle** penceresini kullanın):

```text
data/ogrenci_yuzleri/
├── 1042_Ayse_Demir/
│   ├── foto_1.jpg
│   └── foto_2.jpg
└── Ahmet_Yilmaz/
    └── vesikalik.jpg
```

- Klasör adı `Numara_Ad_Soyad` veya `Ad_Soyad` biçiminde olabilir; sistem numara ve adı otomatik ayrıştırır.
- Her referans fotoğrafta **yalnızca tek ve net bir yüz** bulunmalıdır; 0 yüz, çoklu yüz veya bulanık görüntülerde sistem ayrıntılı uyarı verir.

### Grafik Arayüz (GUI) Sekmeleri

1. **Video ve Tarama:** Video klasörü seçimi, dosya listeleme, bugünün videolarını veya seçili videoları tarama, renk kodlu canlı yüz önizlemesi (`Yeşil`: Eşleşti, `Sarı`: Belirsiz, `Kırmızı`: Tanınmadı, `Gri`: Düşük Kalite).
2. **Günlük Yoklama:** Tarih, sınıf ve durum filtreleri; özet katılım kartları; yoklamayı yeniden hesaplama ve manuel durum/mazeret (`İzinli` vb.) düzenleme.
3. **Tanınmayan Kişiler:** Kümelenmiş tanınmayan yüzlerin önizlemesi, mevcut öğrenciye atama, yeni öğrenci olarak kaydetme veya ziyaretçi/yoksayıldı işaretleme.
4. **Öğrenci Yönetimi:** Yeni öğrenci ekleme, tek tıkla yüz vektörü indeksleme, öğrenci ve vektör yönetimi.
5. **Raporlar:** Tarih aralığı ve sınıf bazlı önizleme, tek tıkla Excel (`.xlsx`) ve CSV (`.csv`) dışa aktarımı.
6. **Ayarlar:** Kare örnekleme aralığı, tespit/tanıma eşikleri, belirsizlik emniyet marjı, geç kalma saati ve KVKK veri saklama süresi.

### Komut Satırı Arayüzü (CLI)

Grafik arayüz açmadan terminal veya zamanlanmış görevler (Windows Görev Zamanlayıcı) üzerinden çalıştırılabilir:

```bash
# 1. Öğrenci yüz fotoğraflarını indeksle
python main.py index-faces --dir data/ogrenci_yuzleri

# 2. Bir klasördeki veya tek bir video dosyasındaki yüzleri tara
python main.py scan C:\KameraKayitlari --interval 1.0

# 3. Belirli bir günün yoklamasını listele
python main.py attendance --date 2026-10-23 --class-name 10-A

# 4. Yoklamayı tespit kayıtlarından yeniden hesapla
python main.py attendance --date 2026-10-23 --recalculate

# 5. Raporu Excel ve CSV olarak dışa aktar
python main.py export --date 2026-10-23 --excel reports/yoklama_10A.xlsx --csv reports/yoklama_10A.csv

# 6. Tarih aralığı raporu oluştur
python main.py export --start-date 2026-10-01 --end-date 2026-10-23 --class-name 10-A

# 7. KVKK saklama süresi temizliği ve veritabanı optimizasyonu (VACUUM)
python main.py maintenance --days 180 --clean-orphans --check-integrity
```

---

## Yapılandırma (`config.json`)

Varsayılan şablon [`config.example.json`](config.example.json) dosyasında yer alır. Başlıca parametreler:

| Bölüm | Parametre | Varsayılan | Açıklama |
| :--- | :--- | :--- | :--- |
| `video_scanner` | `sample_interval_sec` | `1.0` | Video kare örnekleme aralığı (saniye) |
| `detection` | `score_threshold` | `0.6` | YuNet yüz tespit güven eşiği |
| `detection` | `min_face_size_pixels` | `30` | Kabul edilebilir en küçük yüz boyutu (px) |
| `detection` | `blur_threshold` | `35.0` | Laplacian netlik / bulanıklık alt eşiği |
| `recognition` | `cosine_threshold` | `0.363` | SFace kosinüs benzerliği eşleşme eşiği |
| `recognition` | `ambiguity_margin` | `0.05` | En iyi 2 aday arasındaki minimum güven farkı |
| `attendance` | `late_threshold` | `"09:00:00"` | Geç kalma sınır saati (`HH:MM:SS`) |
| `attendance` | `consecutive_gap_sec` | `2.0` | Ardışık tespitleri tek olayda birleştirme penceresi (sn) |
| `security` | `data_retention_days` | `180` | KVKK tespit verisi saklama süresi (gün) |

---

## Bağımsız Windows `.exe` Derleme (PyInstaller)

Python kurulu olmayan Windows bilgisayarlarda dağıtmak üzere tek klasörlü (`--onedir`) bağımsız paket üretmek için:

```bash
python build_exe.py
```

Çıktı `dist/AIVideoYoklama/` klasöründe oluşturulur (`AIVideoYoklama.exe`, `baslat.bat`, `models/` ve `config.json` otomatik paketlenir).

---

## Testler

Proje 57 otomatik birim ve entegrasyon testine sahiptir (tüm yüz testleri `tests/fixtures/` içindeki sentetik görselleri kullanır; gerçek kişi verisi gerektirmez):

```bash
pytest -v
```

---

## Proje Yapısı

```text
.
├── main.py                      # GUI ve CLI giriş noktası
├── config.json                  # Uygulama yapılandırma dosyası
├── config.example.json          # Örnek yapılandırma şablonu
├── requirements.txt             # Python bağımlılıkları
├── pyproject.toml               # Proje ve pytest yapılandırması
├── build_exe.py                 # PyInstaller derleme betiği
├── yoklama.spec                 # PyInstaller paketleme spesifikasyonu
├── baslat.bat                   # Windows tek tıkla başlatıcı
├── scripts/
│   └── download_models.py       # OpenCV Zoo ONNX model indirici (SHA-256 doğrulamalı)
├── app/
│   ├── main_window.py           # PySide6 6 sekmeli ana pencere ve diyaloglar
│   ├── cli.py                   # Başsız komut satırı motoru
│   ├── video_scanner.py         # Bellek dostu video okuyucu ve QThread tarayıcı
│   ├── face_detector.py         # YuNet yüz tespit ve görselleştirme katmanı
│   ├── face_quality.py          # Boyut ve Laplacian bulanıklık kalite filtresi
│   ├── face_recognizer.py       # SFace 128D vektör çıkarıcı ve bellek içi eşleştirici
│   ├── face_tracker.py          # Ardışık tespit birleştirme motoru
│   ├── student_indexer.py       # Öğrenci fotoğrafı indeksleyici ve tekillik kontrolü
│   ├── unknown_manager.py       # Tanınmayan yüz kümeleme yöneticisi
│   ├── attendance_service.py    # Günlük yoklama hesaplama ve devamsızlık servisi
│   ├── report_exporter.py       # Excel (.xlsx) ve UTF-8-BOM CSV raporlayıcı
│   ├── maintenance.py           # KVKK veri saklama temizliği ve SQLite VACUUM
│   └── database.py              # SQLite veritabanı katmanı (7 ilişkisel tablo)
├── tests/
│   ├── fixtures/                # Testler için sentetik yüz görüntüleri
│   └── test_*.py                # Birim ve entegrasyon testleri (57 test)
├── models/                      # İndirilen ONNX modelleri (Git tarafından yoksayılır)
├── data/                        # SQLite DB ve öğrenci fotoğrafları (Git tarafından yoksayılır)
├── unknown_faces/               # Tanınmayan yüz kırpıntıları (Git tarafından yoksayılır)
├── reports/                     # Dışa aktarılan raporlar (Git tarafından yoksayılır)
└── logs/                        # Döner çalışma logları (Git tarafından yoksayılır)
```

---

## Güvenlik ve KVKK Bildirimi

> **Önemli Hukuki ve Etik Uyarı:** Bu uygulamada işlenen yüz görüntüleri ve 128 boyutlu öznitelik vektörleri, **6698 sayılı KVKK Madde 6** kapsamında **özel nitelikli kişisel veri (biyometrik veri)** niteliğindedir.

- Uygulama tüm verileri **yalnızca yerel bilgisayarda** saklar; harici sunuculara aktarım yapmaz.
- Gerçek bir okul veya kurumda devreye alınmadan önce öğrenci/veli **Açık Rıza** ve **Aydınlatma Metinleri** tamamlanmalıdır.
- Ayrıntılı güvenlik ilkeleri için [`SECURITY.md`](SECURITY.md) dosyasını inceleyin.

---

## Katkıda Bulunma ve Lisans

- Katkıda bulunmak için [`CONTRIBUTING.md`](CONTRIBUTING.md) rehberine göz atabilirsiniz.
- Bu proje **MIT Lisansı** altında lisanslanmıştır; ayrıntılar için [`LICENSE`](LICENSE) dosyasına bakın. Üçüncü taraf ONNX modelleri (YuNet & SFace) **Apache 2.0** lisansı ile dağıtılmaktadır.
