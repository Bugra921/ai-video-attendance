# Katkıda Bulunma Rehberi (Contributing)

Bu projeye katkıda bulunmak istediğiniz için teşekkür ederiz! Hata bildirimleri, yeni özellik önerileri, dokümantasyon iyileştirmeleri ve kod katkıları her zaman memnuniyetle karşılanır.

## Geliştirme Ortamı Kurulumu

```bash
# 1. Depoyu klonlayın
git clone https://github.com/<kullanici-adi>/<repo-adi>.git
cd <repo-adi>

# 2. Sanal ortam (venv) oluşturun ve etkinleştirin
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 3. Bağımlılıkları yükleyin
pip install -r requirements.txt

# 4. Resmi OpenCV Zoo ONNX modellerini indirin
python scripts/download_models.py

# 5. Testleri çalıştırın
pytest -v
```

## Pull Request (PR) Kuralları

1. `main` dalından yeni bir özellik veya hata düzeltme dalı oluşturun:
   - `feat/yeni-ozellik-adi`
   - `fix/hata-aciklamasi`
   - `docs/dokumantasyon-guncellemesi`
2. Kod değişiklikleriniz için uygun birim veya entegrasyon testlerini `tests/` klasörüne ekleyin.
3. PR açmadan önce tüm test paketinin sıfır hata ile geçtiğinden emin olun (`pytest -v`).
4. **Gizlilik Kontrolü:** Commit içeriğinde kesinlikle gerçek kişilere ait fotoğraf, video, `.db` veritabanı, `.xlsx` rapor, `.log` dosyası veya yerel bilgisayar dosya yolu (`C:\Users\...`) bulunmadığından emin olun.
5. Açıklayıcı commit mesajları ve PR özetleri yazın.

## Hata Bildirimi ve Özellik İsteği

- Hata bildirirken işletim sisteminizi, Python sürümünüzü, hatayı tekrarlama adımlarını ve ilgili hata çıktısını (kişisel verileri gizleyerek) paylaşın.
- Büyük mimari değişiklikler için kod yazmadan önce bir Issue açarak yaklaşımı tartışmanız önerilir.
