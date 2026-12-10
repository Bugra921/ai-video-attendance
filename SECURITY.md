# Güvenlik ve KVKK Politikası

## Biyometrik Veri ve Gizlilik (KVKK / GDPR)

Bu yazılım yüz görüntüleri ve 128 boyutlu sayısal yüz öznitelik vektörleri işler. Bu veriler **6698 sayılı Kişisel Verilerin Korunması Kanunu (KVKK) Madde 6** kapsamında **özel nitelikli kişisel veri (biyometrik veri)** niteliğindedir.

### Temel Güvenlik İlkeleri

1. **Tamamen Yerel (Offline) Çalışma:** Uygulama, veritabanını (`data/yoklama.db`), yüz fotoğraflarını ve ONNX modellerini yalnızca yerel bilgisayarda saklar; harici sunuculara veya bulut hizmetlerine hiçbir veri göndermez.
2. **Sürüm Kontrolünde Veri İzolasyonu:** `.gitignore` dosyası; öğrenci fotoğraflarını, SQLite veritabanlarını, güvenlik kamerası videolarını, tanınmayan yüz kırpıntılarını, raporları ve çalışma loglarını Git takibinden hariç tutar. **Asla gerçek öğrenci verilerini veya kamera kayıtlarını Git deposuna eklemeyin.**
3. **Saklama ve İmha Süresi:** `config.json` içindeki `security.data_retention_days` (varsayılan `180` gün) ayarı ve `python main.py maintenance` komutu aracılığıyla süresi dolmuş tespit kayıtları ve artık görüntüler düzenli olarak silinmeli ve veritabanı `VACUUM` ile temizlenmelidir.
4. **Hukuki Sorumluluk:** Gerçek bir eğitim veya iş ortamında kullanıma geçmeden önce veri sorumlusu tarafından:
   - Açık Rıza ve Aydınlatma Metinleri hazırlanmalı (reşit olmayanlar için veli onayı alınmalı),
   - Veri İşleme Envanteri güncellenmeli,
   - Bilgisayar ve disk şifreleme / erişim kontrolü tedbirleri uygulanmalıdır.

## Güvenlik Açığı Bildirimi

Bir güvenlik açığı tespit ederseniz, lütfen herkese açık Issue açmak yerine depo sahibine GitHub **Security Advisories (Private Vulnerability Reporting)** üzerinden gizli olarak bildirin.
