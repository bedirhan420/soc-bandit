# socbandit — Sosyal Ağlarda Çok Kollu Haydut Tabanlı Öneri

Gazi Üniversitesi · Bilgisayar Mühendisliği · *Sosyal Ağ Analizi ve Güvenliği*
Öğrenci: Bedirhan ÇELİK (26833301040) · Son teslim: **28 Aralık 2026, 12:00**

Ağ yapısını kullanan bağlamsal haydut (LinUCB) algoritmalarını; soğuk başlangıç, bot manipülasyonu
ve içerik çeşitliliği boyutlarında **tek bir kontrollü simülasyonda** karşılaştıran Python projesi.

## Hızlı başlangıç
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                      # iskelet testleri (sanity testleri haftalar ilerledikçe açılır)
socbandit run configs/smoke.yaml
```

## Dokümanlar (önce bunları okuyun)
| Dosya | İçerik |
|---|---|
| `docs/01_architecture.md` | Katmanlar, sınıf diyagramı, tur akışı, değişmezler |
| `docs/02_solid_and_patterns.md` | SOLID eşlemesi + hangi desen, nerede, neden |
| `docs/03_experiment_protocol.md` | AS→hipotez→deney→ölçüt→test izlenebilirliği, istatistik protokolü, ablasyonlar |
| `docs/04_project_plan.md` | Haftalık plan (16 Kas–28 Ara), görev kırılımı, risk ve kesme planı |
| `docs/05_report_and_checklist.md` | Rapor iskeleti, literatür→kod eşlemesi, teslim kontrol listesi |

## Dizin yapısı
```
configs/      YAML deneyleri (base + e0…e5)       src/socbandit/   paket (katmanlı)
docs/         tasarım ve plan                      tests/           birim + sanity testleri
scripts/      kalibrasyon, toplu çalıştırma        results/         (git dışı) ham sonuçlar
data/raw/     SNAP dosyası (elle indirilir)        notebooks/       keşif amaçlı
```

## Canlı deney arayüzü
Senaryoyu (ağ türü, homofili, profil gürültüsü, botlar) ve yöntemleri tarayıcıdan seçip raporla aynı
simülasyon kodunu çalıştırır; pişmanlık eğrileri, eşleştirilmiş karşılaştırma tablosu, sosyal katkı,
bot bozulması ve ağın gerçekleşen homofilisini gösterir.
```bash
pip install -e ".[demo]"
make demo                      # = streamlit run demo/app.py  → http://localhost:8501
```

## Durum
Bütün yöntemler (bağlamsız taban çizgiler, LinUCB ailesi, HANS, HANS-G, HANS-θ, GOB.Lin, lojistik UCB,
NELA), içerik ve arkadaş önerisi ortamları, bot modelleri ve analiz hattı çalışır durumdadır. Raporlanan
20 deney (65.940 koşu) `configs/` altındaki YAML dosyalarıyla `make <deney>` komutlarıyla yeniden üretilir;
ön-kayıtlı hipotezler ve sonuçları `docs/03_experiment_protocol.md` içindedir.
