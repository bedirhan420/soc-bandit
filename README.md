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

## Durum
Bu depo bir **iskelet**dir: altyapı (kayıt defteri, tohum yönetimi, config/ızgara, istatistik,
çeşitlilik fonksiyonları, homofili üretici, ağ üreticileri, bot/tıklama modelleri) çalışır;
algoritma ve ortam gövdeleri `NotImplementedError` + `TODO(Hafta N)` olarak bırakılmıştır.
`grep -rn "TODO(Hafta" src/` ile haftalık iş listesini görebilirsiniz.
