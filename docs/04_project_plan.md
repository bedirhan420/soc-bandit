# 04 — Proje Planı (16 Kasım – 28 Aralık 2026, 12:00)

> Bugün 21 Kasım (Hafta 1'in sonu). Form takvimi korunmuştur; her hafta için **Bitti Tanımı (DoD)** eklenmiştir.
> Süre varsayımı: haftada ~15–20 saat. **Kritik yol:** Ortam → Taban çizgiler → LinUCB → Ağ destekli + Bot → Deneyler → Rapor.

| Hafta | Tarih | Görevler | DoD (bitti sayılır eğer…) | Teslim |
|---|---|---|---|---|
| **1** | 16–22 Kas | • Literatür: 19 makale, 12'lik açıklamalı kaynakça<br>• Bu iskeleti repoya al (`git init`, ilk commit), `pip install -e .[dev]`, testler yeşil<br>• Hipotezleri (`03` §3) dondur<br>• SNAP dosyasını indir | Annotated bibliography hazır; `pytest` geçiyor; hipotez dosyası commit'li | Kaynakça |
| **2** | 23–29 Kas | • `ProfileObserver`, `ContentRecEnvironment.next_observation/step`, `FriendRecEnv` **hariç**<br>• `SnapEgoFacebookLoader`<br>• `scripts/calibrate_click_model.py` → (α, τ) seç<br>• Sanity testleri: oracle regret=0, sızıntı yok, CRN, rastgele doğrusal regret<br>• Hız ölçümü (koşu başına sn) → bütçe revizyonu | Rastgele ajan duman koşusu çalışıyor; kalibrasyon tablosu (rastgele-CTR≈.10–.15, oracle≈.4–.6); 4 sanity testi yeşil | Çalışan simülasyon ortamı |
| **3** | 30 Kas–6 Ara | • `RandomAgent/Popularity` doğrulama; ε-greedy, UCB1, Thompson<br>• `CTR, CumulativeRegret, ColdStartCurve` metrikleri<br>• `ResultStore`, `run_single`, `ExperimentRunner` (+joblib, checkpoint)<br>• `tune_agent` (ayrık tohum)<br>• **E0** koşusu ve E1'in taban kısmı | UCB1 alt-doğrusal regret testi yeşil; E1-taban 30 tohumla koştu; sonuçlar diske yazıldı | Baseline sonuçları |
| **4** | 7–13 Ara | • `SelfRepresentation`, `InteractionContextBuilder`, `RidgeState`, `LinUCBAgent`<br>• `NeighborMeanSmoother`, `net_linucb`<br>• `HubPlacement`, `TargetedPromotionBot`, `TrustRadiusWeighter` (makale formülünü doğrula)<br>• Sanity: λ=0 ⇒ özdeşlik, doğrusal ortamda LinUCB>UCB1, hub derece testi | E0'da LinUCB alt-doğrusal; E2 küçük pilot (3 tohum) anlamlı yön gösteriyor; E3 pilot çalışıyor | Model sonuçları |
| **5** | 14–20 Ara | • **E1, E2, E3, E4 tam koşular** (checkpoint, `--jobs`)<br>• `analysis/stats, plots, tables` tamamla; Holm + etki büyüklükleri<br>• `ExposureDiversity` metrik gövdesi<br>• (ops.) LogisticUCB, E5 | Tüm şekil/tablolar `results/report/` altında tek komutla üretiliyor | Sonuç tabloları ve grafikler |
| **6** | 21–28 Ara | • Rapor yazımı (`05` iskeleti), sunum (10–12 slayt)<br>• Tekrarlanabilirlik: temiz klonda `run_all.sh` + `analyze` doğrulaması<br>• **27 Ara: donma**; yalnız metin düzeltmesi<br>• 28 Ara 12:00 öncesi teslim | Kontrol listesi (`05` §3) tamam | Sunum + final rapor |

## Kritik yol dışı rahatlama kuralları (geç kalma durumunda KES)
Öncelik sırası **düşükten yükseğe** (önce bunlardan vazgeç):
1. E5 / arkadaş önerisi izi ve Gymnasium adaptörü (isteğe bağlı).
2. `LaplacianSmoother`, `PropagationSmoother` (yalnız `neighbor_mean` kalır; sınırlılık olarak yaz).
3. `LogisticUCBAgent` ve "sıklık maliyetli LinUCB" (formda *isteğe bağlı*).
4. Ağ boyutu/yoğunluk ek ablasyonları; `slate_size` duyarlılığı.
5. Seed sayısını duyarlılık ızgaralarında 10'a indir (başlık karşılaştırmalar **30'da kalır**).
**Vazgeçilmezler:** E1, E2 (λ×homofili), E3 (hub/rastgele × ağ/ağsız + savunma), E4 (CTR–çeşitlilik), 30 tohum, CI + Wilcoxon/Holm.

## Risk kaydı
| Risk | Olasılık | Etki | Önlem |
|---|---|---|---|
| Ağ bilgisi kazanç göstermiyor | Orta | Orta | Negatif sonuç da bulgudur; homofili/gürültü ablasyonu **neden**'i açıklar; homofili=0 kontrol kolu |
| Hesaplama süresi taşıyor | Orta | Yüksek | Hafta 2'de hız ölçümü; `05`'te kesme listesi; checkpoint + paralel |
| Sigmoid kalibrasyonu: tüm ajanlar ≈ rastgele ya da ≈ oracle | Orta | Yüksek | Hafta 2 kalibrasyon betiği; hedef CTR aralığı |
| Savunma formülü makaleyle uyuşmuyor | Düşük | Düşük | Rapor "esinli prototip" der; farkı açıkça yazar |
| Hata/yanlış sonuç (sessiz bug) | Orta | Yüksek | Sanity testleri **koşulardan önce** zorunlu; CRN eşitlik testi |
| Son hafta rapor sıkışıklığı | Yüksek | Yüksek | Rapor iskeleti Hafta 3'ten itibaren doldurulur (yöntem/ortam bölümleri), şekiller otomatik |
| Veri kaybı | Düşük | Yüksek | Git + `results/` yedeği (haftalık) |

## Çalışma düzeni
- **Git akışı:** `main` her zaman yeşil; özellik dalları `feat/<ad>`; haftalık etiket `week-N`.
- **Günlük rutin:** `make lint test` → küçük commit; haftada bir `docs/` güncelle.
- **Deney günlüğü:** her koşu için `docs/log.md`'ye tarih, YAML özeti (fingerprint), gözlem, şüpheli sonuç.
- **Danışman toplantısı (öneri):** Hafta 2 sonu (ortam kalibrasyonu) ve Hafta 4 sonu (pilot sonuçlar).
