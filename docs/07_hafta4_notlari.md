# Hafta 4 notları — HANS-LinUCB

## Ne eklendi
| Dosya | İçerik |
|---|---|
| `src/socbandit/features/hans.py` | `HANSRepresentation` ("hans"): kullanıcı başına komşu ağırlığı λ_u, havuzlanmış varyans kestirimleri, tanılar |
| `src/socbandit/agents/factories.py` | `hans_linucb` ajanı (`use_neighbors`, `use_profile`, `neighbor_weighting`, `lambda_max`, `shuffled`) |
| `src/socbandit/features/smoothers.py` | `ShuffledNeighborMeanSmoother.view(state)`: karıştırılmış graf görünümü (HANS kontrolü bunu kullanır) |
| `core/interfaces.py`, `agents/linear.py`, `experiments/runner.py` | `BanditAgent.diagnostics()`; koşu sonunda `meta_agent_*` sütunlarına yazılır (HANS'ın λ ortalaması, σ², τ², C…) |
| `analysis/summary.py`, `analysis/report.py` | `head_to_head_table`: HANS − her rakip, koşul başına, eşleştirilmiş Wilcoxon + Holm, en iyi rakip işaretli |
| `configs/tune_hans.yaml`, `e2c_hans.yaml`, `e2c_pilot.yaml` | alpha ayarı; E2c (8.100 koşu, hepsi α = 4) ve 3 tohumluk pilotu (810 koşu) |
| `tests/test_hans.py`, `tests/test_analysis.py` | 13 + 1 yeni test |

## Model (ayrıntı `hans.py` modül belgesinde)
Kullanıcının tercih vektörü dört kaynaktan sonsal ortalama olarak kestirilir: popülasyon ortalaması μ, profil,
kendi tıklamaları ve komşuların tıklamaları. Komşular doğrudan bir "kaynak" olarak değil, **önseli kişiselleştiren
bir regresyon** olarak girer:

    m_N(u) = μ + β_u·(z_N(u) − μ),    β_u = C / (V_N + v_N(u))

C, kullanıcının sapması ile komşularının sapmasının havuzlanmış kovaryansıdır (homofilinin veriden ölçümü).
Homofili yoksa C ≈ 0, dolayısıyla β ≈ 0 ve HANS komşuları kendiliğinden yok sayar. Kullanıcının kendi verisi
biriktikçe (n_u/σ² büyüdükçe) komşu payı λ_u küçülür; tıklaması olmayan kullanıcıda en büyüktür.

### Neden ilk tasarımdan vazgeçildi
İlk sürüm komşu ortalamasını önselden **bağımsız** bir kaynak gibi ele alıyordu (varyansı d²_u + v_N). Homofili
sıfırken d̂² ≈ V0 çıkmasına rağmen tıklamasız kullanıcılara λ ≈ 0,24 veriyordu: komşu ortalaması da popülasyon
ortalamasının etrafında toplandığı için bağımsız bilgi sayılıp iki kez kullanılıyordu. Sonuç: h = 0'da ağsıza göre
+%3 ile +%6 zarar (2 tohum). Regresyon biçimi bu çifte sayımı ortadan kaldırıyor; h = 0'da λ ≈ 0.

## İlk kontrol (BA, 2 tohum, alpha = 4; yalnız yön için — rapora girmez)
Ağsız LinUCB'ye göre pişmanlık değişimi:

| Hücre | sabit λ = 0,25 | HANS | hans_self | E2a'nın en iyisi (30 tohum) |
|---|---|---|---|---|
| h = 0, σ = 0,3 | +%8,2 | −%3,4 | −%3,9 | block +%0,1 |
| h = 0,5, σ = 0,3 | −%4,4 | −%6,3 | −%2,4 | block −%0,8 |
| h = 0,9, σ = 0,3 | −%8,2 | −%11,6 | −%0,4 | λ=0,5 −%7,9 |
| h = 0, σ = 0 | +%7,9 | +%2,6 | +%2,8 | block +%9,3 |
| h = 0,9, σ = 0 | −%0,5 | −%2,3 | +%2,0 | λ=0,25 −%1,8 |
| h = 0,5, σ = 0,6 | +%0,1 | −%8,4 | −%5,3 | block −%6,0 |

Okuma:
- **Düşük homofili:** HANS ≈ hans_self; komşular yok sayılıyor (λ ≈ 0). Sabit λ'nın +%8'lik zararı yok.
- **Yüksek homofili:** HANS − hans_self ≈ −11 puan (σ = 0,3): kazanç komşulardan geliyor. Sosyal olduğu E2c'deki
  karıştırılmış graf kontrolüyle doğrulanacak.
- **Dikkat:** HANS'ın kazancının bir kısmı komşudan değil, daha iyi öz-kestirimden (hans_self) geliyor. Rapor bu yüzden
  HANS'ı hem ağsıza hem hans_self'e göre verecek. σ = 0'da hans_self ağsızdan biraz kötü (+%2–3): öz-kestirim, kesin
  profili popülasyon ortalamasına doğru büzüyor. Tıklama dağılımı tercih vektörüyle aynı ölçekte olmadığından
  (sigmoid tıklama modeli) τ² kestirimi profil gürültüsünü olduğundan büyük görüyor. E2c bunun büyüklüğünü 30 tohumla ölçecek.
- **Maliyet:** HANS koşusu ≈ 9,5 sn, LinUCB ≈ 5 sn (havuz istatistikleri 200 çağrıda bir yeniden hesaplanıyor).

## e2c_pilot (3 tohum, α = 8) ve α düzeltmesi
İlk pilot HANS'ı α = 8 ile koştu. Gürültüsüz profilde (σ = 0) HANS, komşusuz HANS ve blok-Laplacian ağsızdan +%8–17 kötü
çıktı. Kaynağı yöntem değil α: aynı hücrelerde (3 tohum, BA) ağsız LinUCB'nin kendisi α = 8 ile +%8–9 kötüleşiyor.

| Hücre | LinUCB α=8 | HANS α=4 | HANS α=8 | hans_self α=4 | blok-Laplacian α=4 | α=8 |
|---|---|---|---|---|---|---|
| h=0, σ=0 | +%8,3 | +%0,9 | +%10,6 | +%1,0 | +%1,5 | +%11,3 |
| h=0,9, σ=0 | +%9,3 | −%3,0 | +%8,2 | +%1,5 | | |
| h=0,9, σ=0,3 | +%2,8 | −%10,8 | −%8,1 | −%0,2 | −%11,6 | −%5,3 |
| h=0,9, σ=0,6 | | | | | −%21,9 | −%17,8 |

Sonuç: E2c'de bütün ajanlar referansla aynı α = 4 ile koşuluyor (protokolde sapma olarak kayıtlı). Bu, E2a'daki
"blok ajan σ = 0'da kötü" bulgusunu da sorgulatıyor; E2c'ye α = 4'lü `block_mean` eklendi. Blok-Laplacian α = 4 ile
yüksek homofilide HANS kadar güçlü: asıl rakip o.

Pilotun (α = 8) yine de gösterdikleri: HANS'ın düşük homofilide komşuyu kapattığı (HANS ≈ hans_self ≈ hans_shuffled)
ve yüksek homofilideki kazancın sosyal olduğu (h = 0,9, σ = 0,3: HANS − hans_shuffled ≈ −10 puan BA, −11 puan WS).

## E2c tam koşu (30 tohum, tüm ajanlar α = 4) — sonuçlar olduğu gibi
| Hipotez | Sonuç |
|---|---|
| H2f (HANS hiçbir yerde ağsızdan anlamlı kötü değil) | **Kısmen.** σ ≥ 0,3'te her hücrede tuttu. σ = 0'da h = 0,25 ve 0,5'te ağsızdan anlamlı kötü: BA +%7,3 / +%6,2, WS +%8,4 / +%7,5. h = 0'da +%3–4 (anlamsız). |
| H2g (yüksek h'de en iyi sabit λ'dan, düşük h'de Laplacian'dan kötü değil) | **Çoğunlukla.** Her hücrenin en iyi rakibine karşı 30 hücrede 2 kazanır, 19 fark yok, 9 kaybeder. h ≥ 0,75 ve σ > 0'da hiç kaybetmiyor; kayıplar σ = 0 (6) ve düşük h'de blok-Laplacian / hans_self'e karşı (3). |
| H2h (kazanç sosyal) | **Tuttu**, yüksek homofilide: h ≥ 0,75, σ ≥ 0,3'te gerçek − karıştırılmış graf −3,5 ile −22 puan, hepsi anlamlı; h = 0'da ≈ 0. Ama h = 0,25–0,5, σ = 0'da sosyal katkı +3–4 puan (BA'da anlamlı): komşu bilgisi burada zarar ediyor. |
| H2c (E2a'dan, α karışıklığı) | E2a'daki "blok ajan σ = 0'da %9–12 kötü" α = 8'den geliyordu: α = 4'lü blok-ortalama σ = 0'da +%0–2. |

En büyük kazanç: WS, h = 0,9, σ = 0,6'da ağsıza göre −%27.

## Teşhis: σ = 0, orta homofilideki zarar nereden geliyor? (geliştirme tohumları 0–2; `scripts/diag_hans/`)
1. **İlk tahmin çürüdü.** Tahmin: profil kesinken komşu bilgisi profille aynı bilgiyi taşıyor, HANS ikisini bağımsız
   sayıp çifte sayıyor. Ölçüm (`hans_diag.py`, h = 0,5, σ = 0): profilli kullanıcılarda λ = 0,005–0,017; komşular
   onların kestirimini değiştirmiyor. Zarar profilli kullanıcılarda değil.
2. **Zarar soğuk kullanıcılarda** (`regret_groups.py`): h = 0,5, σ = 0'da HANS − hans_self farkının (+3,8 puan) neredeyse
   tamamı profilsiz kullanıcıların 5. etkileşiminden sonrasında (soğuk 5–20: +2,52 vs +1,10; 20+: +3,23 vs +0,25).
3. **Komşu katsayısı doğru kestiriliyor** (`hans_diag.py`): gözlenemeyen gerçek ilgilerden hesaplanan β ile HANS'ın
   kestirdiği β örtüşüyor (h = 0,25 WS: 0,37–0,40 vs gerçek 0,44; h = 0,9: 1,22–1,43 vs 1,37). Sorun β'da değil.
4. **Zarar ve kazanç, kullanıcının ilk birkaç tıklamasında komşu kullanımından doğuyor** (`gate_test.py`, K = 3):

   | Hücre | HANS | yalnız ilk 3 tıklamaya kadar | yalnız 3 tıklamadan sonra | hans_self |
   |---|---|---|---|---|
   | h = 0,25, σ = 0, WS | +%10,2 | +%9,8 | +%2,0 | +%2,2 |
   | h = 0,5, σ = 0, BA | +%6,2 | +%5,8 | +%2,3 | +%2,4 |
   | h = 0,9, σ = 0,6, BA | −%24,2 | −%23,7 | −%6,5 | −%6,6 |
   | h = 0,9, σ = 0,3, WS | −%20,0 | −%20,1 | −%5,6 | −%2,8 |

   HANS fiilen bir **erken etkileşim (soğuk başlangıç) yöntemi**: kazancın da zararın da neredeyse tamamı kullanıcının
   ilk birkaç tıklamasında komşu bilgisini kullanmaktan geliyor. Zarar sonra büyüyor: erken komşu-etkili öneriler soğuk
   kullanıcının tıklama geçmişini kalıcı olarak etkiliyor (geri besleme). Komşu bilgisi gerçek ilgiler açısından
   bilgilendirici olduğu hâlde (madde 3) pişmanlığı artırıyor; σ = 0'da ağsız LinUCB'nin kendi soğuk başlangıç
   davranışı (paylaşılan θ, kesin profillerle iyi öğrenilmiş) zaten güçlü olduğu için.
5. **Denenen iki düzeltme işe yaramadı:**
   - Komşu bilgisi olarak komşuların profil dahil öz-kestirimleri (`neighbor_source: self`): zarar büyüdü
     (h = 0,5 σ = 0: +%8,1; h = 0,25 WS: +%11,7), yüksek h'de kazanç azaldı (−%20,6). Ablasyon olarak kodda.
   - Maruziyete göre düzeltilmiş geçmiş (konu başına CTR; `exposure_test.py`): her yerde çok kötü
     (profilli kullanıcılarda σ = 0'da +%21). Kodda değil, yalnız teşhis betiğinde.

**Açık soru:** Komşu bilgisinin erken kullanımının ne zaman faydalı olduğunu (yüksek h) ne zaman zararlı olduğunu
(σ = 0, orta h) β dışındaki bir ölçütle ayırt etmek. β gerçek ilgiler açısından doğru olduğu için ölçüt, pişmanlığa doğrudan
bağlı olmalı (ör. erken tıklamaları komşulu/komşusuz bağlamın hangisinin daha iyi öngördüğünün çevrimiçi karşılaştırması).
Herhangi bir düzeltme 100–129 tohumlarında ön-kayıtlı doğrulamadan geçmeden raporlanmaz (protokol).

## HANS-G: öngörü kapısı (26.11)
Teşhis, β'nın doğru olmasına rağmen komşu bilgisinin σ = 0, orta homofilide zarar ettiğini gösterdi; dolayısıyla
"komşu kullanılmalı mı?" kararı pişmanlığa doğrudan bağlı bir ölçütle verilmeli. HANS-G (`agents/hans_gate.py`):
her turda komşulu ve komşusuz bağlamı kurar; tıklama gelince, model güncellenmeden önce paylaşılan θ ile iki
bağlamın tıklama öngörüsünün karesel hatasını karşılaştırır (yalnız λ_u > 0,01 turlarında). Farkın üstel ortalaması
(yarı ömür 2000 gözlem) negatifse kapı açık, değilse komşusuz öz-kestirim kullanılır; ilk 200 gözlemde açık.
Tek, dünya düzeyinde bir kapı: karar E2c'de homofili × gürültüye bağlıydı, kullanıcıya değil.

Geliştirme kontrolü (tohum 0–2; parametreler önceden seçildi, ayarlanmadı — yalnız yön için):

| Hücre | ağsız | hans_self | HANS v1 | HANS-G | kapı açık payı |
|---|---|---|---|---|---|
| h = 0,5, σ = 0, BA | 0 | +%2,4 | +%6,2 | +%1,0 | 0,06–0,19 |
| h = 0,25, σ = 0, WS | 0 | +%2,2 | +%10,2 | +%3,2 | 0,00–0,03 |
| h = 0,9, σ = 0,6, BA | 0 | −%6,6 | −%24,2 | −%23,1 | 0,83–0,97 |
| h = 0,9, σ = 0,3, WS | 0 | −%2,8 | −%20,0 | −%21,1 | 0,88–0,98 |

Kapı zararlı dünyalarda kapanıyor, faydalı dünyalarda açık kalıyor. σ = 0'da kalan +%1–3, komşudan değil
öz-kestirimden geliyor (hans_self ile aynı düzey). Doğrulama: E2d, tohum 100–129, ön-kayıt protokolde (H4a–H4d).

## E2d sonuçları — HANS-G doğrulaması (tohum 100–129, ön-kayıtlı; sonuçlar olduğu gibi)
| Hipotez | Sonuç |
|---|---|
| H4a: HANS-G hiçbir hücrede ağsızdan anlamlı kötü değil | **Tutmadı.** 5 hücrede kötü, hepsi σ = 0, h ≤ 0,5: +%3,4 / +%3,6 (h = 0), +%3,2 / +%3,0 (h = 0,25), +%3,5 (BA h = 0,5). Bu zarar komşulardan değil öz-kestirimden: aynı hücrelerde HANS-G ≈ hans_self (fark −1,1 ile +0,3 puan). |
| H4b: σ = 0, h ∈ {0,25; 0,5}'te HANS-G > HANS v1 | **Tuttu (4/4).** −6,5 / −5,7 / −6,0 / −6,7 puan, hepsi anlamlı. |
| H4c: h ≥ 0,75, σ ≥ 0,3'te HANS-G, v1'den kötü değil | **Tuttu (8/8).** 3 hücrede anlamlı biçimde daha iyi (−1,7 ile −2,1 puan), 5 hücrede fark yok. |
| H4d: aynı hücrelerde kazanç sosyal | **Tuttu (8/8).** Gerçek − karıştırılmış graf −4,3 ile −22,2 puan, hepsi anlamlı. Düşük h'de ≈ 0 (kapı kapanıyor). |

- HANS-G, 30 hücrenin hiçbirinde HANS v1'den anlamlı biçimde kötü değil; 13'ünde daha iyi.
- E2c bulgusu yeni tohumlarda tekrarlandı: HANS v1, σ = 0'da 8 hücrede ağsızdan kötü (+%2,6 ile +%9,6). HANS-G bunu
  5 hücreye ve +%3–3,6'ya indiriyor; kalan kısım hans_self'in öz-kestirim zararı.
- Her hücrenin en iyi rakibine karşı: 3 kazanç, 18 fark yok, 9 kayıp. Kayıpların 5'i ağsıza karşı (σ = 0, öz-kestirim),
  2'si blok-Laplacian'a karşı (BA, σ = 0,6, h = 0,25 / 0,5: +2,5 / +2,7 puan), 2'si σ = 0 yüksek h'de
  Laplacian / sabit λ = 0,25'e karşı (+2,2 / +1,9 puan).
- Kalan açık sorun: öz-kestirimin kesin profilde (σ = 0) ağsız LinUCB'nin basit temsilinden %2–3,5 kötü olması
  (tıklama geçmişi kesin profili zamanla yanlı biçimde ezmeli; teşhis maddesi 1). Düzeltilirse yeni bir doğrulama
  (yeni tohumlar) gerekir.

## Komutlar
```bash
make test                      # 121 test
make tune-hans                 # alpha ayarı (5 değer × 5 ayrık tohum)
make e2c-pilot JOBS=8          # 810 koşu, ~15 dk
socbandit analyze results/ --out results/report
make e2c JOBS=8                # 8.100 koşu, ~2 sa (8 çekirdek)
make e2d JOBS=8                # HANS-G doğrulaması, tohum 100–129, 8.100 koşu
```
Çıktılar (`results/report/e2c_hans/`): `head_to_head__hans_mean.csv` (H2f, H2g), `social_contribution.csv` (H2h),
`network_ablation.csv`, ısı haritaları; λ tanıları ham sonuç tablosunda `meta_agent_hans_lambda_mean` vb.
