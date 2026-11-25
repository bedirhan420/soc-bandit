# 03 — Deney Protokolü, Karşılaştırmalar ve Ablasyonlar

## 1. Ölçütler (tanımlar `metrics/` içinde)
| Ölçüt | Tanım | Not |
|---|---|---|
| Kümülatif ödül | gerçek kullanıcı turlarındaki toplam tıklama | botların tıklaması **sayılmaz** |
| Kümülatif **pseudo-regret** | Σₜ [oracle top-k beklenen ödül − seçilen kolların gerçek p toplamı] | gerçek olasılıklar ortamda bilinir → düşük varyans; yalnız gerçek kullanıcı turları |
| **Tur başı pişmanlık** (`regret_rate`) | kümülatif pseudo-regret / gerçek kullanıcı turu sayısı | **Bot koşullarında ZORUNLU:** botların turları regret'e girmediği için kümülatif regret bot oranıyla kendiliğinden küçülür (%20 bot → %80 regret); AS3 karşılaştırmaları ve göreli bozulma bununla yapılır |
| CTR | tıklama / gösterim; pencereli (1000 tur) + son %10 | gerçek kullanıcılar |
| Bağlantı kabul oranı | kabul / öneri (arkadaş izi) | E5 |
| 1 − Gini | içerik maruziyet sayımlarının Gini'si | yüksek = çeşitli |
| ILD | slate içi ortalama kosinüs uzaklığı | |
| Soğuk başlangıç eğrisi | soğuk kullanıcının k. etkileşimdeki CTR (k=1…20) + eğri altı alan | AS2 |
| Göreli bozulma | (ölçüt_bot − ölçüt_bot0)/ölçüt_bot0 | AS3 |
| Hedef maruziyeti | slate'lerde hedef içeriğin payı | hedefli bot |
| Ek (isteğe bağlı) | homojenleşme: kullanıcıların maruziyet vektörleri arası ort. kosinüs; kullanıcı başı konu entropisi | AS4, Chaney 2018 esinli |

## 2. İstatistiksel protokol (akademik koşullar)
1. **30 bağımsız tohum.** Her tohum bağımsız bir *dünya* üretir (ağ + ilgiler + katalog + geliş sırası + gürültü) → güven aralığı dünya değişkenliğini de kapsar.
2. **CRN (ortak rastgele sayılar):** aynı tohumda tüm ajanlar aynı dünyayı görür ⇒ ajanlar arası **eşleştirilmiş** karşılaştırma, varyans düşer.
3. **Rapor:** ortalama ± SD ve %95 t-güven aralığı (n=30); eğrilerde GA bandı. Dağılım çarpıksa bootstrap GA (`bootstrap_ci`).
4. **Anlamlılık:** eşleştirilmiş **Wilcoxon işaretli sıra** testi (normal varsayımı yok); **Holm–Bonferroni** ile her araştırma sorusu ailesi içinde düzeltme.
5. **Etki büyüklüğü:** `d_z` (eşleştirilmiş Cohen) ve Cliff's δ; yalnız p-değeri raporlanmaz.
6. **Hiperparametre ayarı adildir:** her ajan için aynı ızgara boyutu/bütçe; **ayrık tuning tohumları (10000–10004)**; değerlendirme tohumlarına (0–29) sızıntı yok. YAML'daki ε/c/α ızgaraları *duyarlılık analizi* (ablasyon) içindir; başlık karşılaştırmalar tuned parametrelerle yapılır.
7. **Ön-kayıt:** hipotezler (aşağıda) deneyler **çalışmadan önce** `docs/` içinde dondurulur; sonuç beklenenden farklıysa da raporlanır (negatif sonuç meşrudur).
8. **Tekrarlanabilirlik:** her sonuç `config.fingerprint`, git sha, paket sürümleri, tohum ile kaydedilir; `scripts/run_all.sh` tüm sonuçları sıfırdan üretir.
9. **Ortam kalibrasyonu raporlanır:** rastgele-CTR ve oracle-CTR (`scripts/calibrate_click_model.py`); ölçülen homofili (ayarlanan h değil), ağ istatistikleri tablosu.

## 3. Hipotez → Deney → Çıktı izlenebilirliği
| AS | Hipotez (yönlü, çürütülebilir) | Deney | Faktörler | Karşılaştırma | Çıktı |
|---|---|---|---|---|---|
| **AS1** | H1a: LinUCB, UCB1/TS/ε-greedy/popülerlikten daha düşük regret ve yüksek CTR verir. H1b: sigmoid ortamda LinUCB regret'i doğrusal ortama göre **belirgin** yüksektir; lojistik UCB farkı kapatır. | **E1** (+E0 doğrulama) | tıklama modeli {sigmoid, doğrusal} × ağ {BA, WS}; ajan | LinUCB vs her taban (eşleştirilmiş); model sapması = regret(sigmoid) − regret(doğrusal) (aynı tohum) | Fig. regret eğrileri, Tablo ajan×koşul, sapma tablosu |
| **AS2** | H2a: ağ bilgisi yalnızca yeterli homofilide ağsız LinUCB'ye göre pişmanlığı azaltır; düşük homofilide (h ≤ 0,5) her λ'da artırır (faz sınırı). H2b: profil gürültüsü arttıkça faz sınırı daha düşük homofiliye kayar (kendi profili zayıflayan kullanıcı komşuya daha çok muhtaçtır). H2c: ağırlığı veriden öğrenen blok birleştirme, sabit λ'nın en kötü durumundan kaçınır ama en iyi λ'ya ulaşamaz. H2d: çok sıçramalı düzgünleştirme (Laplacian/yayılım) faz sınırını komşu ortalamasına göre değiştirmez; sorun düzgünleştiricide değil sabit ağırlıktadır. H2e (kontrol): düşük homofilide ağsıza göre görülen kazanç, derece-korumalı karıştırılmış grafta da görülür (popülasyon ön bilgisi); grafın sosyal katkısı = gerçek − karıştırılmış, yalnız yüksek homofilide pozitiftir. | **E2a** faz diyagramı, **E2b** düzgünleştiriciler | E2a: homofili {0…0,9} × ağ {BA, WS} × profil gürültüsü {0; 0,3; 0,6}; λ {0,25…1} + blok. E2b: homofili × ağ; komşu ortalaması, Laplacian λ {0,25…1}, yayılım, blok-Laplacian | ağ destekli − linucb (göreli regret, soğuk AUC; eşleştirilmiş) | Panel ısı haritaları (λ/varyant × h, panel = ağ × gürültü), faz sınırı özeti |
| **AS3** | H3a: bot oranı arttıkça tüm ajanlar bozulur. H3b: hub yerleşimi, **ağ destekli** LinUCB'yi ağsıza göre **orantısız** daha çok bozar (etkileşim: yerleşim×ağ). H3c: güven-ağırlıklı savunma bozulmayı azaltır, ancak bot=0'da küçük bir maliyeti olabilir (Cheng 2025 Fig. 7); etkisi sınırlı kalabilir çünkü ağırlık güven yarıçapına bağlıdır, bot kimliğine değil. H3d: hedefli botlar popülerlik/UCB1'i en çok yanıltır. | **E3** | bot oranı {0,5,10,20,30%} × yerleşim {rastgele, hub} × bot tipi {hedefsiz, hedefli}; ajan {popülerlik, UCB1, LinUCB±savunma, net±savunma} | göreli bozulma farkı; (yerleşim×ağ) etkileşimi (fark-farkı, bootstrap GA) | Fig. dayanıklılık eğrileri, savunma kazancı tablosu, hedef maruziyeti |
| **AS4** | H4a: sömürücü ajanlar (popülerlik, düşük ε/c) CTR'ı yüksek, çeşitliliği düşük yapar; CTR–çeşitlilik ters ilişkilidir. H4b: topoloji (BA hub'lı) maruziyet eşitsizliğini WS'ye göre artırır. | **E4** | ağ {BA, WS} × homofili {düşük, yüksek}; keşif parametresi süpürmesi | Spearman(CTR, 1−Gini/ILD); Pareto cephesi | Fig. Pareto, çeşitlilik tablosu |
| (ops.) | AS1–2 arkadaş önerisi izinde SNAP ego-Facebook'ta tekrarlanır | **E5** | — | kabul oranı | Tek tablo + kısa tartışma |

Eski `e2_network_ablation` (pilot) arşivde kalır; raporlanan AS2 sonuçları E2a/E2b'den gelir. Laplacian ve yayılım düzgünleştiricileri artık uygulanmış ve test edilmiştir.

## 4. Ablasyon kaydı (her biri bir YAML anahtarı)
| Bileşen | Anahtar | Düzeyler |
|---|---|---|
| Ağ bilgisi | `net_linucb.neighbor_weight` | 0 (=ağsız), .25, .5, .75, 1 |
| Düzgünleştirici | `smoother` | identity, neighbor_mean, propagation, laplacian |
| Ağ bilgisinin birleşimi | ajan | sabit λ karışımı (`net_linucb`), blok birleştirme (`block_linucb`), (Hafta 4) HANS |
| Graf kontrolü | `smoother: shuffled_neighbor_mean` | derece-korumalı rastgele yeniden bağlama (homofili yok, derece aynı) |
| Homofili | `users.homophily` | 0, .25, .5, .75, .9 |
| Soğuk başlangıç oranı | `users.cold_start_fraction` | 0, .2, .5 |
| Profil gürültüsü | `users.profile_noise_sd` | 0, .3, .6 |
| Ağ boyutu/yoğunluğu | `network.n_users`, `params.m/k/p` | 200/500/1000; m 2/3/5; k 4/6/10, p .01/.1/.5 |
| Keşif | ε, UCB `c`, LinUCB `alpha` | 4–5 düzey (duyarlılık) |
| Tıklama modeli | `behavior.click_model` | sigmoid, doğrusal |
| Bot | `bots.ratio / placement / behavior` | bkz. E3 |
| Savunma | `weighter`, `c` | uniform, trust_radius (c ∈ {.5,1,2}) |
| Dilim uzunluğu | `slate_size` | 1, 5, 10 (duyarlılık) |

Yöntem: **tek-faktör (OFAT) varsayılan etrafında** + yalnızca hipotezli iki etkileşim için tam faktöriyel (λ×h, yerleşim×ağ).

## 5. Hesaplama bütçesi (ÖLÇÜLMÜŞ: pilot_e2, tam boyut 500 kullanıcı × 20.000 tur)
Koşu başına ≈ 3,5–4,2 sn (LinUCB / ağ destekli LinUCB; klasik ajanlar ≈ 3 sn). Koşu sayıları YAML'lara göre:
E1 ≈ 2.160, E2a = 8.100 (karıştırılmış graf kontrolleriyle), E2b = 2.400, E3 ≈ 3.060 (ratio=0 tekrarları elenmiş), E4 ≈ 2.400 → **≈ 18.100 koşu ≈ 20 CPU-saat**
(8 çekirdekte ≈ 2,5–3 saat). E2a'nın 3 tohumluk pilotu: `configs/e2a_pilot.yaml` (540 koşu). İlk tahmindeki 25–50 CPU-saat aşırı kötümserdi. Gerekirse kesme kaldıraçları:
1. Duyarlılık ızgaralarını 10 tohumla çalıştır, başlık karşılaştırmaları 30 tohumla.
2. `n_users=300`, `rounds_per_user=30` (geliştirme ve ikincil ızgaralar).
3. Koşular checkpoint'li (`socbandit run` kesilirse kaldığı yerden devam eder); `--jobs N` ile paralel.

**Ayar protokolü:** `socbandit tune configs/tune.yaml` (ayrık tuning tohumları 10000–10004); savunma eşiği `c` ayrıca SALDIRI ALTINDA
`configs/tune_trust.yaml` ile ayarlanır (c büyükse ağırlık hep 1 olur: güven yarıçapı ≈ 0,02–0,1'e iner, savunma etkisizleşir).
**Seçilen değerler:** ε=0,1; UCB1 c=0,1; LinUCB α=4; net_linucb α=4 (hepsi ızgara içinde). Faz diyagramına eklenen ajanlar `configs/tune_phase.yaml` ile aynı bütçeyle ayarlandı: block_linucb α=8 (komşu ortalaması ve Laplacian), Laplacian karışımlı net_linucb α=4. Seçilen değer ızgaranın
KENARINDAYSA ızgara genişletilip ayar tekrarlanır; her ajan eşit bütçeyle (5 değer) ayarlanır.

## 6. Geçerlilik tehditleri (rapora)
İç: kalibrasyon seçimleri sonuçları etkileyebilir (duyarlılık ile ele alınır); ajanların ayarlama eşitliği. Dış: sentetik ilgi/homofili modeli; SNAP yalnız yapı sağlar; tek tıklama modeli ailesi. Yapı: pseudo-regret gerçek kullanıcı değerini temsil eder varsayımı. Sonuç: çok sayıda karşılaştırma → Holm düzeltmesi, etki büyüklükleri.
