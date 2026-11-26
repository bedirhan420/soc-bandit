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
| **AS2 / Hafta 4** | **Ön-kayıt (E2c koşulmadan önce, E2a/E2b sonuçlarına dayanarak):** H2f: HANS, homofilinin hiçbir düzeyinde ağsız LinUCB'den anlamlı biçimde kötü değildir (düşük homofilide komşu ağırlığı kendiliğinden ≈ 0'a iner). H2g: h ≥ 0,75'te HANS, en iyi sabit λ'dan (aynı deneyde, ortalamaya göre seçilmiş — rakibe iyimser) kötü değildir; h ≤ 0,5'te Laplacian rakiplerinden kötü değildir. H2h: HANS'ın kazancı yüksek homofilide sosyaldir: gerçek graf − karıştırılmış graf < 0 ve HANS − hans_self < 0; düşük homofilide ikisi de ≈ 0. | **E2c** | E2a ile aynı 30 koşul ve tohumlar; ajan (hepsi α = 4): ağsız, sabit λ {0,25; 0,5}, Laplacian λ=0,25, blok-Laplacian, blok-ortalama, HANS, hans_self (komşusuz ablasyon), hans_shuffled (kontrol) | `head_to_head__hans_mean` (HANS − her rakip, ağsızın yüzdesi; Wilcoxon + Holm, karar: kazanır/fark yok/kaybeder), `social_contribution` (hans_mean ↔ hans_shuffled), ağsıza göre ısı haritaları; λ tanıları `meta_agent_hans_*` | Fig. HANS vs en iyi rakip (h ekseni, panel = ağ × gürültü), kazanç ayrıştırması tablosu |
| **AS3** | H3a: bot oranı arttıkça tüm ajanlar bozulur. H3b: hub yerleşimi, **ağ destekli** LinUCB'yi ağsıza göre **orantısız** daha çok bozar (etkileşim: yerleşim×ağ). H3c: güven-ağırlıklı savunma bozulmayı azaltır, ancak bot=0'da küçük bir maliyeti olabilir (Cheng 2025 Fig. 7); etkisi sınırlı kalabilir çünkü ağırlık güven yarıçapına bağlıdır, bot kimliğine değil. H3d: hedefli botlar popülerlik/UCB1'i en çok yanıltır. | **E3** | bot oranı {0,5,10,20,30%} × yerleşim {rastgele, hub} × bot tipi {hedefsiz, hedefli}; ajan {popülerlik, UCB1, LinUCB±savunma, net±savunma} | göreli bozulma farkı; (yerleşim×ağ) etkileşimi (fark-farkı, bootstrap GA) | Fig. dayanıklılık eğrileri, savunma kazancı tablosu, hedef maruziyeti |
| **AS4** | H4a: sömürücü ajanlar (popülerlik, düşük ε/c) CTR'ı yüksek, çeşitliliği düşük yapar; CTR–çeşitlilik ters ilişkilidir. H4b: topoloji (BA hub'lı) maruziyet eşitsizliğini WS'ye göre artırır. | **E4** | ağ {BA, WS} × homofili {düşük, yüksek}; keşif parametresi süpürmesi | Spearman(CTR, 1−Gini/ILD); Pareto cephesi | Fig. Pareto, çeşitlilik tablosu |
| AS2 / Hafta 5 | H6a–H6c (aşağıda ön-kayıt): AS2 bulguları gerçek topolojide, arkadaş önerisi görevinde tekrarlanır | **E5** | `configs/e5_snap_friend.yaml` | kabul oranı, pişmanlık, `head_to_head__hansg_mean`, `social_contribution` | Tek tablo + kısa tartışma |
| AS2 / Hafta 5c | H7a–H7d (aşağıda ön-kayıt): HANS'ın gözlem varyansı düzeltmesi arkadaş izinde zararı giderir | **E5b** | `configs/e5b_snap_friend_validation.yaml` | `head_to_head__hansgemp_mean`, `social_contribution` | Tek tablo + kısa tartışma |

**Ön-kayıttan sapma (26.11, e2c_pilot sonrası, tam E2c koşulmadan önce):** E2c'de tüm ajanlar α = 4 ile koşulur (tune_hans α = 8 seçmişti). Pilot, α = 8'in profil gürültüsüz (σ = 0) hücrelerde ağsız LinUCB dahil HER ajana +%8–11 pişmanlık eklediğini gösterdi (3 tohum, BA: lin α=8 +%8,3 / +%9,3; blok-Laplacian α=4 +%1,5 vs α=8 +%11,3). Ayar tek koşulda (σ = 0,3) 5 tohumla yapıldığı için 4 ile 8 ayırt edilemiyordu (15193 ± 1109 vs 15037 ± 1531). Referansla aynı α, yöntem karşılaştırmasını α farkından arındırır. **Sonuç:** E2a'daki H2c bulgusu ("blok ajan σ = 0'da %9–12 kötü") büyük olasılıkla blok ajanın α = 8 ile koşulmasından kaynaklanıyor; E2c'deki `block_mean` (α = 4) bunu yeniden ölçer ve H2c E2c'ye göre raporlanır. Hipotez metinleri değiştirilmedi.

**E2c sonrası kural (26.11):** E2c (tohum 0–29) HANS v1'in doğrulayıcı testidir ve sonuçları olduğu gibi raporlanır. E2c sonuçlarına bakılarak yapılan her HANS değişikliği için E2c artık geliştirme verisidir: değişiklik, ön-kayıtlı hipotezlerle ve daha önce hiç kullanılmamış **100–129 tohumlarında** ayrı bir doğrulama deneyiyle test edilmeden raporlanmaz. Teşhis koşuları yalnız 0–2 tohumlarını kullanır (`scripts/diag_hans/`).

**Ön-kayıt: E2d — HANS-G doğrulaması (26.11, koşulmadan önce).** HANS-G (`agents/hans_gate.py`) komşu bilgisini, paylaşılan modelle tıklamaları komşusuz bağlamdan daha iyi öngördüğü sürece kullanır (prequential karesel hata farkının üstel ortalaması < 0). E2c teşhisine bakılarak tasarlandı; geliştirme kontrolü yalnız 0–2 tohumlarında, 4 hücrede yapıldı ve parametreleri (warmup = 200, yarı ömür = 2000, min λ = 0,01) önceden seçilip ayarlanmadı. Doğrulama `configs/e2d_hansg_validation.yaml`, **tohum 100–129**, E2c ile aynı 30 koşul ve rakipler. Hipotezler (Wilcoxon, tablo boyunca Holm, α = 0,05):
- **H4a:** HANS-G hiçbir hücrede ağsız LinUCB'den anlamlı biçimde kötü değildir (HANS v1'in E2c'de karşılayamadığı H2f).
- **H4b:** σ = 0 ve h ∈ {0,25; 0,5} hücrelerinde (4 hücre) HANS-G, HANS v1'den anlamlı biçimde iyidir.
- **H4c:** h ≥ 0,75 ve σ ∈ {0,3; 0,6} hücrelerinde (8 hücre) HANS-G, HANS v1'den anlamlı biçimde kötü değildir (yüksek homofili kazancı korunur).
- **H4d:** h ≥ 0,75 ve σ ≥ 0,3'te HANS-G'nin kazancı sosyaldir: `hansg_mean` − `hansg_shuffled` < 0 (anlamlı).
Ayrıca (hipotez değil, tanımlayıcı): her hücrenin en iyi rakibine karşı kazanç / fark yok / kayıp sayıları, H2g ile aynı biçimde. Sonuç ne çıkarsa çıksın raporlanır; E2d'den sonra HANS-G değiştirilirse yeni bir doğrulama gerekir. **Sonuç (26.11):** H4a tutmadı (σ = 0, h ≤ 0,5'te 5 hücrede ağsızdan +%3,0–3,6 kötü; HANS-G ≈ hans_self, yani öz-kestirimden), H4b 4/4, H4c 8/8, H4d 8/8 tuttu. Ayrıntı: docs/07.

**Ön-kayıt: E3b — kamuflajlı botlar (Hafta 5, 26.11, koşulmadan önce).** `configs/e3b_camouflage.yaml`, BA, σ = 0,3, h ∈ {0,5; 0,9}, bot oranı {0; 0,05; 0,10; 0,20}, yerleşim {random, hub}, davranış {targeted_promotion, camouflage}; tohum 0–29; tüm ajanlar α = 4. Kamuflajlı bot (`bots/behaviors.py`) hedef içeriğe her zaman, diğerlerine düğümündeki homofilik ilgi vektörüyle gerçek bir kullanıcı gibi tıklar. Ölçüt: tur başı pişmanlıktaki bozulma (aynı ajan, tohum ve homofilide bot yokken değere göre). Ağ kullanan ajanlar: `net_plain`, `net_trust`, `block_laplacian`, `hans_mean`, `hansg_mean`, `hansg_trust`. Hipotezler (Wilcoxon, tablo boyunca Holm, α = 0,05; yalnız oran ≥ 0,10 hücreleri):
- **H5a (graf saldırı yüzeyidir):** Kamuflajlı botlarda, h = 0,9'da, ağ kullanan ajanların bozulması ağsız `linucb_plain`'inkinden büyüktür (`bot_attack`, diff_vs_ref > 0).
- **H5b (merkez yerleşim):** Ağ kullanan ajanlarda hub yerleşimi rastgele yerleşimden daha zararlıdır; `linucb_plain`'de anlamlı fark yoktur (`bot_contrast__placement`).
- **H5c (kamuflaj güven ağırlığını atlatır):** Güven ağırlığı (`*_trust`) hedefli botlarda bozulmayı azaltır, kamuflajlı botlarda azaltmaz: kamuflaj − hedefli farkı (`bot_contrast__behavior`) trust ajanlarında pozitif ve anlamlıdır.
- **H5d (keşif sorusu, yönsüz):** HANS-G'nin kapısı saldırı altında komşu bilgisini kısar mı? `hansg_mean` ile `hans_mean` bozulmaları karşılaştırılır; `meta_agent_gate_open_share` raporlanır.
İkincil: hedef içeriğin gerçek kullanıcılara gösterilme payındaki artış (`target_lift`). Pilot (`e3b_camouflage_pilot.yaml`, tohum 0–2) yalnız boru hattı içindir. **Sonuç (26.11):** H5a tutmadı, H5b kısmen (hedefli botlarda), H5c tutmadı (kamuflaj daha az zararlı), H5d: kapı korumuyor. Ayrıntı: docs/08.

**Ön-kayıt: E5 — SNAP ego-Facebook arkadaş önerisi (Hafta 5, 26.11, koşulmadan önce).** `configs/e5_snap_friend.yaml`: gerçek arkadaşlık topolojisi (her tohumda 500 düğümlük BFS alt grafı), sentetik homofilik ilgi, kabul = σ(−5 + 0,5·log(1+ortak komşu) + 4·kosinüs); kol = arkadaşların arkadaşı aday, k = 3; h ∈ {0; 0,5; 0,9}, σ ∈ {0,3; 0,6}; tohum 0–29; ajanlar α = 4. Hipotezler (Wilcoxon, tablo boyunca Holm, α = 0,05):
- **H6a (AS2 tekrarı):** h = 0,9'da HANS-G ağsız LinUCB'den anlamlı biçimde iyidir (her iki σ); h = 0'da anlamlı biçimde kötü değildir.
- **H6b (sosyal katkı):** h = 0,9'da `hansg_mean` − `hansg_shuffled` < 0 ve anlamlıdır; h = 0'da anlamlı değildir.
- **H6c (sabit λ'nın bedeli tekrarlanır):** h = 0'da `net_mean` λ = 0,5 ağsızdan anlamlı biçimde kötüdür.
Tanımlayıcı: öğrenen ajanların ortak-komşu sezgiseline (`common_neighbors`) göre durumu; en iyi rakibe karşı sayım. Pilot (`e5_snap_friend_pilot.yaml`, tohum 0–2) yalnız boru hattı içindir. **Sonuç (26.11):** H6a ve H6b tutmadı (zarar öz-kestirimden: arkadaş ortamındaki geçmiş biçimi HANS'ın varsayımıyla uyumsuz), H6c σ = 0,3'te tuttu, σ = 0,6'da tutmadı. Ayrıntı: docs/08.

**Ön-kayıt: E5b — HANS gözlem varyansı düzeltmesinin doğrulanması (Hafta 5c, 26.11, koşulmadan önce).** E5'e bakıldıktan sonra HANS'a bir seçenek eklendi: `obs_variance: empirical`. Tek gözlemin yayılımı (σ²) artık her gözlemin tek-sıcak olduğu varsayılmadan, gerçek kare norm toplamından (Σ||x||², `ObservableState.history_sq`) kestirilir. Tek-sıcak tıklamalarda iki formül özdeştir (test edildi). Düzeltme yalnız geliştirme tohumlarında (900–902, sahte graf) denendi. Bu yüzden doğrulama KULLANILMAMIŞ tohumlarla yapılır: `configs/e5b_snap_friend_validation.yaml`, tohum 100–129, E5 ile aynı ızgara ve ortam. Ajanlar: E5'tekiler (`hansg_mean` = v1, dondurulmuş) + `hansemp_self` (komşusuz), `hansgemp_mean`, `hansgemp_shuffled`. **İçerik izi değişmez:** varsayılan `multinomial` kalır, E2c/E2d/E3b sonuçları bu seçenekten etkilenmez. (Geliştirme kontrolü, tohum 0–2: içerik izinde `empirical`, σ = 0'da HANS-G'yi %1–3 → %4,5–7 kötüleştirdi; içerik vektörleri Dirichlet karışımı olduğu için bu beklenen bir fark. Bu yüzden içerik izinde v1 korunur.) Hipotezler (Wilcoxon, tablo boyunca Holm, α = 0,05):
- **H7a (zarar gider):** 6 hücrenin hiçbirinde `hansgemp_mean`, `no_network`'ten anlamlı biçimde kötü değildir.
- **H7b (düzeltme v1'den iyi):** σ = 0,3'ün üç hücresinde `hansgemp_mean`, `hansg_mean`'den anlamlı biçimde iyidir.
- **H7c (ağ fayda verir):** h = 0,9'da (iki σ) `hansgemp_mean`, `no_network`'ten anlamlı biçimde iyidir.
- **H7d (keşif, Holm'suz):** h = 0,9'da sosyal katkı (`hansgemp_mean` − `hansgemp_shuffled`) negatiftir (gerçek graf yardım eder).
Tanımlayıcı: `common_neighbors` ile karşılaştırma; `hansemp_self` − `no_network` farkı (öz-kestirimin bedeli). Sonuçlar E5 tablolarıyla birlikte raporlanır; E5'in olumsuz sonucu silinmez, "v1 arkadaş izinde başarısız; düzeltme sonradan, yeni tohumlarla sınandı" diye yazılır. **Sonuç (26.11, tohum 100–129):** H7a kısmen (6 hücrenin 5'inde ağsızdan kötü değil; h = 0,9, σ = 0,3'te +%1,0, Holm p = 1,4e-4). H7b tuttu (σ = 0,3'te v1'den −%11,4 / −%11,1 / −%2,3, üçü de anlamlı). H7c tutmadı (h = 0,9: +%1,0 kötü / −%0,4 anlamsız). H7d σ = 0,3'te tuttu (sosyal katkı −%0,47, Holm p = 0,0025), σ = 0,6'da tutmadı. v1'in E5'teki zararı yeni tohumlarda da tekrarlandı (+%10,5 / +%10,7 / +%3,3). Ayrıntı: docs/08.

Eski `e2_network_ablation` (pilot) arşivde kalır; raporlanan AS2 sonuçları E2a/E2b'den gelir. Laplacian ve yayılım düzgünleştiricileri artık uygulanmış ve test edilmiştir.

## 4. Ablasyon kaydı (her biri bir YAML anahtarı)
| Bileşen | Anahtar | Düzeyler |
|---|---|---|
| Ağ bilgisi | `net_linucb.neighbor_weight` | 0 (=ağsız), .25, .5, .75, 1 |
| Düzgünleştirici | `smoother` | identity, neighbor_mean, propagation, laplacian |
| Ağ bilgisinin birleşimi | ajan | sabit λ karışımı (`net_linucb`), blok birleştirme (`block_linucb`), HANS (`hans_linucb`), HANS-G (`hans_gate_linucb`) |
| HANS bileşenleri | `use_neighbors`, `use_profile`, `neighbor_weighting`, `lambda_max`, `shuffled` | komşusuz (öz-kestirim ablasyonu), profilsiz, komşu ağırlığı {eşit, hassasiyet}, λ üst sınırı, karıştırılmış graf |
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
E1 ≈ 2.160, E2a = 8.100 (karıştırılmış graf kontrolleriyle), E2b = 2.400, E2c = 8.100 (HANS koşusu ≈ 2× LinUCB süresi → ≈ 15 CPU-saat; pilotu `configs/e2c_pilot.yaml`, 810 koşu), E3 ≈ 3.060 (ratio=0 tekrarları elenmiş), E4 ≈ 2.400 → **≈ 18.100 koşu ≈ 20 CPU-saat**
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
