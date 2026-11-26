# Hafta 5 notları — kamuflajlı botlar (E3b) ve SNAP arkadaş önerisi (E5)

## E3b: graf bir saldırı yüzeyi mi?
| Dosya | İçerik |
|---|---|
| `bots/behaviors.py` | `CamouflageBot` ("camouflage"): hedefe her zaman, diğer içeriklere düğümündeki homofilik ilgi vektörüyle gerçek bir kullanıcı gibi tıklar |
| `core/interfaces.py`, `environment/content_env.py` | `BotBehavior.react_with(slate, uniforms, genuine_probs)`; eski bot davranışları değişmez |
| `analysis/summary.py` | `bot_degradation_long`, `bot_attack_table` (koşul × ajan bozulma, referansa göre fark), `bot_contrast_table` (hub − random, camouflage − targeted) |
| `agents/factories.py` | HANS-G için güven ağırlığı (`trust_c`) |
| `configs/e3b_camouflage*.yaml` | 26 koşul × 8 ajan × 30 tohum = 6240 koşu; ön-kayıt H5a–H5d (protokol) |

Neden kamuflaj: klasik hedefli bot neredeyse yalnız hedefe tıklar; tıklama geçmişi komşularınınkine benzemez ve güven
ağırlığı (aykırı gözlem) onu yakalayabilir. Kamuflajlı bot homofili yüzünden komşularına benzer; komşu ortalamasına ve
HANS'ın homofili kestirimine sızarken hedefi taşır. Bozulma, aynı ajan / tohum / homofilide bot yokken değere göre
ölçülür (tur başı pişmanlık; kümülatif pişmanlık bot oranıyla kendiliğinden düşerdi).

Çıktılar (`results/report/e3b_camouflage/`): `bot_attack.csv` (H5a, H5d), `bot_contrast__placement.csv` (H5b),
`bot_contrast__behavior.csv` (H5c).

## E5: SNAP ego-Facebook arkadaş önerisi
| Dosya | İçerik |
|---|---|
| `networks/generators.py` | `SnapEgoFacebookLoader`: `.txt` / `.txt.gz`, öz-döngü ve küçük bileşenler atılır, rng'li BFS alt örnekleme; dosya yoksa indirme talimatı |
| `environment/friend_env.py` | `FriendOfFriendCandidates`, `FriendRecEnvironment` (durağan graf, CRN'li aday ve gürültü, kabul edilenler hariç) |
| `environment/builder.py`, `config.py` | `track: friend`; `behavior.acceptance_model / acceptance_params / candidate_params` |
| `agents/baselines.py` | `common_neighbors`: ortak komşu sayısına göre sezgisel taban çizgisi |
| `configs/e5_snap_friend*.yaml` | 6 koşul × 8 ajan × 30 tohum = 1440 koşu; ön-kayıt H6a–H6c |

Kol özellikleri: [aday profili (d), log(1+ortak komşu), log(1+derece)/log n]. Kabul edilen adayın profili kullanıcının
geçmişine yazılır; böylece HANS ve graf düzgünleştiricileri içerik izindekiyle aynı biçimde çalışır.
Kabul kalibrasyonu yalnız geliştirme tohumunda (900) ve SNAP'e benzer sahte bir grafta yapıldı: ortalama kabul ≈ 0,12,
tur başı en iyi 3 ≈ 0,32. Sürüm 1'de graf durağan: kabul edilen bağlantı komşuluğa eklenmez (önbellekli graf
düzgünleştiricileri bayatlardı); dinamik graf sürüm 2.

**Düzeltme (26.11, E5 sonucu görülmeden):** İlk E5 koşusu "Kullanıcı 5 için yeterli aday yok (0 < 3)" hatasıyla
durdu. SNAP ego-Facebook 10 ego ağının birleşimi olduğundan 500 düğümlük BFS alt grafı çoğu zaman bir ego ağıdır ve ego
düğümü alt graftaki herkesle arkadaştır: ona önerilecek kimse yoktur. Arkadaş olmayanı k'den az olan kullanıcılar artık
gelişlerden çıkarılıyor (tüm ajanlar için aynı; sayısı `world_n_ineligible_users`). Hata ilk böyle kullanıcı geldiğinde
oluştuğu için hiçbir E5 sonucu kullanılmadı; E5 baştan koşuldu.

Veri: https://snap.stanford.edu/data/facebook_combined.txt.gz → `data/snap/` (sıkıştırılmış hâliyle olabilir).

## Sonuçlar (30 tohum; olduğu gibi)

### E3b
| Hipotez | Sonuç |
|---|---|
| H5a: kamuflajda ağlı ajanlar ağsızdan çok bozulur (h = 0,9) | **Tutmadı.** Kamuflajlı botlar kimseye anlamlı zarar vermiyor (bozulma < %1,6, hiçbir fark anlamlı değil). |
| H5b: hub, ağlı ajanlar için rastgele yerleşimden zararlı; ağsızda değil | **Kısmen.** Hedefli botlarda sabit λ ve HANS ajanlarında anlamlı (h = 0,9, oran 0,2: +4–7 puan); ağsızda değil. Blok-Laplacian'da tersine; kamuflajda yalnız sabit λ, h = 0,5. |
| H5c: güven ağırlığı hedefliye karşı işe yarar, kamuflaja karşı yaramaz | **Tutmadı; önkabul yanlış.** Kamuflaj hedefliden daha az zararlı (fark negatif ve anlamlı). Güven ağırlığı sabit λ'yı korumuyor (h = 0,9 hub 0,2: %10,9 vs %10,5), HANS-G'yi biraz koruyor (%5,2 vs %6,5). |
| H5d (keşif): HANS-G'nin kapısı saldırıda komşuyu kısar mı? | **Kısmıyor.** Hedefli botlarda HANS-G, HANS'tan biraz fazla bozuluyor (%6,5 vs %5,5). |

- Graf saldırı yüzeyi, ama hedefli botlar ve hub yerleşimi üzerinden: sabit λ %10,5, HANS-G %6,5, ağsız ≈ 0.
- Kamuflajlı bot gerçek kullanıcı gibi tıkladığı için komşularına çoğunlukla doğru bilgi taşıyor.
- Hedef içeriğin gösterilme artışı bütün ajanlarda aynı (~2,2–3 puan): yayılım paylaşılan modelden, komşuluktan değil.
- En dayanıklı ağlı yöntem blok-Laplacian (en kötü hücrede ~%2).

### E5
| Hipotez | Sonuç |
|---|---|
| H6a: h = 0,9'da HANS-G ağsızdan iyi; h = 0'da kötü değil | **Tutmadı.** σ = 0,6, h = 0,9'da iyi (−%2,2); σ = 0,3'te her h'de kötü (+%9,8 / +%11,3 / +%3,4, anlamlı). |
| H6b: h = 0,9'da kazanç sosyal | **Tutmadı.** Gerçek − karıştırılmış graf her yerde ≈ 0. |
| H6c: h = 0'da sabit λ = 0,5 ağsızdan kötü | **Kısmen.** σ = 0,3'te +%3,9 (Holm p < 10⁻⁶); σ = 0,6'da −%0,1 (anlamsız). |

Teşhis (geliştirme tohumu 901, sahte graf): HANS-G = HANS = karıştırılmış HANS-G, yani zarar öz-kestirimden. Arkadaş
ortamında geçmiş, kabul edilen arkadaşların PROFİLLERİNİN toplamı; HANS'ın varyans formülleri tek-sıcak tıklamalar
varsayıyor. Kestirimler bozuluyor (τ² = 1e-6, σ² = 0,78) ve komşusuz HANS bile ağsızdan %4,5 kötü. Bu, HANS'ın
arkadaş önerisinde çalışmadığını değil, ortamın geçmiş biçiminin HANS'ın modeliyle uyumsuz kurulduğunu gösterir.
Gelecek çalışma: geçmişi tıklama benzeri tutmak ve 100–129 tohumlarında yeniden doğrulamak.

Ayrıca: bu görevde ağ kazancı küçük (en iyi sabit λ ≈ −%1); σ = 0,6'da ortak-komşu sezgiseli bütün haydutları
geçiyor (−%3 ile −%5); kabul olasılığında ortak komşu terimi ilgi benzerliğine baskın.

## Komutlar
```bash
make test                   # 139 test
make e3b JOBS=8             # 6240 koşu
make e5 JOBS=8              # 1440 koşu (SNAP dosyası gerekir)
socbandit analyze results/ --out results/report
```

## Hafta 5c: HANS düzeltmesi (arkadaş izi)
Sorun (yukarıdaki E5 teşhisi): HANS, "bir gözlemin ne kadar gürültülü olduğunu" (σ²) her gözlemin tek bir konuya
tıklama olduğunu varsayarak hesaplıyordu. Arkadaş izinde bir gözlem, kabul edilen kişinin profil karışımı. Bu yüzden
σ² olduğundan büyük, profil güveni (τ²) neredeyse sıfır çıkıyordu.

Düzeltme: `obs_variance: empirical`. σ², gözlemlerin gerçek kare normlarından hesaplanır (`history_sq`). Tek-sıcak
tıklamalarda eski formülle birebir aynıdır. Varsayılan değişmedi (`multinomial`), içerik deneyleri aynı kalır.

Geliştirme sonucu (tohum 900–902, sahte graf, ağsıza göre pişmanlık farkı):

| Hücre | v1 (komşusuz / HANS-G) | düzeltilmiş (komşusuz / HANS-G) |
|---|---|---|
| h0 σ0.3 | +%9,6 / +%9,6 | −%0,3 / −%0,4 |
| h0.5 σ0.3 | +%9,1 / +%9,0 | −%0,3 / −%0,1 |
| h0.9 σ0.3 | +%10,5 / +%10,5 | −%0,8 / −%1,3 |
| h0.9 σ0.6 | −%0,6 / −%0,6 | −%0,4 / −%0,3 |

İçerik izinde (tohum 0–2) `empirical` σ = 0'da daha kötü (HANS-G +%4,5–7, v1 +%1–3); h = 0,9'da ikisi aynı (≈ −%21–23).
İçerik vektörleri de karışım (ortalama ||v||² ≈ 0,54), yani v1'in formülü orada da bir yaklaşım; ama doğrulanmış olan
o. Sınırlılık olarak raporlanır.

Doğrulama: E5b, kullanılmamış tohum 100–129 (ön-kayıt H7a–H7d, docs/03).

```bash
make test                   # 148 test
make e5b JOBS=8             # 1620 koşu, ~1 saat (SNAP dosyası gerekir)
socbandit analyze results/ --out results/report
```

### E5b sonuçları (tohum 100–129, ağsıza göre pişmanlık farkı; Holm)
| Hücre | v1 HANS-G | düzeltilmiş HANS-G | en iyi sabit λ | ortak komşu |
|---|---|---|---|---|
| h0 σ0.3 | +%10,5 | **−%0,9** (anlamlı iyi) | +%0,6 | +%12,1 |
| h0 σ0.6 | +%0,6 | +%0,2 (fark yok) | −%0,1 | **−%3,3** |
| h0.5 σ0.3 | +%10,7 | −%0,3 (fark yok) | +%0,3 | +%9,7 |
| h0.5 σ0.6 | +%0,2 | +%0,3 (fark yok) | −%0,1 | **−%3,7** |
| h0.9 σ0.3 | +%3,3 | +%1,0 (anlamlı kötü) | **−%0,8** | +%0,5 |
| h0.9 σ0.6 | **−%2,1** | −%0,4 (fark yok) | −%0,9 | **−%4,1** |

| Hipotez | Sonuç |
|---|---|
| H7a: hiçbir hücrede ağsızdan kötü değil | **Kısmen** (5/6; h0.9 σ0.3'te +%1,0) |
| H7b: σ = 0,3'te v1'den iyi | **Tuttu** (3/3; −%11,4 / −%11,1 / −%2,3) |
| H7c: h = 0,9'da ağsızdan iyi | **Tutmadı** |
| H7d: h = 0,9'da gerçek graf yardım eder | **σ = 0,3'te tuttu** (−%0,47), σ = 0,6'da yok |

Yorum: düzeltme büyük arızayı (+%10) giderdi; HANS artık arkadaş izinde "güvenli" (±%1). Kalan +%1,0'ın kaynağı
öz-kestirim (komşusuz `hansemp_self` aynı hücrede +%1,5; komşular bunun yarısını geri alıyor). Bedel: v1'in
h0.9 σ0.6'daki −%2,1 kazancı −%0,4'e düştü. Bu görevde ağdan gelen kazanç zaten küçük, çünkü adayın ortak komşu
sayısı özelliklerde var (graf bilgisi kolun içinde). Gürültülü profilde (σ = 0,6) basit ortak-komşu sezgiseli
bütün haydutları geçiyor. Makaledeki mesaj: "Graf, görev graf bilgisini zaten kolda taşıyorsa az yardım eder;
HANS'ın güvencesi gözlem modelinin doğru kurulmasına bağlı."
