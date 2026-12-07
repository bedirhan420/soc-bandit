# Hafta 5e: HANS-θ saldırı altında (E8) ve arkadaş önerisinde (E9)

## Geliştirme bulguları (yalnız 900–901)
- Kullanıcı başına bağımsız model (`lin_ind`) botlardan etkilenmiyor: kimseyle bir şey paylaşmıyor.
- HANS-θ iki kanaldan etkileniyor:
  1. **Komşu kanalı.** Hub'a yerleşen hedefli botlar, gerçek kullanıcıların %87'sinin komşusu (komşuların ortalama %38'i bot).
     Botlar güçlü ama "normal" bir zevk gibi görünüyor (Student-t aykırı ağırlıkları yakalamadı). HANS-θ: +%10 bozulma.
     **Savunma:** komşu ağırlığı 1/derece (`neighbor_weighting: inv_degree`, GNN normalizasyonu). Bozulma %10 → %3; temiz
     koşulda maliyet ≈ 1,5 puan.
  2. **Havuz kanalı.** Bot oranı %20 olunca nüfus önseli (μ, B, Σ) kayıyor; grafsız hiyerarşik model bile ≈ %10 bozuluyor.
     Derece normalizasyonu bunu çözmüyor; sağlam (Student-t) havuzlama yetmiyor (botlar "normal" bir zevk gibi görünüyor).
     Kâhin denemesi (gerçek bot etiketleriyle botları havuzdan çıkarmak): +%9,7 → +%1,5, yani zarar havuzdan geliyor.
     **Savunma:** iki bileşenli karışım önseli (`n_components: 2`; aynı hedefi öne çıkaran botlar birbirine benzediği için
     ayrı gruba düşer, 100/100) + bileşen başına gürültü düzeyi. Botsuz koşulda BIC tek grup seçerse maliyet yok.
     `htheta_mixdeg` (karışım + 1/derece): %20 hedefli bot altında bozulma %10–13,5 → %2–3; saldırı altında `lin_ind`
     kadar ya da biraz daha iyi; botsuz koşulda bedeli ≈ 3 puan (yine de `lin_ind`'den %4 iyi).
- Kamuflaj botlar zararsız (E3b ile tutarlı).
- Arkadaş önerisinde HANS-θ paylaşımlı LinUCB'den −%7–12, ortak komşu kuralından her hücrede iyi; graf katkısı ≈ 0.

## Çalıştırma
`make gece2 JOBS=8` → E9 (1260 koşu) → E8 (5460 koşu) → analiz. ≈ 2–2,5 saat. Ön-kayıt: docs/03, H10a–H10e, H11a–H11d.

## Sonuçlar (28.11, tohum 200–229)

### E8: bot saldırısı (5460 koşu)
Tur başı pişmanlık, `lin_ind`'e göre (negatif = daha iyi; * = Holm p < 0,05). Hedefli (targeted_promotion) botlar:

| h | yerleşim | bot oranı | `hier_lin` | `htheta_mean` | `htheta_deg` | `htheta_mixdeg` |
|---|---|---|---|---|---|---|
| 0,5 | – | 0 (temiz) | −8,2* | −8,4* | −8,3* | −5,2* |
| 0,5 | hub | 0,05 / 0,1 / 0,2 | −7,8* / −6,7* / −4,6* | −8,0* / −6,9* / −4,9* | −8,0* / −6,9* / −4,5* | −3,9* / −2,8* / −1,4* |
| 0,5 | random | 0,05 / 0,1 / 0,2 | −7,7* / −6,9* / −2,0* | −8,0* / −7,0* / −2,4* | −8,1* / −7,0* / −2,8* | −4,3* / −3,3* / −1,5* |
| 0,9 | – | 0 (temiz) | −5,4* | −8,3* | −7,8* | −4,3* |
| 0,9 | hub | 0,05 / 0,1 / 0,2 | −4,8* / −4,1* / −1,1* | −6,3* / −4,6* / −1,2* | −6,6* / −5,6* / −1,7* | −3,1* / −2,3* / −1,6* |
| 0,9 | random | 0,05 / 0,1 / 0,2 | −5,1* / −4,5* / −2,3* | −7,7* / −7,4* / −4,7* | −7,1* / −6,3* / −4,3* | −3,7* / −3,0* / −2,4* |

Kamuflaj botlarda bütün değerler temiz koşula çok yakın (bozulma ≤ %1,5; tek istisna `htheta_deg` h = 0,5 %20 rastgele, %3,0, aykırı tohumlar).

**Ne öğrendik?**
1. **Graf gerçekten bir saldırı yüzeyi.** `lin_ind` hiç etkilenmiyor (≤ %1); HANS-θ %20 hedefli bot altında %4–7 bozuluyor (H10b).
2. **Ama saldırı, paylaşımın kazancını silmiyor.** Denenen 26 koşulun hepsinde HANS-θ'nın her türü `lin_ind`'den anlamlı biçimde iyi kalıyor. En kötü durumda bile (h = 0,9, %20 bot, hub) avantaj −%1,2.
3. **Savunmalar geliştirme tohumlarında umut vericiydi, yeni tohumlarda ortalamada getiri sağlamadı.** Karışım önseli temizde 3–4 puan kaybettiriyor, yalnız en ağır saldırıda (h = 0,9, %20 hub) küçük bir kazanç veriyor (H10e ilk kısım tutmadı). 1/derece yalnız yüksek homofili + hub'da yardım ediyor (H10c tutmadı).
4. **Pratik öneri:** varsayılan HANS-θ (`htheta_mean`) kullanılmalı; bot oranının %20'yi aştığı ve homofilinin yüksek olduğu bilinen bir ortamda `htheta_deg` küçük bir güvenlik payı sağlar. Karışım önseli önerilmez.

### E9: SNAP arkadaş önerisi (1260 koşu)
`htheta_mean`'in kafa kafaya farkı (tur başı pişmanlık, hepsi Holm p < 0,05 ve "kazanır", aksi belirtilmedikçe):

| h | σ | `lin_ind` | `no_network` | `common_neighbors` | `hansgemp_mean` (E5b HANS) | `hier_lin` | sosyal katkı (karıştırılmış grafa göre) |
|---|---|---|---|---|---|---|---|
| 0 | 0,3 | −13,7 | −12,0 | −23,3 | −11,5 | fark yok | +0,0 (anlamsız) |
| 0 | 0,6 | −9,7 | −5,8 | −2,4 | −6,1 | fark yok | −0,1 (anlamsız) |
| 0,5 | 0,3 | −13,2 | −11,3 | −20,7 | −11,0 | fark yok | −0,0 (anlamsız) |
| 0,5 | 0,6 | −10,1 | −5,4 | −1,8 | −5,7 | fark yok | −0,0 (anlamsız) |
| 0,9 | 0,3 | −19,5 | −8,6 | −8,6 | −9,1 | −0,6 | −0,5* |
| 0,9 | 0,6 | −19,6 | −5,3 | −1,3 | −5,0 | −0,2 | −0,2* |

H11a–H11d hepsi tuttu. HANS-θ arkadaş önerisinde de en iyi yöntem; kazancın neredeyse tamamı hiyerarşik yapıdan (kullanıcılar arası bilgi paylaşımı) geliyor, grafın kendisinin katkısı yarım puanı geçmiyor — aday özellikleri ortak arkadaş sayısını zaten taşıdığı için beklenen buydu.
