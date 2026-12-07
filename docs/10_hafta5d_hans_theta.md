# Hafta 5d: güçlü temel çizgi, HANS-θ, GOB.Lin ve E4b

## Neden
GOB.Lin (Cesa-Bianchi vd., 2013) eklenirken, makaledeki karşılaştırmanın standart üçlüsü (paylaşımlı LinUCB, kullanıcı başına
bağımsız LinUCB-IND, GOB.Lin) kuruldu. Geliştirme tohumlarında (900–901, 500 kullanıcı) LinUCB-IND, bizim paylaşımlı-θ LinUCB'mizi
%10–30, HANS-G'yi de belirgin biçimde geçti (yalnız profil kusursuzken σ = 0'da tersi). Yani E2–E5'teki ağ yöntemleri zayıf bir
temel çizgiye göre ölçülmüştü. Bu sonuçlar silinmiyor; "paylaşımlı-θ ailesi içinde geçerli" diye sınırlandırılıyor.

## HANS-θ (agents/hans_theta.py)
HANS fikri (komşuya ne kadar güvenileceğini veriden öğrenmek) temsil uzayından parametre uzayına taşındı: her kullanıcının kendi
modeli θ_i var; önseli = nüfus ortalaması + profil eşlemesi + β·(komşuların profil-sonrası sapma ortalaması). Önselin tüm
parçaları (μ, B, tam kovaryans Σ, σ²) hiyerarşik modelin EM algoritmasıyla, β marjinal olabilirlik + BIC ile seçiliyor.
Geliştirme sırasında düzeltilen hatalar (yalnız 900–902): moment kestirimi patlıyordu → olabilirlik; nüfus kayması →
merkezleme; tek skaler önsel varyansı 100 kullanıcıda havuzlamayı zararlı yapıyordu → tam kovaryanslı EM.

Geliştirme sonucu (500 kullanıcı, 2 tohum, LinUCB-IND'e göre pişmanlık):

| Koşul | Paylaşımlı LinUCB | HANS-G | Hiyerarşik (grafsız) | HANS-θ | HANS-θ (karıştırılmış graf) |
|---|---|---|---|---|---|
| h 0, σ 0 | −8,6 | −5,2 | −21,8 | −21,7 | −21,8 |
| h 0, σ 0,3 | +33,5 | +32,1 | −7,9 | −7,9 | −8,0 |
| h 0,5, σ 0,3 | +32,4 | +29,4 | −8,3 | −9,3 | −8,6 |
| h 0,9, σ 0 | −6,3 | −5,7 | −18,9 | −18,4 | −18,9 |
| h 0,9, σ 0,3 | +28,7 | +11,9 | −2,1 | −7,1 | −2,1 |
| h 0,9, σ 0,6 | +46,1 | +14,7 | −1,2 | −5,3 | −1,2 |

## Çalıştırma (gece)
`make gece JOBS=8` → E7 (GOB.Lin, 100 kullanıcı, 1440 koşu) → E6 (faz ızgarası, 6300 koşu) → E4b (çeşitlilik, 3240 koşu)
→ analiz. Toplam ≈ 3 saat (Mac, 8 çekirdek). Ön-kayıt: docs/03, H8a–H8d, H9a–H9b; AS4 için Hafta 3 hipotezleri.

## Sonuçlar (E6, E7, E4b; tohum 0–29, Mac)

E6, `lin_ind`'e göre pişmanlık farkı (%; iki ağın ortalaması):

| h | σ | paylaşımlı LinUCB | HANS-G | hiyerarşik | sabit β | HANS-θ | HANS-θ (karışık graf) |
|---|---|---|---|---|---|---|---|
| 0 | 0 | −2,8 | −0,2 | −23,3 | −23,2 | −23,3 | −23,3 |
| 0 | 0,3 | +35,4 | +33,3 | −9,2 | −8,9 | −9,2 | −9,2 |
| 0 | 0,6 | +78,8 | +70,0 | −4,5 | −4,1 | −4,5 | −4,5 |
| 0,5 | 0,3 | +36,7 | +32,0 | −8,3 | −9,0 | −8,7 | −8,3 |
| 0,75 | 0,6 | +62,8 | +35,7 | −3,9 | −5,8 | −6,5 | −3,7 |
| 0,9 | 0 | −4,3 | −6,7 | −20,7 | −21,4 | −21,5 | −20,7 |
| 0,9 | 0,3 | +26,3 | +8,2 | −6,3 | −9,1 | −10,6 | −6,4 |
| 0,9 | 0,6 | +47,4 | +11,6 | −3,4 | −7,2 | −9,0 | −3,4 |

Okuma: kazancın büyük kısmı hiyerarşik önselden (nüfus + profil) geliyor; graf, yüksek homofili ve gürültülü profilde
4–6 puan daha ekliyor; homofili yoksa ya da profil kusursuzsa graf ne yardım ediyor ne zarar veriyor. Uyarlamalı β, sabit
β'ya göre yalnız yüksek homofilide fark yaratıyor (1–2,5 puan). Soğuk başlangıç AUC'de HANS-θ, `lin_ind`'e göre +%0,7.

E7 (100 kullanıcı): HANS-θ, en iyi GOB.Lin'e göre h = 0'da −%17–18, h = 0,5'te −%13–14, h = 0,9 BA'da −%2,5;
h = 0,9 WS'de fark yok. `lin_ind`'e göre GOB.Lin: h = 0,9'da −%5,0 (BA) / −%11,4 (WS), anlamlı iyi (H9a tuttu); h = 0 ve 0,5'te +%7,7 … +%50, anlamlı kötü. Sabit bağlama homofili düşükken zarar veriyor; HANS-θ bunu veriden ayarlıyor (aynı koşullarda −%5–6).

E4b (AS4): CTR ↔ ILD ρ ≈ −0,8 (filtre balonu: isabetli öneri = dar liste); CTR ↔ 1 − Gini ρ ≈ +0,4–0,5. Topoloji
maruziyet eşitsizliğini değiştirmiyor (H4b tutmadı).
