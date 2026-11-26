# λ* doğrulaması (K1'in ikinci yarısı; keşifsel)

## İlk deneme: temsil hatası (MSE) modeli — yanlış uzay
z = (1 − λ)·z_self + λ·z_N için ||z − p||²'yi (p = gerçek ilgi) en küçükleyen λ* = (A − C)/(A + B − 2C).
Sonuç: sıralama doğru (Spearman 0,84) ama λ* her koşulda ≈ 0,24 fazla; ona uymak ortalama +7,3 puan pişmanlık kaybı.

## Sapmanın nedeni
Ajan z'yi doğrudan kullanmıyor: LinUCB, x = vec(z ⊗ v) ⊕ 1 üzerinde TÜM kullanıcılar için ortak bir θ öğreniyor ve
tıklamayı bu doğrusal modelle tahmin ediyor. Dolayısıyla doğru hata ölçüsü "z, p'ye ne kadar yakın" değil, "z'den kurulan en
iyi ortak doğrusal model tıklama olasılığını ne kadar iyi tahmin ediyor". MSE iki şeyi yanlış sayıyor:
1. **Çift büzme.** MSE, gürültülü z_self'i komşu ortalamasına çekmeyi varyans azalttığı için ödüllendiriyor. Ama öğrenilen θ
   gürültüyü zaten kendisi indiriyor (regresyon katsayısı küçülür). Büzmenin kazancı iki kez sayılıyor, yanlılık bedeli bir kez.
   Yalnız bu düzeltme (p ~ z doğrusal uyumu, `r_int`) kaymayı +0,24'ten +0,10'a indiriyor.
2. **Tıklama modeli.** Tıklama olasılığı sigmoid(8·(kosinüs − 0,9)): yalnız ilgiyle çok uyumlu içerikler önemli. Her yöndeki
   hatayı eşit sayan MSE bunu görmüyor. Tıklama olasılıklarının z⊗v üzerindeki en iyi ortak doğrusal tahmininin artığını
   ölçmek (`r_clk`) kalan kaymayı da kaldırıyor.

## Düzeltilmiş model ve sonuç (kalibrasyonsuz)
λ̂ = argmin_λ E[(P(tıklama | p, v) − θ̂_λᵀ vec(z_λ ⊗ v) − b̂_λ)²], θ̂_λ en küçük kareler; momentler ağsız LinUCB koşusundan
(30 koşul × 5 tohum, gerçek ilgiyle). Deneysel en iyi λ: E2a (30 tohum).

| Ölçüt | Spearman | Ortalama sapma | Ort. mutlak hata | Ort. pişmanlık kaybı | Tam ızgara isabeti | Yardım/zarar doğru |
|---|---|---|---|---|---|---|
| MSE (ilk model) | 0,84 | +0,24 | 0,24 | 7,3 puan | 4/30 | 11/30 |
| Doğrusal uyum (r_int) | 0,81 | +0,10 | 0,11 | 2,1 puan | 16/30 | 20/30 |
| **Tıklama tahmini (r_clk)** | **0,86** | **+0,01** | **0,05** | **0,2 puan** | **25/30** | **28/30** |

| h | MSE λ* | düzeltilmiş λ̂ | deneysel en iyi λ |
|---|---|---|---|
| 0 | 0,28 | 0,00 | 0,03 |
| 0,25 | 0,32 | 0,05 | 0,09 |
| 0,5 | 0,37 | 0,12 | 0,12 |
| 0,75 | 0,47 | 0,27 | 0,20 |
| 0,9 | 0,60 | 0,45 | 0,38 |

Profil gürültüsüyle: σ = 0 / 0,3 / 0,6 → λ̂ 0,11 / 0,18 / 0,24; deneysel 0,07 / 0,17 / 0,26 (H2b ile tutarlı).
En büyük kalan ayrışma h = 0,75–0,9, σ = 0 hücrelerinde (WS'de en çok 2,4 puan): öngörü biraz yüksek. Bu hücreler, E2c'de
soğuk kullanıcıların ilk tıklamalarının belirleyici olduğu bölge; zaman içindeki değişimi tek bir ortalama λ'ya indirmenin bedeli
olabilir (sınanmadı).

## Sınırlılık
Ölçüt gerçek ilgileri ve gerçek tıklama olasılıklarını kullanıyor: açıklayıcı bir model, ajanın uygulayabileceği bir kestirici
değil (uygulanabilir sürüm HANS). Momentler ağsız ajanın yörüngesinden; λ > 0 yörüngeyi biraz değiştirir. Analiz önceden
kaydedilmedi (keşifsel); ama düzeltilmiş ölçütte veriden uydurulan parametre YOK (ilk sürümdeki kalibrasyon kaldırıldı).

Yeniden üretim: `scripts/lambda_star/moments.py` → `criteria.py` → `evaluate.py`.
