# Hafta 5f: öneri formunda kalan maddeler

| Form maddesi | Ne yapıldı | Dosya |
|---|---|---|
| "Gerçekleşen homofili ağ üzerinde ölçülerek raporlanır" | Komşu ilgi korelasyonu, merkezlenmiş kosinüs farkı, Newman asortatifliği; simülasyonsuz | `scripts/homophily/realized.py`, `users/interests.py::measure_homophily` |
| Tek faktörlü ablasyonlar: ağ boyutu, yoğunluk, soğuk oranı | E10a–d (her biri tek faktör × h ∈ {0; 0,9}) | `configs/e10*.yaml` |
| Lojistik UCB ("isteğe bağlı") | Çevrimiçi Laplace lojistik UCB; E11a (E1 ızgarası) | `agents/linear.py::LogisticUCBAgent`, `configs/e11a_logistic.yaml` |
| NELA ("mümkünse") | Cheng ve Maghsudi (2025) uygulaması; tespit kesinliği/duyarlılığı gerçek bot etiketleriyle (yalnız analizde) | `agents/nela.py`, `configs/e11b_nela.yaml` |
| Kamuflajlı bot tanımı | Form, uygulanan tanıma göre düzeltildi (hedefe her zaman tıklar, diğerlerinde düğümünün ilgisiyle davranır) | `proje_oneri_formu.docx` |

## Gerçekleşen homofili (tohum 0–29)
Komşu çiftlerin konu ilgisi korelasyonu (ortalama):

| Ağ | h = 0 | 0,25 | 0,5 | 0,75 | 0,9 |
|---|---|---|---|---|---|
| BA (m = 3) | −0,01 | 0,07 | 0,15 | 0,29 | 0,41 |
| WS (k = 6) | 0,00 | 0,08 | 0,21 | 0,47 | 0,74 |
| SNAP ego-Facebook | 0,00 | – | 0,04 | – | 0,32 |

Aynı h'de yoğunluk arttıkça homofili düşüyor (h = 0,9: BA m = 2/3/5 → 0,46/0,41/0,27; WS k = 4/6/10 → 0,77/0,74/0,64);
ağ boyutu etkilemiyor (200/500/1000 → 0,39/0,41/0,41). Sonuç: BA–WS farklarının bir kısmı gerçekleşen homofili farkı;
SNAP'ta h = 0,5 pratikte homofilisiz.

## Geliştirme bulguları (900–901)
- Lojistik UCB α = 8 ≈ LinUCB α = 4 (sigmoid tekdüze: sıralama değişmiyor).
- NELA: 0/1 tıklama gürültüsünde lasso eşikleri ya herkesi ya kimseyi işaretliyor; kesinlik ≈ taban oran. Küçük gürültülü
  doğrusal ödülde (birim test) ekilen anomaliyi buluyor.

## Çalıştırma
`make gece3 JOBS=8` → homofili ölçümü → E11a (720) → E11b (2700) → E10a–d (4 × 900) → analiz. ≈ 5 saat. Ön-kayıt: docs/03, H12–H14.

## Sonuçlar (29.11, tohum 300–329)
Ayrıntılı hipotez değerlendirmesi: docs/03 sonu. Özet:

| Soru | Cevap |
|---|---|
| HANS-θ ablasyonlarda güvenli mi? | Evet: 24/24 hücrede `lin_ind`'den iyi |
| Ağ boyutu | Kazanç büyüyen ağla artıyor (−%6 → −%9,5); grafın payı sabit (~2,7 puan, h = 0,9) |
| Yoğunluk | Seyrek ağda graf daha faydalı (WS: 5,3 → 4,3 puan); gerçekleşen homofili de seyrek ağda yüksek |
| Soğuk kullanıcılar | Toplam kazanç düşüyor (profil kanalı kaybolur) ama grafın payı artıyor (2,6 → 3,4 puan); soğuk AUC'yi yalnız gerçek graf artırıyor |
| Lojistik UCB | LinUCB ile aynı (±%1); model sapması sorun değil |
| NELA | h = 0,5'te %26–31 kötü, h = 0,9'da `lin_ind` düzeyinde; tespit kesinliği taban oran düzeyinde ya da altında |
