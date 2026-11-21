# 05 — Rapor İskeleti, Literatür→Kod Eşlemesi, Teslim Kontrol Listesi

## 1. Rapor iskeleti (IEEE/ACM tarzı, ≈ 12–15 sayfa)
1. **Özet** (boşluk, yöntem, 3 temel bulgu, sınırlılık)
2. **Giriş:** sorun, motivasyon, katkılar (form §Amaçlar), araştırma soruları
3. **İlgili çalışmalar:** form tablosundaki 19 çalışma; **eksen başına** (bağlamsal haydut / ağ destekli / bot-zehirleme / çeşitlilik) kısa sentez; boşluk cümlesi
4. **Problem tanımı ve tehdit modeli:** notasyon, slate bandit, pseudo-regret, bot tipleri, saldırgan bilgisi
5. **Simülasyon ortamı:** ağlar, homofili üretimi (ölçülen homofili), kullanıcı/katalog modeli, tıklama/kabul modeli, kalibrasyon tablosu, CRN
6. **Algoritmalar:** taban çizgiler, klasik haydutlar, LinUCB, ağ destekli LinUCB (temsil formülü), güven-ağırlıklı savunma, (ops.) lojistik UCB
7. **Deney tasarımı:** `03` protokolü (tohumlar, ayarlama, testler, ablasyon tablosu)
8. **Sonuçlar:** AS1 → AS4 (her biri: hipotez, şekil/tablo, istatistik, yorum)
9. **Tartışma:** ağ bilgisi ne zaman işe yarar (homofili/soğuk başlangıç)? hub-bot kırılganlığı; CTR–çeşitlilik ödünleşimi; etik (filtre balonu, manipülasyon)
10. **Sınırlılıklar ve geçerlilik tehditleri** (`01` §8, `03` §6)
11. **Sonuç ve gelecek çalışma** (uyarlanabilir saldırgan, gerçek log verisi, derin keşif — EE-Net)
12. **Ek:** hiperparametre tabloları, E0 doğrulama, tüm ablasyon tabloları, yeniden üretim talimatı

### Şekil / tablo listesi (otomatik üretilir)
F1 ağ özet tablosu · F2 kalibrasyon · F3 regret eğrileri (E1) · F4 model sapması · F5 λ×homofili ısı haritası · F6 soğuk başlangıç eğrisi ·
F7 bot dayanıklılığı (hub/rastgele × ağ/ağsız) · F8 savunma kazancı · F9 hedef maruziyeti · F10 CTR–çeşitlilik Pareto · T1 ajan×koşul özeti (Holm-düzeltmeli p, d_z) · T2 ablasyon özeti

## 2. Literatür → Kod eşlemesi
(Künyeler form ve literatür taraması raporunuzdan alınmalıdır; burada yalnız eşleme vardır. Tablodaki ayrıntılar yazılmadan önce **orijinal makaleden doğrulanmalıdır**.)
| Çalışma (form tablosu) | Projedeki karşılığı |
|---|---|
| Auer et al. (2002) | `UCB1Agent`, `EpsilonGreedyAgent`; sanity: alt-doğrusal regret |
| Chapelle & Li (2011) | `ThompsonBetaAgent` |
| Li et al. (2010) | `LinUCBAgent`, `RidgeState`; CTR ölçütü |
| Cesa-Bianchi et al. (2013), Choi et al. (2023) | `GraphSmoother` ailesi (`laplacian`, `neighbor_mean`) — "esinlenme", birebir yeniden uygulama değil |
| Li et al. (2016), Dai et al. (2024a) | karşılaştırma/ilgili çalışma (kümeleme tabanlı); uygulanmaz, tartışmada konumlandırılır |
| Liu et al. (2026, IEEE ToN) | `LogisticUCBAgent` (isteğe bağlı) |
| Cheng et al. (2025, TNSE) | `TrustRadiusWeighter` (güven-ağırlıklı ridge prototipi) |
| Dai et al. (2024b), Nguyen et al. (2025) | bot/zehirleme tehdit modeli: `BotBehavior` (hedefsiz/hedefli) |
| Chaney et al. (2018), Chueca Del Cerro (2026), Liu et al. (2025, PNAS) | homojenleşme/filtre balonu ölçütleri, tartışma çerçevesi |
| Qassimi & Rakrak (2025), Yin et al. (2023), Letard et al. (2024) | çeşitlilik ölçütleri / çok amaçlı bakış; `ExposureDiversity` |
| Afsar et al. (2022), Yan et al. (2026), Ban et al. (2026) | taksonomi ve arka plan; EE-Net gelecek çalışma |

## 3. Teslim kontrol listesi
- [ ] Temiz klonda `pip install -e .[dev] && pytest` yeşil (sanity testleri `skip`siz)
- [ ] `scripts/run_all.sh` sonuçları sıfırdan üretiyor; `results/report/` tüm şekil/tabloyu içeriyor
- [ ] 30 tohum, ortalama ± SD ve %95 GA her tabloda; Wilcoxon + Holm + etki büyüklüğü
- [ ] Hiperparametre ayarı ayrık tohumlarla; tuned değerler ek tabloda
- [ ] Ölçülen homofili ve kalibrasyon (rastgele/oracle CTR) raporda
- [ ] Hub vs rastgele bot, ağlı vs ağsız LinUCB, savunma ile/sansız sonuçları var
- [ ] CTR–çeşitlilik ödünleşimi (1−Gini, ILD) tartışılmış
- [ ] Negatif/sürpriz sonuçlar saklanmadan raporlanmış; sınırlılıklar bölümü dolu
- [ ] SOLID/desen eşlemesi (`02`) rapora kısa ek olarak girmiş
- [ ] Kaynakça: 19 makale, künyeler doğrulanmış; kod için lisans/atıf notu
- [ ] Gerçek kullanıcı verisi **toplanmadı** beyanı (SNAP yalnız yapı)
- [ ] Sunum (10–12 slayt) ve final rapor **28 Aralık 2026 12:00** öncesi yüklendi
