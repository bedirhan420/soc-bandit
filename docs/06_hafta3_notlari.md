# 06 — Hafta 3 notları: faz diyagramı altyapısı

## Eklenenler (kod)
| Bileşen | Yer | Not |
|---|---|---|
| Laplacian düzgünleştirici | `features/smoothers.py` (`laplacian`) | Yarı-denetimli: (W + γL)Z = W·Z0; çok sıçramalı bilgi, satırlar olasılık vektörü |
| Yayılım düzgünleştirici | `features/smoothers.py` (`propagation`) | APPNP benzeri, `hops` sıçrama, `alpha` geri dönüş |
| Karıştırılmış graf kontrolü | `features/smoothers.py` (`shuffled_neighbor_mean`) | Derece-korumalı rastgele yeniden bağlama; homofiliyi yok eder |
| Blok birleştirmeli temsil | `features/representations.py` (`neighbor_block`), ajan `block_linucb` | [z_self ; z_graph]; blok ağırlığını ridge öğrenir |
| `ObservableState.n_users` | `core/interfaces.py`, `environment/state.py` | Global düzgünleştiriciler için |
| `extends` zinciri | `config.py` | Artık özyinelemeli (pilot → e2a → base), döngü korumalı |
| Analiz | `analysis/summary.py`, `report.py`, `plots.py` | Isı haritası paneli = ağ türü × profil gürültüsü; λ'sız ajanlar da satır; `phase_boundary` tablosu |

Testler: 85 → 105, hepsi geçiyor.

## Yeni yapılandırmalar
| Dosya | Amaç | Koşu |
|---|---|---|
| `e2a_phase_diagram.yaml` | Ana faz diyagramı: homofili × ağ × profil gürültüsü; λ ızgarası, blok, karıştırılmış kontroller | 8.100 |
| `e2b_smoothers.yaml` | Laplacian / yayılım / komşu ortalaması karşılaştırması | 2.400 |
| `tune_phase.yaml` | Yeni ajanların α ayarı (5 değer, ayrık tohumlar) | 75 |
| `e2a_pilot.yaml`, `e2a_control_pilot.yaml` | 3 tohumluk pilotlar (rapora girmez) | 540, 60 |

Ayar sonucu: `block_linucb` α=8 (komşu ortalaması ve Laplacian), Laplacian karışımlı `net_linucb` α=4.

## Pilot bulguları (3 tohum; yön göstergesi, rapor için değil)
1. **Tutarlılık:** profil gürültüsü 0,3 hücreleri eski 30 tohumlu E2 ile r = 0,999 (ortalama mutlak fark 2,3 puan).
2. **Profil gürültüsü faz sınırını kaydırıyor (H2b):** ağ bilgisinin ağsız LinUCB'yi geçtiği en düşük homofili
   BA'da 0,9 → 0,25 → 0 (gürültü 0 → 0,3 → 0,6); WS'de 0,9 → 0 → 0.
3. **Blok birleştirme düşük homofilide en iyi varyant**, ama kontrol pilotu bu kazancın sosyal olmadığını gösteriyor:
   h = 0'da gerçek graf ile karıştırılmış graf aynı (−%4,4 / −%4,5); h = 0,9'da gerçek graf belirgin daha iyi
   (−%12,2 / −%1,7). Grafın sosyal katkısı = gerçek − karıştırılmış; yalnız yüksek homofilide pozitif.

## Tam koşular (Mac, 8 çekirdek örneği)
```bash
pip install -e ".[dev]" && make test
make e2a JOBS=8        # ~1,2 sa
make e2b JOBS=8        # ~20 dk
socbandit analyze results --out results/report --reference no_network
```
Koşular checkpoint'lidir; kesilirse aynı komutla devam eder.

## Sırada (Hafta 4)
HANS-LinUCB (kullanıcı başına λ), GOB.Lin, analitik λ* doğrulaması. HANS karşılaştırmasında referans olarak
karıştırılmış graf kontrolü de raporlanacak.
