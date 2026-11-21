# 01 — Mimari

## 1. Tasarım hedefleri
1. **Bilimsel geçerlilik:** ajan gizli gerçeği (ilgi vektörü, bot kimliği) göremez; tüm ajanlar aynı dünyayı görür (CRN).
2. **Genişletilebilirlik:** yeni ajan / ağ / bot stratejisi eklemek mevcut kodu değiştirmez (OCP).
3. **Tekrarlanabilirlik:** tek ana tohum → adlandırılmış bağımsız akışlar; her sonuç config özeti + git sürümüyle saklanır.
4. **Test edilebilirlik:** saf fonksiyonlar (metrik, istatistik) ve küçük sözleşmeler; ortam–ajan–metrik birbirinden bağımsız.

## 2. Katmanlar (bağımlılık yönü yukarıdan aşağı → soyutlamaya)
```mermaid
flowchart TB
  CLI[cli / scripts] --> EXP
  subgraph EXP[experiments: Facade + Composition Root]
    RUN[ExperimentRunner] --> LOOP[SimulationLoop]
    RUN --> STORE[ResultStore]
    COMP[compose.py]
  end
  EXP --> ENV[environment: ContentRecEnv / FriendRecEnv / Builder]
  EXP --> AGT[agents: Random..LinUCB, Weighters, Factories]
  EXP --> MET[metrics: Observer]
  AGT --> FEAT[features: Representation, Smoother, Context]
  ENV --> POP[users / networks / content / behavior / bots]
  CORE[(core: interfaces, types, registry, seeding)]
  ENV -.-> CORE
  AGT -.-> CORE
  MET -.-> CORE
  FEAT -.-> CORE
  POP -.-> CORE
  ANA[analysis: stats, plots, tables] --> STORE
```
`core` hiçbir üst katmanı import etmez. `agents` ve `environment` birbirini **import etmez**; yalnızca `core.interfaces` ve `core.types` üzerinden konuşurlar.

## 3. Bir turun akışı (zaman çizelgesi)
```mermaid
sequenceDiagram
  participant L as SimulationLoop
  participant E as RecEnvironment
  participant A as BanditAgent
  participant M as Metric(ler)
  L->>E: next_observation()
  E-->>L: Observation(user, arm_ids, arm_vectors, ObservableState)
  L->>A: select(obs, k)
  A-->>L: slate (k kol)
  L->>E: step(obs, slate)
  Note over E: gerçek kullanıcı: p=ClickModel(gizli ilgi); bot: BotBehavior<br/>sonuç = U[t,içerik] < p  (CRN bandı)
  E-->>L: StepInfo (rewards + gizli alanlar)
  L->>A: update(obs, slate, rewards)   %% yalnızca rewards
  L->>M: on_step(info)                  %% gizli alanlar yalnız metriklere
```

## 4. Temel nesneler
| Nesne | Rol | Kim görür |
|---|---|---|
| `GroundTruth` (gizli ilgiler, `is_bot`, bot davranışı) | gerçek olasılıklar, oracle, bot tepkisi | **yalnız ortam** |
| `ObservableState` (profil, tıklama histogramı, komşular) | ajanın gözlemi | ajan (salt-okunur) |
| `Observation` | tur girdisi | ajan |
| `StepInfo` | tur sonucu + gizli ölçüm alanları | metrikler (ajana yalnız `rewards`) |
| `NoiseTape` | U[t, içerik] ortak rastgele sayılar | ortam |

## 5. Ajan tarafı: ağ bilgisinin "takılabilir" olması
```mermaid
classDiagram
  class BanditAgent{<<abstract>> reset() select() update()}
  class ArmStatisticsAgent{<<template>> _scores()}
  class LinUCBAgent{alpha, ridge_lambda}
  class ContextBuilder{<<abstract>>}
  class InteractionContextBuilder
  class UserRepresentation{<<abstract>>}
  class SelfRepresentation
  class NeighborAugmentedRepresentation{<<decorator>> neighbor_weight}
  class GraphSmoother{<<abstract>>}
  class SampleWeighter{<<abstract>>}
  BanditAgent <|-- ArmStatisticsAgent
  BanditAgent <|-- LinUCBAgent
  ArmStatisticsAgent <|-- UCB1Agent
  ArmStatisticsAgent <|-- ThompsonBetaAgent
  ArmStatisticsAgent <|-- EpsilonGreedyAgent
  LinUCBAgent o-- ContextBuilder
  LinUCBAgent o-- SampleWeighter
  ContextBuilder <|-- InteractionContextBuilder
  InteractionContextBuilder o-- UserRepresentation
  UserRepresentation <|-- SelfRepresentation
  UserRepresentation <|-- NeighborAugmentedRepresentation
  NeighborAugmentedRepresentation o-- UserRepresentation : inner
  NeighborAugmentedRepresentation o-- GraphSmoother
  SampleWeighter <|-- UniformWeighter
  SampleWeighter <|-- TrustRadiusWeighter
```
**Kritik karar:** "ağ destekli LinUCB" ayrı bir sınıf değildir. `LinUCB + NeighborAugmentedRepresentation` bileşimidir.
Böylece ablasyon (`neighbor_weight=0` ⇒ ağsız LinUCB ile *özdeş*), savunma (`TrustRadiusWeighter`) ve farklı düzgünleştiriciler
(neighbor_mean / laplacian / propagation) aynı sınıfla, yalnız config ile elde edilir — kod tekrarı ve "farklı uygulama" tehdidi yok.

## 6. Bağlam vektörü ve model sapması
- Kullanıcı temsili `z_u = (1-λ)·z_self + λ·smoother(u)`, `z_self = (1-μ)·profil + μ·normalize(geçmiş)`.
- Bağlam `x_{u,a} = vec(z_u ⊗ v_a) ⊕ [1]` (boyut `d·d_arm+1` = 26, d=5).
- Gerçek tıklama modeli `σ(α(cos(u,v)−τ))` (sigmoid) → doğrusal LinUCB **yanlış belirlenmiş**; `click_model: linear` kontrol ortamı sapmayı ölçer (AS1).

## 7. Değişmezler (testlerle korunur)
1. Ajan `GroundTruth`'a erişemez (`test_sanity_todo`: sızıntı testi, Hafta 2).
2. Aynı tohum + farklı ajan ⇒ aynı ağ/ilgi/katalog/geliş/gürültü (CRN).
3. `neighbor_weight=0` ⇒ `net_linucb ≡ linucb`.
4. `bots.ratio=0` ⇒ popülasyon değişmez (Null Object).
5. Pişmanlık yalnız **gerçek kullanıcı** turlarında hesaplanır; botlar öğrenme sinyalini ve komşu bağlamlarını kirletir ama regret'e girmez.
6. Hub botları kirliliği iki yolla yayar: (a) kendi etkileşimleri küresel/ortak parametreleri bozar, (b) yüksek dereceleri nedeniyle çok sayıda gerçek kullanıcının komşu-ortalama bağlamını kirletir (AS3'ün mekanizması).

## 8. Varsayımlar ve sınırlılıklar (raporun "Tehditler" bölümüne)
Durağan ilgi; slate öğe-bazlı bağımsız geri bildirim (cascade yok); simülasyon–gerçek farkı; botlar ajan stratejisini bilmez (uyarlanabilir saldırgan yok); homofili ağ difüzyonuyla üretilir (gerçek veri değil).
