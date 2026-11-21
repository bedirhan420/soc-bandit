# 02 — SOLID, OOP ve Tasarım Desenleri

## SOLID eşlemesi
| İlke | Projedeki karşılığı |
|---|---|
| **S** — Tek sorumluluk | `ClickModel` yalnız olasılık; `NoiseTape` yalnız rastgelelik; `ObservedStateStore` yalnız gözlenen durum; `ResultStore` yalnız kalıcılık; `SimulationLoop` yalnız döngü. Metrik hesabı ortamda **değil** `metrics/` içinde. |
| **O** — Açık/kapalı | Yeni ajan/ağ/bot/metrik = yeni sınıf + `@REGISTRY.register`. `runner`, `builder`, `loop` değişmez. Yeni deney = yeni YAML. |
| **L** — Liskov | Tüm ajanlar `BanditAgent` sözleşmesini aynen sağlar (aynı `select/update`), `SimulationLoop` hangisi olduğunu bilmez. `test_every_agent_constructs…` + ajan sözleşme testleri. `NeighborAugmentedRepresentation` her `UserRepresentation` yerine geçer. |
| **I** — Arayüz ayrımı | Ajan `ObservableState` (salt-okunur) görür, `ObservedStateStore.record` (yazma) yalnız ortamdadır. `Metric` yalnız `on_step/result`. |
| **D** — Bağımlılığın tersine çevrilmesi | `LinUCBAgent` somut `NeighborMeanSmoother`'a değil `ContextBuilder`/`SampleWeighter` soyutlamasına bağlı; bağımlılıklar `factories.py` / `compose.py` (composition root) içinde enjekte edilir. |

## Desen kataloğu
| Desen | Yer | Gerekçe |
|---|---|---|
| **Strategy** | `ClickModel`, `AcceptanceModel`, `BotBehavior`, `BotPlacement`, `GraphSmoother`, `UserRepresentation`, `SampleWeighter`, `CandidateGenerator` | Deney faktörleri (doğrusal↔sigmoid, rastgele↔hub, ağ var↔yok) çalışma anında takas edilir; ablasyonun kendisi bu. |
| **Factory + Registry** | `core/registry.py`, `core/registries.py`, `agents/factories.py`, `bootstrap.load_plugins` | YAML'daki string → nesne; `if/elif` zinciri yok (OCP). |
| **Template Method** | `ArmStatisticsAgent` (select/update sabit, `_scores` alt sınıfta); `SimulationLoop.run` | Ortak akış tekrar yazılmaz; yeni bağlamsız ajan yalnız skor yazar. |
| **Decorator** | `NeighborAugmentedRepresentation(inner=…)` | Herhangi bir temsile komşu bilgisi "sarılır"; ağsız taban değişmez. |
| **Builder** | `EnvironmentBuilder` | Popülasyon→katalog→bot→gürültü→ortam adımlı, bağımsız tohum akışlarıyla kurulur. |
| **Observer** | `Metric.on_step` (döngü yayıncı) | Yeni metrik, döngüye dokunmadan eklenir. |
| **Null Object** | `UniformWeighter`, `IdentitySmoother`, `BotInjector(ratio=0)` | "Savunma yok / ağ yok / bot yok" koşulları `None` kontrolü olmadan aynı yoldan akar. |
| **Facade** | `ExperimentRunner`, `cli.py` | Tek çağrıyla ızgara→paralel çalıştırma→kayıt. |
| **Repository** | `ResultStore` | Analiz katmanı dosya düzenini bilmez. |
| **Adapter** (isteğe bağlı) | `GymnasiumAdapter` | Dış RL kütüphaneleriyle uyum; çekirdeğe bağımlılık eklemez. |

## Bilerek **kullanılmayan** desenler (aşırı mühendislik uyarısı)
Singleton (global durum tekrarlanabilirliği bozar → kayıt defterleri modül düzeyinde ama salt-eklemeli),
Abstract Factory, Visitor, Command. Gerekçesi raporda tek cümleyle yazılabilir.

## Temiz kod kuralları (CI'da `ruff`, `mypy --strict`)
- Fonksiyon ≤ ~30 satır, tek iş; sihirli sayı yok (hepsi config).
- Tüm rastgelelik `SeedManager.generator(...)` üzerinden; **`np.random.seed`/global RNG yasak**.
- Tip ipuçları zorunlu; `dataclass(frozen=True)` ile değişmez veri taşıyıcılar.
- İsimlendirme: sınıf `PascalCase`, fonksiyon `snake_case`; kısaltma yok (`cum_regret`, `ctr` gibi alan terimleri hariç).
- Docstring: ne yaptığı + matematiksel tanım + hangi makaleden esinlendiği.
- Her PR/commit: `pytest`, `ruff`, `mypy` yeşil. Commit mesajları `feat|fix|test|docs: …`.
