"""Demo arayüzünün simülasyon katmanı: senaryo -> deney yapılandırması -> koşular -> özet tablolar.

Raporlanan sonuçları üreten kodun AYNISINI çağırır (experiments.runner.run_single); yalnızca
yapılandırmayı arayüzdeki seçimlerden kurar ve sonuçları özetler. Streamlit'e bağımlı değildir,
bu yüzden test edilebilir.
"""
from __future__ import annotations

import copy
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:          # paket kurulu değilse depo içinden çalış
    sys.path.insert(0, str(ROOT / "src"))

from socbandit.bootstrap import load_plugins  # noqa: E402
from socbandit.config import AgentConfig, ExperimentConfig, load_config  # noqa: E402

load_plugins()

BASE_CONFIG = ROOT / "configs" / "base.yaml"


@dataclass(frozen=True)
class AgentSpec:
    key: str            # arayüzdeki kısa ad
    name: str           # AGENTS kayıt adı
    params: tuple       # ((ad, değer), ...) — hash'lenebilir olsun diye
    family: str         # "bağlamsız", "ortak model", "kullanıcı başına"
    max_users: int | None = None
    note: str = ""

    def config(self) -> AgentConfig:
        return AgentConfig(self.name, self.key, dict(self.params))


# Ayarlar raporla aynı: ortak modelli ajanlar α = 4, kullanıcı başına ajanlar α = 0,1, UCB1 c = 0,1.
AGENTS: dict[str, AgentSpec] = {a.key: a for a in [
    AgentSpec("Rastgele", "random", (), "bağlamsız"),
    AgentSpec("Popülerlik", "popularity", (), "bağlamsız"),
    AgentSpec("UCB1", "ucb1", (("c", 0.1),), "bağlamsız"),
    AgentSpec("Thompson örneklemesi", "thompson", (), "bağlamsız"),
    AgentSpec("LinUCB (ortak model)", "linucb", (("alpha", 4.0),), "ortak model"),
    AgentSpec("Sabit komşu ağırlığı (λ = 0,5)", "net_linucb", (("alpha", 4.0), ("neighbor_weight", 0.5)),
              "ortak model"),
    AgentSpec("Laplacian düzgünleştirme (λ = 0,5)", "net_linucb",
              (("alpha", 4.0), ("neighbor_weight", 0.5), ("smoother", "laplacian")), "ortak model"),
    AgentSpec("HANS-G", "hans_gate_linucb", (("alpha", 4.0),), "ortak model"),
    AgentSpec("Lojistik UCB", "logistic_ucb", (("alpha", 8.0),), "ortak model"),
    AgentSpec("LinUCB-IND", "lin_ind", (("alpha", 0.1),), "kullanıcı başına"),
    AgentSpec("Hiyerarşik model (grafsız)", "hier_lin", (("alpha", 0.1),), "kullanıcı başına"),
    AgentSpec("HANS-θ", "hans_theta", (("alpha", 0.1),), "kullanıcı başına"),
    AgentSpec("HANS-θ, karıştırılmış graf", "hans_theta", (("alpha", 0.1), ("shuffled", True)),
              "kullanıcı başına", note="sosyal katkı kontrolü"),
    AgentSpec("HANS-θ + 1/derece", "hans_theta", (("alpha", 0.1), ("neighbor_weighting", "inv_degree")),
              "kullanıcı başına"),
    AgentSpec("GOB.Lin", "gob_lin", (("alpha", 0.1),), "kullanıcı başına", max_users=200,
              note="yoğun matris; en çok 200 kullanıcı"),
    AgentSpec("NELA", "nela", (("alpha", 0.1), ("lasso_scale", 0.005)), "kullanıcı başına", max_users=200,
              note="anomali tespiti; en çok 200 kullanıcı"),
]}


@dataclass(frozen=True)
class Scenario:
    network: str = "barabasi_albert"
    n_users: int = 200
    homophily: float = 0.5
    profile_noise: float = 0.3
    cold_fraction: float = 0.2
    click_model: str = "sigmoid"
    bot_ratio: float = 0.0
    bot_placement: str = "random"
    bot_behavior: str = "targeted_promotion"
    rounds_per_user: int = 40

    def without_bots(self) -> Scenario:
        return Scenario(**{**asdict(self), "bot_ratio": 0.0})

    def config(self) -> ExperimentConfig:
        cfg = copy.deepcopy(load_config(BASE_CONFIG))
        cfg.name = "demo"
        cfg.rounds_per_user = self.rounds_per_user
        cfg.env.network.kind = self.network
        cfg.env.network.n_users = self.n_users
        cfg.env.users.homophily = self.homophily
        cfg.env.users.profile_noise_sd = self.profile_noise
        cfg.env.users.cold_start_fraction = self.cold_fraction
        cfg.env.behavior.click_model = self.click_model
        cfg.env.bots.ratio = self.bot_ratio
        cfg.env.bots.placement = self.bot_placement
        cfg.env.bots.behavior = self.bot_behavior
        cfg.metrics = ["cumulative_reward", "cumulative_regret", "ctr", "exposure_diversity",
                       "target_exposure", "cold_start_curve"]
        return cfg


PRESETS: dict[str, dict[str, Any]] = {
    "Homofili yok": dict(
        scenario=Scenario(homophily=0.0, profile_noise=0.3),
        agents=["LinUCB (ortak model)", "Sabit komşu ağırlığı (λ = 0,5)", "LinUCB-IND", "HANS-θ"],
        text="Arkadaşlar kullanıcı hakkında bilgi taşımıyor. Sabit ağırlıkla komşu bilgisi kullanmak zarar "
             "verir; HANS-θ grafı kendiliğinden kapatır (β = 0)."),
    "Yüksek homofili, gürültülü profil": dict(
        scenario=Scenario(network="watts_strogatz", homophily=0.9, profile_noise=0.6),
        agents=["LinUCB (ortak model)", "Sabit komşu ağırlığı (λ = 0,5)", "LinUCB-IND",
                "Hiyerarşik model (grafsız)", "HANS-θ", "HANS-θ, karıştırılmış graf"],
        text="Grafın en çok yardım ettiği bölge. HANS-θ ile karıştırılmış graf arasındaki fark, "
             "arkadaşlık yapısının saf katkısıdır."),
    "Kesin profil, orta homofili": dict(
        scenario=Scenario(homophily=0.25, profile_noise=0.0),
        agents=["LinUCB (ortak model)", "Sabit komşu ağırlığı (λ = 0,5)", "HANS-G", "LinUCB-IND", "HANS-θ"],
        text="Ortak model ailesindeki HANS'ın zorlandığı bölge; kullanıcı kendi profilinden zaten iyi tanınıyor."),
    "Hub'a yerleşmiş hedefli botlar": dict(
        scenario=Scenario(homophily=0.9, bot_ratio=0.2, bot_placement="hub",
                          bot_behavior="targeted_promotion"),
        agents=["LinUCB (ortak model)", "Sabit komşu ağırlığı (λ = 0,5)", "LinUCB-IND", "HANS-θ"],
        text="Paylaşım bir saldırı yüzeyi: paylaşan yöntemler bozulur, hiçbir şey paylaşmayan LinUCB-IND "
             "bağışıktır. Yine de HANS-θ'nın kaybı kazancından küçüktür."),
    "Kamuflajlı botlar": dict(
        scenario=Scenario(homophily=0.9, bot_ratio=0.2, bot_placement="hub", bot_behavior="camouflage"),
        agents=["Sabit komşu ağırlığı (λ = 0,5)", "LinUCB-IND", "HANS-θ"],
        text="Gerçek kullanıcı gibi tıklayan botlar komşularına çoğunlukla doğru bilgi taşır; zararları küçüktür."),
    "Bağlamsız ve bağlamsal": dict(
        scenario=Scenario(homophily=0.5),
        agents=["Rastgele", "Popülerlik", "UCB1", "Thompson örneklemesi", "LinUCB (ortak model)", "LinUCB-IND"],
        text="Kullanıcıyı tanımayan yöntemler rastgele öneriye yakın kalır; bağlamsal yöntemler çok daha "
             "yüksek CTR alır."),
}


@dataclass
class RunSummary:
    agent: str
    seed: int
    regret: float
    regret_per_round: float
    ctr: float
    cold_ctr: float
    ild: float
    coverage: float
    target_exposure: float
    curve: np.ndarray
    extra: dict[str, float] = field(default_factory=dict)


def run_one(scenario: Scenario, agent_key: str, seed: int) -> RunSummary:
    """Tek senaryo × tek ajan × tek tohum. Raporun kullandığı run_single'ı çağırır."""
    from socbandit.experiments.runner import run_single

    spec = AGENTS[agent_key]
    if spec.max_users is not None and scenario.n_users > spec.max_users:
        raise ValueError(f"{agent_key} en çok {spec.max_users} kullanıcıyla çalıştırılabilir.")
    res = run_single(scenario.config(), spec.config(), seed)
    m, meta = res.metrics, res.meta
    cum = np.asarray(m["cum_regret"], dtype=float)
    genuine = float(m.get("genuine_rounds", len(cum))) or float(len(cum))
    idx = np.unique(np.linspace(0, len(cum) - 1, 200).astype(int))
    extra = {k.removeprefix("agent_"): float(v) for k, v in meta.items()
             if k.startswith("agent_det_") and v == v}
    return RunSummary(agent=agent_key, seed=seed, regret=float(cum[-1]), regret_per_round=float(cum[-1]) / genuine,
                      ctr=float(m["ctr_overall"]), cold_ctr=float(m.get("cold_auc", np.nan)),
                      ild=float(m.get("ild_mean", np.nan)), coverage=float(m.get("one_minus_gini", np.nan)),
                      target_exposure=float(m.get("target_exposure", np.nan)),
                      curve=np.column_stack([idx + 1, cum[idx]]), extra=extra)


def world_summary(scenario: Scenario, seed: int) -> tuple[dict[str, float], Any, np.ndarray, np.ndarray]:
    """Ağ ve gerçekleşen homofili özeti + çizim için graf, baskın konu ve bot etiketi."""
    from socbandit.experiments.compose import build_env

    env = build_env(scenario.config(), seed)
    pop = env._pop
    return env.summary(), pop.graph, np.argmax(pop.truth.interests, axis=1), np.asarray(pop.truth.is_bot)


def summarize(runs: list[RunSummary], reference: str | None,
              baseline_runs: list[RunSummary] | None = None) -> pd.DataFrame:
    """Ajan başına ortalama ölçüler; referansa göre eşleştirilmiş fark ve (≥ 6 tohumda) Wilcoxon p."""
    from scipy.stats import wilcoxon

    df = pd.DataFrame([{k: v for k, v in asdict(r).items() if k not in ("curve", "extra")} | r.extra for r in runs])
    rows = []
    ref = df[df.agent == reference].set_index("seed") if reference else None
    base = None
    if baseline_runs:
        base = pd.DataFrame([{"agent": r.agent, "seed": r.seed, "rpr": r.regret_per_round}
                             for r in baseline_runs]).set_index(["agent", "seed"])["rpr"]
    for agent, g in df.groupby("agent", sort=False):
        g = g.set_index("seed")
        row: dict[str, Any] = {
            "Ajan": agent, "Tohum": len(g),
            "Pişmanlık": g.regret.mean(), "Pişmanlık ss": g.regret.std(ddof=1) if len(g) > 1 else np.nan,
            "CTR": g.ctr.mean(), "Soğuk kullanıcı CTR": g.cold_ctr.mean(),
            "ILD": g.ild.mean(), "1 − Gini": g.coverage.mean(),
        }
        if ref is not None and agent != reference:
            common = g.index.intersection(ref.index)
            diff = (g.loc[common, "regret"] - ref.loc[common, "regret"]) / ref.loc[common, "regret"] * 100
            row["Referansa göre %"] = diff.mean()
            row["Daha iyi olduğu tohum"] = f"{int((diff < 0).sum())}/{len(common)}"
            if len(common) >= 6 and np.any(diff != 0):
                row["Wilcoxon p"] = float(wilcoxon(g.loc[common, "regret"], ref.loc[common, "regret"]).pvalue)
        if base is not None:
            deg = [(g.loc[s, "regret_per_round"] / base.loc[(agent, s)] - 1) * 100
                   for s in g.index if (agent, s) in base.index]
            if deg:
                row["Bot bozulması %"] = float(np.mean(deg))
        if g.target_exposure.notna().any():
            row["Hedef maruziyeti"] = g.target_exposure.mean()
        for k in ("det_precision", "det_recall"):
            if k in g:
                row["Tespit kesinliği" if k == "det_precision" else "Tespit duyarlılığı"] = g[k].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def social_contribution(runs: list[RunSummary], reference: str, real: str = "HANS-θ",
                        shuffled: str = "HANS-θ, karıştırılmış graf") -> float | None:
    """Raporla aynı tanım: gerçek ve karıştırılmış grafın referansa göre göreli pişmanlık farkı (puan).

    Eksi değer, gerçek arkadaşlık yapısının yardım ettiğini gösterir.
    """
    a = {r.seed: r.regret for r in runs if r.agent == real}
    b = {r.seed: r.regret for r in runs if r.agent == shuffled}
    ref = {r.seed: r.regret for r in runs if r.agent == reference}
    seeds = sorted(set(a) & set(b) & set(ref))
    if not seeds:
        return None
    return float(np.mean([(a[s] - b[s]) / ref[s] * 100 for s in seeds]))
