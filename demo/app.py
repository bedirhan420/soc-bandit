"""socbandit canlı deney arayüzü.  Çalıştırma:  make demo   (ya da: streamlit run demo/app.py)

Senaryoyu (ağ, homofili, profil gürültüsü, botlar) ve ajanları seçip raporla aynı simülasyon kodunu
tarayıcıdan çalıştırır. Sonuçlar raporla aynı ölçütlerle özetlenir.
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate import (  # noqa: E402
    AGENTS,
    PRESETS,
    Scenario,
    run_one,
    social_contribution,
    summarize,
    world_summary,
)

st.set_page_config(page_title="Sosyal Graf Ne Zaman Yardım Eder? · Canlı deney", layout="wide")

NET = {"Barabási–Albert (hub'lı)": "barabasi_albert", "Watts–Strogatz (küçük dünya)": "watts_strogatz"}
PLACE = {"Rastgele düğümler": "random", "Hub'lar (en yüksek derece)": "hub"}
BEHAV = {"Hedefli (tek içeriği öne çıkarır)": "targeted_promotion",
         "Kamuflajlı (gerçek kullanıcı gibi)": "camouflage",
         "Hedefsiz (rastgele tıklar)": "untargeted_random"}
CLICK = {"Sigmoid (doğrusal değil)": "sigmoid", "Doğrusal": "linear"}
inv = lambda d, v: next(k for k, x in d.items() if x == v)  # noqa: E731

DEFAULTS = {"net": inv(NET, "barabasi_albert"), "n_users": 200, "h": 0.5, "sigma": 0.3, "cold": 0.2,
            "click": inv(CLICK, "sigmoid"), "bot_ratio": 0.0, "place": inv(PLACE, "random"),
            "behav": inv(BEHAV, "targeted_promotion"), "rpu": 40, "n_seeds": 3, "seed0": 500,
            "agents": ["LinUCB (ortak model)", "LinUCB-IND", "HANS-θ", "HANS-θ, karıştırılmış graf"]}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def apply_preset() -> None:
    name = st.session_state.preset
    if name == "Özel":
        return
    p = PRESETS[name]
    sc: Scenario = p["scenario"]
    st.session_state.update(
        net=inv(NET, sc.network), n_users=sc.n_users, h=sc.homophily, sigma=sc.profile_noise,
        cold=sc.cold_fraction, click=inv(CLICK, sc.click_model), bot_ratio=sc.bot_ratio,
        place=inv(PLACE, sc.bot_placement), behav=inv(BEHAV, sc.bot_behavior), agents=list(p["agents"]))


@st.cache_data(show_spinner=False, max_entries=2000)
def cached_run(scenario: Scenario, agent: str, seed: int):
    return run_one(scenario, agent, seed)


@st.cache_data(show_spinner=False, max_entries=50)
def cached_world(scenario: Scenario, seed: int):
    summary, graph, topic, is_bot = world_summary(scenario, seed)
    import networkx as nx
    pos = nx.spring_layout(graph, seed=1, iterations=60)
    xy = np.array([pos[i] for i in range(graph.number_of_nodes())])
    edges = np.array(graph.edges())
    return summary, xy, edges, topic, is_bot, np.array([d for _, d in graph.degree()])


# ---------------------------------------------------------------- kenar çubuğu
with st.sidebar:
    st.header("Senaryo")
    st.selectbox("Hazır senaryo", ["Özel", *PRESETS], key="preset", on_change=apply_preset,
                 help="Bir senaryo seçince aşağıdaki ayarlar ve ajanlar ona göre doldurulur.")
    if st.session_state.preset != "Özel":
        st.caption(PRESETS[st.session_state.preset]["text"])

    st.subheader("Ağ")
    st.selectbox("Ağ türü", list(NET), key="net")
    st.slider("Kullanıcı sayısı", 100, 500, step=50, key="n_users",
              help="Rapordaki ana deneyler 500 kullanıcı; GOB.Lin ve NELA en çok 200.")

    st.subheader("Kullanıcılar")
    st.slider("Homofili h", 0.0, 0.9, step=0.05, key="h",
              help="İlgilerin arkadaşlara ne kadar benzediği (ayar değeri). Gerçekleşen benzerlik "
                   "'Ağ ve homofili' sekmesinde ölçülür.")
    st.slider("Profil gürültüsü σ", 0.0, 0.6, step=0.1, key="sigma",
              help="Sistemin gördüğü profil = gerçek ilgi + gürültü. Büyük σ = güvenilmez profil.")
    st.slider("Soğuk kullanıcı oranı", 0.0, 0.5, step=0.05, key="cold", help="Profili tamamen boş kullanıcılar.")
    st.selectbox("Tıklama modeli", list(CLICK), key="click")

    st.subheader("Botlar")
    st.slider("Bot oranı", 0.0, 0.3, step=0.05, key="bot_ratio")
    if st.session_state.bot_ratio > 0:
        st.selectbox("Yerleşim", list(PLACE), key="place")
        st.selectbox("Davranış", list(BEHAV), key="behav")
        st.checkbox("Botsuz karşılaştırmayı da çalıştır (bozulma için)", value=True, key="with_base",
                    help="Aynı tohumlarla botsuz koşu yapılır; süre iki katına çıkar.")

    st.subheader("Ajanlar")
    st.multiselect("Karşılaştırılacak yöntemler", list(AGENTS), key="agents")
    with st.expander("Deney ayarları"):
        st.slider("Tohum sayısı", 1, 10, key="n_seeds",
                  help="Her ajan her tohumda bir kez çalışır; ≥ 6 tohumda Wilcoxon testi gösterilir.")
        st.number_input("İlk tohum", 0, 100000, key="seed0",
                        help="Rapordaki tohumlar 0–329 ve 900–902; varsayılan 500 bunlardan bağımsızdır.")
        st.slider("Kullanıcı başına ziyaret", 10, 40, step=10, key="rpu",
                  help="Ufuk = ziyaret × kullanıcı sayısı. Raporda 40.")
    run = st.button("Deneyi çalıştır", type="primary", width="stretch")

ss = st.session_state
scenario = Scenario(network=NET[ss.net], n_users=ss.n_users, homophily=round(ss.h, 2),
                    profile_noise=round(ss.sigma, 2), cold_fraction=round(ss.cold, 2), click_model=CLICK[ss.click],
                    bot_ratio=round(ss.bot_ratio, 2), bot_placement=PLACE[ss.get("place", DEFAULTS["place"])],
                    bot_behavior=BEHAV[ss.get("behav", DEFAULTS["behav"])],
                    rounds_per_user=ss.rpu)
seeds = list(range(int(ss.seed0), int(ss.seed0) + ss.n_seeds))

# ---------------------------------------------------------------- başlık
st.title("Sosyal graf ne zaman yardım eder?")
st.caption("Raporla aynı simülasyon kodu: seçtiğin senaryoda yöntemler aynı tohumlarla, eşleştirilmiş olarak "
           "çalışır. Pişmanlık düşük oldukça yöntem iyidir.")

if run:
    agents = list(ss.agents)
    skipped = [a for a in agents if AGENTS[a].max_users and scenario.n_users > AGENTS[a].max_users]
    agents = [a for a in agents if a not in skipped]
    if skipped:
        st.warning(f"{', '.join(skipped)} en çok 200 kullanıcıyla çalışır; bu koşuda atlandı. "
                   "Kullanıcı sayısını 200'e indirerek ekleyebilirsin.")
    if not agents:
        st.error("En az bir yöntem seç.")
    else:
        base_sc = scenario.without_bots() if scenario.bot_ratio > 0 and ss.get("with_base", True) else None
        jobs = [(scenario, a, s) for a in agents for s in seeds]
        if base_sc is not None:
            jobs += [(base_sc, a, s) for a in agents for s in seeds]
        bar = st.progress(0.0, text="Hazırlanıyor…")
        runs, base_runs = [], []
        for i, (sc, a, s) in enumerate(jobs, start=1):
            bar.progress(i / len(jobs), text=f"{a} · tohum {s}{' · botsuz' if sc is base_sc else ''} ({i}/{len(jobs)})")
            (base_runs if sc is base_sc else runs).append(cached_run(sc, a, s))
        bar.empty()
        ss.result = dict(scenario=scenario, runs=runs, base_runs=base_runs or None, agents=agents, seeds=seeds)

res = ss.get("result")
tab_res, tab_net, tab_help = st.tabs(["Sonuçlar", "Ağ ve homofili", "Nasıl okunur?"])

with tab_res:
    if not res:
        st.info("Soldan bir senaryo ve yöntem seçip **Deneyi çalıştır**'a bas. 200 kullanıcı ve 3 tohumla "
                "dört yöntem yaklaşık yarım dakika sürer.")
    else:
        if res["scenario"] != scenario or res["seeds"] != seeds:
            st.warning("Ayarları değiştirdin; aşağıdaki sonuçlar önceki koşuya ait. Yeniden çalıştır.")
        agents = res["agents"]
        ref_default = "LinUCB-IND" if "LinUCB-IND" in agents else agents[0]
        ref = st.selectbox("Referans yöntem (göreli fark buna göre)", agents, index=agents.index(ref_default))
        table = summarize(res["runs"], ref, res["base_runs"]).sort_values("Pişmanlık")

        best = table.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("En düşük pişmanlık", best["Ajan"])
        c2.metric("Pişmanlığı", f"{best['Pişmanlık']:.0f}")
        sc_val = social_contribution(res["runs"], ref)
        c3.metric("HANS-θ sosyal katkısı", "—" if sc_val is None else f"{sc_val:+.1f} puan",
                  help="Gerçek graf ile karıştırılmış graf arasındaki fark, referansın pişmanlığına göre. "
                       "Eksi = arkadaşlık yapısı yardım ediyor. HANS-θ ve karıştırılmış sürümü birlikte seçilmeli.")
        c4.metric("Tohum × yöntem", f"{len(res['seeds'])} × {len(agents)}")

        fmt = {"Pişmanlık": "%.0f", "Pişmanlık ss": "%.0f", "CTR": "%.3f", "Soğuk kullanıcı CTR": "%.3f",
               "ILD": "%.3f", "1 − Gini": "%.3f", "Referansa göre %": "%+.1f", "Wilcoxon p": "%.3g",
               "Bot bozulması %": "%+.1f", "Hedef maruziyeti": "%.3f", "Tespit kesinliği": "%.2f",
               "Tespit duyarlılığı": "%.2f"}
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={k: st.column_config.NumberColumn(format=v) for k, v in fmt.items()})
        st.caption("Referansa göre %: eksi değer referanstan daha az pişmanlık (daha iyi) demektir. "
                   "Wilcoxon p düzeltmesizdir ve yalnızca 6 ve üzeri tohumda gösterilir.")

        curves = []
        for a in agents:
            arr = np.stack([r.curve for r in res["runs"] if r.agent == a])
            curves.append(pd.DataFrame({"Tur": arr[0, :, 0], "Kümülatif pişmanlık": arr[:, :, 1].mean(0),
                                        "Yöntem": a}))
        chart = alt.Chart(pd.concat(curves)).mark_line().encode(
            x="Tur:Q", y="Kümülatif pişmanlık:Q", color=alt.Color("Yöntem:N", sort=agents),
            tooltip=["Yöntem", "Tur", alt.Tooltip("Kümülatif pişmanlık:Q", format=".0f")]).properties(height=380)
        st.altair_chart(chart, width="stretch")

        per_seed = pd.DataFrame([{"Yöntem": r.agent, "Tohum": r.seed, "Pişmanlık": r.regret} for r in res["runs"]])
        with st.expander("Tohum bazında pişmanlık (eşleştirilmiş karşılaştırma)"):
            st.dataframe(per_seed.pivot(index="Tohum", columns="Yöntem", values="Pişmanlık")[agents].round(0),
                         width="stretch")

with tab_net:
    summary, xy, edges, topic, is_bot, deg = cached_world(scenario, seeds[0])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ortalama derece", f"{summary['mean_degree']:.1f}")
    c2.metric("En yüksek derece", f"{summary['max_degree']:.0f}")
    c3.metric("Gerçekleşen homofili", f"{summary['interest_corr']:.2f}",
              help="Komşu çiftlerin ilgileri arasındaki ortalama Pearson korelasyonu (raporun ana ölçüsü).")
    c4.metric("Konu asortatifliği", f"{summary['topic_assortativity']:.2f}",
              help="Komşuların aynı baskın konuyu paylaşma eğilimi (Newman).")
    st.caption(f"Ayarlanan h = {scenario.homophily:.2f} · kümelenme katsayısı {summary['avg_clustering']:.2f} · "
               f"bot sayısı {int(is_bot.sum())} · tohum {seeds[0]}")
    lines = pd.DataFrame({"x": xy[edges[:, 0], 0], "y": xy[edges[:, 0], 1],
                          "x2": xy[edges[:, 1], 0], "y2": xy[edges[:, 1], 1]})
    nodes = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "Baskın konu": [f"Konu {t + 1}" for t in topic],
                          "Bot": np.where(is_bot, "Bot", "Kullanıcı"), "Derece": deg,
                          "Boyut": 20 + 4 * deg})
    base = alt.Chart(lines).mark_rule(opacity=0.15, strokeWidth=0.6, color="gray").encode(
        x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), x2="x2", y2="y2")
    pts = alt.Chart(nodes).mark_circle(opacity=0.9).encode(
        x="x:Q", y="y:Q", color=alt.Color("Baskın konu:N"), size=alt.Size("Boyut:Q", legend=None),
        shape=alt.Shape("Bot:N", scale=alt.Scale(domain=["Kullanıcı", "Bot"], range=["circle", "cross"])),
        tooltip=["Baskın konu", "Bot", "Derece"])
    st.altair_chart((base + pts).properties(height=520), width="stretch")
    st.caption("Renk: kullanıcının baskın ilgi konusu. Homofili yüksekse aynı renkler kümelenir. "
               "Nokta boyutu dereceyle büyür; botlar çarpı işaretidir.")

with tab_help:
    st.markdown("""
**Pişmanlık**: her turda, kullanıcının gerçek tıklama olasılıklarını bilen ideal önericiye göre kaybedilen
beklenen tıklama; bütün turlar boyunca toplanır. Düşük iyidir.

**Referansa göre %**: (yöntem − referans) / referans × 100, aynı tohumlarda eşleştirilmiş. Eksi = daha iyi.

**Sosyal katkı**: HANS-θ'nın gerçek graftaki ve dereceleri korunarak karıştırılmış graftaki pişmanlık farkı.
Kazancın gerçekten arkadaşlık yapısından gelip gelmediğini gösterir.

**Bot bozulması**: tur başı pişmanlığın aynı tohumdaki botsuz koşuya göre yüzde artışı.

**CTR**: gösterilen önerilerin tıklanma oranı. **ILD**: tek listedeki içeriklerin çeşitliliği.
**1 − Gini**: katalogun ne kadar eşit gösterildiği.

**Ayarlar raporla aynıdır**: ortak modelli yöntemler α = 4, kullanıcı başına yöntemler α = 0,1, UCB1 c = 0,1,
lojistik UCB α = 8. Burada az tohumla ve istersen daha küçük ağla çalışıldığı için sayılar rapordakilerle
birebir aynı olmayabilir; rapordaki kesin sonuçlar 30 tohum ve Holm düzeltmeli testlerle elde edilmiştir.
""")
