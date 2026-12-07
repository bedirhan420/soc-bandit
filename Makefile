JOBS ?= 4
.PHONY: install test lint typecheck smoke e1 e2 e2a e2a-pilot e2b tune-phase tune-hans e2c e2c-pilot e2d e3b e3b-pilot e5 e5-pilot e5b e6 e7 e4b gece e8 e9 gece2 e3 e4 analyze demo all
install:
	pip install -e ".[dev]"
test:
	pytest -q
lint:
	ruff check src tests
typecheck:
	mypy src
smoke:
	socbandit run configs/smoke.yaml
e1:
	socbandit run configs/e1_baselines.yaml
e2:
	socbandit run configs/e2_network_ablation.yaml
e2a:
	socbandit run configs/e2a_phase_diagram.yaml --jobs $(JOBS)
e2a-pilot:
	socbandit run configs/e2a_pilot.yaml --jobs $(JOBS)
e2b:
	socbandit run configs/e2b_smoothers.yaml --jobs $(JOBS)
tune-phase:
	socbandit tune configs/tune_phase.yaml
tune-hans:
	socbandit tune configs/tune_hans.yaml
e2c-pilot:
	socbandit run configs/e2c_pilot.yaml --jobs $(JOBS)
e2c:
	socbandit run configs/e2c_hans.yaml --jobs $(JOBS)
e2d:
	socbandit run configs/e2d_hansg_validation.yaml --jobs $(JOBS)
e3b-pilot:
	socbandit run configs/e3b_camouflage_pilot.yaml --jobs $(JOBS)
e3b:
	socbandit run configs/e3b_camouflage.yaml --jobs $(JOBS)
e5-pilot:
	socbandit run configs/e5_snap_friend_pilot.yaml --jobs $(JOBS)
e5:
	socbandit run configs/e5_snap_friend.yaml --jobs $(JOBS)
e5b:
	socbandit run configs/e5b_snap_friend_validation.yaml --jobs $(JOBS)
e6:
	socbandit run configs/e6_hans_theta.yaml --jobs $(JOBS)
e7:
	socbandit run configs/e7_goblin.yaml --jobs $(JOBS)
e4b:
	socbandit run configs/e4b_diversity.yaml --jobs $(JOBS)
e8:
	socbandit run configs/e8_bots_htheta.yaml --jobs $(JOBS)
e9:
	socbandit run configs/e9_snap_friend_htheta.yaml --jobs $(JOBS)
e10:
	for f in e10a_size e10b_density_ba e10c_density_ws e10d_cold; do socbandit run configs/$$f.yaml --jobs $(JOBS) || exit 1; done
e11:
	socbandit run configs/e11a_logistic.yaml --jobs $(JOBS) && socbandit run configs/e11b_nela.yaml --jobs $(JOBS)
homofili:  # gerçekleşen homofili (simülasyon yok, ~2 dk)
	python scripts/homophily/realized.py --seeds 0-29
gece3:  # Hafta 5f: homofili ölçümü → E11 (lojistik, NELA) → E10 (ablasyonlar) → analiz
	$(MAKE) homofili && $(MAKE) e11 && $(MAKE) e10 && socbandit analyze results/ --out results/report
gece2:  # Hafta 5e: E9 (kısa) → E8 → analiz
	$(MAKE) e9 && $(MAKE) e8 && socbandit analyze results/ --out results/report
gece:   # Hafta 5d: E7 (kısa) → E6 → E4b → analiz
	$(MAKE) e7 && $(MAKE) e6 && $(MAKE) e4b && socbandit analyze results/ --out results/report
e3:
	socbandit run configs/e3_bot_robustness.yaml
e4:
	socbandit run configs/e4_diversity.yaml
analyze:
	socbandit analyze results/ --out results/report
demo:  # canlı deney arayüzü (tarayıcıda açılır); önce: pip install -e ".[demo]"
	streamlit run demo/app.py

all: lint typecheck test e1 e2 e3 e4 analyze
