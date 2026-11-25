JOBS ?= 4
.PHONY: install test lint typecheck smoke e1 e2 e2a e2a-pilot e2b tune-phase e3 e4 analyze all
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
e3:
	socbandit run configs/e3_bot_robustness.yaml
e4:
	socbandit run configs/e4_diversity.yaml
analyze:
	socbandit analyze results/ --out results/report
all: lint typecheck test e1 e2 e3 e4 analyze
