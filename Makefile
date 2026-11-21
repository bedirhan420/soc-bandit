.PHONY: install test lint typecheck smoke e1 e2 e3 e4 analyze all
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
e3:
	socbandit run configs/e3_bot_robustness.yaml
e4:
	socbandit run configs/e4_diversity.yaml
analyze:
	socbandit analyze results/ --out results/report
all: lint typecheck test e1 e2 e3 e4 analyze
