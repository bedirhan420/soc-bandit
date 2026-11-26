JOBS ?= 4
.PHONY: install test lint typecheck smoke e1 e2 e2a e2a-pilot e2b tune-phase tune-hans e2c e2c-pilot e2d e3b e3b-pilot e5 e5-pilot e5b e3 e4 analyze all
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
e3:
	socbandit run configs/e3_bot_robustness.yaml
e4:
	socbandit run configs/e4_diversity.yaml
analyze:
	socbandit analyze results/ --out results/report
all: lint typecheck test e1 e2 e3 e4 analyze
