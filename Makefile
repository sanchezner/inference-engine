PY ?= .venv/bin/python
export PYTHONPATH := .
export HF_HUB_DISABLE_PROGRESS_BARS := 1
export TQDM_DISABLE := 1

VLLM_PY ?= .venv-vllm/bin/python

.PHONY: check bringup bench-bandwidth bench-profile bench-baseline bench-paged bench-prefix bench-fusion bench-chunked bench-graph bench-engine-graph probe-vllm bench-compare bench-gap-profile

check:
	$(PY) tests/unit/paged_attn.py
	$(PY) tests/unit/reshape_cache.py
	$(PY) tests/unit/rmsnorm.py
	$(PY) tests/unit/rope.py
	$(PY) tests/unit/decode_graph.py
	$(PY) tests/unit/prefix_cache.py
	$(PY) tests/sched/sampling.py
	$(PY) tests/sched/engine_core.py
	$(PY) tests/sched/trace.py
	$(PY) checks/trace.py
	$(PY) checks/prefix.py
	$(PY) checks/config.py
	$(PY) checks/roofline.py
	$(PY) checks/weights.py
	$(PY) checks/forward.py
	$(PY) checks/cache.py
	$(PY) checks/batch.py
	$(PY) checks/paged.py
	$(PY) checks/scale.py

bringup:
	$(PY) bench/bringup.py

bench-bandwidth:
	$(PY) bench/bandwidth.py

bench-profile:
	$(PY) bench/profile.py

bench-baseline:
	$(PY) bench/baseline.py

bench-paged:
	$(PY) bench/micro/paged_decode.py

bench-prefix:
	$(PY) bench/e2e/prefix.py

bench-fusion:
	$(PY) bench/fusion.py

bench-chunked:
	$(PY) bench/e2e/chunked.py

bench-graph:
	$(PY) bench/graph.py

bench-engine-graph:
	$(PY) bench/e2e/engine_graph.py

# separate venv for vLLM to avoid conflicts with torch:
#   python3.14 -m venv .venv-vllm
#   .venv-vllm/bin/pip install -U pip
#   .venv-vllm/bin/pip install vllm --extra-index-url https://download.pytorch.org/whl/cu129
#   .venv-vllm/bin/pip uninstall -y torchaudio
# torchaudio's cu129 wheel fights vLLM's cu130 torch on import; text generate doesnt need it.
# Keep the script under bench/e2e/: a file named profile.py in bench/ shadows stdlib profile.
probe-vllm:
	$(VLLM_PY) bench/e2e/probe_vllm.py

# Engine + HF in .venv, vLLM in .venv-vllm. One results JSON under bench/results/.
bench-compare:
	$(PY) bench/e2e/compare.py

# Kernel-family profile of the compare gap. Needs .venv-vllm and 2026-12-01-compare.json.
bench-gap-profile:
	$(PY) bench/e2e/gap_profile.py
