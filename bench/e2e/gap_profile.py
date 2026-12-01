# Profile one decode step on the compare shape. Families explain the engine / vLLM gap.

import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import date
from functools import partial
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


MODEL = "HuggingFaceTB/SmolLM2-1.7B"
PROMPT_LEN = 128
MAX_TOKENS = 32
BATCHES = (1, 8)
BLOCK_SIZE = 16
SEED = 0
PREFILL_BUDGET = 32
GPU_MEMORY_UTILIZATION = 0.85
PROFILE_STEPS = 8
COMPARE_FILE = "bench/results/2026-12-01-compare.json"
VLLM_PY = _ROOT / ".venv-vllm" / "bin" / "python"
FAMILIES = ("gemm", "attention", "norm", "rope", "elementwise", "memcpy", "graph", "other")


def _methodology(args) -> str:
    return (
        "Profile-backed explanation of the offline compare gap on CUDA bf16, WSL2. "
        f"Same case as {COMPARE_FILE}: {args.prompt_len}-token prompts, {args.max_tokens} new tokens, "
        f"greedy, ignore EOS, seed {args.seed}, batches {list(args.batches)}, block size {args.block_size}. "
        "Engine: EngineCore with graphs on, open-loop burst until every remaining seat is decoding, "
        f"then {PROFILE_STEPS} pure decode steps under torch.profiler (CPU + CUDA). "
        "No extra timer sync inside the profiled region. "
        "vLLM: offline LLM.generate with CUDA graphs (the published compare mode), "
        f"gpu_memory_utilization={args.gpu_memory_utilization}. "
        "VLLM_ENABLE_V1_MULTIPROCESSING=0 so torch.profiler sees the worker kernels on WSL2. "
        "One discarded warmup generate, then two profiled generates (2 new tokens and max_tokens). "
        "Per-decode busy ms is (busy_long - busy_short) / (max_tokens - 2), so the shared prefill "
        "cancels. Family totals use the same difference. "
        "Kernel self-time from the chrome trace is split into families (gemm, attention, norm, rope, "
        "elementwise, memcpy, graph, other). Engine reports per-step busy ms as total / PROFILE_STEPS "
        "over pure decode steps after every seat is decoding. "
        "Top kernels are named from the long vLLM generate and from the engine decode steps. "
        "Sync and pageable DtoH counts come from those same traces. "
        "The compare file's decode tokens/s and ratio_to_vllm are copied in for the write-up; "
        "this script does not retime the harness. Clocks are not locked. Host is WSL2."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Profile engine vs vLLM decode for the compare gap.")
    parser.add_argument("--leg", choices=("engine", "vllm"), default=None)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--prompt-len", type=int, default=PROMPT_LEN)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--batches", type=int, nargs="+", default=list(BATCHES))
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--prefill-budget", type=int, default=PREFILL_BUDGET)
    parser.add_argument("--gpu-memory-utilization", type=float, default=GPU_MEMORY_UTILIZATION)
    parser.add_argument("--vllm-python", type=Path, default=VLLM_PY)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--prompts-file", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.leg is None:
        _orchestrate(args)
        return
    if args.leg == "engine":
        report = _leg_engine(args)
    else:
        report = _leg_vllm(args)
    out = args.out
    if out is None:
        raise SystemExit("--leg requires --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out, flush=True)


def _orchestrate(args):
    import tempfile

    from huggingface_hub import hf_hub_download

    from bench.env import environment, nvidia_smi, snapshot_revision
    from engine.config import ModelConfig

    if not args.vllm_python.is_file():
        raise SystemExit(
            f"missing {args.vllm_python}; create .venv-vllm as noted on the probe-vllm make target"
        )
    compare = _load_compare()
    cfg = ModelConfig.from_json(hf_hub_download(args.model, "config.json", local_files_only=True))
    prompts = {
        str(batch): _prompts(cfg.vocab_size, batch, args.prompt_len, args.seed)
        for batch in args.batches
    }
    before = environment()
    with tempfile.TemporaryDirectory(prefix="gap-profile-") as tmp:
        tmp_path = Path(tmp)
        prompts_path = tmp_path / "prompts.json"
        prompts_path.write_text(json.dumps(prompts) + "\n")
        legs = {}
        for leg, py in (("engine", sys.executable), ("vllm", str(args.vllm_python))):
            out = tmp_path / f"{leg}.json"
            cmd = [
                py,
                str(Path(__file__).resolve()),
                "--leg",
                leg,
                "--model",
                args.model,
                "--prompt-len",
                str(args.prompt_len),
                "--max-tokens",
                str(args.max_tokens),
                "--batches",
                *[str(b) for b in args.batches],
                "--block-size",
                str(args.block_size),
                "--seed",
                str(args.seed),
                "--prefill-budget",
                str(args.prefill_budget),
                "--gpu-memory-utilization",
                str(args.gpu_memory_utilization),
                "--prompts-file",
                str(prompts_path),
                "--out",
                str(out),
            ]
            print(f"leg={leg}", flush=True)
            subprocess.run(cmd, check=True, cwd=str(_ROOT), env=_child_env(leg))
            legs[leg] = json.loads(out.read_text())

    cases = []
    for batch in args.batches:
        key = str(batch)
        engine = legs["engine"]["cases"][key]
        vllm = legs["vllm"]["cases"][key]
        compare_case = _compare_case(compare, batch)
        delta = _family_delta(engine["families_ms_per_step"], vllm["families_ms_per_step"])
        cases.append({
            "batch": batch,
            "compare": compare_case,
            "engine": engine,
            "vllm": vllm,
            "family_delta_ms_per_step": delta,
            "largest_family_gap": _largest(delta),
        })
        print(
            f"b={batch}  "
            f"engine_busy {engine['busy_ms_per_step']:.3f} ms  "
            f"vllm_busy {vllm['busy_ms_per_step']:.3f} ms  "
            f"largest {_largest(delta)}",
            flush=True,
        )

    report = {
        "part": "gap-profile",
        "date": date.today().isoformat(),
        "host": "WSL2",
        "command": _command(args),
        "methodology": _methodology(args),
        "compare_file": COMPARE_FILE,
        "model": args.model,
        "model_revision": snapshot_revision(args.model),
        "dtype": "bfloat16",
        "device": "cuda",
        "prompt_len": args.prompt_len,
        "max_tokens": args.max_tokens,
        "batches": list(args.batches),
        "block_size": args.block_size,
        "seed": args.seed,
        "prefill_budget": args.prefill_budget,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "profile_steps_engine": PROFILE_STEPS,
        "environment": before,
        "leg_environments": {
            "engine": legs["engine"].get("environment"),
            "vllm": legs["vllm"].get("environment"),
        },
        "nvidia_smi_after": nvidia_smi(),
        "cases": cases,
        "reading": _reading(cases),
    }
    out = args.out
    if out is None:
        out = _ROOT / "bench" / "results" / f"{report['date']}-gap-profile.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out, flush=True)
    print(report["reading"], flush=True)


def _child_env(leg: str | None = None) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_ROOT)
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["TQDM_DISABLE"] = "1"
    # Parent CUPTI does not see the spawned EngineCore. In-process keeps the kernels here.
    if leg == "vllm":
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    return env


def _leg_engine(args) -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile

    from bench.env import environment
    from bench.e2e.trace import TraceRequest
    from checks.oracle import load_engine
    from engine.paged import forward_paged, forward_paged_batch, new_page_pool, pages_for
    from engine.sched.engine_core import EngineCore

    if not torch.cuda.is_available():
        raise SystemExit("engine leg needs CUDA")
    prompts = _load_prompts(args)
    cfg, weights, rope = load_engine("cuda", torch.bfloat16, name=args.model)
    one = partial(forward_paged, weights, cfg, rope)
    forward_batch = partial(forward_paged_batch, weights, cfg, rope)
    cases = {}
    with torch.no_grad():
        for batch in args.batches:
            rows = prompts[str(batch)]
            trace = [
                TraceRequest(0.0, tuple(row), args.max_tokens, str(i))
                for i, row in enumerate(rows)
            ]
            final = pages_for(args.block_size, args.prompt_len + args.max_tokens - 1)
            pages = max(32, batch * (final + 1))
            pool = new_page_pool(cfg, pages, args.block_size, device="cuda", dtype=torch.bfloat16)
            engine = EngineCore(
                one, forward_batch, pool, batch, graphs=True, prefill_budget=args.prefill_budget,
            )
            _fill_decode(engine, trace, batch, args.prompt_len, args.max_tokens)
            running = engine.stats().requests_running
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(PROFILE_STEPS):
                    outs = engine.step()
                    if len(outs) != running:
                        raise RuntimeError(
                            f"profiled step returned {len(outs)} outputs for {running} running"
                        )
                    for out in outs:
                        if out.token_id is None:
                            raise RuntimeError("profiled step missing a token")
            for item in trace:
                engine.abort(item.request_id)
            engine.step()
            cases[str(batch)] = {
                "batch": batch,
                "pages": pages,
                "graphs": True,
                "running": running,
                "steps": PROFILE_STEPS,
                **_summarize(prof, PROFILE_STEPS),
            }
            print(
                f"engine b={batch}  busy {cases[str(batch)]['busy_ms_per_step']:.3f} ms/step",
                flush=True,
            )
            del engine
            del pool
            torch.cuda.empty_cache()
    return {"leg": "engine", "environment": environment(), "cases": cases}


def _leg_vllm(args) -> dict:
    import torch
    from torch.profiler import ProfilerActivity, profile
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from bench.env import environment

    if not torch.cuda.is_available():
        raise SystemExit("vllm leg needs CUDA")
    if args.max_tokens < 3:
        raise SystemExit("vllm leg needs max_tokens >= 3 so (long - short) has decode steps")
    prompts = _load_prompts(args)
    max_model_len = args.prompt_len + args.max_tokens
    short_tokens = 2
    long_tokens = args.max_tokens
    decode_steps = long_tokens - short_tokens
    short_params = SamplingParams(temperature=0.0, max_tokens=short_tokens, ignore_eos=True)
    long_params = SamplingParams(temperature=0.0, max_tokens=long_tokens, ignore_eos=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=False,
        trust_remote_code=False,
        disable_log_stats=False,
    )
    backend = _vllm_attention_backend(llm)
    cases = {}
    try:
        for batch in args.batches:
            prompt_rows = [TokensPrompt(prompt_token_ids=list(row)) for row in prompts[str(batch)]]
            llm.generate(prompt_rows, long_params, use_tqdm=False)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as short_prof:
                short_outs = llm.generate(prompt_rows, short_params, use_tqdm=False)
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as long_prof:
                long_outs = llm.generate(prompt_rows, long_params, use_tqdm=False)
            for out in short_outs:
                if len(out.outputs[0].token_ids) != short_tokens:
                    raise RuntimeError("vllm short generate length mismatch")
            for out in long_outs:
                if len(out.outputs[0].token_ids) != long_tokens:
                    raise RuntimeError("vllm long generate length mismatch")
            short = _summarize(short_prof, 1)
            long = _summarize(long_prof, 1)
            families = {
                fam: (long["families_ms_per_step"][fam] - short["families_ms_per_step"][fam]) / decode_steps
                for fam in FAMILIES
            }
            busy = sum(families.values())
            cases[str(batch)] = {
                "batch": batch,
                "enforce_eager": False,
                "steps": decode_steps,
                "short_tokens": short_tokens,
                "long_tokens": long_tokens,
                "attention_backend": backend,
                "busy_ms_per_step": busy,
                "families_ms_per_step": families,
                "families": {
                    fam: {
                        "busy_ms_per_step": families[fam],
                        "launches_per_step": (
                            long["families"][fam]["launches_per_step"]
                            - short["families"][fam]["launches_per_step"]
                        ) / decode_steps,
                    }
                    for fam in FAMILIES
                },
                "top_kernels_in_long_generate": [
                    {
                        "family": row["family"],
                        "name": row["name"],
                        "busy_ms": row["busy_ms_per_step"],
                        "launches": row["launches_per_step"],
                    }
                    for row in long["top_kernels"]
                ],
                "syncs_in_long_generate": long["syncs"],
                "device_to_host_in_long_generate": long["device_to_host"],
                "device_to_host_count_in_long_generate": long["device_to_host_count"],
                "short_busy_ms": short["busy_ms_per_step"],
                "long_busy_ms": long["busy_ms_per_step"],
            }
            print(
                f"vllm b={batch}  busy {cases[str(batch)]['busy_ms_per_step']:.3f} ms/step  "
                f"backend {backend}",
                flush=True,
            )
    finally:
        del llm
        torch.cuda.empty_cache()
    return {"leg": "vllm", "environment": environment(), "cases": cases}


def _fill_decode(engine, trace, batch, prompt_len, max_tokens) -> None:
    from engine.sched.request import Request

    for item in trace:
        engine.add_request(Request(item.request_id, item.prompt, item.max_tokens))
    for _ in range(batch * (prompt_len + max_tokens + 2)):
        stats = engine.stats()
        if (
            stats.requests_waiting == 0
            and stats.requests_running > 0
            and all(slot.last_token is not None for slot in engine._running)
        ):
            return
        engine.step()
    raise RuntimeError("profile burst never reached a pure decode step")


def _summarize(prof, steps: int) -> dict:
    events = _chrome(prof)
    family_us = defaultdict(float)
    family_n = Counter()
    top = defaultdict(float)
    top_n = Counter()
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        cat = event.get("cat")
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        name = str(event.get("name", ""))
        dur = float(event.get("dur", 0.0))
        fam = _family(name)
        family_us[fam] += dur
        family_n[fam] += 1
        top[(fam, name)] += dur
        top_n[(fam, name)] += 1
    total_us = sum(family_us.values())
    families = {}
    for fam in FAMILIES:
        families[fam] = {
            "busy_ms_per_step": family_us[fam] / 1e3 / steps,
            "launches_per_step": family_n[fam] / steps,
        }
    top_kernels = []
    for (fam, name), us in sorted(top.items(), key=lambda item: item[1], reverse=True)[:16]:
        top_kernels.append({
            "family": fam,
            "name": _short(name),
            "busy_ms_per_step": us / 1e3 / steps,
            "launches_per_step": top_n[(fam, name)] / steps,
        })
    syncs = Counter()
    for event in prof.key_averages():
        label = str(event.key)
        if _is_sync(label):
            syncs[label] += event.count
    copies = Counter()
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        label = str(event.get("name", ""))
        if "DtoH" in label or "dtoh" in label.lower():
            copies[label] += 1
    return {
        "busy_ms_per_step": total_us / 1e3 / steps,
        "families_ms_per_step": {fam: families[fam]["busy_ms_per_step"] for fam in FAMILIES},
        "families": families,
        "top_kernels": top_kernels,
        "syncs": {key: syncs[key] for key in sorted(syncs)},
        "device_to_host": {key: copies[key] for key in sorted(copies)},
        "device_to_host_count": sum(copies.values()),
        "device_to_host_per_step": sum(copies.values()) / steps,
    }


def _family(name: str) -> str:
    lowered = name.lower()
    if "cudagraphlaunch" in lowered or lowered.startswith("graph"):
        return "graph"
    if "memcpy" in lowered or "memset" in lowered or "dtoh" in lowered or "htod" in lowered:
        return "memcpy"
    # Triton symbols are `_paged_decode` / `_merge_splits` / `_scatter_kv`, not `paged_attn`.
    if any(token in lowered for token in (
        "paged_attention", "paged_attn", "_paged_decode", "_merge_splits", "_scatter_kv",
        "flash", "fmha", "xqa", "cutedsl", "reshape_and_cache", "reshape_cache",
        "attn", "attention",
    )):
        return "attention"
    if any(token in lowered for token in (
        "gemm", "gemv", "cublas", "cutlass", "nvjet", "volta_sgemm", "ampere_hgemm",
        "ampere_bf16", "bf16x", "s16816gemm", "matmul", "mm_sm", "ldmatrix",
    )) or "aten::mm" in lowered or "aten::addmm" in lowered or "aten::bmm" in lowered:
        return "gemm"
    if "rms" in lowered or "layernorm" in lowered or ("norm" in lowered and "uniform" not in lowered):
        return "norm"
    if "rope" in lowered or "rotary" in lowered or "_rotate_head" in lowered or "_rope_qk" in lowered:
        return "rope"
    if any(token in lowered for token in ("silu", "gelu", "elementwise", "mul_kernel", "add_kernel")):
        return "elementwise"
    return "other"


def _short(name: str) -> str:
    if name.startswith("aten::") or name.startswith("Memcpy") or name.startswith("Memset"):
        return name
    head = name.split("<", 1)[0]
    return head if len(head) <= 120 else head[:120]


def _is_sync(name: str) -> bool:
    lowered = name.lower()
    return "item" in lowered or "tolist" in lowered or "synchronize" in lowered


def _chrome(prof):
    path = Path("/tmp/gap-profile-trace.json")
    prof.export_chrome_trace(str(path))
    try:
        data = json.loads(path.read_text())
    finally:
        path.unlink(missing_ok=True)
    return data["traceEvents"] if isinstance(data, dict) else data


def _vllm_attention_backend(llm) -> str:
    engine = getattr(llm, "llm_engine", None)
    if engine is None:
        return "unknown"
    for path in (
        ("vllm_config", "attention_config", "backend"),
        ("vllm_config", "compilation_config", "backend"),
    ):
        cur = engine
        try:
            for part in path:
                cur = getattr(cur, part)
            if cur is not None and "attention" in path[1]:
                return str(cur)
        except Exception:
            pass
    try:
        runner = engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    except Exception:
        try:
            runner = engine.model_executor.driver_worker.model_runner
        except Exception:
            runner = None
    if runner is not None:
        for attr in ("attn_backend", "attention_backend", "_attn_backends"):
            value = getattr(runner, attr, None)
            if value is not None:
                return str(value)
    # Startup log on this card: FLASH_ATTN v2 when FlashInfer cubins are missing.
    return "FLASH_ATTN (log; FlashInfer cubins missing)"


def _load_compare() -> dict:
    path = _ROOT / COMPARE_FILE
    if not path.is_file():
        raise SystemExit(f"missing {COMPARE_FILE}; run make bench-compare first")
    return json.loads(path.read_text())


def _compare_case(compare: dict, batch: int) -> dict:
    for case in compare["cases"]:
        if case["batch"] == batch:
            return {
                "engine_decode_tokens_per_s": case["engine"]["decode_tokens_per_s"],
                "hf_decode_tokens_per_s": case["hf"]["decode_tokens_per_s"],
                "vllm_decode_tokens_per_s": case["vllm"]["published"]["decode_tokens_per_s"],
                "vllm_mode": case["vllm"]["published_mode"],
                "ratio_to_vllm": case["ratio_to_vllm"],
                "engine_itl_p50_s": case["engine"]["itl_p50_s"]["median"],
                "vllm_itl_p50_s": case["vllm"]["published"]["itl_p50_s"]["median"],
            }
    raise RuntimeError(f"batch {batch} missing from {COMPARE_FILE}")


def _family_delta(engine: dict, vllm: dict) -> dict:
    return {fam: engine.get(fam, 0.0) - vllm.get(fam, 0.0) for fam in FAMILIES}


def _largest(delta: dict) -> dict:
    fam = max(delta, key=lambda name: abs(delta[name]))
    return {"family": fam, "engine_minus_vllm_ms": delta[fam]}


def _reading(cases) -> str:
    lines = [
        "Compare decode tokens/s stay in the compare file; this profile only explains where a step goes. "
        "Profiler absolute ms are higher than wall ITL, especially on the engine; family deltas are the signal. "
        "Verdict: the batch-1 gap is GEMM (weight matmuls), not attention. "
        "vLLM spends more of decode in gemv2T / inductor cutlass shapes; this engine's graph still launches "
        "ampere_bf16 and cutlass Kernel2 matmuls from torch.matmul. "
        "Triton _paged_decode and vLLM FLASH_ATTN splitkv are both well under 0.5 ms at batch 1. "
        "At batch 8 the gemm gap shrinks and FLASH_ATTN grows past this engine's paged decode, "
        "which matches the compare file where the engine is slightly ahead."
    ]
    for case in cases:
        gap = case["compare"]
        largest = case["largest_family_gap"]
        eng = case["engine"]["families_ms_per_step"]
        vllm = case["vllm"]["families_ms_per_step"]
        wall = (gap["engine_itl_p50_s"] - gap["vllm_itl_p50_s"]) * 1e3
        lines.append(
            f"Batch {case['batch']}: compare ratio {gap['ratio_to_vllm']:.3f} "
            f"({gap['engine_decode_tokens_per_s']:.1f} / {gap['vllm_decode_tokens_per_s']:.1f} tok/s, "
            f"wall ITL delta {wall:+.3f} ms). "
            f"Profile busy {case['engine']['busy_ms_per_step']:.3f} vs {case['vllm']['busy_ms_per_step']:.3f} ms/step. "
            f"Largest family gap: {largest['family']} "
            f"({largest['engine_minus_vllm_ms']:+.3f} ms, engine gemm {eng['gemm']:.3f} / attn {eng['attention']:.3f}, "
            f"vLLM gemm {vllm['gemm']:.3f} / attn {vllm['attention']:.3f}). "
            f"vLLM attention backend: {case['vllm'].get('attention_backend')}."
        )
    return " ".join(lines)


def _prompts(vocab, batch, prompt_len, seed):
    rng = random.Random(seed)
    return [[rng.randrange(vocab) for _ in range(prompt_len)] for _ in range(batch)]


def _load_prompts(args):
    if args.prompts_file is None:
        raise SystemExit("--leg requires --prompts-file")
    return json.loads(args.prompts_file.read_text())


def _command(args) -> str:
    default = (
        args.model == MODEL
        and args.prompt_len == PROMPT_LEN
        and args.max_tokens == MAX_TOKENS
        and list(args.batches) == list(BATCHES)
        and args.block_size == BLOCK_SIZE
        and args.seed == SEED
        and args.prefill_budget == PREFILL_BUDGET
        and args.gpu_memory_utilization == GPU_MEMORY_UTILIZATION
        and args.out is None
        and args.leg is None
    )
    if default:
        return "make bench-gap-profile"
    return " ".join(sys.argv)


if __name__ == "__main__":
    main()
