# Same greedy case on three systems. Claim 1 needs the ratio to vLLM; HF is the third reference.

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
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
WARMUP = 1
REPS = 5
PREFILL_BUDGET = 32
GPU_MEMORY_UTILIZATION = 0.85
VLLM_PY = _ROOT / ".venv-vllm" / "bin" / "python"


def _methodology(args, vllm_mode: str) -> str:
    return (
        "Offline comparison on CUDA bf16, WSL2: this engine through the trace replayer, "
        "Hugging Face generate (sdpa), and vLLM offline LLM.generate. "
        f"One case shape: {args.prompt_len}-token synthetic prompts, {args.max_tokens} new tokens, "
        f"greedy, ignore EOS, seed {args.seed}. Batches {list(args.batches)}. "
        "Every system sees the same token-id prompts. HTTP is not in these numbers. "
        "Engine: open-loop burst at t=0 through EngineCore, graphs on, block size 16, "
        f"prefill budget {args.prefill_budget}. Decode tokens/s is batch / inter-token p50 "
        "(nearest-rank over one replay; reported value is the median of those p50s). "
        "HF: AutoModelForCausalLM.generate, sdpa, compile disabled, EOS disabled. "
        "A stopping criterion synchronizes and stamps each new token; decode tokens/s is "
        "batch / median inter-token gap, pooled over repetitions after one discarded warmup. "
        "vLLM: TokensPrompt with the same ids, SamplingParams temperature 0 and ignore_eos. "
        f"gpu_memory_utilization={args.gpu_memory_utilization}, max_model_len covers the case, "
        "disable_log_stats=False so RequestOutput.metrics is filled. "
        "The published vLLM column is the faster of enforce_eager and CUDA graphs on this card; "
        f"this run published {vllm_mode}. Decode tokens/s uses mean inter-token from each request's "
        "first_token_ts and last_token_ts ((last - first) / (n - 1)), then batch / median of those means. "
        f"{args.reps} timed repetitions after {WARMUP} discarded warmup per system. "
        "Ratio is engine decode tokens/s over the published vLLM decode tokens/s. Clocks are not locked."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline engine / HF / vLLM comparison.")
    parser.add_argument("--leg", choices=("engine", "hf", "vllm"), default=None)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--prompt-len", type=int, default=PROMPT_LEN)
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--batches", type=int, nargs="+", default=list(BATCHES))
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--reps", type=int, default=REPS)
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
    elif args.leg == "hf":
        report = _leg_hf(args)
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
    cfg = ModelConfig.from_json(hf_hub_download(args.model, "config.json", local_files_only=True))
    prompts = {
        str(batch): _prompts(cfg.vocab_size, batch, args.prompt_len, args.seed)
        for batch in args.batches
    }
    before = environment()
    with tempfile.TemporaryDirectory(prefix="compare-") as tmp:
        tmp_path = Path(tmp)
        prompts_path = tmp_path / "prompts.json"
        prompts_path.write_text(json.dumps(prompts) + "\n")
        legs = {}
        for leg, py in (
            ("engine", sys.executable),
            ("hf", sys.executable),
            ("vllm", str(args.vllm_python)),
        ):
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
                "--reps",
                str(args.reps),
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
            subprocess.run(cmd, check=True, cwd=str(_ROOT), env=_child_env())
            legs[leg] = json.loads(out.read_text())

    vllm_mode = legs["vllm"]["published_mode"]
    cases = []
    for batch in args.batches:
        key = str(batch)
        engine = legs["engine"]["cases"][key]
        hf = legs["hf"]["cases"][key]
        vllm = legs["vllm"]["cases"][key]
        published = vllm["modes"][vllm_mode]
        engine_tps = engine["decode_tokens_per_s"]
        vllm_tps = published["decode_tokens_per_s"]
        cases.append({
            "batch": batch,
            "engine": engine,
            "hf": hf,
            "vllm": {
                "published_mode": vllm_mode,
                "published": published,
                "modes": vllm["modes"],
            },
            "ratio_to_vllm": None if vllm_tps <= 0 else engine_tps / vllm_tps,
        })
        print(
            f"b={batch}  "
            f"engine {engine_tps:.1f}  "
            f"hf {hf['decode_tokens_per_s']:.1f}  "
            f"vllm[{vllm_mode}] {vllm_tps:.1f}  "
            f"ratio {cases[-1]['ratio_to_vllm']:.3f}",
            flush=True,
        )

    report = {
        "part": "compare",
        "date": date.today().isoformat(),
        "host": "WSL2",
        "command": _command(args),
        "methodology": _methodology(args, vllm_mode),
        "model": args.model,
        "model_revision": snapshot_revision(args.model),
        "dtype": "bfloat16",
        "device": "cuda",
        "prompt_len": args.prompt_len,
        "max_tokens": args.max_tokens,
        "batches": list(args.batches),
        "block_size": args.block_size,
        "seed": args.seed,
        "reps": args.reps,
        "warmup_discarded": WARMUP,
        "prefill_budget": args.prefill_budget,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "vllm_published_mode": vllm_mode,
        "environment": before,
        "leg_environments": {
            "engine": legs["engine"].get("environment"),
            "hf": legs["hf"].get("environment"),
            "vllm": legs["vllm"].get("environment"),
        },
        "nvidia_smi_after": nvidia_smi(),
        "cases": cases,
    }
    text = json.dumps(report, indent=2) + "\n"
    out = args.out
    if out is None:
        out = _ROOT / "bench" / "results" / f"{report['date']}-compare.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(out, flush=True)


def _child_env() -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_ROOT)
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["TQDM_DISABLE"] = "1"
    return env


def _leg_engine(args) -> dict:
    import torch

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
            runs = []
            for _ in range(WARMUP):
                _engine_once(engine, trace, batch)
            for _ in range(args.reps):
                runs.append(_engine_once(engine, trace, batch))
            cases[str(batch)] = {
                "batch": batch,
                "pages": pages,
                "graphs": True,
                **_rate_column(runs),
            }
            print(
                f"engine b={batch}  {cases[str(batch)]['decode_tokens_per_s']:.1f} tok/s",
                flush=True,
            )
            del engine
            del pool
            torch.cuda.empty_cache()
    return {"leg": "engine", "environment": environment(), "cases": cases}


def _engine_once(engine, trace, batch) -> dict:
    import torch

    from bench.e2e.trace import replay

    summary, _ = replay(engine, trace)
    torch.cuda.synchronize()
    if summary["finished"] != batch or summary["rejected"] or summary["aborted"]:
        raise RuntimeError(f"engine trace did not finish cleanly: {summary}")
    itl = summary["itl_s"]["p50"]
    if not itl or itl <= 0:
        raise RuntimeError(f"engine inter-token p50 was {itl}")
    return {
        "itl_p50_s": itl,
        "itl_p99_s": summary["itl_s"]["p99"],
        "ttft_p50_s": summary["ttft_s"]["p50"],
        "elapsed_s": summary["elapsed_s"],
        "decode_tokens_per_s": batch / itl,
        "e2e_tokens_per_s": summary["tokens"] / summary["elapsed_s"],
    }


def _leg_hf(args) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList

    from bench.env import environment

    if not torch.cuda.is_available():
        raise SystemExit("hf leg needs CUDA")
    prompts = _load_prompts(args)

    class StepClock(StoppingCriteria):
        def __init__(self):
            self.times = []
            self._stop = None

        def __call__(self, input_ids, scores=None, **kwargs):
            torch.cuda.synchronize()
            self.times.append(time.perf_counter())
            n = input_ids.shape[0]
            if self._stop is None or self._stop.shape[0] != n:
                self._stop = torch.zeros(n, dtype=torch.bool, device=input_ids.device)
            return self._stop

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()
    model.generation_config.eos_token_id = None
    model.generation_config.pad_token_id = 0
    model.generation_config.disable_compile = True
    clock = StepClock()
    criteria = StoppingCriteriaList([clock])
    cases = {}
    try:
        with torch.inference_mode():
            for batch in args.batches:
                ids = torch.tensor(prompts[str(batch)], device="cuda", dtype=torch.long)
                runs = []
                for i in range(WARMUP + args.reps):
                    clock.times.clear()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = model.generate(
                        ids,
                        max_new_tokens=args.max_tokens,
                        do_sample=False,
                        eos_token_id=None,
                        pad_token_id=0,
                        use_cache=True,
                        disable_compile=True,
                        stopping_criteria=criteria,
                    )
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - t0
                    if out.shape != (batch, args.prompt_len + args.max_tokens):
                        raise RuntimeError(f"hf generate returned {tuple(out.shape)}")
                    if len(clock.times) != args.max_tokens:
                        raise RuntimeError(f"hf stamped {len(clock.times)} tokens")
                    gaps = [b - a for a, b in zip(clock.times, clock.times[1:])]
                    itl = statistics.median(gaps)
                    row = {
                        "itl_p50_s": itl,
                        "itl_p99_s": sorted(gaps)[max(0, int(0.99 * (len(gaps) - 1)))],
                        "ttft_p50_s": clock.times[0] - t0,
                        "elapsed_s": wall,
                        "decode_tokens_per_s": batch / itl,
                        "e2e_tokens_per_s": batch * args.max_tokens / wall,
                    }
                    if i >= WARMUP:
                        runs.append(row)
                    del out
                cases[str(batch)] = {
                    "batch": batch,
                    "attn_implementation": "sdpa",
                    **_rate_column(runs),
                }
                print(
                    f"hf b={batch}  {cases[str(batch)]['decode_tokens_per_s']:.1f} tok/s",
                    flush=True,
                )
    finally:
        del model
        torch.cuda.empty_cache()
    return {"leg": "hf", "environment": environment(), "cases": cases}


def _leg_vllm(args) -> dict:
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from bench.env import environment

    if not torch.cuda.is_available():
        raise SystemExit("vllm leg needs CUDA")
    prompts = _load_prompts(args)
    max_model_len = args.prompt_len + args.max_tokens
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
    modes = {}
    for eager in (True, False):
        label = "eager" if eager else "graphs"
        print(f"vllm loading mode={label}", flush=True)
        try:
            llm = LLM(
                model=args.model,
                dtype="bfloat16",
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=max_model_len,
                enforce_eager=eager,
                trust_remote_code=False,
                disable_log_stats=False,
            )
        except Exception as exc:
            print(f"vllm mode={label} load failed: {exc}", flush=True)
            modes[label] = {"status": "load_failed", "error": str(exc).splitlines()[0]}
            torch.cuda.empty_cache()
            continue
        cases = {}
        try:
            for batch in args.batches:
                prompt_rows = [
                    TokensPrompt(prompt_token_ids=list(row)) for row in prompts[str(batch)]
                ]
                runs = []
                for i in range(WARMUP + args.reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    outs = llm.generate(prompt_rows, params, use_tqdm=False)
                    torch.cuda.synchronize()
                    wall = time.perf_counter() - t0
                    row = _vllm_row(outs, batch, args.max_tokens, wall)
                    if i >= WARMUP:
                        runs.append(row)
                cases[str(batch)] = {
                    "batch": batch,
                    "enforce_eager": eager,
                    **_rate_column(runs),
                }
                print(
                    f"vllm[{label}] b={batch}  {cases[str(batch)]['decode_tokens_per_s']:.1f} tok/s",
                    flush=True,
                )
            modes[label] = {"status": "ok", "cases": cases}
        finally:
            del llm
            torch.cuda.empty_cache()

    ok = {name: blob for name, blob in modes.items() if blob.get("status") == "ok"}
    if not ok:
        raise SystemExit("vllm leg: both eager and graphs failed to load")
    # Publish the faster batch-1 decode rate; fall back to the only mode that loaded.
    def score(name):
        return ok[name]["cases"][str(args.batches[0])]["decode_tokens_per_s"]

    published = max(ok, key=score)
    cases = {}
    for batch in args.batches:
        key = str(batch)
        cases[key] = {
            "batch": batch,
            "modes": {name: ok[name]["cases"][key] for name in ok},
        }
    return {
        "leg": "vllm",
        "published_mode": published,
        "environment": environment(),
        "modes_status": {name: modes[name].get("status") for name in modes},
        "cases": cases,
    }


def _vllm_row(outs, batch, max_tokens, wall) -> dict:
    itls = []
    ttfts = []
    for out in outs:
        n = len(out.outputs[0].token_ids)
        if n != max_tokens:
            raise RuntimeError(f"vllm returned {n} tokens, expected {max_tokens}")
        metrics = out.metrics
        if metrics is None or metrics.first_token_ts <= 0 or metrics.last_token_ts <= 0:
            raise RuntimeError("vllm request metrics missing first/last token timestamps")
        if n < 2:
            raise RuntimeError("vllm decode ITL needs at least 2 generated tokens")
        itls.append((metrics.last_token_ts - metrics.first_token_ts) / (n - 1))
        # first_token_latency is wall; first_token_ts is monotonic and must not be mixed with arrival_time.
        ttfts.append(metrics.first_token_latency)
    itl = statistics.median(itls)
    return {
        "itl_p50_s": itl,
        "itl_p99_s": sorted(itls)[max(0, int(0.99 * (len(itls) - 1)))],
        "ttft_p50_s": statistics.median(ttfts),
        "elapsed_s": wall,
        "decode_tokens_per_s": batch / itl,
        "e2e_tokens_per_s": batch * max_tokens / wall,
    }


def _rate_column(runs) -> dict:
    rate = statistics.median(run["decode_tokens_per_s"] for run in runs)
    return {
        "itl_p50_s": _spread(run["itl_p50_s"] for run in runs),
        "itl_p99_s": _spread(run["itl_p99_s"] for run in runs),
        "ttft_p50_s": _spread(run["ttft_p50_s"] for run in runs),
        "elapsed_s": _spread(run["elapsed_s"] for run in runs),
        "decode_tokens_per_s": rate,
        "e2e_tokens_per_s": statistics.median(run["e2e_tokens_per_s"] for run in runs),
        "runs": runs,
    }


def _spread(values):
    values = list(values)
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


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
        and args.reps == REPS
        and args.prefill_budget == PREFILL_BUDGET
        and args.gpu_memory_utilization == GPU_MEMORY_UTILIZATION
        and args.out is None
        and args.leg is None
    )
    if default:
        return "make bench-compare"
    return " ".join(sys.argv)


if __name__ == "__main__":
    main()
