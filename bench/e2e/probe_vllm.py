# Smoke only: claim 1 needs offline LLM.generate on this card before the harness.
import argparse
import time

import torch
from vllm import LLM, SamplingParams


MODEL = "HuggingFaceTB/SmolLM2-1.7B"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    args = parser.parse_args()

    print("loading", args.model, flush=True)
    t0 = time.perf_counter()
    # Eager keeps the 8 GB card under the utilization cap during the smoke.
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        trust_remote_code=False,
    )
    print(f"load_s={time.perf_counter() - t0:.1f}", flush=True)
    print("mem_alloc_gb", round(torch.cuda.memory_allocated() / 1e9, 3), flush=True)
    print("mem_reserved_gb", round(torch.cuda.memory_reserved() / 1e9, 3), flush=True)

    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
    prompts = [
        "The capital of France is",
        "In machine learning, a transformer is",
    ]
    t1 = time.perf_counter()
    outs = llm.generate(prompts, params)
    print(f"generate_s={time.perf_counter() - t1:.2f}", flush=True)
    for out in outs:
        n = len(out.outputs[0].token_ids)
        print(f"n_tokens={n} prompt={out.prompt!r} text={out.outputs[0].text!r}", flush=True)
    print("ok", flush=True)


if __name__ == "__main__":
    main()
