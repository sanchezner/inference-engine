# AI disclosure

I used AI coding assistants (mainly Cursor) heavily on this project, and most of the code was drafted by an agent. This serves to explain what that means and what it doesn't.

## Why disclose this

For a project of this scale, it felt inappropriate to let readers assume if this was an act of pure heroics or pure AI generation; neither of them are correct. I believe the interesting part of this project is how I came to the decisions I made (paging vs gather, what I measure, when a kernel is worth writing, what to leave to cuBLAS, etc.). It was just exercised with a very (very) fast assistant who typed out the first draft.

## My part

The main reason/goal of this project was understanding inference engines. I set the scope, the order of work, and what "done" meant for each piece of work. I decided what belonged in this engine and what didn't. I read the diffs, ran the checks, rejected designs that didn't make sense, and made every commit myself.

## How the work actually ran

I divided the work into small slices, and for each of them, I brought a target and acceptance criteria, whether that was matching Hugging Face within a tolerance, beating a measured baseline, or just keeping `make check` green. The agent then worked under those constraints to draft the code, I reviewed it, asked for changes when the design was wrong, and then committed.

Correctness is verified by checking every live path against a reference (HF, a PyTorch op, etc.), and the numbers come from commands that can be re-run under `bench/`.

## AI didn't...

- set the project's goals
- invent any claims; those wait on measured acceptance
- push to git or decide that a slice was finished
- replace my ability to walk through the code
