# basalt-spec-decode

Speculation above the token level for a local, single-user inference box: use the
time the user spends typing, and the gaps between an agent's steps, to take work
off the critical path of the next request.

This repository holds the benchmark harness, the fixtures, the raw results, the
research log and the paper. The engine changes live on a branch
(`basalt-speculative`) of the [Basalt](https://github.com/jesdga95/basalt)
inference engine, which this repository drives but does not contain.

Token-level speculative decoding (draft and verify) stays on in every run. What
is studied here sits above it and acts before the request exists:

| ID | Feature | What it does |
|---|---|---|
| S1 | Ahead prefill | Reads the typed part of the draft into the conversation before enter |
| S2 | Speculator | Runs the model on the unfinished draft to predict files and searches |
| S3 | Read-only tool cache | Runs `read`, `grep`, `glob`, `ls` ahead and keeps a result only if the turn asks for the same call |
| S4 | Predicted context | Puts confidently predicted files in the prompt so their state is already in the slot |
| S5 | Expert warm-up | Reads sampled text in a throwaway conversation to move the expert placement |
| Index | Expert index | Records which experts a project's files route to and places them in VRAM while the engine is idle |

and, found on the way, how fast a speculative request can be cancelled once the
user presses enter (`docs/LOG.md`, 2026-12-02 03:55).

## Status

Research code, measured on one machine and one model. Read `docs/LOG.md` for
what was tried, in order, with the numbers and the dead ends; `paper/` is the
write-up. Results that did not hold are kept and said to be so.

## Layout

| Path | What |
|---|---|
| `harness/specbench/` | The harness: server launcher, client, typing replay, agent loop, speculation features, benchmark runner, report |
| `harness/tests/` | Its unit tests (no GPU) |
| `fixtures/workspaces/` | Seven small projects (C++, Rust, Python ML, planning, prose, a book, general questions) with scripted sessions and checks |
| `configs/hw/` | Complete server configs per hardware profile |
| `configs/matrix/` | Benchmark matrices: which configs, how many repetitions, which sessions |
| `clients/opencode/` | A sidecar and a TUI plugin that connect opencode to ahead prefill |
| `results/` | Raw result files of every run, with the scripts that made the one-off measurements |
| `docs/LOG.md` | The research log |
| `docs/CONTRACT.md` | File formats, schemas and module interfaces |
| `docs/PLAN.md` | The plan of record and the kill criteria fixed before the runs |
| `paper/` | LaTeX source; its tables and figures are generated from `results/` |
| `scripts/` | Engine build script (Windows, MSVC, CUDA 13.5) and a CPU-use logger |

## Requirements

- Python 3.10 or later for the harness (standard library only).
- For real runs: a built tree of the engine branch, a model pack, and the GPU the
  engine supports. The configs here assume an RTX 5090 as CUDA device 1.
- For the paper: [tectonic](https://tectonic-typesetting.github.io/).

## Try it without a GPU

The engine's server has a mock engine with the same HTTP surface. The harness can
run a whole matrix against it:

```
cd harness
python -m unittest discover -s tests
python -m specbench.abbench --matrix ../configs/matrix/smoke.json --engine PATH\TO\ENGINE\TREE --mock
```

`--dry-run` prints the plan and the time it expects to take, and writes nothing.

## A real run

```
scripts\build-engine.bat PATH\TO\ENGINE\TREE
cd harness
python -m specbench.abbench --matrix ../configs/matrix/faststop-h1.json --engine PATH\TO\ENGINE\TREE
python -m specbench.report ../results/RUN_ID --paper ../paper
tectonic ../paper/main.tex
```

Edit `configs/hw/H1.json` first: the model path and the GPU index are this
machine's. A run starts one cold server per cell, replays each session's typing
in real time, and writes one directory under `results/` with every request, the
server and engine logs, power samples and a manifest of commits and settings.

Rules the numbers depend on:

- One run at a time, and nothing else on the machine: the experts that are not in
  VRAM are computed on the CPU, so a test suite running beside a benchmark costs
  decode speed. `scripts/cpu-watch.ps1` logs what else used the CPU.
- If the card also drives a desktop, watch its idle draw and the memory other
  processes hold; a woken desktop cost about 7% decode speed in one run here.
- Speculative work is read-only, stays inside the workspace root, skips a deny
  list of secret-looking files and has size caps. Web access is off unless a
  config turns it on.

## What to measure

Lead with time to first token and time per generated token. Wall time per turn
moves 10 to 15% between identical runs because the model takes different tool
paths, which is the size of most effects here.

## Citing

See `paper/`. Until it is published, cite the repository and the commit.
