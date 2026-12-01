# basalt-spec-decode: plan of record

Speculation above the token level for a local, single-user inference box: use the
idle GPU time while the user is still typing (and between agent steps) to remove
work from the critical path. Token-level speculation (the MTP drafter, `--spec`)
stays on throughout; this project stacks on top of it.

Sources: `L:\models\BASALT_TYPEAHEAD_PLAN.md` (feature list, kill criteria) and
`L:\models\BASALT_AHEAD_TRANSCRIPT.md` (design conversation). Where this file and
those disagree, this file wins, because it reflects what the code actually does
(see `docs/findings/00-engine-facts.md`).

## Layout

| Path | What |
|---|---|
| `L:\models\basalt-speculative` | Engine worktree, branch `basalt-speculative`, cut from `upstream/main` c4556f21. Follows the engine's CONTRIBUTING.md in full. |
| `L:\models\basalt-spec-decode` | This repo: harness, fixtures, configs, raw results, LaTeX paper. Never merged into the engine. |
| `L:\models\Qwen3.8-FN-Uncensored-NVFP4-DQ6_K.basalt` | The model pack every run uses. |

Nothing is pushed to any remote without the owner's say-so.

## What changed after reading the engine

1. Adaptive expert placement and a saved learned profile already exist for
   Flash-Next. We do not rebuild them. The open question is only whether
   speculative reads can warm them before the turn starts.
2. Rollback mostly exists. Slots resume from the deepest checkpoint that is an
   exact token prefix, and every turn end already has one. An edited draft
   therefore costs a re-read of the user message, which is the baseline cost.
3. Chunked and one-shot prefill are not bit-identical (greedy near-ties), and a
   resume from a checkpoint is already in that class. The correctness gate for
   the prefill feature is the paired quality suite, plus a reported
   token-identity rate, not strict greedy identity.
4. There is no prefill-only request and no priority scheduling. That is the one
   engine primitive this project adds.

## Features

| ID | Name | Where | What it does |
|---|---|---|---|
| S0 | Instrumentation | harness (+ existing engine counters) | TTFT, per-token timestamps, tier hit split, power, waste |
| S1 | Ahead prefill | engine + serve | Reads the typed part of the draft into the slot before enter |
| S2 | Speculator | harness (client side) | Main model, told the draft is unfinished, returns intent, files, searches, each with a confidence |
| S3 | Read-only tool cache | harness | `read`/`grep`/`glob`/`ls` (and opt-in search) run ahead; kept only if the real turn asks for the same call |
| S4 | Predicted context | harness + S1 | Confident files go in a fixed block before the user message so their KV is already in the slot |
| S5 | Expert warm-up | harness (+ existing adaptive tiers) | Low-confidence guesses and repo samples are read in a throwaway conversation; KV dropped, placement kept |

Scope rules for speculative work: read-only tools only, workspace root only
(symlinks resolved), deny list for secrets, size caps, web off unless enabled.

## Hardware and decode settings

- H1: RTX 5090 alone (CUDA device 1). All work is proven here first.
- H2: RTX 5090 + RTX 5060 Ti peer (`gpu "1,0"`, `gpu-mode peer`). Run after H1,
  on the configs that survived.
- MTP drafting on in every run. `kv int8`. Greedy decoding, fixed seed.
- Every number records the GPU power limit, driver, engine commit, full config.

## Order of work

1. Setup: stop background backup, build upstream engine, materialise fixtures.
2. Phase 0 measurements with no engine change: load time, prefill curve
   (8..2048 tokens on a 20K slot), TTFT baselines, tier hit rates, and whether a
   throwaway read moves the next turn's hit rate.
3. S1 in the engine and server, with tests and the quality gate.
4. S2, S3, S4, S5 in the harness.
5. Benchmark matrix on H1, then the reduced set on H2.
6. Analysis, figures, paper update. Negative results are reported as plainly as
   positive ones.

## Benchmark rules

- One run at a time. A lock file guards the GPU; a preflight refuses to start if
  another compute process is on either card.
- Each config starts from a cold engine. Configs are interleaved per repetition
  in a balanced order so drift and temperature cancel.
- The harness is given a wall-clock budget. If the matrix does not fit, it drops
  repetitions first, then extended sessions, and logs exactly what it dropped.
- Typing is replayed in real time. Speculative work only gets the time a real
  user would have given it.

## Kill criteria (from the typeahead plan, adjusted)

| Feature | Keep only if |
|---|---|
| S1 | Median TTFT improves at least 30% on paste-then-instruct or first-turn workloads, and no workload regresses TTFT by more than 5 ms, the instant-enter case included |
| S2+S3 | Speculator file recall at least 50% at precision at least 60%, and agent wall time improves over the stack without them |
| S4 | Agent wall time improves at least 10% with no task-outcome regression and context growth inside the budget |
| S5 | Decode miss rate or p5 rolling tok/s on the following turn improves measurably over no warm-up |

## Paper

`paper/` holds the LaTeX source. It is updated at the end of every phase from the
raw result files; figures and tables are generated, never typed in by hand.
