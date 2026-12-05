# Typing Time Speculation (`basalt-spec-decode`)

> **Why Wait for Enter on a Local Inference Box?**  
> **[Paper PDF (22 pp)](paper/main.pdf)** · **[Research Article (GitHub Pages)](https://kemerd.github.io/typing-time-speculation/)** · **[Markdown Article](docs/blog.md)** · **[Engine Fork (`basalt-typ-spec`)](https://github.com/Kemerd/basalt-typ-spec)** · **[Cite (`CITATION.cff`)](CITATION.cff)**

Speculation above the token level for a local, single-user inference box: use the
time the user spends typing, and the gaps between an agent's steps, to take work
off the critical path of the next request.

This repository (`https://github.com/Kemerd/typing-time-speculation`) holds the
finished 22-page research paper (`paper/main.pdf`: 15 pp main text & references +
7 pp supplementary appendix, 8 pure-LaTeX vector figures, 23 tables), the
benchmark harness, deterministic workspace fixtures, raw results, the research
log, and the light-mode GitHub Pages research article (`docs/`).

The companion inference-engine implementation (Read-ahead, fast-stop preemption,
fork-isolated checkpoints, proactive `PLACE`, Turn-Phase Lookup, and Prediction++)
is publicly available at **[`Kemerd/basalt-typ-spec`](https://github.com/Kemerd/basalt-typ-spec)**
(forked from [Basalt](https://github.com/jesdga95/basalt), branch `basalt-speculative`).
It is intended for upstream pull request to Basalt and remains publicly available
in the standalone fork regardless of upstream merge status.

---

Clients to use this: https://github.com/Kemerd/typing-time-speculation-clients

---

## How It Works

Humans type at roughly **1.1 tok/s** (52 WPM average across 168,000 volunteers;
dictation ~150 WPM, author 164 WPM / 3.6 tok/s), while a local Blackwell GPU
decodes past **200 tok/s**. Because a single-user local box has an idle GPU,
private local drafts, and modest energy cost, *typing-time speculation* moves
three surviving mechanisms into the pre-Enter window—stacking cleanly above
token-level multi-token-prediction (MTP) draft-and-verify decoding:

1. **Read-ahead (`S1`):** Incrementally prefills completed words of the draft
   into the session slot via a cancellable `/v1/ahead/prefill` endpoint.
2. **Turn-Phase Lookup (`PLACE`):** Proactively stages up to
   `min(floor(2C/3), 128)` experts/layer in VRAM during idle pauses, keyed by
   prior turn-opening routing rather than file path.
3. **Prediction++ (Forked Rehearsal):** Sends the real turn prompt (capped at
   256 tokens, hidden output) in a non-destructive `fork` to warm VRAM experts
   and a read-only, workspace-jailed tool cache—cancelled in tens of
   milliseconds on Enter.

![Wait-for-Enter serving versus typing-time speculation architecture and timeline](docs/assets/fig_architecture.png)

---

## Headline Results

All runs evaluate `Qwen3.8-FN-Uncensored-NVFP4-DQ6_K.basalt` (48 layers × 512 routed
experts = **24,576 MoE experts**, interleaved Gated DeltaNet + attention) with
int8 KV cache, greedy decoding, and token-level MTP speculative decoding enabled
throughout, comparing the Wait-for-Enter baseline (`B0`) against our surviving
stack (**Read-ahead `S1` + Turn-Phase Lookup + fork-isolated Prediction++**):

| Hardware Tier | Median TTFT (ms) | p90 TTFT (ms) | Opening Decode (tok/s) | Opening VRAM Hit | All-Reply Decode (tok/s) | Energy / Turn (J) |
|---|---:|---:|---:|---:|---:|---:|
| **RTX 5090 (32 GB, H1)** (*n*=104) | **412 → 114** (3.6×) | **1,566 → 251** (6.2×) | **165.6 → 288.2** (+74%) | **72% → 92%** | 196.3 → 211.9 | 1,443 → 2,055 |
| **RTX 5060 Ti (16 GB)** (*n*=106) | **675 → 274** (2.5×) | **4,150 → 469** (8.8×) | **70.5 → 94.0** (+33%) | **40% → 69%** | 77.6 → 76.1 | 1,012 → 1,271 |
| **Dual-GPU Peer (H2)** (*n*=110) | **356 → 115** (3.1×) | **2,068 → 274** (7.5×) | **287.3 → 396.9** (+38%) | **90% → 97%** | **343.0 → 347.3** | 1,600 → 2,290 |

- **38.5× faster preemption & fork-safe checkpoints:** Intra-chunk layer polling,
  single-expert-paced scratch restoration beside decode, REEF-style CUDA-stream
  device abort, and event-driven HTTP hang-ups cut 7,167-token engine-pipe wait
  from **3,504 → 91 ms** and server E2E wait from **1,293 → 112 ms**. Non-destructive
  `fork` snapshots eliminate hybrid Gated DeltaNet checkpoint evictions, cutting
  paste rereads from **4 → 0** (worst paste TTFT **2,286 → 341 ms**).

![Cross-hardware headline comparison across RTX 5090, RTX 5060 Ti, and Dual-GPU Peer](docs/assets/fig_glance.png)

---

## Transferable MoE Systems Design Playbook (P1–P5)

Although measured on Basalt and Qwen3.8-Flash-Next, five evidence-grounded
principles (Paper §8.6; [Blog §8](docs/blog.md#8-transferable-moe-systems-design-playbook-p1p5))
transfer directly to `llama.cpp`, `vLLM`, `SGLang`, `KTransformers`, and custom
offloaded MoE runtimes:

1. **P1 — Prefetch for phase transitions, not long prefills.** Long prefills
   activate 72–87% of experts (PCIe-bound), whereas turn openings hit a sharp
   phase shift (**0.46** prior-reply overlap).
2. **P2 — Index by turn phase and work kind, not file path.** Routing tracks
   *what output is written* more than *which file is open*; Turn-Phase Lookup
   holds **87%** across mid-session domain switches where project keys collapse
   to **70%**.
3. **P3 — Budget prefetch to `min(floor(2C/3), K*)` with capacity-aware eviction.**
   Tiny 1/6-VRAM budgets under-cover working sets (false ceiling) and 100%
   evicts useful adaptive slots; on tight GPUs, adapt cold-slot guards so
   prefetch isn't silently stalled while watching post-tool eviction overhead.
4. **P4 — Rehearse the real request in an isolated fork.** Hidden, capped
   (≤256 tok), fork-safe rehearsal matches true opening routing, runs **>3× shorter**
   (59 vs. 194 tokens) and **4.3–5.7× cheaper** in GPU time than list speculation,
   and preserves non-truncatable checkpoints—given tens-of-milliseconds preemption.
5. **P5 — Respect adaptive saturation; scale tier capacity first.** Reactive
   placement already saturates offline indexes on steady-state post-tool decode
   (~85% of tokens, **0.85** full-card coverage); skip mid-decode steering and
   invest first in peer-GPU capacity (**196.3 → 343.0 tok/s**) and peer-aware `PLACE`.

---

## What Didn't Work & Future Work (Beyond RAM and VRAM)

We report dead ends, discarded designs, and hardware limits as plainly as wins.
Pre-registered kill criteria dropped throwaway warm-ups (`S5`) and predicted
context injection (`S4` inside `FULL`); list-based speculation (`S2`/`S3`) missed
its 60% precision bar and burned 2,698 J/turn before being superseded by
Prediction++ (2,055 J/turn); 32/layer prefetch under-covered routing; and offline
evidence ruled out long-prefill pre-placement and mid-decode index steering.
Post-tool replies still carry ~84–86% of turn tokens without typing idle time
(regressing −6% on tight 16 GB VRAM), and adding a peer GPU outweighs all
single-card software over full turns.

![Proactive MoE placement diagnostics: 2/3 VRAM knee and opening-reply coverage ladder](docs/assets/fig_index_sweep.png)

Looking ahead (Paper §9.2), our standalone 16 GB run already hit a host-driver
pinned-memory cliff (57.4–58.0 GiB), pushing ~5 GiB of cold experts onto the OS
page cache. As **ultra-large sparse MoE models (100B–1T+ parameters)** exceed
*both* GPU VRAM and workstation DRAM—spilling cold experts onto NVMe/SSD, CXL,
or networked storage where cold fetches shift from tens of milliseconds into
seconds—multi-second human typing windows make Turn-Phase Lookup and forked
rehearsal a compelling candidate for even greater leverage (motivated future
work, unmeasured here). See the full **Design-Space Triage table (Table 7, §8.5)**
and **Future Work (§9.2)**—including verbatim Prediction++ reuse, peer-aware
`PLACE`, `<46`/layer 16 GB tuning, and tool-time prefetch—in the
[research article](https://kemerd.github.io/typing-time-speculation/)
([Markdown](docs/blog.md)) or [`paper/main.pdf`](paper/main.pdf).

---

## Studied Mechanisms

Token-level speculative decoding (draft and verify) stays on in every run. Every
mechanism studied here sits above it and acts before Enter (alongside fast
cancellation and fork isolation discovered on the way; see `docs/LOG.md`,
2026-12-02 03:55):

| ID | Feature | What it does |
|---|---|---|
| S1 | Ahead prefill | Reads the typed part of the draft into the conversation before enter |
| S2 | Speculator | Runs the model on the unfinished draft to predict files and searches |
| S3 | Read-only tool cache | Runs `read`, `grep`, `glob`, `ls` ahead and keeps a result only if the turn asks for the same call |
| S4 | Predicted context | Puts confidently predicted files in the prompt so their state is already in the slot |
| S5 | Expert warm-up | Reads sampled text in a throwaway conversation to move the expert placement |
| Index / Lookup | Expert index & Turn-Phase Lookup | Records per-phase MoE routing vectors and proactively stages `min(floor(2C/3), 128)` experts/layer in VRAM while idle |
| Prediction++ | Forked reply rehearsal | Rehearses the actual turn prompt in a non-destructive `fork` (≤256 tok), warming VRAM experts and the read-only tool cache |
| Fast-stop & `fork` | Preemption & checkpoint isolation | Cancels in-flight speculation across server, layer, CUDA-queue, and scratch-restore paths in tens of milliseconds without evicting hybrid DeltaNet checkpoints |

## Status

Research code, measured on one machine and one model. Read [`docs/LOG.md`](docs/LOG.md)
for what was tried, in order, with the numbers and the dead ends; [`paper/`](paper/)
is the 22-page write-up (`paper/main.pdf`). Results that did not hold are kept
and reported plainly.

## Repository Layout

| Path | What |
|---|---|
| `harness/specbench/` | The harness: server launcher, client, typing replay, agent loop, speculation features, benchmark runner, report |
| `harness/tests/` | Its unit tests (no GPU) |
| `fixtures/workspaces/` | Seven small projects (C++, Rust, Python ML, planning, prose, a book, general questions) with scripted sessions and checks |
| `configs/hw/` | Complete server configs per hardware profile |
| `configs/matrix/` | Benchmark matrices: which configs, how many repetitions, which sessions |
| `clients/opencode/` | A sidecar and a TUI plugin that connect opencode to ahead prefill |
| `results/` | Raw result files of every run, with the scripts that made the one-off measurements |
| `docs/index.html` | Calm, light-mode scholarly GitHub Pages research article (with `docs/blog.css`, `docs/blog.js`, and 300-DPI figures in `docs/assets/`) |
| `docs/blog.md` | Publication-grade GitHub-Flavored Markdown edition of the research article |
| `docs/LOG.md` | The research log |
| `docs/CONTRACT.md` | File formats, schemas and module interfaces |
| `docs/PLAN.md` | The plan of record and the kill criteria fixed before the runs |
| `paper/` | LaTeX source & compiled 22-page paper (`paper/main.pdf`: 15 pp main + 7 pp appendix); its tables and figures are generated from `results/` |
| `CITATION.cff` | Validated Citation File Format (CFF 1.2.0) metadata for GitHub's "Cite this repository" button and Zenodo DOI archival |
| `scripts/` | Engine build script (Windows, MSVC, CUDA 13.5) and a CPU-use logger |

## Requirements

- Python 3.10 or later for the harness (standard library only).
- For real runs: a built tree of the engine fork ([`Kemerd/basalt-typ-spec`](https://github.com/Kemerd/basalt-typ-spec), branch `basalt-speculative`), a model pack, and the GPU the engine supports. The configs here assume an RTX 5090 as CUDA device 1.
- For the paper: [tectonic](https://tectonic-typesetting.github.io/).

## Try Without a GPU

The engine's server has a mock engine with the same HTTP surface. The harness can
run a whole matrix against it:

```bash
cd harness
python -m unittest discover -s tests
python -m specbench.abbench --matrix ../configs/matrix/smoke.json --engine PATH\TO\ENGINE\TREE --mock
```

`--dry-run` prints the plan and the time it expects to take, and writes nothing.

## Running Real Benchmarks

```bash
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

## What to Measure

Lead with time to first token and time per generated token. Wall time per turn
moves 10 to 15% between identical runs because the model takes different tool
paths, which is the size of most effects here.

## Citing

Use GitHub's **"Cite this repository"** button (powered by [`CITATION.cff`](CITATION.cff))
or the BibTeX entry below. Code and scripts are licensed [MIT](LICENSE); the paper
under `paper/` is licensed [CC-BY-4.0](paper/LICENSE).

```bibtex
@techreport{hinton2026typing,
  author       = {Hinton, III, Donald Everett},
  title        = {Typing Time Speculation: Why Wait for Enter on a Local Inference Box?},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/Kemerd/typing-time-speculation/blob/main/paper/main.pdf},
  note         = {Technical paper and reproducible benchmark harness (code: MIT; paper: CC-BY-4.0). Repository: https://github.com/Kemerd/typing-time-speculation}
}
```
