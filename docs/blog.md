# Typing Time Speculation: Why Wait for Enter on a Local Inference Box?

**Donald Everett Hinton III** · December 2026  
> **[Read Full Paper (PDF, 22 pp)](../paper/main.pdf)** · [Research Article (GitHub Pages)](https://kemerd.github.io/typing-time-speculation/) · [Engine Fork (`basalt-typ-spec`)](https://github.com/Kemerd/basalt-typ-spec) · [Citation (`CITATION.cff`)](../CITATION.cff) · [Research Log](LOG.md)

> **TL;DR — People type at ~1.1 tok/s. Local GPUs decode past 200 tok/s.**  
> Moving prompt read-ahead (`S1`), proactive **Turn-Phase Lookup** MoE expert placement, and fork-isolated reply rehearsal (**Prediction++**) into human typing time cuts median TTFT on a 32 GB RTX 5090 from **412 to 114 ms** (**3.6× faster**; p90 **1,566 → 251 ms**) and lifts turn-opening decode from **165.6 to 288.2 tok/s (+74%)** at **92% VRAM hits** (vs. 72% baseline)—while exposing hard limits where software stops and hardware capacity dominates.

---

## Headline Results at a Glance

| Hardware Tier | Configuration | Median TTFT (ms) | p90 TTFT (ms) | Opening Decode (tok/s) | Opening VRAM Hit | Post-Tool Decode (tok/s) | All-Reply Decode (tok/s) | Turn Wall (s) | Energy / Turn (J) | Checks Passed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RTX 5090 (32 GB, H1)** (*n*=104) | Baseline (`B0`) | 412 | 1,566 | 165.6 | 72% | 202.7 | 196.3 | 5.05 | 1,443 | 175/180 |
| **RTX 5090 (32 GB, H1)** (*n*=104) | **Read-ahead + Lookup + Prediction++** | **114** | **251** | **288.2** | **92%** | 203.8 | **211.9** | **4.43** | 2,055 | 173/180 |
| **RTX 5060 Ti (16 GB)** (*n*=106) | Baseline (`B0`) | 675 | 4,150 | 70.5 | 40% | **79.0** | **77.6** | 11.97 | 1,012 | 184/190 |
| **RTX 5060 Ti (16 GB)** (*n*=106) | **Read-ahead + Lookup + Prediction++** | **274** | **469** | **94.0** | **69%** | 74.0 | 76.1 | **10.90** | 1,271 | 185/190 |
| **Dual-GPU Peer (H2)** (*n*=110) | Baseline (`B0`) | 356 | 2,068 | 287.3 | 90% | **353.8** | 343.0 | 4.03 | 1,600 | 181/188 |
| **Dual-GPU Peer (H2)** (*n*=110) | **Read-ahead + Lookup + Prediction++** | **115** | **274** | **396.9** | **97%** | 341.0 | **347.3** | **3.39** | 2,290 | 183/188 |

*All runs serve `Qwen3.8-FN-Uncensored-NVFP4-DQ6_K.basalt` (48 MoE layers × 512 routed experts = **24,576 experts**, interleaving Gated DeltaNet [[7]](#ref-7) with attention [[8]](#ref-8)) on Basalt [[5]](#ref-5),[[6]](#ref-6), int8 KV cache, greedy decoding, and token-level MTP draft-and-verify speculative decoding [[3]](#ref-3),[[4]](#ref-4) **always on**.*

![Wait-for-Enter versus typing-time speculation architecture and timeline](assets/fig_architecture.png)
*Figure 1. Wait-for-Enter serving (`B0`) versus typing-time speculation (`Read-ahead + Turn-Phase Lookup + Prediction++`) on a single-user local MoE box.*

![Cross-hardware headline comparison across RTX 5090, RTX 5060 Ti, and Dual-GPU Peer](assets/fig_glance.png)
*Figure 2. Before versus after across 32 GB RTX 5090 (`H1`), 16 GB RTX 5060 Ti, and Dual-GPU Peer (`H2`). Left: median TTFT. Center: turn-opening decode. Right: all-reply throughput, exposing the post-tool boundary and peer-GPU capacity dominance.*

---

## 1. Why Wait for Enter on a Local Box?

Across 168,000 volunteers, average human typing speed is 52 WPM [[1]](#ref-1)—roughly **1.1 tok/s** at four tokens per three English words. Dictation reaches ~150 WPM [[2]](#ref-2) (>3 tok/s); top typists hit 120 WPM, and the author was timed at 164 WPM (3.6 tok/s). Meanwhile, our local Blackwell box decodes at **~203 tok/s** and prefills faster still.

Local serving stacks still sit idle until Enter because they inherit **cloud multi-tenant economics**: in hosted APIs, GPUs are already busy, wrong guesses displace paying users, and streaming unsent drafts leaks private keystrokes. On a local single-user workstation, all three invert:

1. **The GPU is idle** during typing and paste pauses.
2. **Drafts never leave the machine.**
3. **Wrong guesses cost only electricity**—our final stack uses **2,055 J/turn** vs. **1,443 J/turn** baseline (>1,000 turns per kWh).

**Typing-time speculation** operates *above the token level* on the input prefix, MoE VRAM placement, and read-only tool cache before Enter, stacking cleanly on top of token-level multi-token-prediction (MTP) draft-and-verify decoding.

---

## 2. Pre-Registered Triage: Killing Bad Ideas on Raw Logs

Before running the initial `H1` feature matrix (RTX 5090, 14 sessions × 2 reps, *n*=56 turns/config, pre-fast-stop engine), we locked binary kill criteria for five candidate features (`S1`–`S5`). A feature survives only if every pre-registered clause passes against its matched server profile (enabling the 8,192 MiB dual-session conversation cache alone regressed baseline TTFT from 409.5 to 627.1 ms, +78.7 ms paired, so `S5` and `FULL` are judged against `B0C`).

![Initial H1 plan matrix showing TTFT whiskers, turn wall time, and first-request decode](assets/fig_plan.png)
*Figure 3. Initial `H1` plan matrix (pre-fast-stop, n=56). `S1` collapses TTFT; `S123` reaches the lowest median TTFT (125.9 ms) and lifts first-request decode via VRAM warming yet exposes a 1,474.5 ms p95 stop tail; `S5` and `FULL` regress latency.*

| Feature | Pre-Registered Gate | Measured on `H1` (*n*=56) | Verdict |
|---|---|---|---|
| **S1** Read-ahead | ≥30% TTFT gain (paste or turn-1); worst variant ≤+5 ms vs. `B0` | Paste **91.0%**, turn-1 **58.9%**; worst **−15.4 ms**; 94 ms (10.5%) wasted GPU | **Keep** |
| **S2+S3** Speculator + tool cache (`S123`) | File recall ≥50% at precision ≥60%; wall time below `S1` | Recall 58.5%, precision **48.7%** (<60%); wall −150 ms; unexpected **+57.9 tok/s** 1st-req decode (73.6% → 86.9% VRAM hit) | **Drop on precision → Pursue mechanism** |
| **S5** Throwaway warm-up | Turn-1 miss rate or p5 rolling decode CI clear of 0 vs. `B0C` | Miss +0.3 [+0.0, +1.1] pp; p5 −2.9 [−12.9, +4.1] tok/s; 3,274 ms waste/turn | **Drop** |
| **S4+S5** Predicted context (`FULL`) | Wall gain ≥10% over `S123`; zero check regression; block ≤6,000 tok | Wall −5.1%; pass rate −3.6 pp (`pyml` drops to 75.0%); 13,652-tok block; 3,434 J/turn | **Drop** |

The triage delivered two clear directions: ship `S1`, kill `S4` and `S5`, and isolate the two discoveries hidden inside `S123`—a **1,474.5 ms p95 cancellation tail** and an unexpected **+57.9 tok/s MoE VRAM-warming speedup**.

---

## 3. Making Preemption Take Milliseconds & Fork-Safe Checkpoints

On a single-slot inference engine, any speculative work still running when Enter arrives lands straight on the critical path. Dissecting `S123`'s 1,474.5 ms p95 tail (11/56 turns >500 ms) exposed **three nested barriers** hiding behind one another—cleared by four transferable fixes:

1. **Intra-chunk layer preemption (Build B):** Poll `STOP` before every layer instead of between multi-thousand-token chunks, cutting 7,167-token engine-pipe total wait from **3,504 → 202 ms**.
2. **Single-expert-paced scratch restoration beside decode (Builds C→D):** Batched prefill borrows trailing VRAM expert slots as scratch. Simply deferring PCIe restore (Build C) cuts stop-ack to 48 ms but shifts copy-back straight onto next TTFT (166 ms; 214 ms total). Bulk-queueing restores ran *slower* by blocking decode uploads on the H2D copy queue. Restoring borrowed experts **one at a time beside decode** (Build D) removes head-of-line blocking (**110 ms** total wait).
3. **REEF-style async device-queue eviction (Build E):** Adopting REEF's queue-draining pattern [[9]](#ref-9), a dedicated CUDA stream flips a device-memory abort flag that already-queued MoE expert kernels check on their first instruction, cutting engine-pipe wait **38.5×** down to **91 ms** (28 ms stop-ack + 64 ms next TTFT; 285 → 44 ms at 226 tokens).
4. **Event-driven HTTP hang-ups:** Removing 500 ms server polling eliminates the hidden polling floor—dropping 4,000-token end-to-end wait from **1,293 ms** (stuck at **606 ms** with engine fixes alone!) down to **112 ms** (**11.5× faster**).

![Preemption microbenchmarks across engine Builds A through E and server E2E polling removal](assets/fig_cancel.png)
*Figure 4. Preemption microbenchmarks. (a) Engine-pipe total wait drops 38.5× across Builds A→E (3,504 → 91 ms). (b) Server E2E wait at 4,000 extra tokens drops 1,293 → 112 ms only after eliminating 500 ms server polling.*

In whole-session replays (14 sessions × 3 reps, *n*=84 turns/config), fast-stop cut `S1` median TTFT from **518 → 215 ms** (p90 **2,382 → 346 ms**, **0/84 slow turns >500 ms** vs. 43/84 baseline, faster on 80/84 turns) and `S123` to **122 ms** (p90 **914 → 271 ms**, slow turns **11/56 → 1/84**, paste-then-instruct **2,355 → 126 ms**).

### Solving Non-Truncatable Recurrent State with `fork`

One lone **2,286 ms** paste outlier survived under `S123`—not from cancellation, but from **hybrid Gated DeltaNet [[7]](#ref-7) + attention checkpoint eviction**. Unlike KV caches, recurrent DeltaNet state cannot be truncated to an earlier token and restores only from saved checkpoints. Once a conversation held ≥4 prior requests, a speculative "rider" evicted Read-ahead's draft-end checkpoint, forcing the real request to re-prefill the entire paste from history end.

Adding a non-destructive **`fork`** primitive—snapshotting live recurrent + KV state at entry without consuming a checkpoint slot and remounting it on completion or stop—cut paste rereads from **4 → 0**, slow turns from **1 → 0**, and worst paste TTFT from **2,286 → 341 ms** (median **116 ms**, p90 **237 ms**, **118/118 checks passed**).

---

## 4. Three Empirical Laws of Offloaded MoE Locality

Replacing throwaway warm-up (`S5`) with three lightweight engine primitives—per-request prefill/decode routing count vectors, throwaway routing reads, and an interruptible `PLACE` command—uncovered three laws on RTX 5090 (192 VRAM expert slots/layer out of 512; 24,576 total):

- **Law 1 — Long prefills are wider than VRAM:** Reading a 1.3k–3.3k-token file activates **17,769–21,426 of 24,576 experts (72–87%)**. Pre-placing 64 experts/layer cuts read time only **0.7%–14.9%** because PCIe streaming dominates.
- **Law 2 — Placement size has a sharp 2/3 VRAM knee:** Our first decode test placed 32/layer (1/6 VRAM) and returned a misleadingly tiny oracle ceiling (+7.5% code, +2.8% prose; top-32 covers only 0.510 code / 0.448 prose). Sweeping to **128/layer (2/3 VRAM)** lifts code new tasks from **182 → 226 tok/s** (+44) and second edits from **169 → 197 tok/s** (+28), whereas filling 100% (**192/layer**) *regresses* code (220, 179 tok/s) and prose edits (136 vs. 153 tok/s) by evicting useful adaptive slots.
- **Law 3 — Turn phase and work kind beat file identity:** Causal offline top-128 replay across 28 sessions reveals a massive **turn-boundary cliff**: the prior reply covers only **0.46** of the next opening reply! Coverage climbs from list speculator (**0.72**), per-file (**0.74**), and project (**0.77**) to prior *turn-opening* replies (**0.81**, +4 pts over project without even reading the draft) and full combined lookup (**0.82** vs. **0.97** oracle). Meanwhile, draft-read routing cosine similarity classifies **28/28** synthetic request-kind rewordings at zero extra cost, and post-tool replies saturate at **0.85** full-card project coverage—ruling out mid-decode index steering.

![Proactive MoE placement diagnostics: 2/3 VRAM knee and opening-reply coverage ladder](assets/fig_index_sweep.png)
*Figure 5. Proactive MoE diagnostics on `H1` (192 slots/layer). (a) Oracle decode peaks at 128/layer (2/3 VRAM) while 32/layer under-covers and 192/layer evicts adaptive slots. (b) Causal offline opening-reply coverage exposes the 0.46 turn-boundary shift and turn-phase advantage (0.81–0.82).*

---

## 5. Turn-Phase Lookup & Prediction++ (Forked Rehearsal)

Offline replay explained why list-based speculation scored just **0.72**: prompting a model to output a list of filenames routes through different experts than writing a real opening sentence plus tool call. We built both missing mechanisms:

- **Turn-Phase Lookup (`Lookup`):** Fires on session open, after each draft read, and after each prediction, staging `min(floor(2C/3), 128)` experts/layer from an equal-weight blend of (1) this project's prior opening replies, (2) all projects' prior opening replies, (3) cross-project openings weighted by draft-read cosine similarity, and (4) the latest prediction routing, plus a small project weight.
- **Prediction++ (forked reply rehearsal):** Sends the *real* prompt (conversation, system prompt, tools, and draft) as a fork-isolated side request capped at 256 tokens, immediately cancelled on Enter, with hidden output.

![RTX 5090 seven-configuration ladder showing TTFT and opening decode speed](assets/fig_one.png)
*Figure 6. Single 32 GB GPU (`H1`, n=104 turns): median TTFT drops 412 → 114 ms (107 ms with list prediction) while Lookup + Prediction++ lifts opening decode 165.6 → 288.2 tok/s (+74%, 92% VRAM hit).*

### Why Prediction++ Beats List Speculation on Both Speed and Energy

Real opening replies are brief—a sentence plus one tool call—averaging **59 tokens (0.6 s GPU/turn)** vs. **194 tokens (3.4 s GPU/turn)** for list speculation. Rehearsals therefore finish before Enter more often (**88 vs. 75 of 104 turns**), hit **298.9 tok/s (93% VRAM hit)** when finished, and cut energy from **2,698 J to 2,055 J/turn** (baseline **1,443 J**). And the causal mechanism is crystal clear: rehearsals matched real tool calls on only **18 of 88 turns** (56 cache hits across 382 lookups), proving the gain is **MoE VRAM placement**, not tool caching.

### Cross-Domain Switch Survival (`mixed` Workspace)

On a mixed workspace combining a C++ library with a six-chapter handbook and release notes (8 sessions, 6 switching file kind on Turn 2; 28 turns/config), a single project index boosts Turn 1 (**83%** vs. **70%** unindexed) but **collapses to 70%** after switching file kind. Per-file holds **81%**, while **Turn-Phase Lookup holds 87% across switches** (Turn 1: **88%** / 250.9 tok/s, Turn 2 switch: **87%** / 222.5 tok/s; **88%** / 243.8 tok/s on handbook and **87%** / 231.0 tok/s on code).

![Mixed C++ and handbook workspace Turn 1 vs Turn 2 switch VRAM hit rates](assets/fig_mixed.png)
*Figure 7. Mixed C++ + handbook workspace on `H1`: project indexing collapses after switching file kind (83% → 70%), whereas Turn-Phase Lookup holds steady (88% → 87%).*

---

## 6. Hardware Scaling: The 16 GB Eviction Cliff & Dual-GPU Dominance

Testing the exact stack across smaller and dual-GPU hardware exposed both a capacity cliff and an overarching architectural truth:

1. **Standalone 16 GB RTX 5060 Ti (~69 experts/layer, 46 placed; *n*=106):**
   - **Driver pinned-RAM cliff:** Host driver caps page-locked RAM at 57.4–58.0 GiB, forcing runs to pin 50 GiB and stream ~5 GiB via OS page cache.
   - **Eviction-guard no-op:** Single replies touch multiples of 69 experts/layer, keeping every slot hot so the default cold-slot guard moved only **146 of 2,208** wanted experts at 46/layer. Lifting the guard when *C* < 128 restores movement to **1,372 of 2,208** (and **2,227 of 3,312** at 69/layer).
   - **Real trade-off:** Lookup + Prediction++ cuts median TTFT **675 → 274 ms** (p90 **4,150 → 469 ms**, **8.8× faster**) and lifts opening decode **+33%** (**70.5 → 94.0 tok/s**, 40% → 69% hit), while unconstrained typing-time eviction slightly taxes longer post-tool replies (**79.0 → 74.0 tok/s**, −6%; length-controlled 78.3 → 73.9 tok/s).

![Standalone 16 GB RTX 5060 Ti opening vs post-tool decode and eviction-guard trap](assets/fig_small.png)
*Figure 8. Standalone 16 GB RTX 5060 Ti (~69 slots/layer). (a) Lookup + Prediction++ lifts opening decode +33% while taxing post-tool replies −6%. (b) Lifting the cold-slot guard unblocks expert movement on tight VRAM.*

2. **Dual-GPU Peer Tier `H2` (RTX 5090 + RTX 5060 Ti; *n*=110):**
   - **Capacity beats cleverness:** Holding overflow experts on the peer GPU instead of host CPU lifts unassisted baseline every-reply decode from **196.3 → 343.0 tok/s**, surpassing every single-card software configuration.
   - **Speculation stacks cleanly on top:** Lookup + Prediction++ still drops TTFT **356 → 115 ms** (p90 **2,068 → 274 ms**) and pushes opening decode **287.3 → 396.9 tok/s** (**423.4 tok/s** and **97%** primary VRAM hit when rehearsal completes).

---

## 7. Design-Space Triage: Negative Results, Discarded Designs & Non-Goals

To save future MoE runtime builders from repeating dead ends, Section 8.5 of the paper consolidates every mechanism across three buckets (alongside symmetrically excluded unparseable tool-call turns: 4, 3, and 1 turns across 32 GB, 16 GB, and Dual-GPU runs):

| Mechanism / Design Choice | Disposition | Paper Sec. | Empirical Basis or Scope Boundary |
|---|---|---|---|
| **Bucket A: Tested and Discarded (or Superseded)** | | | |
| Throwaway expert warm-up (`S5`) | **Discarded** | §5 | Failed kill criterion vs. `B0C` (miss +0.3 [+0.0, +1.1] pp; p5 roll32 −2.9 [−12.9, +4.1] tok/s); parked 50.0% of turns and wasted 3,274 ms/turn. |
| Predicted context block (`S4`, `FULL`) | **Discarded** | §5 | Failed kill criterion vs. `S123` (cross-profile): −5.1% wall gain, −3.6 pp mean check pass, 13,652-tok block (>6,000 cap), 7,098 ms waste. |
| List-based speculator (`S2`/`S3`, `S123`) | **Superseded** | §5, §8 | Missed 60% precision bar (48.7% at 58.5% recall); routing mismatched openings (0.72 coverage); burned 3.4 s GPU and 2,698 J/turn vs. 0.6 s and 2,055 J for Prediction++. |
| 32/layer (1/6 VRAM) prefetch | **Discarded** | §7 | Covered only 51.0% (code) / 44.8% (prose) of self-routing; masked true 128/layer code ceiling (182 → 226, 169 → 197 tok/s; 192/layer regressed via adaptive eviction). |
| Per-file expert index | **Superseded** | §7, §8 | Routing tracks task/phase rather than file path: trailing microbenchmark gain (+9/+14 vs. +22/+29 tok/s for work kind) and lower offline coverage (0.74 vs. 0.81 opening blend). |
| Per-project expert index | **Superseded** | §7, §8 | Helped Turn 1 (83% VRAM hit) but collapsed after cross-domain file-kind switches in `mixed` (70% vs. 87% for Turn-Phase Lookup). |
| **Bucket B: Ruled Out by Evidence (Not Built)** | | | |
| Long-prefill expert pre-placement | **Not built** | §7 | Reads of 1.3–3.3k tokens activate 17,769–21,426 of 24,576 experts (72–87%), exceeding VRAM and capping median read gain at −0.7% to −14.9% (PCIe-bound). |
| Mid-decode / post-tool index steering | **Not built** | §7.3 | Offline trace replay showed full-card project entry matches reactive adaptive placement on post-tool replies (0.85; 0.73 at 128/layer vs. 0.92 oracle). |
| **Bucket C: Deliberate Non-Goals & Future Work** | | | |
| Smaller (<46/layer) 16 GB budget | **Non-goal** | §8, §9.2 | Stopped unmeasured after 46/layer boosted opening decode (70.5 → 94.0 tok/s) while taxing length-matched post-tool replies (78.3 → 73.9 tok/s). |
| Verbatim rehearsed-reply serving | **Future work** | §8, §9.2 | Prediction++ hides its draft output and warms VRAM/tools only; serving exact-match drafts verbatim could shorten opening replies further. |
| Peer-GPU-aware `PLACE` | **Future work** | §8, §9.2 | Current `PLACE` ignores peer-GPU residency (`H2`); filtering peer-resident experts would dedicate primary VRAM to RAM/CPU misses. |
| Post-tool / tool-time prefetch | **Future work** | §8, §9.2 | Post-tool replies carry ~84–86% of turn tokens (opening = 14–16%) with no typing window; overlapping prefetch with slow tool calls remains open. |
| Multi-user priority scheduling | **Non-goal** | §3, §9 | Assumes a single-user, single-slot local box; shared multi-tenant servers require admission and priority control before spending idle cycles speculatively. |
| Storage-tiered MoEs (>RAM+VRAM) | **Future work** | §9.2 | Ultra-large (100B–1T+) MoEs spilling to NVMe/SSD, CXL, or networked storage face multi-second cold fetches, elevating typing-time prefetch leverage (unmeasured). |

---

## 8. Transferable MoE Systems Design Playbook (P1–P5)

Although measured on Basalt and Qwen3.8-Flash-Next, these five principles (Section 8.6) stem from sparse routing and memory-tier physics shared across **`llama.cpp`**, **`vLLM`**, **`SGLang`**, **`KTransformers`**, and custom offloaded MoE runtimes:

1. **P1 — Prefetch for phase transitions, not long prefills.**  
   Long prefills activate 72–87% of experts (PCIe-bound), whereas turn-opening decodes hit a sharp phase shift (**0.46** prior-reply overlap). Focus idle placement on phase boundaries.
2. **P2 — Index by turn phase and work kind, not file path.**  
   Routing tracks *what output is written* more than *which file is open*; Turn-Phase Lookup survives domain switches (**87%**) where project keys fail (**70%**).
3. **P3 — Budget prefetch to `min(floor(2C/3), K*)` with capacity-aware eviction.**  
   Tiny budgets (1/6 VRAM) under-cover working sets; 100% evicts adaptive slots. On tight GPUs where single decodes churn every slot, cold-slot guards silently stall prefetch while unconstrained eviction can tax long post-tool replies.
4. **P4 — Rehearse the real request in an isolated fork.**  
   A hidden, capped (≤256 tok), fork-safe rehearsal matches true expert routing, runs **>3× shorter** (59 vs. 194 tokens) and **4.3–5.7× cheaper** in GPU time (0.6–0.8 s vs. 3.4 s) than list speculation, warms VRAM and tools jointly, and preserves non-truncatable checkpoints—*given* tens-of-milliseconds preemption across server, layer, device-queue, and scratch-restore paths.
5. **P5 — Respect adaptive saturation; scale tier capacity first.**  
   Reactive placement already matches offline indexes on steady-state post-tool decode (~85% of tokens, **0.85** full-card coverage). Skip mid-decode index steering and invest first in peer-GPU capacity (**196.3 → 343.0 tok/s**) and peer-aware `PLACE`.

---

## 9. Limitations & Future Work

### 9.1 Limitations

We report limits and unresolved anomalies alongside wins:

- **Post-tool ceiling:** Turn-opening replies account for only **14–16%** of turn tokens; post-tool replies have no preceding typing window and gain nothing from typing-time work (dipping −6% on 16 GB).
- **Scope:** One workstation, one model pack (`Qwen3.8-Flash-Next`), seeded real-time typing traces, deterministic two-turn workspaces, greedy decoding (where repetitions follow nearly identical trajectories), and single-user single-slot serving. `S4` ran only inside `FULL` alongside `S5`. Tuning a smaller (<46/layer) 16 GB placement budget was left unmeasured.
- **Four disclosed unexplained anomalies:** (1) pre/post-fork baseline speed shift, (2) `Lookup + Prediction` repetition split (286.0 vs. 239.5 tok/s at identical hit rate), (3) Prediction++'s elevated p90 TTFT tail (251/272 vs. 174/222 ms), and (4) overall TTFT overhead on `mixed` (235–247 vs. 201 ms, driven by Turn 2).

### 9.2 Future Work: Scaling Beyond VRAM and Host RAM

- **Ultra-large MoE models (100B–1T+ parameters) beyond VRAM and host RAM:** Our measurements cover a 24,576-expert sparse MoE spilled across GPU VRAM and pinned host DRAM over PCIe, where staging a working set takes hundreds of milliseconds—yet the 16 GB run already hit a driver pinned-memory cliff (57.4–58.0 GiB), forcing ~5 GiB of cold experts onto the OS page cache. As frontier sparse MoEs scale into the hundreds of billions to 1T+ parameters, weights exceed *both* GPU VRAM and workstation DRAM, spilling cold experts onto **NVMe/SSD arrays, CXL memory expanders, or networked storage tiers** where cold fetches stretch from tens of milliseconds into **seconds**. Because human typing opens multi-second idle windows before Enter, combining Turn-Phase Lookup with fork-isolated rehearsal to pull active experts up the storage hierarchy before submission is a compelling candidate for even greater leverage—strictly motivated future work (unmeasured here) requiring storage-aware eviction policies, cancellable I/O queues, and multi-tier placement budgets.
- **Verbatim Prediction++ reuse, peer-aware `PLACE`, and tight-VRAM tuning:** Verifying and serving unchanged rehearsed opening tokens directly; filtering peer-resident experts in `PLACE` on multi-GPU boxes (`H2`); and sweeping `<46`/layer budgets or post-opening restoration on 16 GB cards to eliminate the post-tool eviction tax.
- **Tool-execution overlap and broader validation:** Testing whether slow agent tool calls provide non-typing idle windows for post-tool expert prefetch across the ~84–86% post-tool token share, and validating across diverse MoE architectures, multi-turn sessions, real developer keystrokes, and multi-user priority-scheduled servers.

---

## 10. Related Work

Typing-time speculation sits orthogonally above token-level draft-and-verify speculative decoding [[3]](#ref-3),[[4]](#ref-4) and generalizes modular prompt caching [[10]](#ref-10) from stored historical text to live keystrokes. Unlike streaming-input systems that begin generating visible answers from partial prompts or speech—such as LiveMind [[11]](#ref-11), PredGen [[12]](#ref-12), and streaming-revision typing [[13]](#ref-13)—our mechanisms emit nothing before Enter and discard mismatched work silently. Our read-only tool cache and forked rehearsal push speculative tool execution [[14]](#ref-14),[[15]](#ref-15) into the pre-submission typing window.

On the MoE side, prior offloaded serving engines—including MoE-Infinity [[16]](#ref-16), Fiddler [[17]](#ref-17), Pre-gated MoE [[18]](#ref-18), ProMoE [[19]](#ref-19), DAOP [[20]](#ref-20), and FineMoE [[21]](#ref-21)—prefetch experts *within* an active request from layer to layer; Turn-Phase Lookup and Prediction++ act one stage earlier, between turns during human typing, complementing intra-request prefetchers rather than replacing them. Finally, our fast-stop path adapts REEF-style GPU kernel eviction [[9]](#ref-9) and connects to preemptive LLM schedulers such as FastServe [[22]](#ref-22), ConServe [[23]](#ref-23), and FlowPrefill [[24]](#ref-24), differing in that single-user aborted speculation never needs to resume, while dominant stalls lay outside kernels in synchronous scratch restoration and socket polling.

---

## References

1. <a id="ref-1"></a>V. Dhakal, A. M. Feit, P. O. Kristensson, and A. Oulasvirta. *Observations on Typing from 136 Million Keystrokes*. Proc. CHI '18, ACM, 2018. [doi:10.1145/3173574.3174220](https://doi.org/10.1145/3173574.3174220)
2. <a id="ref-2"></a>S. Ruan, J. O. Wobbrock, K. Liou, A. Ng, and J. A. Landay. *Comparing Speech and Keyboard Text Entry for Short Messages in Two Languages on Touchscreen Phones*. Proc. ACM IMWUT, 1(4), 2017. [arXiv:1608.07323](https://arxiv.org/abs/1608.07323)
3. <a id="ref-3"></a>Y. Leviathan, M. Kalman, and Y. Matias. *Fast Inference from Transformers via Speculative Decoding*. Proc. ICML 2023, PMLR 202, pp. 19274–19286, 2023.
4. <a id="ref-4"></a>C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper. *Accelerating Large Language Model Decoding with Speculative Sampling*. 2023. [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)
5. <a id="ref-5"></a>Basalt Project. *Basalt: A Local Inference Engine for NVIDIA Blackwell*. Software repository, 2026. [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt)
6. <a id="ref-6"></a>Prismix. *Basalt Announcement (Mirror of the r/LocalLLaMA Post)*. Online archive, 2026. [prismix.dev/news/bb0f0693cafc](https://prismix.dev/news/bb0f0693cafc)
7. <a id="ref-7"></a>S. Yang, J. Kautz, and A. Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule*. 2024. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
8. <a id="ref-8"></a>S. Raschka. *LLM Architecture Gallery: Qwen3.8 Flash-Next 125B-A6B*. Online technical reference, 2026. [sebastianraschka.com](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-8-flash-next-125b-a6b/)
9. <a id="ref-9"></a>M. Han, H. Zhang, R. Chen, and H. Chen. *Microsecond-Scale Preemption for Concurrent GPU-Accelerated DNN Inferences*. USENIX OSDI '22, pp. 539–558, 2022. [USENIX OSDI '22](https://www.usenix.org/conference/osdi22/presentation/han)
10. <a id="ref-10"></a>I. Gim, G. Chen, S.-s. Lee, N. Sarda, A. Khandelwal, and L. Zhong. *Prompt Cache: Modular Attention Reuse for Low-Latency Inference*. MLSys, Vol. 6, 2024. [arXiv:2311.04934](https://arxiv.org/abs/2311.04934)
11. <a id="ref-11"></a>C. Chen, G. L. Zhang, X. Yin, C. Zhuo, U. Schlichtmann, and B. Li. *LiveMind: Low-Latency Large Language Models with Simultaneous Inference*. 2024. [arXiv:2406.14319](https://arxiv.org/abs/2406.14319)
12. <a id="ref-12"></a>S. Li and A. Grover. *PredGen: Accelerated Inference of Large Language Models through Input-Time Speculation for Real-Time Speech Interaction*. 2025. [arXiv:2506.15556](https://arxiv.org/abs/2506.15556)
13. <a id="ref-13"></a>N. Dragunov, M. Mikhalchuk, and A. Razzhigaev. *Answering While You Type: Optimizing Time-to-Answer with Streaming Generation*. 2026. [arXiv:2610.26296](https://arxiv.org/abs/2610.26296)
14. <a id="ref-14"></a>N. Ye, A. Ahuja, G. Liargkovas, Y. Lu, K. Kaffes, and T. Peng. *Speculative Actions: A Lossless Framework for Faster Agentic Systems*. 2025. [arXiv:2510.04371](https://arxiv.org/abs/2510.04371)
15. <a id="ref-15"></a>D. Nichols, P. Singhania, C. Jekel, A. Bhatele, and H. Menon. *Optimizing Agentic Language Model Inference via Speculative Tool Calls*. 2025. [arXiv:2512.15834](https://arxiv.org/abs/2512.15834)
16. <a id="ref-16"></a>L. Xue, Y. Fu, Z. Lu, L. Mai, and M. Marina. *MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache*. 2024. [arXiv:2401.14361](https://arxiv.org/abs/2401.14361)
17. <a id="ref-17"></a>K. Kamahori, T. Tang, Y. Gu, K. Zhu, and B. Kasikci. *Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models*. 2024. [arXiv:2402.07033](https://arxiv.org/abs/2402.07033)
18. <a id="ref-18"></a>R. Hwang, J. Wei, S. Cao, C. Hwang, X. Tang, T. Cao, and M. Yang. *Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference*. ISCA 2024, pp. 1018–1031, ACM/IEEE, 2024. [doi:10.1109/ISCA59077.2024.00078](https://doi.org/10.1109/ISCA59077.2024.00078)
19. <a id="ref-19"></a>X. Song, Z. Zhong, R. Chen, and H. Chen. *ProMoE: Fast MoE-Based LLM Serving Using Proactive Caching*. 2024. [arXiv:2410.22134](https://arxiv.org/abs/2410.22134)
20. <a id="ref-20"></a>Y. Zhang, S. Aggarwal, and T. Mitra. *DAOP: Data-Aware Offloading and Predictive Pre-Calculation for Efficient MoE Inference*. Accepted at DATE 2025. [arXiv:2501.10375](https://arxiv.org/abs/2501.10375)
21. <a id="ref-21"></a>H. Yu, X. Cui, H. Zhang, H. Wang, and H. Wang. *Taming Latency-Memory Trade-Off in MoE-Based LLM Serving via Fine-Grained Expert Offloading*. EuroSys '26, pp. 176–191, ACM, 2026. [doi:10.1145/3767295.3769319](https://doi.org/10.1145/3767295.3769319)
22. <a id="ref-22"></a>B. Wu, Y. Zhong, Z. Zhang, S. Liu, F. Liu, Y. Sun, G. Huang, X. Liu, and X. Jin. *FastServe: Iteration-Level Preemptive Scheduling for Large Language Model Inference*. USENIX NSDI '26, pp. 57–74, 2026. [USENIX NSDI '26](https://www.usenix.org/conference/nsdi26/presentation/wu-bingyang)
23. <a id="ref-23"></a>Y. Qiao, S. Anzai, S. Yu, H. Ma, S. Yang, Y. Wang, M. Kim, Y. Wu, Y. Zhou, J. Xing, J. E. Gonzalez, I. Stoica, and H. Xu. *ConServe: Fine-Grained GPU Harvesting for LLM Online and Offline Co-Serving*. To appear at ICML 2026 (2024). [arXiv:2410.01228](https://arxiv.org/abs/2410.01228)
24. <a id="ref-24"></a>C.-c. Hsieh, Z. Zong, X. Chen, J. Li, J. Zhai, and L. Wen. *FlowPrefill: Decoupling Preemption from Prefill Scheduling Granularity to Mitigate Head-of-Line Blocking in LLM Serving*. 2026. [arXiv:2602.16603](https://arxiv.org/abs/2602.16603)

*The complete 38-entry bibliography appears in the full 22-page paper ([`paper/main.pdf`](../paper/main.pdf)).*

---

## Code Availability & Cite This Work

- **Paper, Harness, Fixtures & Raw Results:** [`https://github.com/Kemerd/typing-time-speculation`](https://github.com/Kemerd/typing-time-speculation)
- **Companion Basalt Engine Fork:** [`https://github.com/Kemerd/basalt-typ-spec`](https://github.com/Kemerd/basalt-typ-spec) — implements Read-ahead, fast-stop cancellation, fork-isolated checkpoints, proactive `PLACE`, Turn-Phase Lookup, and Prediction++ (intended for upstream pull request to [Basalt](https://github.com/jesdga95/basalt), and publicly maintained in the standalone fork regardless of upstream merge status).

This repository includes a validated [`CITATION.cff`](../CITATION.cff) (CFF 1.2.0) supporting GitHub's native **"Cite this repository"** button and Zenodo DOI archival.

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

**APA:**  
Hinton, D. E., III. (2026). *Typing Time Speculation: Why Wait for Enter on a Local Inference Box?* GitHub. https://github.com/Kemerd/typing-time-speculation/blob/main/paper/main.pdf

---

*Paper text, tables, and figures: CC-BY-4.0 ([`paper/LICENSE`](../paper/LICENSE)). Benchmark harness, fixtures, and scripts: MIT ([`LICENSE`](../LICENSE)).*
