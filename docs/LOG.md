# Lab log

Newest entry last. Every number names its conditions. Raw files are under
`results/`.

Standing conditions unless an entry says otherwise: engine `upstream/main`
c4556f21 (unmodified), RTX 5090 alone (CUDA device 1, 575 W limit, driver
621.40, PCIe 5.0 x8), model `Qwen3.8-FN-Uncensored-NVFP4-DQ6_K.basalt`,
`max-context 65536`, `kv int8`, `resident-experts`, `vram-reserve-mib 768`,
MTP drafting on (`spec=8`), greedy, thinking off, one request at a time, nothing
else on the GPU. Backblaze stopped for the night.

## 2026-12-01 04:20 PST: cold start

Raw: `results/probe-2026-12-01/`.

- Cold start to model loaded: 36.8 to 40.9 s over four starts (weights 18 to
  19 s of that). A restart right after a stop loaded in 18.1 s.
- One GPU holds 28.0 to 28.2 GiB of weights, with 40.2 to 40.4 GiB in RAM. With
  two slots the card holds 27.6 GiB, so the second slot costs about 0.6 GiB of
  expert room.
- The server warns that it shrinks the expert cache to fit the slots.

## 2026-12-01 04:25 PST: is a draft read ahead of time reused?

Raw: `probe2.out`, `probe3.out`, `probe3.json`. Prompt: a 5.5K-token system
message plus a 6.2K-token paste and a one-line instruction (11,745 tokens).

| Case | Reused tokens | Server TTFT (s), 3 reps |
|---|---|---|
| Everything read at enter (fresh session) | 0 | 3.68, 3.28, 3.25 |
| Draft prefix read first, then the real request extends it | 11,730 | 0.05, 0.04, 0.04 |
| Draft prefix read first, then the instruction is rewritten | 5,564 | 1.97, 1.96, 1.95 |

- The draft was sent as a raw prompt with `max_tokens=1`, rendered by the client
  from the server's own template and cut after a whole word. No engine change.
- When the real request extends the draft, only 15 tokens are left to read and
  time to first token falls from 3.25 s to 0.04 s (about 80 times).
- When the user rewrites the message, the slot falls back to the checkpoint at
  the start of the user message. That costs the same as re-reading the message,
  and no more.
- Odd-number check: the first repetition of each case is slower (3.68 s, and
  decode at 139 tokens/s against about 315) because the expert cache is cold
  right after start; hit rate rises from 0.82 to about 0.96. Decode rates here
  come from 48-token replies and are noisy.
- This client-side form is fragile and is not the end state. The paste must not
  contain control-token text: with a paste of server source code the client
  render differed from the server's by 4 tokens (the chat path marks literal
  control tokens as plain text, the raw path does not) and reuse fell to 5,564.
  It also cannot be stopped without losing the read, and sending the identical
  draft twice re-reads it from the message start. Those are the reasons for the
  engine read request.

## 2026-12-01 04:30 PST: what a side conversation costs the main one

Raw: `probe4.out`, `probe4-p2.out`, `probe4-p2.json`. Main conversation as
above; the side request is a 1,055-token prompt with a 96-token reply in its own
session; then the main conversation's second turn.

| Server config | Main turn 2 reused | Main turn 2 TTFT (s) | Control (no side request) |
|---|---|---|---|
| one slot, default | 0 | 3.33, 3.31 | 0.06, 0.06 |
| one slot, `conversation-cache-mib 8192` | 11,788 | 0.15, 0.11 | 0.06, 0.06 |
| two slots (`parallel 2`) | 11,787 | 0.09, 0.09 | 0.09, 0.07 |

- With one slot and default settings a side conversation wipes the main one. A
  speculator in its own conversation is only usable with the conversation cache
  on (about 50 to 90 ms to bring the main conversation back) or with a second
  slot (no measurable cost to TTFT).
- In every config the main turn decodes slower right after the side request:
  150 to 200 tokens/s against 250 to 285 in the control, and hit rate 0.89 to
  0.91 against 0.96 to 0.98. The side request was about different material, so
  it pulled expert placement away. This is the interference a speculator can
  cause, and it is also the first evidence that speculative reads do move
  placement. Samples are 48 tokens; the benchmark measures it properly.

## 2026-12-01 04:45 PST: cost of small reads, and does a throwaway read warm the next turn?

Raw: `probe5.out`, `probe5.json`. One slot, `conversation-cache-mib 8192`.

Reading more tokens onto a warm 6.1K-token conversation (3 reps, server
`prompt_ms`):

| New tokens | prompt_ms |
|---|---|
| 16 | 132, 116, 118 |
| 38 | 259, 206, 179 (and 233, 193, 163) |
| 166 | 494, 417, 390 |
| 926 | 792, 733, 726 |
| 2,862 | 1332, 1181, 1184 |

- Up to 64 tokens the read goes through the verify windows at roughly 5 ms per
  token. Above that the batched read costs about 0.35 to 0.45 s before the first
  token and then about 0.3 ms per token. A mid-size increment is therefore the
  worst value for money, and a read in flight can hold a real request back by
  up to its remaining time unless the real request adopts it.
- Odd-number check: these raw reads are slower per token than the 15-token tail
  in the earlier probe (17 to 24 ms). The earlier tail was read inside a request
  that went on to decode; the difference is not explained yet and the
  microbenchmark must measure it through the real endpoint.

A 320-token C++ answer after a prose turn, with different throwaway reads in
between (3 reps, interleaved order):

| Preceding throwaway read | Decode tokens/s | Hit rate | Read cost (s) |
|---|---|---|---|
| none | 160.4, 177.0, 180.9 | 0.80, 0.84, 0.84 | 0 |
| 36 KB of related C++ source, 32 tokens generated | 199.1, 204.7, 205.1 | 0.88, 0.88, 0.88 | 2.4 to 2.8 |
| same, 160 tokens generated | 200.3, 203.9, 202.4 | 0.87, 0.88, 0.87 | 3.3 to 3.5 |
| 36 KB of unrelated prose, 160 tokens generated | 163.1, 158.7, 168.0 | 0.82, 0.81, 0.81 | 3.3 to 3.5 |

- A throwaway read of related material raised decode speed by about 17% over no
  read (mean 203 against 173 tokens/s) and the hit rate by 4 to 8 points. An
  unrelated read did not help. The existing adaptive tiers do the moving; the
  read only tells them where to go.
- Generating 160 tokens after the read was no better than 32, so the short form
  is enough.
- This is the gain right after a content shift (prose to code), where the
  placement is wrong. In a steady coding session the gain will be smaller.
- The measured turn's first token came about 70 to 80 ms later after a throwaway
  read (0.41 to 0.46 s against 0.33 to 0.37 s), the cost of switching
  conversations.

## 2026-12-01 04:50 PST: what one tool round trip costs, and a file already in context

Raw: `probe6.out`, `probe6.json`. One slot, default config, fresh session per
case, a 2.7K-token system prompt with two tools, one question that needs a
1.85K-token file. Three reps.

| Case | Requests in turn 1 | Turn 1 wall (s) |
|---|---|---|
| Model calls `read`, then answers (thinking off) | 2, 2, 2 | 2.83, 3.03, 3.04 |
| Same with thinking on | 2, 2, 2 | 3.71, 3.87, 3.52 |
| File placed in the user message up front, read at enter | 1, 2, 2 | 2.53, 3.93, 4.01 |

- The round trip itself: the tool call is 32 tokens (about 0.15 s), then the
  second request reads the 1,855-token result in 1.06 to 1.08 s. The reply so
  far is reused in full (2,708 of 4,563 tokens), so nothing is read twice.
- A fresh session reads the 2.7K-token system prompt and tools in 1.42 to 1.52 s
  before the first token. That is idle-time work a session-open read removes.
- Turn 2 reuses all but about 27 tokens, with thinking on or off. The reply is
  not re-read on the next turn in these cases.
- Putting the file in context is not enough on its own. In two of three reps the
  model called `read` for the file it already had, and the turn got slower
  (3.9 to 4.0 s against 3.0 s) because the file was then read twice. Two fixes
  follow: the agent prompt must say that files in the context block are current,
  and a `read` of a file that is already in the block with the same hash should
  return a one-line pointer, not the content again.
- In this probe the injected file was read at enter, on the critical path. With
  the block read ahead of time the first request has about 15 tokens left to
  read, so the comparison that matters is about 0.25 s against 1.5 s for a turn
  in a warm session. That is an estimate from the pieces above, not a
  measurement yet.
- Odd-number check: the three reps differ only in a tag in the system prompt,
  yet the model's choice to call the tool flipped between them. Outcomes on
  tasks like this are sensitive to tiny prompt changes, so the benchmark needs
  several sessions per category and must report tool-call counts, not just
  times.

## 2026-12-01 06:40 PST: first full baseline pass through the harness

Raw: `results/20261201T142219Z-b0-core/`. Unmodified engine, config B0 (no
speculation), the 14 core sessions (28 turns) across the seven workspaces, one
repetition, typing replayed in real time.

- All 59 checks passed in all 28 turns, so the fixture tasks are solvable by the
  model and the checks are not too strict to be useful.
- Time to first token: median 477 ms. By typing variant: typed 499 ms (n=12),
  backspace 338 ms (n=5), mid-edit 325 ms (n=2), instant 249 ms (n=2),
  paste-then-instruct 2,368 ms (n=7).
- Wall time per turn: median 4.04 s (p5 1.70 s, p95 9.62 s), with 3.96 requests
  per turn on average (111 requests: 39 read, 31 grep, 5 glob, 4 ls, 20 edit,
  2 write).
- Where the 129 s of turn time went: 71.3 s reading prompts (55%), 50.4 s
  decoding (39%), the rest in tools and HTTP. The model read 119,146 tokens and
  wrote 10,353.
- The median request reads only 170 new tokens but pays the batched read's fixed
  cost each time. Reading, not decoding, is the larger share of an agent turn on
  this box, and most of it is tool results. That is what predicted context has
  to remove.
- Decode: median 195 tokens/s per request, hit rate median 0.85.
- The cell took 800 s, of which 550 s was replayed typing. Seven configs at
  three repetitions would take 4.7 hours, so the night matrix runs two
  repetitions.
- Odd-number check: typed turns sit near 0.5 s to first token, not the 0.06 s of
  the earlier probe. These requests carry the tool definitions and each turn's
  first request reads the new user message through the windows path; the
  earlier probe's turn 2 had no tools. One repetition only: the spread across
  repetitions is not known yet.

## 2026-12-01 08:05 PST: the engine read request, validated on the GPU

Raw and tables: `results/s1-validation-2026-12-01/` (`SUMMARY.md`,
`ahead_checks.py`, `raw-final.json`). Engine branch `basalt-speculative`, final
commit c5303244 (28 commits on upstream c4556f21). Three repetitions per case,
fresh session each, client-side time to first token.

- New in the engine and server: a read-only request (`GEN 0`, `GENT 0 draft=1`,
  `SGEN <slot> 0`), the rule that holds back a draft's unfinished last word, a
  checkpoint at a finished draft read's end, draft checkpoints that leave the
  cache first, and `POST /v1/ahead/prefill`.
- Paste then instruct, 11.5K-token prompt: 2.80 to 3.26 s without the read,
  0.039 to 0.053 s with it.
- A draft rewritten from its first word costs the same as never having read it
  (1.49 to 1.52 s against 1.49 to 1.50 s).
- Typing growth in nine calls: every call extended the last one and read 4 to 6
  tokens in 8 to 25 ms. The hold rule did not break once.
- Session open: an empty draft reads the system prompt ahead (5,530 tokens in
  1.4 s of idle time); the first request then starts in 0.06 to 0.08 s.
- A side request that extends the draft in the same conversation reuses all of
  it, and the next draft reads 7 tokens in 15 to 17 ms.
- Enter 50 ms into a long read: 2.82 to 2.85 s, the same as no read. Before the
  adoption rule it was 2.89 to 2.93 s.
- A draft whose text the real request does not extend still holds the request
  back until the chunk in flight ends (up to about 1.5 s here). The stop is only
  checked between chunks. Not fixed.
- Greedy output of the new build is identical to the upstream build
  (`tools/greedy_identity.py`, 900 tokens). Both GPU test scripts pass.

## 2026-12-01 08:10 PST: first full-stack smoke, and why the speculator moved

Raw: `work/smoke-real/20261201T160416Z-smoke-real` (not kept as a result; it
used a design that was replaced). Two sessions, one repetition.

- Ahead read alone: paste turn first token at 0.31 s (baseline pass: 1.57 s).
- Full stack, predictions right: one request and 0.70 to 0.72 s for turns that
  took 3 to 4 requests and 4 to 5 s in the baseline pass.
- Full stack, paste turn: 1.81 s to first token. Five speculator runs at about
  2.4 s each, in their own conversation and re-reading the paste each time,
  pushed the paste's own read past enter.
- Change made: the speculator now extends the draft inside the main
  conversation, so it reads only its own suffix, and the draft is always read
  first.

## 2026-12-01 14:45 PST: the main matrix on the 5090 alone

Raw: `results/20261201T181109Z-night-h1` (six configs, two repetitions, 14 core
sessions, 28 turns per cell), `results/20261201T213513Z-pair-h1` (S15, two
repetitions). The run was stopped by hand at 11:10 inside cell 5 (the user
needed the GPU) and resumed at 12:19; the cut cell was rerun whole.

Pooled over both repetitions, 56 turns per config:

| Config | TTFT median | TTFT p90 | Wall sum | vs B0 | Requests | Checks | Decode tok/s | Hit | J/turn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 442 ms | 2,306 ms | 258.4 s | | 220 | 116/118 | 187.6 | 0.834 | 1,640 |
| B0C | 702 ms | 2,448 ms | 257.5 s | -0.3% | 215 | 116/118 | 186.6 | 0.833 | 1,259 |
| S1 | 183 ms | 318 ms | 209.2 s | -19.0% | 213 | 117/118 | 186.7 | 0.831 | 1,701 |
| S5 | 492 ms | 2,434 ms | 281.1 s | +8.8% | 218 | 117/118 | 181.7 | 0.823 | 2,286 |
| S15 | 245 ms | 361 ms | 236.4 s | -8.5% | 234 | 116/118 | 190.4 | 0.833 | 2,167 |
| S123 | 129 ms | 861 ms | 228.3 s | -11.7% | 210 | 118/118 | 191.3 | 0.867 | 2,899 |
| FULL | 172 ms | 886 ms | 217.3 s | -15.9% | 201 | 114/118 | 198.7 | 0.869 | 3,688 |

- The ahead read alone (S1) is the best config on total time and on the slow
  tail of first-token time. It holds for the code workspaces (-18%) and for the
  writing, planning and general ones (-21%).
- The sampled warm-up reads (S5) lose: slower alone, and S15 gives back more
  than half of what S1 gains. Decode speed moved by 2% at most.
- The speculator configs have the lowest median first-token time and fewer
  requests, but a worse p90 than S1 and no better total. A speculator run still
  takes about 1.75 s (134 runs per config).
- FULL failed three checks the baseline passed (`book-edit-1` t0, `pyml-qa-1`
  t1, `book-qa-1` t1). Not yet examined. `cpp-edit-1` t0 fails in nearly every
  config, the baseline included.
- The conversation cache alone (B0C) raises median first-token time from 442 to
  702 ms, in both repetitions. Unexplained.

Caveats on this run:

- Repetition 1 of B0, B0C, S1 and S5 (10:11 to 11:05) ran while agents were
  building the opencode client on the same machine (mock servers, Python tests,
  Node). Experts held in RAM are computed on the CPU, so CPU load can lower
  decode speed. Decode in those cells was about 5% under repetition 2 for B0,
  B0C and S5. Repetition 2 of every config, repetition 1 of S123 and FULL, and
  both S15 cells ran with nothing else going.
- On repetition 2 alone: B0 118.6 s, B0C 123.5 s, S1 100.5 s (-15.3%),
  S5 142.2 s (+19.9%), S123 108.4 s (-8.6%), FULL 105.0 s (-11.5%); S15 118.2 s
  and 118.3 s in its two cells (level with B0).
- The two B0 cells differ by 15% in wall sum. S1 and FULL beat both B0 cells in
  both of theirs; S123 and S15 do not.

What the per-request data says about expert placement (705 requests of 60 or
more tokens): hit rate and decode speed correlate at 0.74, about 67 tok/s per
+0.10 of hit rate (below 0.78: median 134 tok/s; 0.82 to 0.86: 188; 0.90 and
up: 287). Without a speculator the first request of a turn runs at hit 0.70 to
0.76 and 119 to 155 tok/s; with one (S123, FULL) it starts at 0.87 to 0.89 and
207 to 223 tok/s. Request length is a confound, since hit rate climbs inside a
request.

## 2026-12-01 14:45 PST: extended sessions, first pass (one cell is not usable)

Raw: `results/20261201T220422Z-extended-h1` (B0, S1, FULL; one repetition; the
14 sessions outside the core set, long "write" turns included).

| Config | TTFT median | TTFT p90 | Wall sum | vs B0 | Requests | Checks | Decode tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 304 ms | 598 ms | 154.0 s | | 125 | 34/40 | 175.6 |
| S1 | 187 ms | 322 ms | 207.5 s | +34.7% | 128 | 35/40 | 113.0 |
| FULL | 267 ms | 1,054 ms | 145.1 s | -5.8% | 104 | 38/40 | 173.1 |

- The S1 cell is an outlier and is not counted. From its fourth session on,
  decode speed fell steadily (142 tok/s down to 39 by the last turn) at normal
  hit rates (0.78 to 0.91). GPU memory, power and utilisation while busy look
  like the other cells, the server log has no warning, and the S1 cells of the
  main matrix show no such decline. Cause not found; CPU contention from other
  use of the machine is the suspicion. Rerun started at 14:42, with CPU use of
  everything but the engine logged every 10 s (`logs/cpu-extended-rerun.csv`).
- The write sessions fail checks in the baseline too (10/16 for B0).

## 2026-12-01 15:20 PST: extended sessions, rerun (the outlier did not repeat)

Raw: `results/20261201T224201Z-extended-h1`, CPU log `cpu-other-processes.csv` beside it
(181 samples: everything but the engine used a median 1.8 of 32 cores, 5.3 at
most).

| Config | TTFT median | TTFT p90 | Wall sum | vs B0 | Requests | Checks | Decode tok/s | Hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 219 ms | 397 ms | 168.5 s | | 135 | 34/40 | 176.4 | 0.835 |
| S1 | 159 ms | 293 ms | 138.2 s | -18.0% | 124 | 35/40 | 185.0 | 0.829 |
| FULL | 495 ms | 933 ms | 148.1 s | -12.2% | 107 | 37/40 | 192.7 | 0.867 |

- S1 decoded at 185 tok/s with no decline along the cell, so the 113 tok/s cell
  of the first pass was the machine, not the build. That cell stays excluded.
- By kind of session (wall sum, B0 / S1 / FULL): question 53.6 / 49.1 / 47.8 s,
  edit 41.9 / 38.4 / 41.7 s, write 73.0 / 50.7 / 58.5 s.
- FULL's median first-token time is worse than the baseline's here (495 against
  219 ms), the opposite of the core sessions. Not yet examined.
- The two B0 cells of the extended set (154.0 s and 168.5 s) differ by 9%.

## 2026-12-01 15:30 PST: the failed checks are turns that ran out of requests

Every failed check in the core set (night and pair runs) belongs to a turn that
used all 8 requests the harness allows and ended with no answer; no turn with
an answer failed a check. Turns that hit the cap, of 56 per config: B0 4, B0C 4,
S1 1, S5 2, S15 4, S123 1, FULL 5. In the extended rerun, of 28: B0 6, S1 3,
FULL 3, and one turn each in S1 and FULL failed a check with an answer.

So the three checks FULL failed and the baseline passed are not wrong answers
from injected context (those turns had no context block and no cache hit): the
model took a longer tool path and was cut off. The counts are too small to rank
the configs. The cap also shortens the longest turns, in every config.

## 2026-12-01 18:50 PST: the expert index (built, validated, wired into the harness)

Engine branch `basalt-speculative`, c5303244 to a3f64642 (not pushed). Raw data,
scripts and logs: `results/expert-index-2026-12-01/` (`engine/`, `index/`); the
harness smoke is in `work/index-smoke/20261202T023009Z-index-smoke`.

What exists:

- Engine (`--expert-index DIR`, off by default): a request can report its routing
  as a usage vector (`route=NAME`, prompt part and decode part), a read can be
  throwaway (`keep=0`), and `PLACE` moves a wanted set into VRAM in steps of
  `adapt-swaps` experts that a request stops.
- Server (`"expert-index": true`): one index per project folder, named by the
  `x-basalt-project` header. It holds per-file read vectors and a project vector
  learned from real requests, places the project vector at
  `POST /v1/project/open` and when a draft names another project, and has an
  indexer (`python -m serve.index FOLDER`, or `POST /v1/project/index`).
- Harness: `S16` (read-ahead + an index that starts empty and learns) and `S16I`
  (the same, with the workspaces indexed before the cell; indexing time is kept
  out of the turn times).

Measured (one card, no saved profile, 256-token greedy requests):

| Question | Result |
| --- | --- |
| Ceiling: place a request's own recorded routing first | book: hit .908 to .933, 184 to 223 tok/s. cpp: .870 to .871, 175 to 181 tok/s |
| What predicts a request's decode routing (top 32 per layer) | same project's decodes 42%, other projects' decodes 30%, the file's own read 23%, stock profile 21%, the request itself 51% |
| First request after a project switch, project vector | book +.025 hit, +25 tok/s; cpp +.007 hit, +9 tok/s (within noise) |
| The same, per-file blend | book +.031 hit, +31 tok/s; cpp -.009 hit, -8 tok/s |
| Session open with an announce | book +.028 hit, +32 tok/s; cpp +.013 hit, +13 tok/s |
| Cost of a placement | about 1,250 experts in about 200 ms of idle time, about 21 GB/s each way |
| A request that interrupts a placement | first token 75.5 ms against 56.3 ms (mean of 20 each), 94.9 ms at worst |
| Indexing | cpp 41 files in 34.4 s, book 22 files in 17.2 s; an unchanged project re-runs in 1 s |

Reading:

- The per-project vector is the part that works, and it has to be built from
  decode routing. A file's read vector predicts decode routing no better than
  the stock profile, so the per-file level stays off (`expert-index-files`,
  hidden) and the index's default lookup is the project.
- The gain is on prose and at the start of a request after a switch. Code gains
  little: its decode routing is wider than the top 64 per layer, and the stock
  resident set already covers .757 of decode routing.
- Whole-request time moved about 6% in the switch test, because reading a
  1,900-token prompt was about half of each request.

Things to keep in mind when quoting these:

- The sample is 4 prose and 5 code requests, each run twice; the two runs are
  not independent (greedy decoding repeats the history).
- Placement changes which experts run on the GPU and so the rounding: every
  placed request wrote a different greedy text from the unplaced one. Draft
  acceptance moves with the text (cpp .734 to .751), which confounds tok/s for
  code. With the index off and `adapt-swaps 0`, output matched the upstream
  build on 3 requests.
- Index reads run at 1.1 to 1.6k tok/s, far below the card's prompt speed.
  Not examined.
- The server suite has 12 failing tests before and after this work; none is in
  the index code.
- The smoke (one rep, 4 sessions): on the second visit to a workspace the first
  request's hit rate was .35 to .46 with read-ahead alone and .72 to .80 with
  either index config; first token and turn time barely moved.

## 2026-12-01 18:50 PST: overnight runs started

`index-h1.json` (B0, S1, S16, S16I; 28 sessions in listed order so each
workspace is visited twice; 2 reps; estimate 4.4 h), then `clean-h1.json` (B0,
B0C, S1, S5, S15, S123, FULL on the core sessions; 2 reps; estimate 4.2 h). Both
set `max_round_trips` 16, up from 8, for every config, so their check counts and
turn times are not comparable with the earlier runs. CPU use is logged every
10 s to `work/cpu-overnight.csv` (`scripts/cpu-watch.ps1`); no agent or other job
of ours runs meanwhile.

## 2026-12-02 01:30 PST: the expert-index matrix and the clean main matrix

Raw: `results/20261202T024958Z-index-h1` (18:50 to 22:05) and
`results/20261202T060454Z-clean-h1` (22:05 to 01:18), each with
`cpu-other-processes.csv` (2,328 samples over both: everything but the engine
used a median 1.2 of 32 cores, 4.85 at most). Both ran with `max_round_trips` 16.

### Expert-index matrix (28 sessions, each workspace visited twice, 2 reps, 112 turns per config)

| Config | TTFT median | TTFT p90 | Wall sum | vs B0 | Requests | Checks | Decode tok/s | Hit | J/turn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 428 ms | 1,911 ms | 551.3 s | | 469 | 194/198 | 197.5 | 0.843 | 1,398 |
| S1 | 212 ms | 346 ms | 508.2 s | -7.8% | 480 | 193/198 | 199.3 | 0.844 | 1,756 |
| S16 (index learned) | 197 ms | 314 ms | 511.2 s | -7.3% | 484 | 196/198 | 200.0 | 0.851 | 1,763 |
| S16I (index pre-built) | 195 ms | 337 ms | 477.0 s | -13.5% | 442 | 196/198 | 196.6 | 0.846 | 1,713 |

First request of the first turn after a workspace switch (mean; 14 sessions per row):

| Config | First visit: hit | tok/s | Second visit: hit | tok/s |
| --- | --- | --- | --- | --- |
| B0 | 0.688 | 128.8 | 0.676 | 114.5 |
| S1 | 0.674 | 120.2 | 0.667 | 119.7 |
| S16 | 0.694 | 129.1 | 0.787 | 140.0 |
| S16I | 0.705 | 131.2 | 0.786 | 139.6 |

- The project-level index does what it was aimed at: on coming back to a
  workspace the first request starts at 0.79 instead of 0.67 hit rate and 140
  instead of 120 tok/s. A learned index does as well as a pre-built one there.
- On a first visit the pre-built index is within noise of none (S16 has an
  empty index on a first visit and reads 0.694 against S1's 0.674, which sizes
  the noise).
- Nothing shows over whole turns: decode speed is 197 to 200 tok/s in all four.
  S16I's -13.5% of wall time is 8% fewer requests (442 against 480), not faster
  requests, and is not credited to the index.
- S1 is -17.0% on the first 14 sessions (212.9 s against 256.6 s) and +0.2% on
  the second 14 (295.3 s against 294.7 s, with 263 requests against 242).
- One turn of 448 failed (S1 r2, rust-edit-2 turn 1). Not examined.
- This matrix had no index-without-read-ahead cell, and the index it tested is
  the project-level lookup only. The per-file and per-folder lookup for reads
  and edits, which was the user's plan from the start, was built into the store
  but tested for the wrong job (the answer after a switch, from read vectors)
  and then left off. It is untested for what it was meant for.

### Clean main matrix (14 core sessions, 2 reps, 28 turns per config per rep)

| Config | Wall vs B0, r1 | r2 | Wall per generated token vs B0, r1 | r2 | TTFT median (both) | Checks (both) | 1st-request hit | tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 126.4 s | 126.0 s | 12.0 ms | 12.1 ms | 409 ms | 116/118 | 0.744 | 148.5 |
| B0C | +4.2% | +10.9% | +4% | +2% | 627 ms | 118/118 | 0.740 | 147.4 |
| S1 | -17.8% | +0.7% | -15% | -9% | 183 ms | 118/118 | 0.736 | 141.9 |
| S5 | +16.5% | +12.8% | +8% | +6% | 494 ms | 118/118 | 0.745 | 147.4 |
| S15 | -9.3% | -4.7% | -15% | -13% | 162 ms | 118/118 | 0.749 | 146.4 |
| S123 | -15.4% | +23.5% | -15% | -14% (one turn left out) | 126 ms | 118/118 | 0.858 | 207.1 |
| FULL | -6.7% | -6.8% | -8% | -9% | 194 ms | 116/118 | 0.859 | 201.4 |

- The two reps disagree on wall time because the model's tool path differs
  from run to run: S1 r2 sent 117 requests and generated 11,526 tokens where
  B0 r2 sent 103 and generated 10,439; B0 r2 answered rust-qa-1 turn 0 in one
  request (0.4 s) that took three in r1 (4.8 s). Over 28 turns this moves the
  wall sum by 10 to 15%, the size of the effects. Wall time per generated
  token agrees between the reps to a few points and is the steadier measure;
  the report should lead with per-request and per-token figures.
- With the cap at 16 no turn of B0, B0C, S1, S5, S15 or S123 ran out of
  requests, and every check passed in all but B0 (116/118) and FULL (116/118,
  2 turns at the cap).
- S123 r2 has one turn of 47.8 s (planning-qa-1 turn 0, normally about 3 s). The
  speculator's run ended with the engine reporting "verify: a device wait timed
  out (mid chain: kind 2, line 80, block 143)"; the server restarted the engine
  and the real request waited 44 s for the model to load. That code is
  upstream's and untouched by this branch. It happened at about 00:04, when the
  desktop on the same card woke (next point). Without that turn S123 r2 is
  -11.8%.
- Rep 2 from about 00:01 is not clean. The 5090 also drives the desktop: its
  idle draw went from 18 W to about 55 W and the memory in use outside the
  engine from 668 MiB to 1,083 to 1,355 MiB when the user came back to the
  machine. Cells after that (S123, S15, S5, S1, B0C, B0 of r2) decoded about 7%
  slower than their r1 (B0 190.5 against 204.2 tok/s) and used about 50% more
  energy per turn; FULL r2, which ran before, matches its r1. CPU use stayed
  low throughout, so the CPU log alone does not catch this. A run should also
  watch the card's idle draw and the memory other processes hold.
- FULL's two reps generated exactly the same number of tokens (10,695) from
  the same prompt tokens (1,445,037); no other config repeated itself. Not
  examined.
- B0C raises the median first-token time again (627 against 409 ms), as in
  both earlier runs. Not examined.

## 2026-12-02 03:55 PST: cancelling a speculative request, from seconds to tens of milliseconds

Raw: `results/stop-latency-2026-12-02/` (`stoplat.py` drives the engine's pipe,
`httpstop.py` the real server; `summarize.py` prints the tables below; each
`*.json` has its engine or server log beside it). Engine commits on
`basalt-speculative`: `0686b099`, `ca7417d2`, `a64de6ee`; server: `52478e9c`,
`8827b750`.

**Why this was looked at.** In the clean matrix, read-ahead + prediction had the
best median first-token time (126 ms) and the best decode rate, but a slow tail:
in 7 of 56 turns a speculator request was still running at Enter and the first
token came after 876 to 1,159 ms, of which the prompt read was about 50 ms. The
rest was waiting for the speculator to let go of the engine. Every prediction
result so far (S123 and FULL in all three matrices) was taken with that wait in
it.

**What was slow.** Three separate things, found one after the other:

1. The engine looked at a STOP only between prompt chunks. A chunk is up to
   8,192 tokens, so a stopped read ran its chunk to the end, generated one
   token, and only then answered. Measured: 242 ms for 226 new tokens up to
   3.2 s for 7,167.
2. Before answering, the engine copied back the experts whose VRAM slots the
   read had borrowed as scratch space (45 ms for 382 slots, 129 ms for 1,106).
3. The server noticed a client that hung up only at its next half-second look,
   in two places (the socket watcher and the loop reading the engine's lines).

**What was changed.**

- The read checks for a stop before every layer of a chunk and abandons the
  chunk (`0686b099`).
- A stopped read answers without filling the borrowed slots; a request that
  follows within 20 ms reads on in them, and an idle engine fills them. When a
  reply starts, the slots are filled by a thread beside the decode windows, one
  expert at a time, and their experts are computed from their RAM copies until
  they land at a fixed window (`ca7417d2`). Queuing all the copies at once did
  not work: the window's own small uploads waited behind them in the card's
  copy queue and the first token came later, not sooner (52 to 198 ms against
  31 to 70 ms with the thread; that run's file was overwritten by the thread's,
  so only these two ranges are kept).
- A stop is also seen while a layer waits for the card, and the expert kernels
  still queued read a flag on the card and return at once (`a64de6ee`).
- The server passes a hang-up to the engine the moment the socket reports it
  (`52478e9c` for engines with batch slots, `8827b750` for the loop a
  one-request engine uses, which is the one the benchmark server runs; the
  first commit alone changed nothing measurable, which the end-to-end run
  showed).

**Engine, STOP written on the pipe** (median ms over 2 to 3 repetitions and two
STOP delays; "next" is the first token of the request sent at DONE, which reads
12 new tokens; "sum" is what the user waits after Enter):

| New tokens being read | Before: stop / next / sum | Layer stop | + loan kept | + filled beside the reply | + in-layer stop, kernel flag |
| --- | --- | --- | --- | --- | --- |
| 226 | 242 / 43 / 285 | 25 / 30 / 56 | 10 / 46 / 54 | 9 / 42 / 49 | 6 / 39 / 44 |
| 449 | 318 / 34 / 352 | 33 / 29 / 62 | 12 / 51 / 63 | 9 / 41 / 53 | 6 / 40 / 45 |
| 876 | 545 / 34 / 579 | 49 / 32 / 77 | 16 / 60 / 79 | 17 / 47 / 65 | 10 / 46 / 54 |
| 1,754 | 778 / 34 / 812 | 61 / 28 / 89 | 25 / 78 / 104 | 22 / 55 / 75 | 12 / 52 / 64 |
| 3,582 | 1,075 / 36 / 1,111 | 90 / 29 / 117 | 34 / 93 / 127 | 30 / 55 / 83 | 11 / 56 / 67 |
| 7,167 | 3,238 / 266 / 3,504 | 172 / 29 / 202 | 48 / 166 / 214 | 42 / 67 / 110 | 28 / 64 / 91 |

With nothing to stop, the same request's first token takes 27 to 38 ms. Keeping
the loan alone only moved the copy from the stop into the next request (sum
unchanged); filling it beside the reply is what removed it.

**Server, the client hangs up and sends the real request at once** (ms from the
hang-up to the real request's first token; the predictor adds 500 to 4,000
tokens to a 3,200-token conversation and is hung up 40 or 300 ms after it was
sent):

| Predictor's extra tokens | Upstream, 40 / 300 ms | Engine changes only | Engine and server changes |
| --- | --- | --- | --- |
| none (control) | 88 | 55 | 52 |
| 500 | 589 / 284 | 560 / 305 | 79 / 74 |
| 1,000 | 776 / 510 | 572 / 309 | 88 / 87 |
| 4,000 | 1,293 / 970 | 606 / 339 | 112 / 113 |

**Checks.** `prompt_stop_test` (new, in the engine tree): a request stopped at
its first layers and well inside a 6,000-token chunk ends as cancelled, and the
request after it (a short one at once, the long one at once, a short one after
an idle engine) reuses the same conversation; with pinned tiers it also
generates the same greedy tokens as before any stop. `prompt_read_test`,
`draft_checkpoint_test`, `expert_index_test` pass. With the adaptive tier a
reply's first windows compute the borrowed experts on the CPU, which rounds
differently from the GPU, so its tokens are not compared; with pinned tiers the
slots are filled before the reply, as before.

**What is left.** 28 ms at 7,167 tokens is the attention kernels in flight
(they do not read the flag) and the copy stream's last copies. The first stop of
a long text can take 100 to 170 ms (first rows of each `gpu-flag.json`
repetition): the request had not reached its first layer yet. Neither was
pursued.

**Odd things, stated plainly.**

- The first version of `httpstop.py` did not hang up at all: once a streamed
  reply's headers are read, `http.client` hands the socket to the response, and
  closing the connection object closes nothing. Its runs are kept as
  `http-no-hangup*.json`; they measure a predictor that runs to its end (0.8 to
  1.9 s) and nothing else. The benchmark harness is not affected (it shuts its
  own socket).
- `batch_stop_test` fails on this machine in 4 of 4 runs of the untouched
  upstream build and in 3 of 6 of this branch ("continuation reused 31 of 78").
  `prompt_cancel_test`, `reply_checkpoint_test` and `prompt_yield_test` also
  fail on upstream. None is counted against the branch; none was examined.
- Eleven server tests fail on Windows with and without the server change
  (signal names, temp-file cleanup, path case). One other
  (`test_a_failed_window_names_its_error`) failed once in a long run and passed
  alone and with its file three times.
- Correction to the 01:30 entry: the "device wait timed out" fault in S123 r2
  was attributed there to the desktop waking on the same card. That is not
  established. It happened once, during a speculator request, about when the
  desktop woke; in today's several hundred stops on an idle desktop it did not
  happen. Cause undetermined.
- The fixed cost of a read above 64 tokens (226 tokens in 420 ms against 12 in
  16 ms) is the batched prompt path streaming, over PCIe, every expert the
  chunk routes to that is not in VRAM, plus the loan (the engine's own comment
  in `prompt_windows.cpp` says so). Experts placed ahead of a read would cut
  it, which is what the per-file index is for; the loan's part is gone for
  replies as of `ca7417d2`. That commit changes every config, the baseline
  included, so earlier matrices are not comparable with later ones on
  first-token time.

## 2026-12-02 04:45 PST: the per-file index at its best case, reads and decode

Raw: `results/per-file-2026-12-02/` (`readplace.py`, `workplace.py`,
`overlap.py`, `summarize.py`; engine logs beside each run). Engine `8827b750`,
one card, adaptive tier on, no saved profile, the engine's pipe (no server), an
idle machine. This is the test the 01:30 entry said was missing: the per-file
and per-folder entries used for what they were meant for.

**Reads.** Each file is read as a tool result would be, with nothing placed,
after `PLACE` of the summed read vectors of the other files in its folder, and
after `PLACE` of its own recorded read vector (the most a per-file read entry
can do). Second read of each pair, median ms:

| Workspace | Tokens | Experts the read routes to | Nothing placed | Folder entry | Own entry | Own against nothing |
| --- | --- | --- | --- | --- | --- | --- |
| book (4 files) | 2,170 | 18,534 | 1,163 | 1,023 | 998 | -14.9% |
| cpp (3) | 2,148 | 20,834 | 1,340 | 1,233 | 1,226 | -8.5% |
| prose (4) | 1,339 | 17,769 | 923 | 874 | 847 | -8.3% |
| pyml (2) | 1,761 | 20,090 | 1,156 | 1,138 | 1,129 | -2.3% |
| rust (4) | 3,334 | 21,426 | 1,449 | 1,399 | 1,404 | -0.7% |

Asking for 192 experts per layer instead of 64 (the whole card given to one
file's read) gives the same read times with the entry placed (book 982, cpp
1,283, prose 812, rust 1,446); the larger percentages in that run come from a
worse starting point, the previous file's placement.

Why so little: a 1,300 to 4,300-token file routes to 17,100 to 21,700 of the
model's 24,576 experts, and about 9,200 fit in VRAM. Whatever is placed, the read
streams more than half of the experts it uses over the link, about 2.4 MB each,
and that is most of its 0.9 to 1.5 s. A folder entry does almost as well as the
file's own. This also settles the "index reads run at 1.1 to 1.6k tok/s" line of
the 18:50 entry: a read of a few thousand tokens is bound by the link, not by
the card.

**Decode.** Two different requests per file (12 files, 3 each in cpp, rust,
book, prose): A is asked first and is what an index would have learned from, B
is asked later and is measured (256 tokens, greedy). One fresh engine per mode
and repetition, the entry placed (top 32 per layer) before each request B.
Changes are means of per-request differences against the same request with
nothing placed; code / prose:

| Entry placed before request B | VRAM hit rate | First 64 tokens, tok/s | Whole reply, tok/s |
| --- | --- | --- | --- |
| nothing | .881 / .844 | 172 / 147 (medians) | 202 / 165 (medians) |
| project: A's decode on the workspace's other files | -.005 / -.004 | +2.7% / -4.3% | -1.2% / -0.9% |
| folder: the same, same folder only | -.010 / -.004 | -5.2% / -1.4% | -2.5% / -0.7% |
| file, work entry: A's decode on this file | -.010 / +.012 | +1.6% / -1.5% | +1.3% / +0.1% |
| file, read entry: A's prompt routing on this file | +.005 / +.007 | -4.7% / -7.7% | +0.3% / -1.6% |
| task: B's decode on the workspace's other files | +.008 / +.002 | +5.2% / +3.0% | +1.9% / -0.9% |
| kind: B's decode in the other workspace of the same kind | +.010 / -.008 | +6.9% / +3.5% | +2.6% / -2.6% |
| own: B's own decode routing (ceiling) | +.019 / +.020 | +12.3% / +12.4% | +7.5% / +2.8% |

The two base repetitions wrote identical texts and differ by 0.9% in tok/s over
the first 64 tokens and 0.7% over the reply. A placement changes the rounding
and so the text and the draft acceptance (.78 to .84 across modes), so a tok/s
difference of a few percent between modes is not all placement.

**What predicts a request's decode routing** (`overlap.py`: the share of
request B's decode rows that land on the top 32 experts per layer of a
predictor; code / prose):

| Predictor | Share |
| --- | --- |
| The request itself | .510 / .448 |
| Same workspace, same kind of request, other files | .436 / .365 |
| Other workspace of the same kind, same kind of request | .401 / .336 |
| Same workspace, other kind of request, other files | .328 / .228 |
| Same file, other kind of request | .315 / .239 |
| Same file, its read | .250 / .242 |
| Workspaces of the other kind (code for prose, prose for code) | .109 / .094 |

Reading:

- The file is the wrong key for the decode. What a reply routes to follows what
  is being written (tests, an explanation, a rewrite), far more than which file
  was read: the same request on a project in another language predicts better
  (.401) than another request on the same file (.315). A file's work entry
  learned from one kind of request does not help the next kind.
- The engine's own adaptive placement already serves .84 to .88 of decode
  routing from VRAM without any index. A perfect entry adds .02 and 12% over
  the first 64 tokens, 3 to 8% over a 256-token reply. That is the whole prize
  on this machine for placing before a request, and entries a real index could
  hold (same project and kind of request) got about half of it for code and
  none for prose.
- For reads the prize is 8% of the read at the median, and a folder entry gets
  most of it.
- Not tested here: steering swaps during a long decode, placement by a saved
  profile, and a second card.

Caveats: 12 files, 2 kinds of request per kind of text, one model. The two
kinds of request for code share a workspace's vocabulary, so "kind of request"
and "what the output looks like" are not separated.

## 2026-12-02 06:35 PST: baseline, read-ahead and read-ahead + prediction with the fast stop

Raw: `results/20261202T122810Z-faststop-h1` (04:28 to 06:22, engine `8827b750`,
`configs/matrix/faststop-h1.json`: B0, S1, S123, 3 reps, the 14 core sessions,
`max_round_trips` 16). `summarize.py` in the run folder prints the tables below
and takes other run folders as arguments. All 9 cells ran, 252 turns, none
failed. `cpu-other-processes.csv`: 682 samples, everything but the engine used a
median 1.10 of 32 cores (95th percentile 1.99, at most 3.11, a Windows service
for half a minute at 05:33). The card drew 16.3 W with 718 MiB in use before the
run and 16.9 W with 727 MiB after it: the desktop stayed asleep. No engine
restart and no "device wait timed out" in any server log.

Per config, the three reps together (84 turns each):

| Config | TTFT median | TTFT p90 | Turns over 500 ms | Wall per generated token | vs B0 | Decode tok/s | Hit | Requests | Checks | J/turn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 518 ms | 2,382 ms | 43 | 12.30 ms | | 202.5 | 0.818 | 331 | 177/177 | 1,383 |
| S1 (read-ahead) | 215 ms | 346 ms | 0 | 10.55 ms | -14.2% | 202.5 | 0.832 | 336 | 174/177 | 1,820 |
| S123 (+ prediction, tool cache) | 122 ms | 271 ms | 1 | 9.97 ms | -18.9% | 208.1 | 0.872 | 338 | 175/177 | 2,835 |

Per rep (wall per generated token, ms): B0 12.36, 12.36, 12.18; S1 10.51,
10.55, 10.60; S123 9.95, 9.92, 10.04. Summed wall: B0 381.6 s, S1 330.1 s
(-13.5%), S123 319.7 s (-16.2%).

Each turn paired with the baseline's same turn of the same rep (84 pairs),
median per-turn change:

| Config | First token | First token, % | Wall per generated token | Turns with a faster first token |
| --- | --- | --- | --- | --- |
| S1 | -304 ms | -68.9% | -10.7% | 80 of 84 |
| S123 | -394 ms | -76.7% | -15.2% | 79 of 84 |

First-token time by how the message was entered (median, ms; B0 / S1 / S123):
typed (36 turns) 533 / 193 / 119; pasted then an instruction typed (21)
2,355 / 272 / 126; typed with backspaces (15) 364 / 118 / 107; edited in the
middle (6) 311 / 216 / 282; sent at once (6) 228 / 239 / 240. Nothing is gained
when there is no typing time, as expected.

The first request of a turn (the one the user waits on): hit rate 0.717 / 0.743
/ 0.863 and 172.2 / 167.7 / 227.9 tok/s for B0 / S1 / S123; its prompt read
takes a median 425 / 81 / 53 ms.

What the fast stop changed, against `20261202T060454Z-clean-h1` (same sessions,
engine before the stop work):

- S123's slow tail is gone. Before: 11 of 56 turns over 500 ms to the first
  token, p90 914 ms. Now 1 of 84, p90 271 ms. Eight of the earlier eleven were
  turns whose own read took 44 to 410 ms and whose first token still came after
  0.6 to 1.2 s: the real request waiting for the speculator's request to end.
  No turn does that now (S123's slowest typed turn is 277 ms). One was the
  engine fault, which did not repeat. The other two are the next point.
- S1 and B0 did not move, as they should not: S1 p90 365 to 346 ms, wall per
  generated token 10.66 to 10.55 ms; B0 12.05 to 12.30 ms.
- Enter never waited more than 3 ms on speculative work in any turn.

The one slow S123 turn, and a defect behind it (not from the stop work; the
same turn was slow in both reps of the earlier run):

- pyml-qa-1 turn 1, rep 1: a pasted message of 13.6k tokens, first token after
  2,286 ms (the baseline's 2,488 ms). The read-ahead had read the paste, then a
  speculator run rode it, and after that the engine could no longer continue
  from the end of the read: every later draft read the paste again (four reads
  of 13.6k to 14.0k tokens, 2.1 to 2.8 s each), and Enter came while the last
  speculator run was going, so the real request read it a fifth time.
- Cause, from the engine's code and the token counts: the model's running state
  cannot be cut back to an arbitrary token, so a request continues either from
  the live state or from a saved checkpoint. A speculator run moves the live
  state past the draft, so the next draft needs the checkpoint the read took at
  its end. The chain holds `--prompt-cache` checkpoints (6), and a read's
  checkpoint is the first to leave when the chain is over (commit `78fe91c3`,
  "a draft never costs a turn its place"). With the root and five turn
  checkpoints in the chain, the read's checkpoint leaves the moment it is
  taken; with four, it leaves when the speculator's own turn checkpoint
  arrives. The next draft then falls back to the last turn checkpoint, the end
  of the history, and reads the whole current message again.
- It needs a conversation with four or more earlier requests, which is every
  real conversation after its first turn or two. Here the sessions are two
  turns long: it happened in 4 of 84 S123 turns (pyml-qa-1 rep 1, whose first
  turn took 5 requests, and book-qa-1 in all three reps, 4 requests), and in
  the two pyml reps where the first turn took 3 requests it did not. The cost
  is bounded by the size of the current message: nothing for a typed sentence,
  the baseline's whole read for a paste.
- So S123's advantage on pasted messages is not safe in longer conversations
  until this is fixed, and two-turn sessions under-count it. The fix belongs in
  the engine: a request that rides a draft must leave the conversation as it
  found it. Not done yet.

Other things to know about these numbers:

- The reps are not three independent samples of the model's tool path. B0's
  rep 1 and rep 2 gave the same answer in all 28 turns (10,132 tokens each);
  S1's three reps agree in 27 or 28 of 28; S123's rep 2 and rep 3 agree in 20.
  In the earlier run the paths differed between reps (and the desktop woke up
  half way). So the spread between reps here is timing noise on one or two
  paths per config, which is why wall per generated token agrees to 1%.
- 5 failed checks, all the same turn: cpp-edit-1 turn 0 hit the cap of 16
  requests in S1 (all three reps, one path) and S123 (reps 2 and 3, one path);
  B0 answered it in 6 and 9 requests and S123 rep 1 passed. With one or two
  paths per config this cannot say whether read-ahead makes that turn longer.
  It did not fail in S1 in the earlier run.
- B0's median first-token time (518 ms here, 409 ms in the earlier run) sits
  between two groups of turns, about half under 500 ms and half between 0.8 and
  2.5 s, so it moves with a turn or two. The mean is steadier (898 and 850 ms).
- Energy per turn counts the typing time. S123 spends about twice the
  baseline's energy per turn (2,835 against 1,383 J): 201 speculator runs over
  84 turns, 3.5 s of thrown-away GPU work per turn. S1 costs 32% more.
- S123's speculator: 201 runs, 13 cut by a newer draft; of the files it
  predicted 0.52 were used (precision) and it named 0.70 of the files used
  (recall); the tool cache answered 45 calls and missed 211.
- S123 decodes the first request of a turn faster (227.9 against 172.2 tok/s)
  with a higher hit rate (0.863 against 0.717): the speculator's own decode, in
  the same conversation, moves the experts in before the real request.

Read: read-ahead removes most of the wait for the first token (median 518 to
215 ms, and no turn over half a second), and adding prediction and the tool
cache takes it to 122 ms and 19% less wall time per generated token, at twice
the energy. With the fast stop the combination no longer has slow turns of its
own, except the paste case above.

## 2026-12-02 07:55 PST: a request that rides a draft leaves the conversation as it found it

The defect of the entry above, fixed in the engine (`160ffb57`,
`serve: fork=1 leaves the conversation as the request found it`) and the
harness (`de41ad7`: the speculator's request sends `"fork": true`).

What a fork does: it takes no checkpoint of its own; before its prompt is read
the engine saves the running state where it starts (unless the chain already
holds a checkpoint there), and when it ends or is stopped the engine mounts
that state again and drops whatever the request added past it. The live
conversation is then the draft's end once more, so the next draft and the real
request read on from it whatever the cache holds. The speculator's decode still
teaches the adaptive tier. It is a hint, not a condition: a model without it, or
an engine that batches, runs the request as before. Other designs considered and
not taken: letting a draft's checkpoint push out a turn's (it breaks the rule
that typing never costs a finished turn its place, and at a small cache it costs
the only turn checkpoint), and extra places for draft checkpoints outside the
count (page-locked RAM for every user, also those who never send a draft).

Checks: `draft_checkpoint_test` has a new case with a full chain (two turns,
`--prompt-cache 2`): a fork reuses the draft's end, the same fork asked again
reuses the same and writes the same tokens (the state it returns to is the one
it started from), a fork stopped at once also returns, the next draft and the
message read on from the draft, and the turn boundaries are still there. It
passes, with `prompt_stop_test`, `conv_cache_test`, the server's 219 unit tests
and the harness's 76. `prompt_read_test` failed once in three runs at "first
token after a read differs from the prompt alone" (token 5 against 198 on its
synthetic prompt) and passed twice; that check has no fork in it and compares
one greedy token whose experts run on the CPU or the GPU depending on timing.
Flaky since the kept loan, not looked at further.

Whole sessions: `results/20261202T145719Z-fork-h1` (06:57 to 07:47, B0 and S123,
2 reps, same sessions and cap; 4 cells, 112 turns, none failed; other processes
a median 0.89 cores, at most 3.21; the card 15.7 W and 727 MiB before, 20.3 W
and 727 MiB after).

| S123's speculator request | Turns | Turns that read a paste again | Turns over 500 ms | Slowest paste | TTFT median | p90 | Wall per generated token | vs B0 of the same run | Checks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Moves the conversation on (run before) | 84 | 4 | 1 | 2,286 ms | 122 ms | 271 ms | 9.97 ms | -18.9% | 175/177 |
| A fork | 56 | 0 | 0 | 341 ms | 116 ms | 237 ms | 9.50 ms | -16.3% | 118/118 |

- The two sessions that met the condition (first turn of 5 and of 4 requests)
  now read their pasted message once: drafts after a speculator run reuse
  19,558 of 19,570 tokens where they reused 5,616, and the real request reads
  15 tokens. S123's slowest turn is 450 ms (a message edited in the middle).
- Paired with the baseline's same turn: first token -426 ms (-79.0%) at the
  median, wall per generated token -14.5%, a faster first token in 53 of 56.
- The whole second run is faster than the first, baseline included: B0 11.36
  against 12.30 ms per generated token, 210.7 against 202.5 tok/s, and the same
  13,659-token read at 6,252 to 6,377 tok/s against 5,750 to 5,950. The
  baseline has no fork in it. Cause not found (same card temperature, the
  engine's CPU use a little higher, 3.1 against 2.8 cores). So the rows above
  are each against their own run's baseline, and the two runs are not compared
  on absolute time.
- In this run the two reps differ in every turn's answer (0 of 28 identical,
  both configs), unlike the run before. Whether reps repeat is itself not
  stable.
- cpp-edit-1 turn 0, which hit the request cap in S1 and S123 in the run
  before, passed in both S123 reps here: that failure was the path, not the
  feature. The 2 failed checks are one baseline turn (general-edit-1 turn 1,
  rep 2) that wrote the wrong date.
- A quarter of the speculator's runs are wasted for a plain reason: 32 of 134
  (49 of 201 in the run before) end "malformed", and every one of them stopped
  at the cap of 256 tokens with its JSON unfinished. Raising the cap or
  shortening the reply would recover them. Not done.

Read: read-ahead + prediction + tool cache now has no slow turn of its own in
these sessions, with a pasted message or without.

## 2026-12-02 15:00 PST: the per-file index again: edits, how much to place, and the kind of work

Raw: `results/per-file-2026-12-02/` (`editplace*.json`, `workplace-top192.json`,
`workplace-top128.json`, `kindsig.json`, each with its log, its engine logs and
its `*-cpu-other-processes.csv`; `workplace.py` gained `--set`, `--tag`,
`--routes`, `--base-again` and `--extra`). Engine `160ffb57`, the engine's pipe,
one card, adaptive tier on. The user asked for these: an edit after an edit was
never tested, and the 04:45 entry's "ceiling" placed 32 experts a layer of the
192 the card holds.

**The 04:45 conclusion was too strong.** "A perfect entry adds .02 and 12% over
the first 64 tokens" is what a 32-a-layer placement can do, not what knowing
ahead can do. A request's own top 32 a layer hold 51% of its decode rows.

**Set 2: an edit after a different edit of the same file** (`--set edit`; code:
"add input validation ..." then "split the longest function ..."; prose:
"tighten the first three paragraphs" then "edit the weakest three paragraphs").
The baseline hit rate of a code edit is .78, against .86 for writing tests: an
edit has more to gain.

**How much to place.** The request's own routing, placed before it, by size.
Whole-reply tok/s, mean of 18 requests (6 files, 3 runs), base of the same run:

| Placed first | Code, set 1 | Code, set 2 | Prose, set 1 | Prose, set 2 |
| --- | --- | --- | --- | --- |
| nothing | 182 | 169 | 153 | 148 |
| own, 32 a layer | 198 | 172 | 164 | 151 |
| own, 64 | 195 | 189 | 165 | 157 |
| own, 128 | 226 | 197 | 169 | 153 |
| own, 192 (every slot) | 220 | 179 | 180 | 136 |

128 a layer is the best size for code in both sets and beats 192 in three of the
four columns; for prose the best size is 192 in set 1 and 64 in set 2, within
the spread of each other. Hit rate at 128: code .860 to .906 and .781 to .851.

**Entries an index can hold, at 128 a layer** (a run of their own, 13:50 to
14:31, with its own base; whole-reply tok/s, mean of 18; in brackets the mean
paired difference and its standard error):

| Placed first | Code, set 1 | Code, set 2 | Prose, set 1 | Prose, set 2 |
| --- | --- | --- | --- | --- |
| nothing | 171 | 166 | 152 | 154 |
| project: request A on the project's other files | 193 (+22 ± 8) | 187 (+20 ± 4) | 152 (+1 ± 3) | 161 (+7 ± 3) |
| folder: the same, same folder | 191 (+21 ± 7) | 187 (+21 ± 5) | 145 (-7 ± 8) | 157 (+3 ± 3) |
| file: request A on this file | 180 (+10 ± 10) | 180 (+14 ± 5) | 144 (-7 ± 8) | 152 (-2 ± 6) |
| task: request B on the project's other files | 193 (+22 ± 8) | 195 (+29 ± 7) | 155 (+3 ± 4) | 163 (+9 ± 2) |

At 192 a layer (12:17 to 13:46): task 210 / 188 / 173 / 153 against a base of
182 / 169 / 153 / 148; kind (request B in the other project of the same kind)
212 / 178 / 171 / 152; project 200 / 156 / 154 / 145; folder 205 / 176 / 155 /
148; file 189 / 167 / 163 / 130; the file's read 178 / 164 / 162 / 149.

Reading:

- Knowing ahead is worth 28 to 44 tok/s on a 256-token code reply (17 to 24%)
  with a perfect entry at 128 a layer, and 20 to 29 with an entry an index can
  hold. Prose gains 5 to 17 with a perfect entry and little with a real one.
- The entry that works is keyed by the kind of work. Same kind of request on
  other files, or in another project, beats this file's own entry from a
  different request at both sizes. For code the project's and the folder's
  entries do as well as the same-kind one in set 1 and a little less in set 2.
- The file's own entry is not better than the folder's or the project's in any
  column. The file's read entry does nothing for decode.
- A wrong entry costs more the more is placed: at 192 the project's entry lost
  13 tok/s on code edits and the file's 18 on prose edits; at 128 neither did.

Noise, and what is odd:

- These runs are noisier than the 04:45 one. The user was at the machine for
  the first of them, and a Backblaze upload worker (`bztransmit`) kept running
  after its service was stopped; other processes used a median 2.3 to 2.8 cores
  (1.2 overnight). Base repetitions wrote the same text for 0 to 3 of 12
  requests (12 of 12 at 04:45), and a base request's whole-reply tok/s varied by
  3.5 to 15 (sd) between repetitions. A difference under about 10 tok/s is not
  one. `bztransmit` was stopped at 14:35.
- The own entry at 192 is slower than at 128 with a higher or equal hit rate in
  two columns, and the 12:00 run at 32 a layer has own below the file's entry on
  tok/s with the best hit rate. Placement changes the text and with it the draft
  acceptance; tok/s is not a pure function of the hit rate.
- Prose set 2, own at 192: 136 against 148 with nothing placed (sd of the
  difference 48 over 18 requests): a few very slow requests. Not examined.

**Can the kind be told from the draft?** (`kindsig.py`.) The seven asks above
and four rewordings of each, read as drafts with no file (17 to 28 tokens). A
reworded ask's nearest original, by the cosine of the two reads' routing, was
the ask it rewords in 28 of 28 (mean likeness to its own kind .868, to another
kind .694; with the mean over all asks taken out .527 against -.110). By word
and word-pair counts: 27 of 28. Seven kinds and wordings written by the
experimenter: the signal is there; whether real messages fall into kinds is not
shown by this.

Done on this evidence:

- Engine `c1177955`: the index keeps and places 128 a layer (was 64), and a
  `fork` request teaches it nothing (the speculator's reply is a prediction, not
  the project's work).
- Harness: `S16F` (read-ahead, the index with its per-file lookup) and `S123F`
  (the same under prediction and the tool cache). `index-files-h1.json`: B0, S1,
  S16, S16F, S123, S123F on the 28 sessions, 2 reps, started 14:41.
- Next: signatures of the benchmark's own messages read inside a conversation
  (`sigstudy.py`), then kinds of work in the server's index.

## 2026-12-02 19:25 PST: whole sessions with the index, alone and under prediction

Run `20261202T224155Z-index-files-h1` (14:41 to 19:14, engine `c1177955`, the
index at 128 a layer). Six configs on the 28 sessions (each workspace visited
twice), 2 reps in mirrored order: B0, S1 (read-ahead), S16 (S1 + the index,
project entry), S16F (S1 + the index with its per-file lookup), S123
(read-ahead, prediction, tool cache), S123F (S123 + the index with its per-file
lookup). Other processes used a median 1.0 core (p90 1.9): the quietest run so
far. `summarize.py` in the run folder prints everything below.

672 turns ran. 7 failed, each on a tool call the model wrote as broken JSON
(HTTP 400; one in a baseline cell too). The 4 (session, turn) pairs that failed
anywhere are left out of every config: 104 turns per config.

| | B0 | S1 | S16 | S16F | S123 | S123F |
|---|---|---|---|---|---|---|
| first token, median ms | 352 | 218 | 176 | 182 | 124 | 120 |
| first token, 90th pct ms | 1483 | 339 | 306 | 310 | 248 | 210 |
| first request of a turn, tok/s | 164 | 176 | 192 | 200 | 216 | 230 |
| first request, VRAM hit rate | .725 | .730 | .792 | .808 | .842 | .868 |
| requests after a tool call, tok/s | 207 | 207 | 210 | 206 | 206 | 204 |
| every request, tok/s | 199 | 202 | 207 | 205 | 207 | 208 |
| every request, tok/s, rep 1 / rep 2 | 202 / 196 | 204 / 200 | 203 / 211 | 208 / 202 | 212 / 203 | 205 / 211 |
| wall per turn, s | 4.65 | 4.16 | 4.01 | 4.06 | 4.15 | 4.07 |
| energy per turn, J | 1548 | 1651 | 1637 | 1647 | 2387 | 2414 |
| checks passed of 186 | 184 | 184 | 183 | 182 | 183 | 184 |

Differences with a 95% interval from resampling the 52 (session, turn) pairs:

| | first request tok/s | first request hit rate | first token ms | every request tok/s |
|---|---|---|---|---|
| S16 against S1 | +15 [6, 26] | +.061 [.038, .087] | -41 [-67, -12] | +5 [-1, 12] |
| S16F against S1 | +24 [14, 34] | +.078 [.056, .100] | -36 [-59, -3] | +3 [-2, 9] |
| S16F against S16 | +9 [1, 15] | +.016 [.006, .026] | +6 [-18, 34] | -2 [-8, 4] |
| S123 against S1 | +40 [19, 68] | +.112 [.085, .140] | -94 [-121, -60] | +5 [-3, 14] |
| S123F against S123 | +14 [3, 26] | +.026 [.012, .044] | -6 [-14, 4] | +1 [-7, 6] |
| S123F against B0 | +67 [45, 94] | +.143 [.115, .169] | -234 [-277, -190] | +9 [2, 15] |

Reading:

- The index does what it was built for on the request it can reach. A placement
  made while the user types serves the first request of the turn: 176 to 192
  tok/s with the project entry, 200 with the per-file lookup, and the hit rate of
  that request from .730 to .792 and .808. It also takes about 40 ms off the
  first token: the experts the first tokens need are already on the card.
- It stacks with prediction. Prediction alone lifts the first request to 216
  tok/s at a hit rate of .842 (the likely reason: the speculator's reply to the
  draft drags the adaptive placement toward the coming turn; not tested apart
  from the tool cache); the index on top gives
  230 and .868. From the baseline to everything on, the first request of a turn
  goes from 164 to 230 tok/s and its first token from 352 to 120 ms.
- The per-file lookup is a little better than the project entry on the first
  request (+9 tok/s, +.016 hit) and not on anything else.
- Over a whole turn none of it shows. The first request is 14 to 16% of a turn's
  tokens; the requests after a tool call run at 204 to 210 tok/s in every config
  with a hit rate of .85 to .87, and no placement is made for them. Every-request
  tok/s differs between repetitions of one config by 4 to 9, as much as the
  configs differ from each other.
- By kind of session, first request: qa 155 / 169 / 183 / 186 / 246 / 243, edit
  176 / 187 / 213 / 219 / 212 / 249, write 156 / 171 / 189 / 204 / 215 / 217
  (B0 to S123F). The index gives edits the most without prediction.
- On the second visit to a workspace the index has more to go on: first request
  160 (S1) against 191 (S16) and 210 (S16F); first visit 182 against 192 and 197.
- The index costs no measurable energy (1637 and 1647 J a turn against 1651);
  prediction is where the energy goes.
- Placement work: S16 made 21 placements a cell (33,600 experts, 5.3 s); S16F
  182 to 201 (73,700, 11.8 s, 127 to 145 of them cut short by the next request);
  S123F 230 to 257 (141,000, 22.4 s).

Odd:

- Baseline energy per turn: 1733 J in rep 1 (first cell, 14:41) and 1363 in
  rep 2 (last cell, 18:50). The other configs' repetitions agree to within 130 J.
  Not examined; the card also drives the desktop, and its idle draw is in every
  turn's energy.
- Wall time per generated token says S123F is slower than S123 (9.90 against
  9.26 ms) while its wall per turn is lower. S123 happened to write longer
  replies (46,600 tokens against 42,800); wall per token is not comparable
  across configs whose replies differ in length, and wall per turn is given
  above instead.
- The one session with no file gives 4 turns a config: its row is noise.

**Signatures of the benchmark's own messages** (`sigstudy.py`, 19:15;
each of the 56 session messages and the 35 asks of `kindsig.py` read as a draft
inside a conversation whose system prompt is already read, whole and cut to its
first half). `draft=1 route=NAME` works on the engine as it is.

- The asks, now read inside a conversation: nearest other ask is of its kind in
  35 of 35 (likeness, same kind against other kind, median .862 against .703).
- Session messages, with the session's label (qa, edit, write, nofile) as the
  kind: same kind .645 against .580 at the median, heavily overlapping; the
  nearest other message has the same label for 88%, and is from the same
  workspace for 45%. The labels are coarse, so this bounds nothing, but real
  messages do not fall into tight groups the way reworded asks do.
- A half-typed message's nearest whole message is itself for 98% (likeness to
  itself .87 at the median): the signature settles early in the typing.
- With the mean taken out, same-label session messages sit at .075 against
  -.085: a fixed threshold on that scale (the .30 the first draft of the kinds
  lookup used) would match almost nothing but rewordings.

What follows for the lookup: no hard kinds. Keep the last requests of a project
as records (the draft's signature, the reply's routing) and place a blend of
their routing weighted by how alike their signature is to the draft's. With
nothing alike it is the project entry, which already works; with a near match it
is the same-kind entry.

## 2026-12-02 20:35 PST: which entry predicts a reply, measured on traced sessions; the lookup that came out of it

Before building the blend, a check that it would be better than the project
entry, on real sessions and without a 4.5 hour grid per idea.

**Collection.** A server from the worktree `basalt-speculative-kinds` with a
temporary trace in the index (never committed): for every learned request, what
the read of the user's message routed to (its signature, from the drafts) and
what the reply routed to; in the second cell also every prediction (a `fork`
request). Two cells of the 28 sessions: `20261203T032351Z-kinds-collect-h1`
(S16K as it was then, read-ahead + index, 19:23 to 19:46, 231 requests in 56
turns) and `20261203T034605Z-kinds-collect-predict-h1` (S123K, with prediction,
19:46 to 20:08, 260 requests and 100 predictions). Traces and the script:
`results/kinds-2026-12-02/` (`study.py`, `trace-s16k/`, `trace-s123k/`).

**The study.** Each request is a target in the order it ran; every predictor
sees only what ran before it and names 128 experts a layer; the score is the
share of the reply's routing on the named experts (1.0: everything the reply
used was named).

For the reply that opens a turn (49 targets a cell that have an earlier turn in
their project):

| names the experts of | first cell | second cell | second cell, the 40 turns with a prediction |
|---|---|---|---|
| the reply before it in the project (about what the card holds) | .457 | .465 | |
| the files in play (the per-file lookup's blend) | .736 | .721 | |
| the speculator's latest reply to the draft | | | .723 |
| the project entry (every earlier reply, rate 0.2) | .771 | .748 | .756 |
| the nearest earlier turn by draft signature | .770 | .747 | |
| the earlier turns of the project, weighted by signature | .790 | .771 | |
| the opening replies of the project only | .796 | .773 | |
| the opening replies of every project | .800 | .779 | |
| the two together over a quarter of the project entry | .815 | .794 | .799 |
| those and the speculator's latest reply | | | .814 |
| everything: those, the first replies of every project weighted by signature, the speculator's latest reply where there is one | .822 | .815 | .824 |
| the reply's own routing | .969 | .967 | .966 |

Paired differences: the two opening entries against the project entry
+.044 ± .009 and +.046 ± .011; the signature blend on top of them +.007 (first
cell, .815 to .822); the prediction on top of them +.015 and both +.025 (second
cell, the 40 turns).

For a reply after a tool call (155 and 178 targets): the project entry .732 and
.736, its own routing .925 and .921, the reply before .673 and .681, and every
other entry below the project's. At 192 a layer (every slot) the project entry
names .850; the engine's own placement reaches a hit rate of .85 to .87 on
these requests in the grid.

Reading:

- The reply that opens a turn routes unlike the reply before it (.46). That is
  the first-request penalty of the grid (hit .73 against .85 later), and it is
  why a placement while typing pays.
- The kind of work that matters in real sessions is the place in the turn. An
  entry learned from opening replies alone beats the project entry by 4 to 5
  points and needs no signature.
- The draft's signature is worth 1 point here. It told reworded asks apart 35 of
  35 (`sigstudy.py`); real messages are not rewordings of each other.
- The per-file blend is worse than the project entry by 3 points. (The grid had
  S16F a little ahead of S16 on the first request, +.016 hit; the server's
  lookup also falls back to folders and places after tool calls, which this
  study does not model. Not resolved; the second grid has S123F again.)
- The speculator's reply does not route like the turn it predicts (.72, below
  the project entry): it writes a JSON list of guesses, the turn writes prose
  and a tool call. It adds 1 point in the sum. That prediction lifts the first
  request in the grid (hit .84) is then mostly the adaptive tier moving during
  the speculator's decode toward the project's recent work, not toward this turn.
- No entry reaches the reply's own routing; .82 against .97. The rest is the
  request itself. The one thing that would know it ahead is the real reply to the
  draft, run speculatively instead of the JSON prediction: not built, noted.
- Steering the placement during the reply from index entries cannot win for the
  requests after a tool call: no entry names more than the adaptive tier already
  holds. The promised steering step is dropped on this evidence.

**Built** (engine `d6f15e4b`, on `basalt-speculative`; switch
`--expert-index-kinds`, off by default): the index learns an opening vector per
project and one over every project (`general/`), keeps the last 64 opening
replies with their message's signature (a draft's read writes a route file for
it), and remembers a session's latest `fork` routing. A draft, a session-open
announce and the end of a `fork` place the "everything" sum above. A placement
is "kept" when it asks for exactly the experts placed last. The hard kinds of
the first draft (centred likeness, thresholds) are gone. 57 index tests pass;
of the whole server suite 8 fail the same way on the tree before (Windows-only
cases in test_death_note, test_lifeline, test_protocol_facts,
test_totals_paths) and 3 more failed once under load and were not seen again.

Harness: `S16K` and `S123K` are the index with this lookup and without the
per-file one; a placement's level can be "kinds". Smoke (S123K, 3 sessions):
placements of 1,500 to 2,400 experts in 240 to 375 ms.

**Running:** `index-kinds-h1.json`, started 20:31: S1, S16, S16K, S123, S123F,
S123K on the 28 sessions, 3 reps, about 7 hours.

## 2026-12-03 04:50 PST: the second grid stopped after one repetition; Prediction++ built; a spoiled cell and why

**The second grid** (`20261203T043140Z-index-kinds-h1`) finished repetition 1 of
five of its six configs (56 turns each, none failed) and was then paused for
the user's own use of the GPU; the user decided it need not be finished. S123K
has no clean cell in it (two attempts interrupted by the pause, a third spoiled,
below). Repetition 1, the request that opens a turn and the rest:

| config | first token, median | first reply | its VRAM hit | later replies | every reply | energy per turn | total, 56 turns |
|---|---|---|---|---|---|---|---|
| S1 read-ahead | 178 ms | 167.3 tok/s | .735 | 209.7 tok/s | 202.8 tok/s | 1918 J | 292.1 s |
| S16 + project entry | 192 ms | 182.8 | .796 | 204.7 | 201.2 | 1785 J | 255.1 s |
| S16K + lookup by place in the turn | 175 ms | 207.2 | .857 | 206.1 | 206.3 | 1855 J | 262.8 s |
| S123 read-ahead + prediction | 127 ms | 224.5 | .843 | 202.4 | 205.2 | 2474 J | 240.5 s |
| S123F + per-file lookup | 123 ms | 230.5 | .870 | 207.3 | 210.3 | 2613 J | 254.6 s |

The lookup by place in the turn does without prediction what the project entry
did not: the opening reply at 207 tok/s against 183 (project entry) and 167
(read-ahead), at read-ahead's energy. One repetition: the first grid's two
repetitions of one config differed by up to 10 tok/s on this figure. Replies
after a tool call are the same in every config (202 to 210 tok/s), as before.
Total time over the 56 turns follows the model's tool path more than the
config (read-ahead alone 292 s here, 4.25 s a turn in the first grid against
5.22 s here), which is why it is not a headline figure.

Odd and not explained: energy per turn is higher than in the first grid for
the same configs (S1 1918 J against 1651 J). A suspect, not checked yet: the
card's idle draw. It read 51 to 55 W with the desktop in use and 18 W some
minutes after the user left (display asleep, 1162 MiB held by other
processes); a turn's energy window includes its typing time, so 35 W of idle
draw is a few hundred joules a turn. `power.csv` of both runs has the idle
stretches between cells to check this against.

**Per-file entries on top of the lookup** (offline, `study.py` on the first
trace, a predictor added: the lookup's sum with the entries of the files in
play laid over it as the per-file lookup weighs them): .821 against .822 for
the opening reply, .729 against .725 after a tool call. Nothing, on projects
of one kind of file. A project that mixes kinds (code and a docs folder) is the
untested case; the user asked for one.

**A spoiled cell, kept as a lesson.** The resume at 04:34 (S123K r1) started
when the user handed the machine over, and something of theirs was still
running: other processes held 1773 MiB on the 5090 at launch and 1233 MiB ten
minutes later, and the CPU log's busiest other process until 04:38 was a
`grep` filtering another session's job output. The cell's first 17 replies
decoded at 73 to 142 tok/s (150 to 260 in every earlier cell), then at 04:36:14
the engine reported `verify: a device wait timed out`, exited, and the server
restarted it; one turn failed and the next waited 44 s for its first token. At
04:37:45 Windows started "Optimize drives" (the machine had gone idle), one
full core. The cell was stopped and its records kept as aborted. Before the
next launch: maintenance stopped (`MSchedExe.exe Stop`), no process above 0.2
cores, the 5090 at 1162 MiB and 18 W. Rule added to the routine: read the CPU
log and the first replies' speed of a cell before trusting it, and check for
idle-time maintenance when the machine is left alone.

**Prediction++** (the user's name for it; they had assumed prediction already
worked this way). The speculator answers a draft with a JSON list of guesses,
and the trace study showed that list routes unlike the turn it predicts (.72,
under the project entry). Prediction++ sends the real request for the draft
instead: the same messages, tools and parameters the turn would send at Enter,
as a `fork` (the conversation is left as it was found), capped at 256 tokens
like the speculator. Nothing is appended to the draft, so it reads nothing the
ahead read did not. Three things come of it: the adaptive tier moves toward the
real opening reply while it decodes; the server takes its routing as the
session's prediction and the lookup places it (the engine already does this for
any `fork`); and its read-only tool calls are run ahead with their exact
arguments into the tool cache (writes are never run, a call cut by the cap has
no arguments to run, the toolbox's deny rules apply as for the agent). Harness
only, no engine change: `SpecConfig.rehearse` (S7), configs `S137`
(read-ahead + Prediction++ + tool cache) and `S137K` (with the lookup). Not
built: serving the rehearsed reply itself when the final message equals the
draft; that needs the server and waits for a measurement of this version.
110 harness tests pass (7 new).

Smoke on the engine as it is (`20261203T124320Z-predictpp-smoke-h1`, S137K, 3
sessions, 6 turns, none failed; too few for a figure, enough to see it work):
a rehearsal is 23 to 72 tokens and 150 to 510 ms (a speculator run is 256
tokens and over a second); 12 rehearsals finished and 1 was cancelled by Enter.
On the five turns that had a finished rehearsal the opening reply ran at 214 to
314 tok/s with a hit rate of .92 to .94; on the one that had none, 194 tok/s
and .862. The tool cache answered 4 of 43 lookups: a rehearsal of a half-typed
message calls tools the finished message does not. One turn (book-qa-1 turn 1)
ran into the 16-request limit and failed both checks, where the five cells
above took 3 to 6 requests and passed; one turn says nothing, the full cells
will.

**The placement size follows the card** (engine worktree
`basalt-speculative-kinds`, not committed yet): a placement asks for two thirds
of the VRAM slots a layer has, rounded up, at most the 128 a vector keeps. The
5090 has 9179 slots here, 191 a layer, so it still asks for 128; a card with 81
a layer would ask for 54 where the fixed 128 would have asked for more than it
holds. Whether two thirds is the right share on a small card is not measured.
58 index tests pass (1 new).

**Running**, 04:49: `predictpp-priority-h1.json` on the 5090, S123K and S137K,
2 repetitions each (order S123K, S137K, S137K, S123K), about 92 minutes. Next:
`predictpp-array-h1.json` (B0, S1, S16K, S123, S137, 2 repetitions), then the
5060 Ti alone.

## 2026-12-03 06:45 PST: prediction against Prediction++ under the lookup, 5090

Run `20261203T124752Z-predictpp-priority-h1`, the 28 sessions, 2 repetitions,
16 requests a turn, order S123K, S137K, S137K, S123K. 224 turns; two failed,
both in S137K and both the known failure (the model wrote a tool call whose
JSON the server could not parse: rust-edit-2 turn 1 in r1, book-write-1 turn 1
in r2), and both are left out of every cell, so each cell is 54 turns.
`summarize.py` in the run folder (the figures of `index-files-h1`'s script,
plus what the prediction requests did), output in `summary.txt`.

| | S123K r1 | S123K r2 | S123K | S137K r1 | S137K r2 | S137K |
|---|---|---|---|---|---|---|
| first token, median ms | 107 | 113 | 109 | 134 | 109 | 115 |
| first token, 90th percentile ms | 179 | 189 | 184 | 250 | 255 | 255 |
| opening reply, tok/s | 284.1 | 240.3 | 257.6 | 293.7 | 284.1 | 289.0 |
| opening reply, VRAM hit | .903 | .898 | .901 | .918 | .916 | .917 |
| later replies, tok/s | 200.9 | 197.3 | 199.2 | 202.5 | 206.4 | 204.5 |
| every reply, tok/s | 207.9 | 203.0 | 205.4 | 211.2 | 213.3 | 212.3 |
| wall ms per generated token | 9.77 | 9.66 | 9.71 | 9.39 | 9.96 | 9.68 |
| requests | 232 | 216 | 448 | 236 | 259 | 495 |
| generated tokens | 24817 | 23561 | 48378 | 24986 | 26092 | 51078 |
| wall time of the turns, s | 242.4 | 227.6 | 470.0 | 234.5 | 260.0 | 494.5 |
| energy per turn, J | 2904 | 2532 | 2718 | 2029 | 2132 | 2080 |
| checks passed | 95/97 | 94/97 | 189/194 | 96/97 | 91/97 | 187/194 |

What the prediction requests did, per turn:

| | S123K (speculator) | S137K (rehearsal) |
|---|---|---|
| requests sent | 2.06 | 1.94 |
| finished | 1.25 | 1.83 |
| tokens of a finished one | 194 | 58 |
| time spent in them, ms | 3414 | 615 |
| tool calls run ahead | 2.94 | 1.66 |
| tool-cache hits / lookups | 63/386 | 58/406 |
| turns with a finished one before Enter | 77 of 108 | 90 of 108 |
| opening reply with one, tok/s and hit | 264.3, .905 | 299.9, .929 |
| opening reply without, tok/s and hit | 243.4, .889 | 232.8, .859 |

Reading it:

- The opening reply is where the two differ: 289.0 tok/s at .917 against 257.6
  at .901. A rehearsal is a third of the speculator's length and finishes
  before Enter on 90 turns of 108 where the speculator does on 77, so more
  turns start with their routing already forecast; and what it forecasts is the
  reply itself, not a JSON object about it (299.9 and .929 on the turns that
  had one, against 264.3 and .905).
- First token: the medians are the same within the repetitions' spread (109 and
  115 ms); the 90th percentile is longer under the rehearsal (255 against
  184 ms). Not explained yet. The first request reads its prompt in 80 ms
  against 67 ms on average, which points at turns where Enter found a rehearsal
  still decoding; to check per turn.
- Later replies and every reply: 204.5 and 212.3 tok/s against 199.2 and 205.4.
- Wall time is not lower: 494.5 s against 470.0 s, because S137K's cells made
  more requests (495 against 448) and more tokens. Per generated token the two
  are the same (9.68 and 9.71 ms). The request count moves between repetitions
  of one config by as much (216 to 232, 236 to 259), so this is the sessions
  taking different paths, not the configs.
- Energy: 2080 J a turn against 2718 J. The speculator decodes 3.4 s a turn
  while the user types, the rehearsal 0.6 s.
- The rehearsed opening reply made exactly the tool calls of the real opening
  reply on 18 of the 90 turns that had one, and the tool cache answered no more
  under the rehearsal than under the speculator (58 of 406 against 63 of 386).
  Running the reply's own calls ahead is not what pays here; the routing is.
  Most rehearsals finish on a draft that is not the final message.
- Checks: 187 of 194 against 189 of 194. S137K r2 passed 91 of 97; to look at
  which turns before reading anything into it.

Odd, and flagged: S123K's opening reply is 284.1 tok/s in r1 and 240.3 in r2
at the same hit rate (.903, .898). r2 was the run's last cell.

**Not a clean run by the rule.** Windows' idle maintenance started the drive
optimizer again by itself (it was stopped by hand before the run): 04:56:36 to
04:59:34 and 05:06:46 to 06:06:46, one core of 32 in a `svchost`, on drives the
model is not on (event log: Defrag 258/264, Maintenance 800). The cells ran
04:49 to 05:12 (S123K r1), 05:12 to 05:35 (S137K r1), 05:35 to 05:59 (S137K
r2), 05:59 to 06:20 (S123K r2), so both S137K cells ran under it in full and
the S123K cells in part; the load fell more on the config that came out ahead.
The CPU log also shows `grep` at 0.2 to 0.6 cores from 04:48 to 05:07 and from
06:06 to 06:20: 19 `tail | grep` pipelines left by other sessions of the user's
on other projects' logs, not started by this work and not stopped by it. From
this run on a guard loop checks every 20 s whether `defragsvc` runs and stops
the maintenance when it does (`work/maintenance-guard.log` records each stop).

Committed just before this entry (`8830e1c`): the mixed workspace (`fixtures/workspaces/mixed`,
the cpp library with a six-chapter handbook and prose release notes, 8 sessions
of 2 turns that go between docs and code, reached by listed ids only; matrix
`mixed-h1.json`: S1, S16, S16F, S16K), CONTRACT's rows for S16F, S123F, S16K,
S123K, S137, S137K and S7. 350 harness tests pass.

**Running**, 06:42: `predictpp-array-h1.json`, B0, S1, S16K, S123, S137, 2
repetitions, about 3.8 hours.

## 2026-12-03 10:40 PST: the seven configs on the 5090, on the same turns

Run `20261203T142541Z-predictpp-array-h1`: B0, S1, S16K, S123, S137, the 28
sessions, 2 repetitions, 10 cells, 06:25 to 10:25. 560 turns; four failed, all
the known failure and all in rust-edit-1 (both turns, in S137 r2 and in S1 r2,
the same parse error at the same column in both cells; turn 1 fails because
turn 0's malformed call is in its history). Pooled with the priority run of the
entry above by `summarize.py . ../20261203T124752Z-predictpp-priority-h1`: a
turn that failed in any cell of either run is out of every config (4 turns:
rust-edit-1 turns 0 and 1, book-write-1 turn 1, rust-edit-2 turn 1), so each
config is 104 turns, 2 repetitions of the same 52. Output in
`summary-with-priority.txt`; the run's own summary (108 turns a config) in
`summary.txt`.

| | B0 | S1 | S16K | S123 | S137 | S123K | S137K |
|---|---|---|---|---|---|---|---|
| first token, median ms | 412 | 191 | 146 | 117 | 119 | 107 | 114 |
| first token, 90th percentile ms | 1566 | 333 | 281 | 222 | 272 | 174 | 251 |
| opening reply, tok/s | 165.6 | 161.2 | 195.7 | 202.7 | 232.1 | 257.8 | 288.2 |
| opening reply, VRAM hit | .720 | .740 | .854 | .844 | .864 | .901 | .917 |
| later replies, tok/s | 202.7 | 203.9 | 201.6 | 204.8 | 209.4 | 197.6 | 203.8 |
| every reply, tok/s | 196.3 | 196.3 | 200.7 | 204.5 | 212.3 | 204.2 | 211.9 |
| wall ms per generated token | 11.27 | 10.17 | 10.03 | 9.99 | 9.80 | 9.75 | 9.62 |
| requests | 444 | 450 | 439 | 433 | 464 | 417 | 462 |
| wall time of the turns, s | 525.4 | 492.5 | 469.3 | 471.9 | 468.9 | 440.2 | 460.8 |
| energy per turn, J | 1443 | 1790 | 1819 | 2517 | 1992 | 2698 | 2055 |
| checks passed, of 180 | 175 | 172 | 172 | 179 | 177 | 175 | 173 |

The opening reply by whether a prediction request had finished before Enter:

| | turns with | tok/s, hit | turns without | tok/s, hit |
|---|---|---|---|---|
| S123 | 74 | 212.8, .863 | 30 | 183.6, .796 |
| S137 | 88 | 254.9, .894 | 16 | 161.1, .698 |
| S123K | 75 | 262.9, .904 | 29 | 246.0, .891 |
| S137K | 88 | 298.9, .928 | 16 | 228.5, .857 |

Reading it:

- The two repetitions of each config of this run agree (opening reply: B0
  164.1 and 166.9, S1 158.9 and 164.3, S16K 198.9 and 195.1, S123 207.0 and
  199.9, S137 232.6 and 233.2), which the priority run's S123K did not (284.1
  and 240.3). S123K's figure is the least certain in the table.
- The opening reply climbs with each thing that tells the engine what the reply
  will route to: nothing (165.6, 161.2), the lookup (195.7), a guess about the
  reply (202.7), the reply itself rehearsed (232.1), and the lookup with either
  (257.8, 288.2). The lookup and the rehearsal add to each other: 161.2 to
  195.7 by the lookup alone, to 232.1 by the rehearsal alone, to 288.2 by both.
- Without a finished rehearsal S137's opening reply is the baseline's (161.1 at
  .698): everything S137 gains comes from the rehearsal. Under the lookup the
  same turns still run at 228.5.
- The rehearsal finishes before Enter on 88 turns of 104, the speculator on 74
  or 75, with a quarter of the decode time (0.6 to 0.8 s a turn against 3.4 s)
  and 500 to 650 J a turn less.
- Later replies are the same in every config (197.6 to 209.4): nothing here
  acts after the opening reply.
- First token is set by the read-ahead (412 to 191 ms) and then by whatever
  shortens the first request's read (146 to 107 ms); the rehearsal's 90th
  percentile is the longest of the predicting configs (272 and 251 ms against
  222 and 174).
- Total time: 525.4 s for the baseline, 440.2 to 471.9 s for everything from
  S16K on; between those the request count (417 to 464) moves the total more
  than the configs do.
- Energy a turn is lowest for the baseline (1443 J): everything else works
  while the user types. Read-ahead adds about 350 J, the speculator another
  700 to 900 J, the rehearsal 200 to 240 J.

Hygiene of this run: the guard loop found `defragsvc` running at 07:28 to 07:43
and 09:28 to 09:43 and stopped the maintenance every 20 s; the CPU log shows
no process at a core in those windows (the service stays up idle for a
quarter of an hour). The other processes sum to about 1.1 cores of 32 through
the whole run, the same in every cell: the 19 `tail | grep` pipelines of other
sessions together 0.2 to 0.4, an updater for a few samples each hour.

## 2026-12-03 11:00 PST: the 16 GB card alone: what it took to start

Hardware profile H3: the same model and settings on the RTX 5060 Ti (CUDA
device 0, 16 GB, nothing else on it), the 5090 not used by the engine. With
H1's settings unchanged the server does not start. Six starts, each tried on
both cells of `smallcard-smoke-h3.json` (the five that never started left
nothing but logs and are not kept):

| page-locked experts | VRAM reserve | what the engine said |
|---|---|---|
| automatic, 63.52 GiB | 768 MiB | no pinned memory for the file read staging (256 MiB) |
| 60 GiB | 768 MiB | the same |
| 56 GiB (56.00 locked) | 768 MiB | copy to device 0: out of memory |
| automatic, 63.73 GiB | 2048 MiB | no pinned memory for the file read staging |
| 56 GiB (56.99 locked) | 2048 MiB | cannot select device 0 for the load |
| 50 GiB (50.99 locked) | 768 MiB | starts |

The card holds 3293 experts (8.48 GiB; 68.6 a layer, the 5090 holds 191), so
54.88 GiB of experts are left for RAM, where the 5090 run locks 56.19 GiB in
all. Somewhere between 57.4 GiB of page-locked memory (what an H1 start holds:
56.19 + 1.0 of free places + 0.25 of staging, and it runs) and 58.0 GiB (56.99
+ 1.0, and it fails) the driver refuses more, and after that every CUDA call
fails with whatever it was doing: the three different messages are one cause.
The machine has 160 GiB of RAM and 123 GiB free, so this is the driver's
ceiling, not the RAM. The engine's changelog names the case and the remedy, a
smaller `resident-budget-gib`. The VRAM reserve was not the cause (the start
that works uses H1's 768 MiB).

H3 therefore runs with `"resident-budget-gib": 50`: 19389 experts are held in
page-locked RAM, hottest first by the profile's rank, and the coldest of the
54.88 GiB (about 5 GiB of them) are read from the model file, which the system
keeps in its file cache after the first read (79% of the expert bytes pinned).
That is a condition of every H3 cell alike and belongs in every H3 table's
caption.

The start check that ran (`20261203T183412Z-smallcard-smoke-h3`, B0 and S137K,
cpp-qa-1 and book-qa-1, 4 turns each, all checks passed; a smoke test, not a
result): B0 77.9 tok/s over every reply at a VRAM hit of .505, opening reply
80.5 at .392, first token 2182 ms median (the first request reads its prompt
in 2068 ms on this card). S137K: 84.6 tok/s at .649, opening reply 109.3 at
.721, first token 260 ms.

## 2026-12-03 11:35 PST: what a placement can do on the 16 GB card

The size study of `per-file-2026-12-02/workplace.py` on the 5060 Ti
(`results/small-card-2026-12-03`, `smallcard.py`; 12 files of four workspaces,
one 256-token request each, 2 repetitions, a fresh engine per mode; `own`
places the request's own decode routing before it, the ceiling of any index).
Sizes: 23, 34, 46 and 69 experts a layer, a third, a half, two thirds and all
of the 68.6 slots a layer has.

With the engine as it was (`sizes.json`):

| | VRAM hit | tok/s, first 64 | tok/s, reply | wanted | in VRAM | moved | left out |
|---|---|---|---|---|---|---|---|
| nothing placed | .558 | 54.9 | 65.2 | | | | |
| own, 23 a layer | .564 | 57.0 | 66.3 | 1104 | 474 | 175 | 455 |
| own, 34 | .562 | 57.7 | 66.4 | 1632 | 691 | 196 | 745 |
| own, 46 | .550 | 55.8 | 65.1 | 2208 | 924 | 146 | 1138 |
| own, 69 | .561 | 56.5 | 66.0 | 3312 | 1046 | 232 | 2034 |

Nothing, at any size, and the last three columns say why: a placement moves a
fifth to a third of what it is missing. `place_swaps` takes a slot only from a
resident expert whose routing count is under 2 (`kPlaceHot`). The adaptive
tier swaps about 5000 experts into this card's 3293 slots during one 256-token
reply (3200 to 3900 into the 5090's 9210), so after one request every slot
holds an expert routed lately and there is no one to take a slot from. On the
5090 two thirds of the slots are cold at any time; that is the difference, not
the size asked for.

With the bar lifted (`PLACE ... hot=inf`, a new setting, engine commit
`1c95fec4` on `basalt-speculative-kinds`; `sizes-hot.json`, the base runs
again in the same sitting):

| | VRAM hit | tok/s, first 64 | tok/s, reply | wanted | in VRAM | moved | ms |
|---|---|---|---|---|---|---|---|
| nothing placed | .558 | 54.7 | 65.1 | | | | |
| own, 23 a layer | .578 | 57.6 | 65.6 | 1104 | 444 | 660 | 175 |
| own, 34 | .572 | 62.4 | 69.9 | 1632 | 698 | 934 | 243 |
| own, 46 | .584 | 61.2 | 66.8 | 2208 | 836 | 1372 | 359 |
| own, 69 | .602 | 66.1 | 70.6 | 3312 | 1066 | 2227 | 579 |

Now everything asked for is moved, and the ceiling itself is low: .602 and
66.1 tok/s over the first 64 tokens with the whole card given to the reply's
own routing. The route files say what the card could hold at best. A 256-token
reply routes to 269 different experts a layer on average (225 to 309 over the
12), and its own best K a layer carry this share of its routing:

| K a layer | 23 | 34 | 46 | 69 | 128 | 191 |
|---|---|---|---|---|---|---|
| share of the reply's routing | .411 | .503 | .582 | .695 | .865 | .952 |

So with perfect foresight and no adaptive tier the 16 GB card serves at most
.695 of a 256-token reply from VRAM, and the 5090 .952. The adaptive tier
without help reaches .558 here; placement with foresight plus the tier, .602,
below the static .695, because the tier keeps moving experts out again as the
reply goes. On this card a long reply runs partly on the CPU whatever is
placed. What is left to win is the short reply that opens a turn (30 to 80
tokens, far fewer different experts), which is what the typing-time work
serves; the smoke test's .392 against .721 is that.

What the server does with it (same engine commit): the placement size is two
thirds of a layer's slots (46 here), and where a layer has fewer slots than a
vector's 128 the server sends `hot=inf`. The 5090's placements are unchanged
(128, the engine's bar). 59 index tests and the engine's
`expert_index_test.py` pass. Not measured: whether 69 is better than 46 under
a predicted want (the study's want is exact, a prediction is not, and at 69
a wrong one costs the whole card).

**Running**, 11:32: `index-kinds-h3.json` on the 5060 Ti alone: B0, S1, S16K,
S123K, S137K, 2 repetitions, engine tree `basalt-speculative-kinds`.

## 2026-12-03 16:50 PST: the five configs on the 16 GB card alone

`results/20261203T193117Z-index-kinds-h3` (H3: the 5060 Ti alone, 50 GiB of
experts page-locked and about 5 GiB of the coldest read from the model file,
in every cell alike; engine `1c95fec4`, placements of 46 a layer with
`hot=inf`). 10 cells of 56 turns, 11:32 to 16:37, about 30 minutes a cell.
Left out of every config: rust-edit-2 turn 1 (failed in both S1 cells),
book-write-1 turn 1 and planning-write-1 turn 1 (S123K r2), all the model's
malformed tool-call JSON. 106 turns a config (`summary.txt`).

| | first token, median ms | 90th pct ms | opening reply tok/s | its VRAM hit | later replies tok/s | every reply tok/s | hit, every reply | total s | J/turn | checks of 190 |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 675 | 4150 | 70.5 | .402 | 79.0 | 77.6 | .544 | 1269.2 | 1012 | 184 |
| S1 | 363 | 512 | 69.0 | .410 | 79.1 | 77.5 | .549 | 1227.9 | 1165 | 182 |
| S16K | 324 | 473 | 74.9 | .589 | 75.5 | 75.4 | .584 | 1158.3 | 1131 | 188 |
| S123K | 325 | 517 | 82.5 | .619 | 76.1 | 77.0 | .602 | 1159.8 | 1652 | 184 |
| S137K | 274 | 469 | 94.0 | .689 | 74.0 | 76.1 | .617 | 1155.9 | 1271 | 185 |

The two repetitions agree: opening reply B0 71.4 and 69.5, S16K 76.3 and 73.6,
S123K 83.4 and 81.6, S137K 92.3 and 95.6; B0 and S1 generate the same 24372
and 24370 tokens in both repetitions.

What the card gets from typing time: the first token (675 to 274 ms, and the
tail from 4150 to about 500 with read-ahead alone) and the opening reply
(70.5 to 94.0 tok/s, .402 to .689 from VRAM). With a finished rehearsal before
Enter (88 of 106 turns) S137K's opening reply is 95.4 tok/s at .707, without
one 86.2 at .602; S123K 88.7 with a finished speculator run (68 turns), 74.7
without. The speculator takes 7.6 s a turn here (3.4 on the 5090) and
finishes 0.97 times a turn; the rehearsal 1.7 s a turn (0.6 to 0.8) and 1.72
times.

What it loses: the replies after a tool call. By the reply's place in the
turn (tok/s, VRAM hit, replies):

| | opening | second | third and later |
|---|---|---|---|
| B0 | 70.5, .402 (106) | 81.9, .555 (100) | 78.3, .593 (286) |
| S1 | 69.0, .410 (106) | 82.3, .560 (98) | 78.5, .595 (294) |
| S16K | 74.9, .589 (106) | 83.1, .583 (100) | 73.8, .582 (257) |
| S123K | 82.5, .619 (106) | 81.5, .606 (101) | 74.9, .594 (266) |
| S137K | 94.0, .689 (106) | 84.3, .619 (102) | 72.1, .587 (262) |

The third and later replies are 4 to 6 tok/s slower in every config that
places, at a VRAM hit within .011 of the baseline's. They hold four fifths of
the tokens, so every reply together comes out level or under (77.6, 75.4,
77.0, 76.1) while the opening reply gains 4 to 24 tok/s. Slower at the same
hit is odd: the hit rate does not say it. Not explained yet. Under the kinds
lookup every placement is made while a message is written (project open,
after a draft's read, after a prediction; `manager.py`, none after a tool
call), so nothing is placed between the replies of a turn: S16K's 161
placements in 56 turns (550 experts a time, 26 s in all) are about three a
turn before Enter, 1650 to 1860 experts in a turn's log lines, half the card.
Suspects, in the order to test them: with every slot free to take, those
placements throw out what the adaptive tier had settled on from the long
replies before, and the tier's work to bring it back falls on the long
replies of this turn (more swaps a round, each a copy while the reply
decodes); and misses that cost more than the baseline's because the experts
now missing are outside the page-locked 50 GiB. The 5090's grid shows the
same sign at a twentieth of the size (later replies 202.7 B0, 201.6 S16K).

Total time still falls (1269 to 1156 to 1160 s), from the first token and the
prompt reads, not from decode.

Not a clean stretch for the CPU: the user was at the machine from about 13:00
to 15:00 (Chrome at half a core or more in 368 of 1833 samples, other
processes 1.7 and 2.2 cores of 32 in the 13:00 and 14:00 hours against 1.1 in
the others). That covers S123K r1, both S137K cells and S123K r2. The guard
stopped the drive optimizer at 11:30 to 11:43 and 15:19 to 15:34. One
one-second summary script was run at 13:27 during S123K r1.

Checked afterwards, whether the slower later replies are only a different mix
of replies (the configs do not write the same replies: B0 has 286 third and
later replies, S16K 257, and on this card a short reply runs far faster than
a long one, 131.7 tok/s under 40 tokens against 68.8 over 300 at B0). The
third and later replies by their length, tok/s and VRAM hit:

| tokens | B0 | S1 | S16K | S123K | S137K |
|---|---|---|---|---|---|
| under 40 | 131.7, .644 | 125.0, .643 | 126.9, .632 | 125.6, .656 | 124.9, .669 |
| 40 to 79 | 97.1, .618 | 101.8, .623 | 94.2, .622 | 92.0, .621 | 92.2, .614 |
| 80 to 149 | 86.2, .569 | 80.9, .570 | 76.2, .544 | 77.8, .562 | 77.5, .552 |
| 150 to 299 | 70.5, .544 | 73.1, .544 | 71.1, .542 | 69.6, .547 | 69.0, .542 |
| 300 and over | 68.8, .570 | 68.4, .570 | 65.9, .560 | 66.8, .569 | 64.6, .558 |
| pooled | 78.3 | 78.5 | 73.8 | 74.9 | 72.1 |
| at B0's tokens per row | 78.3 | 78.1 | 74.8 | 74.9 | 73.9 |

The mix is 1.0 to 1.8 tok/s of it for S16K and S137K and none for S123K; 3.4
to 4.4 tok/s stay at the same lengths, most of it in the replies of 80 to 149
tokens and of 300 and over. For scale: B0's two repetitions, which write the
same tokens, are 78.5 and 76.7 tok/s over every reply, so 2 tok/s is the
noise between cells here and the gap is about twice that. The same table of
the 5090's grid: B0 202.4, S1 199.7, S16K 198.7, S123 202.5, S137 203.7 at
B0's mix, S1 as far from B0 as S16K is, so nothing to see there.

Next for this: whole sessions on this card at smaller placements (23 and 34 a
layer against these 46) and with the engine's own bar, two repetitions each,
since one cell cannot tell 2 tok/s. A placement takes the least routed
residents first, so its size is the number of experts the long replies lose.

## 2026-12-03 17:42 PST: a project of two kinds of files, 5090

`results/20261204T003912Z-mixed-h1` (`mixed-h1.json`: the `mixed` workspace,
the C++ library with a handbook of six chapters and release notes beside it;
8 sessions of 2 turns in which the second turn goes to the other kind of file
in six; S1, S16, S16F, S16K, 2 repetitions; engine `1c95fec4`, whose 5090
placements are those of the earlier grids). Left out of every config:
mixed-write-2 turn 1 (failed in all 8 cells) and mixed-write-1 turn 1 (both
S16 cells), the malformed tool-call JSON again. 28 turns a config. CPU: other
processes 1.09 cores of 32, the guard stopped the drive optimizer at 17:37.

| | first token, median ms | opening reply tok/s | its VRAM hit | later replies tok/s | every reply tok/s | checks of 40 |
|---|---|---|---|---|---|---|
| S1 | 201 | 150.9 | .704 | 206.0 | 199.3 | 36 |
| S16, the project's vector | 247 | 183.9 | .760 | 206.6 | 204.5 | 36 |
| S16F, the files in play | 241 | 188.2 | .807 | 205.4 | 203.7 | 38 |
| S16K, by place in the turn | 235 | 223.7 | .859 | 201.9 | 203.6 | 40 |

The opening reply by what the turn is (tok/s, VRAM hit; the run's very first
turn, with an empty index, is left out of these rows: .616 in every config):

| | S1 | S16 | S16F | S16K |
|---|---|---|---|---|
| first turn of a session (14) | 156.0, .703 | 226.2, .831 | 210.0, .831 | 250.9, .884 |
| second turn, the other kind of file (12) | 148.5, .720 | 155.8, .702 | 180.4, .812 | 222.5, .871 |
| turns on the handbook (12) | 149.4, .709 | 185.6, .777 | 190.8, .823 | 243.8, .885 |
| turns on the code (14) | 155.5, .712 | 197.9, .766 | 198.4, .822 | 231.0, .872 |

What it says about a mixed project:

- The project's one vector serves the session's first turn (.831) and does
  nothing for the turn that goes to the other kind (.702, S1's .720). It is
  not placed again inside a project (`after_draft` returns when the engine is
  already on it), so that turn is served by what the turn before left, and
  the turn before was on the other kind of file.
- The files in play (S16F) keep .812 on that turn, the lookup by place in the
  turn .871, and S16K serves handbook turns and code turns alike (.885 and
  .872). The opening reply of a turn is a short reply that calls a tool
  whatever the file is, and the lookup that keys on that does not care about
  the kind of file.
- Not measured here: how far the routing of a reply about a handbook chapter
  is from one about a source file (the route files would say). The run only
  says which lookup survives the switch.

Odd, not explained: the first token of the second turn is slower under every
index (median 307, 255, 276 ms against S1's 179, 12 turns). One turn carries
much of it, mixed-qa-2 turn 1, a message edited in its middle before Enter:
118 and 121 ms under S1, 357 to 544 under the three indexes in both
repetitions. The earlier grids have slow mid-edited turns under read-ahead
too (book-edit-1 turn 1 on the 16 GB card: 634 ms at B0, 918 to 1127 under
every other config), but there S1 is slow with them. Later replies under S16K
are 4 tok/s under S1's here (201.9, 206.0), the sign seen on the 16 GB card.

## 2026-12-03 17:45 PST: the two cards together

**Running**, 17:42: `index-kinds-h2.json`, the 5090 with the 5060 Ti as its
peer (H2): B0, S16K, S137K, 2 repetitions, the 28 sessions. A placement plans
against the main card's residency only (`place_swaps` over `host_res`), so on
the pair it fills the 5090 and leaves the peer to the adaptive tier.

## 2026-12-03 19:56 PST: the two cards together, measured

`results/20261204T014251Z-index-kinds-h2`, 17:42 to 19:55, 6 cells of 56
turns, about 22 minutes a cell. Left out of every config: rust-edit-1 turn 1
(B0 r2, the malformed tool-call JSON). 110 turns a config. CPU: other
processes 1.07 cores of 32 in every hour, no process at half a core but the
other sessions' grep now and then.

| | first token, median ms | 90th pct ms | opening reply tok/s | its hit | later replies tok/s | every reply tok/s | hit, every reply | total s | J/turn | checks of 188 |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 | 356 | 2068 | 287.3 | .901 | 353.8 | 343.0 | .940 | 443.3 | 1600 | 181 |
| S16K | 185 | 297 | 318.4 | .936 | 340.8 | 337.6 | .946 | 369.7 | 2015 | 186 |
| S137K | 115 | 274 | 396.9 | .965 | 341.0 | 347.3 | .952 | 373.4 | 2290 | 183 |

Repetitions: B0 348.0 and 338.2 tok/s over every reply, S16K 336.6 and 338.5,
S137K 343.3 and 351.1; opening reply B0 291.4 and 283.3, S16K 323.3 and
313.9, S137K 384.7 and 412.1.

The baseline first, because it is the number that stands out: the same
sessions on the 5090 alone decode at 196.3 tok/s over every reply (.820) and
on the pair at 343.0 (.940). The hit rate here is the engine's hits over
lookups, and the lookups the peer takes are counted apart from both
(`serve/engine/console.py`: routed = lookups + offloaded), so .940 is the
share served from the main card's VRAM of what the peer did not take, not a
share of all lookups; first written here as counting the peer's experts as
hits, which was wrong. The peer card is worth
more to this model than everything typing time has bought on one card: a miss
on the 5090 alone is a CPU expert, on the pair most of them are on the 5060
Ti.

What typing time adds on the pair: the first token 356 to 115 ms, the opening
reply 287.3 to 396.9 tok/s (423.4 with a finished rehearsal before Enter, 94
of 110 turns; 292.4 without), total time 443 to 370 s. The rehearsed opening
reply made the same tool calls as the real one on 26 of 94 turns. Later
replies are again under the baseline's (353.8, 340.8, 341.0); at the same
reply lengths the third and later replies are 349.7, 337.1 and 339.0, with
B0's own two cells at 356.1 and 343.9, so the gap is the size of the noise
between cells and all four placing cells are under both baseline cells. A
placement fills the 5090 from RAM without looking at the peer: an expert it
brings in may be one the peer holds, and what it evicts goes to the CPU
unless the peer's rounds pick it up. Not tested.

## 2026-12-03 19:57 PST: the 16 GB card, how much to place

**Running**, 19:56: ten cells on the 5060 Ti alone, one after the other in
mirrored order so a drift over the evening falls on every variant alike
(`work/place-size-h3.log`; `place-size-h3.json` is S137K once over the 28
sessions, `place-size-b0-h3.json` B0): B0, 23 a layer, 35, 46, 46 with the
engine's own bar, then the same five backwards. The rule is set in the kinds
worktree's `serve/index/manager.py` before each cell (`PLACE_SHARE` 1/3, 1/2,
2/3; the bar by not sending `hot=`), an uncommitted edit that is checked out
again at the end. The question: the size at which the opening reply still
gains and the third and later replies stop losing 3 to 4 tok/s.

**Stopped**, 20:55, on the user's call (the 1.5 tok/s over every reply is not
worth a different size): the baseline cell finished
(`20261204T035648Z-place-size-b0-h3`: 77.7 tok/s over every reply, opening
reply 70.4, later replies 79.0, first token 652 ms; the afternoon's two cells
gave 77.6, 70.5, 79.0, 675), the cell at 23 a layer was 42 turns in and is
not a result. The worktree's edit is checked out again. The placement size
stays two thirds of a layer's slots.

## 2026-12-03 21:00 PST: the hottest experts on both cards

The user's question: can half of the work be done on each card and the
results added, without the cards talking. Inside a layer that is what the
mixture's experts are: each routed expert is computed alone and the layer
adds them, and peer mode already computes the peer's experts beside the main
card's. By default the main card keeps the hottest experts and the peer takes
the ones that do not fit, so the peer works only on the overflow. With
`gpu-share` the hottest experts are dealt between the two cards by share
(`docs/configuration/gpus.md`, "the main card's hot share"), so both cards
compute for every token. A layer still needs the sum before the next layer
starts, so there is one hand-over a layer in each direction whatever is
shared; a mode that shards every layer (`tensor`) is a reserved name that no
model runs.

**Running**, 20:58: `share-h2.json`, B0 once over the 28 sessions on the pair
with `gpu-share` 4,1 (`H2S41`), without it (`H2`), 2,1 (`H2S21`) and 1,1
(`H2S11`).

**Stopped**, 21:05, on the user's word (not what was meant: the question was
about splitting the arithmetic itself across two cards, and the machine was
wanted back): `share-h2.json` never finished a cell; its folder and the
`H2S*` profiles are removed, with the empty folders the stopped
placement-size driver left behind.

## 2026-12-03 22:40 PST: the paper, with everything in it

The user's decision: the results are enough, write the paper, cover everything
that was tried, charts a layman can read.

- `results/20261203T142541Z-predictpp-array-h1/textables.py` writes the new
  tables (`final_one`, `final_small`, `final_pair`, `final_predict`,
  `final_mixed`, `final_sizes`), every quoted number as `\fn{key}`
  (`final_numbers.tex`), and five charts as pgfplots source under
  `paper/figures` (`fig_glance`, `fig_plan`, `fig_one`, `fig_small`,
  `fig_mixed`): horizontal bars from one baseline, the value at each bar's end,
  grey for the baseline, the best row dark and starred.
- New sections: `glance.tex`, an unnumbered page in plain words after the
  abstract with the before-and-after chart of the three setups, and
  `opening.tex`, "The reply that opens a turn": the lookup by place in the
  turn, Prediction++, the seven configurations on one card, the mixed project,
  the 16 GB card (the page-locked ceiling, the placements that moved nothing,
  the low ceiling, the slower later replies), the two cards, and the list of
  what was tried. Abstract, conclusion, limitations and the end of the index
  section follow.
- The Results section had shown the report's empty tables since the skeleton.
  `specbench.report` is now run on `20261202T060454Z-clean-h1`, the plan's
  first full matrix (verdicts: S1 keep; S2+S3, S4+S5 and S5 drop), its
  matplotlib figure is replaced by `fig_plan`, and the second profile's block
  and the two microbenchmark subsections, never measured in the form the
  report reads, are taken out with a sentence saying where those things are
  measured. `report.configs_for` shows the plan's configs always and the later
  ones only where they ran (350 tests pass).
- `results/kinds-2026-12-02`: `study.py trace-s16k --top 192` and
  `textables.py` run, so `index_predictors.tex` exists; the paper had not
  built without it.
- Corrected while writing: the engine's hit rate on two cards is the share of
  the lookups the peer did not take, not a share of all lookups.
- `tectonic paper/main.tex`: 35 pages. Not explained and said so in the text:
  S123K's two repetitions, the longer first-token tail under Prediction++, the
  mid-edited turn of the mixed run, the slower later replies on the 16 GB
  card.

Not decided, the user's: author line, licence, where it is published, whether
the 76 MB of traces under `results/kinds-2026-12-02` go into the repository,
and the local paths and user name inside the raw result files.

## 2026-12-04 05:42 PST: published, and Prediction++ in the opencode sidecar

The user's decisions: author Donald Everett Hinton III; MIT for the code, CC BY
4.0 for the paper; raw results keep their local paths.

- This repository is on GitHub as `Kemerd/typing-time-speculation`, private
  until the user makes it public. The two trace folders under
  `results/kinds-2026-12-02` (76 MB) are not in it.
- The user's fork of Basalt was renamed from `basalt-dfly` to
  `Kemerd/basalt-typ-spec`. The engine work is its branch
  `basalt-speculative` (1c95fec4), now the default branch. The nine drafter
  branches (DFly, DFlash, grammar and scope drafts) were renamed under
  `archive/`; every branch and tag was compared with a mirror taken before
  the rename and none moved. The fork's `main` still holds the drafter state.
- A mistake of mine on the way: `gh repo fork --fork-name` renamed the
  existing fork instead of making a second one, and the engine branch was in
  that public repository for about two minutes before the rename was the plan.
- `clients/opencode`: the sidecar gains `--expert-index` (the project header
  on forwarded conversation requests, draft reads and rehearsals; the
  session-open announce) and `--rehearse` (Prediction++: the request for the
  draft sent ahead as a fork, capped at 256 tokens, stopped by any real
  request). Before this the client named no project, so a server with the
  index on learned nothing from opencode's requests.
- Tests: `python -m unittest` in `clients/opencode/tests`, 61 pass, 17 of
  them new (`test_rehearse.py`). **Not run against an engine**: the user has
  the machine back and asked for no GPU test. What the scripted upstream cannot
  show: that the server stops a rehearsal when the sidecar closes its socket
  (the harness's rehearsals were stopped the same way, over the same
  HTTP/1.0 socket), and the rates opencode gets with it.
- Found while writing it: on Windows, shutting a socket down from one thread
  does not wake a read already waiting on it in another. The rehearsal waits in
  `select` on its socket and on a wake pair, and the stop is one byte on that
  pair.
- Not carried over from the harness: running the rehearsed reply's read-only
  tool calls ahead. opencode runs its own tools.
