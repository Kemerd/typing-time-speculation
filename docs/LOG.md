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
