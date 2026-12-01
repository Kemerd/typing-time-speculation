# S1 validation: reading ahead with POST /v1/ahead/prefill

Final engine commit: c5303244 (branch basalt-speculative, local only). Engine C++ unchanged since 597b2628
(bin/basalt.exe built from it); serve/ runs from the tree, so the run below exercises the final serve code.

## Conditions
- GPU: RTX 5090 (CUDA device 1, nvidia-smi index 1), power limit 575 W, max SM clock 3090 MHz.
- Config: single GPU, max-context 65536, kv int8, resident-experts, vram-reserve 768 MiB, ram-reserve 4096 MiB,
  port 8091, solo engine. Cold start 37.3 s.
- Every case and rep used a fresh session and a unique tag. Texts: system prompt 5488 tokens, docs paste 5999.
- ttft is client-side (send to first streamed text). Script: ahead_checks.py; raw: raw-final.json; table:
  summary-final.txt (summarize_final.py).

## Results (final code, 3 reps each)
| Case | Result |
|---|---|
| a. Paste then instruct | Baseline 11558 tokens, reused 0, prompt_ms 3207 (cold first) / 2782 / 2785, ttft 3.26 / 2.80 / 2.82 s. Ahead read 11547 in 2781-2787 ms. Real: reused 11547 of 11559, prompt_ms 11.7-17.3, ttft 0.039-0.053 s. |
| c. Rewritten from the first word | Real: reused 5528-5529 (start of the user message), prompt_ms 1463-1490, ttft 1.49-1.52 s. Control (system read ahead): prompt_ms 1464-1480, ttft 1.49-1.50 s. Same within noise. |
| d. Typed growth, 9 calls | Identical in all reps: reused 0, 5535, 5540, 5545, 5551, 5555, 5559, 5564, 5569; each call read 4-6 tokens in 8-25 ms (first: 5535 in 1423-1437 ms); all_extend true. Real: reused 5574 of 5589, prompt_ms 14-28. |
| e. Identical draft twice | Second: skipped, reused 11546, read 0, 0.1-0.2 ms. |
| f. Empty last message | Read 5530 in 1411-1425 ms. Real: reused 5530 of 5557, prompt_ms 32-46, ttft 0.060-0.078 s. |
| g. Side request between drafts | D read 11539. Side reused 11539 (generated 64/32/64). D2 reused 11539, read 7 in 15-17 ms. Real reused 11546 of 11558, prompt_ms 9.5-11.4, ttft 0.040-0.042 s. |
| h. Instant enter (draft, then the real request 50 ms later) | see below |

### Case h (gap 50-51 ms; same-server warm baseline from case a: ttft 2.80-2.82 s)
| h | Ahead reply | Real reused | Real prompt_ms | ttft (s) |
|---|---|---|---|---|
| Extends, before adoption (597b2628) | cancelled, read 5527 | 5527 | 1477-1486 | 2.89-2.93 |
| Extends, final | done, read 11529 in 2806-2830 ms | 11529 | 34-39 | 2.82-2.85 |
| Diverges, final | cancelled, read 5529-5530 in 1455-1467 ms | 5529-5530 | 1479-1492 | 2.92-2.94 |
| Hang-up, final (extends; the ahead client closes 0.25 s after the real request) | (client gone) | 11529-11530 | 34-37 | 2.81-2.84 |

An instant enter now costs the same as no read-ahead (+0.00-0.04 s against the warm baseline; the read had only
a 50 ms head start). A client that aborts its prefill call on send no longer loses the feature: the real request
reused the whole draft. That variant was not measured on the pre-fix code; the server tests show the old code
stopped the read there.

## Adoption rule (serve/service.py, Service.preempt_drafts)
- On a solo engine, a chat, messages or responses request whose rendered prompt extends the draft its own
  session is reading lets that read end, up to ADOPT_WAIT_S = 30 s plus the prefill chunk in flight, and goes on
  from it. A draft of that session still waiting is dropped.
- From then on the read is the request's: its draft's client hanging up, a newer draft, other sessions' requests,
  raw completions, encodes and a swap's preempt leave it to end; only the bound stops it.
- Everything else stops drafts as before: raw completions and KoboldCpp routes, image/video encodes, requests that
  do not extend the draft, other sessions' drafts, --parallel (the engine's _take_control still stops the draft).

## Tests
- serve/tests/test_ahead_prefill.py: 47 passed, 4 skipped (solo-only tests in the BatchDrafts class). Covers:
  the extending request comes while the read goes on and follows it; the bound ends the read through itself
  (elapsed >= 0.3 s, no stop_draft); the draft's client hanging up after takeover; a non-extending newer draft and
  another session's request after takeover; messages and responses routes take the read over; a waiting draft is
  dropped; another session's draft is stopped. Each fix was mutation-checked: restoring the old behaviour fails it.
- Full server suite: 12 failed, 1696 passed, 46 skipped (serve-tests-final.log). The failures (test_console_page,
  test_death_note, test_image_sources, test_lifecycle, test_lifeline, test_protocol_facts, test_totals_paths) also
  fail with upstream c4556f21's serve/ (Windows/encoding environment); test_security, flaky earlier, passed.
- GPU tests (prompt_read_test, draft_checkpoint_test): pass on 597b2628 (ctest-gpu-3.log); the draft_checkpoint
  fix keeps the side request's checkpoint off the next draft's path.
- Greedy identity (tools/greedy_identity.py, --gpu 1): GREEDY IDENTICAL, 900 tokens. It drives the engine binary
  directly, so it covers the engine commits only, not the serve-side adoption; that is covered by the server tests
  and the case h runs above.

## Open items
- STOP latency: the engine checks for a stop only between prefill chunks (Prefill::Run::execute), and the server
  polls a draft's cancel/bound per engine line or every 0.5 s. In h-diverges a STOP sent ~50 ms into the read took
  effect at 1455-1467 ms, at the 5529-token chunk boundary. Every real request that does not take the read over
  waits that long. A check inside a chunk (qwen4exp engine code) would shorten it; not done.
- Adoption with --parallel: not implemented (needs engine-side plumbing).
- The 30 s bound on the real engine: covered only by the fake-engine server test.
- Which branch prompt_read_test's stop sub-checks took: not checked.

## Odd numbers
- Cold first request about 15% slower (3207 vs about 2783 ms prompt read). Likely first-use warm-up.
- /metrics ttft_s leaves out queue wait: h-extends server ttft_s 0.05 s against 2.82-2.85 s on the client. Client
  numbers are used above.
- Token counts differ by 1-3 from the earlier runs (e.g. 11547 vs 11544): the run tag in the system prompt differs.
- g side reply was 32 tokens in rep 1 (64 in the others): it ended early on its own; each rep's tag differs.
- Case b was not re-run: the code paste is built from serve/service.py, which these commits change, so its text
  (now 5998 tokens, </think> only) is not comparable.
