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
