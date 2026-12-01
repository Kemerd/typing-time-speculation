# Engine facts (upstream/main c4556f21)

Read from the code, not measured. File references are relative to the engine
tree. Measurements go in `01-baseline.md`.

## Process model

- The server (`serve/`, Python stdlib `http.server`) drives one resident
  `basalt --serve` child per model over a stdin/stdout line protocol
  (`serve/engine/process.py:1-37`): `GEN`/`GENT` (solo), `SGEN`, `BGEN` (batch
  slot), `PROMPT`/`PROMPTI` (tokenize only), `PMATCH`, `PFREE`, `BSTOP`,
  `BYIELD`, `STOP`, `VRAM`, `QUIT`; replies `READY`, `INFO`, `RESUME`, `PP`, `T`,
  `DONE`, `BADM`, `BT`, `BDONE`, `BWAIT`, `CONV`, `ERR`.
- The engine handles one request at a time (`Runtime::dispatch`,
  `src/program/serve/commands.cpp:88`). Python serialises on `Service.fifo` and
  `ProcessEngine.ctl`. There is no priority queue.
- There is no prefill-only command.
- Session id: headers `x-session-id`, `x-claude-code-session-id`,
  `x-llm-flow-id`, `x-session-affinity`, or body `session_id`
  (`serve/handler.py:136-147`). It pins a session to a slot. There is no
  `conversation_id`.
- `POST /v1/completions` takes a raw prompt with no chat template.

## Slots, reuse and rewind

- Matching is by exact token prefix (`src/program/serve/request_restore.cpp`).
  The live session is used if it is a prefix of the prompt; otherwise the deepest
  checkpoint that is a prefix. Checkpoints past the resume point are erased. No
  match wipes the slot.
- There is no truncate. Positional state (K/V, pooled indexer keys, draft-layer
  K/V) is rewound by writing over it. Running state (Gated DeltaNet recurrence
  and conv history, n-gram embedding history, indexer tail) can only come from a
  checkpoint (`src/models/qwen4exp/serve/qfn_state.hpp:116-127`).
- One checkpoint is about 118 MB of host RAM. Limits: `prompt_cache = 6`,
  `checkpoint_pool_mib = 4096`. Kinds: turn end, root (2048 tokens), periodic
  (every 16384), prompt-part boundaries. The root is pinned; the rest leave by
  least recent use.
- A stopped read does not become the live session, but checkpoints it took on
  the way stay valid. `BYIELD` parks a partial read for the exact same prompt
  only.
- Each Flash-Next slot is sized to the whole `max-context`, so N slots cost N
  times the KV.

## Prefill

- Parts of at most 64 tokens go through the verify windows. Longer parts use the
  batched read, which pays a fixed cost per pass (it streams the experts the
  chunk routes to that are not in VRAM, and refills the cache slots it borrows).
- A stop flag is checked between chunks. `STOP` is one global flag; `BSTOP` is
  per slot.
- One chunk and several chunks give different rounding, so answers can differ by
  greedy near-ties (`src/models/qwen4exp/serve/prompt.cpp:160-161`,
  `docs/precision/qwen38-flash-next.md:68-71`).

## Expert tiers (Flash-Next)

- Start placement comes from `data/profiles/qwen4exp-48x512.prof` or a saved
  learned profile (`--expert-profile-save`). The `.basalt` `profile` section is
  gone.
- Adaptive rounds already run during decode
  (`src/models/qwen4exp/serve/tiers.cpp`): decayed per-(layer, expert) `usage`
  counts, swaps between VRAM, pinned RAM and the peer card, applied only between
  verify windows. Expert storage has no locks; a free-running swapper is unsafe.
- A miss is served one of three ways (`decode/expert_dispatch.cpp:84-316`):
  read over PCIe from pinned mapped host memory, computed on the peer card, or
  computed by the CPU pool.
- Counters that exist: per request hits, lookups, RAM blobs, file blobs
  (`DONE` line); per slot `hit {vram, peer, cpu}` at `/slots`; `hit_rate`,
  `pcie_share`, `ttft_s`, `prompt_ms`, `decode_tok_s` per request row at
  `/metrics`. There is no per-layer or per-expert hit split by tier and no
  bytes-moved counter for swaps.

## MTP drafting

- `--spec` defaults to 8 for Flash-Next with an MTP head; verify windows hold at
  most 8 rows. Rejected drafts are undone by replaying the kept rows, which only
  reaches back one window. `spec-min-p` no longer exists.

## Rules that bind engine changes (CONTRIBUTING.md)

- Tokenizing and per-request work run in C++. `serve/` parses, routes and
  streams, and names no model.
- One serving loop. Shared code sees a model only through the adapter.
- A/B and diagnostic flags are off by default and not documented as settings.
- No run scripts, notes or generated reports in the engine repo. Docs under 300
  lines per file.
- Decode comes first: a prefill change shows a decode number too.
- Benchmarks state the GPU power limit, alternate builds in one session, pin
  expert tiers for identity checks, and use cold first runs.

## Machine

- RTX 5090 is CUDA device 1 (575 W limit, PCIe 5.0 x8). RTX 5060 Ti is device 0
  (180 W limit). 160 GB RAM. Model pack 131.7 GB on RAID0 NVMe.
