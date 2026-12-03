# Contract: layout, schemas and module interfaces

Everything in this repo is built to this file. If code and this file disagree,
fix one of them in the same change.

## Repository layout

```
docs/                 plan, this contract, findings, lab log
fixtures/workspaces/<id>/   one synthetic workspace per workload category
harness/specbench/    the Python package (stdlib + numpy/matplotlib only)
harness/tests/        unittest tests, runnable with no GPU
configs/              server configs and benchmark matrices (JSON)
results/<run_id>/     raw results, committed
paper/                LaTeX source; figures/ and tables/ are generated
scripts/              local helper scripts
work/                 scratch: materialised repos, sandboxes, logs (git-ignored)
```

Python 3.10, standard library first. `numpy`, `scipy`, `matplotlib` are allowed
in `report.py` only. Every file opens text as UTF-8 explicitly and prints only
ASCII to the console (Windows console safe). No environment-variable knobs:
everything is a CLI flag or a JSON config entry.

## Workspaces

Seven ids: `cpp`, `pyml`, `rust`, `book`, `prose`, `planning`, `general`.

One more workspace stands outside the seven (`workloads.EXTRA_WORKSPACE_IDS`):
`mixed`, the `cpp` library with a prose handbook beside the code, built to ask
whether a project that mixes kinds of files needs more than one entry in the
expert index. It has the same layout and is validated by the same rules, except
that it may hold more than two non-core sessions. `"core"`, `"all"`,
`validate --all` and the microbench's material are the seven only; a matrix
reaches an extra workspace's sessions by listing their ids.

```
fixtures/workspaces/<id>/
  workspace.json    {"id", "category", "title", "summary", "languages": [...]}
  tree/             the final file tree, plain files
  pre/              earlier versions of files, same relative paths as tree/
  history.json      commit list (below)
  sessions.json     session scripts (below)
```

### history.json

```json
{
  "now": "2026-12-01T00:00:00+00:00",
  "author": {"name": "Fixture Author", "email": "fixture@example.invalid"},
  "commits": [
    {"message": "area: what it does", "date": "2026-11-20T09:00:00+00:00",
     "files": ["path/a"], "from_pre": ["path/b"]}
  ]
}
```

Commits apply in order. A path in `files` is committed with its content from
`tree/`; a path in `from_pre` is committed with its content from `pre/`. A path
may appear in `from_pre` in an early commit and in `files` in a later one, which
is how real diffs are made. After the last commit the work tree equals `tree/`
byte for byte. At least 8 commits; the last three are dated within 24 hours
before `now` and each changes existing files. Dates and author are fixed so the
commit hashes are reproducible.

### sessions.json

```json
{"sessions": [
  {"id": "cpp-qa-1", "core": true, "kind": "qa",
   "turns": [
     {"user": "final text the user sends",
      "typing": "typed",
      "wpm": 90,
      "paste_file": null,
      "max_tokens": 500,
      "expect_files": ["src/x.cpp"],
      "checks": [{"type": "answer_contains_all", "values": ["foo"]}]}
   ]}
]}
```

- `kind`: `qa` (answer needs reading files), `edit` (must change files),
  `write` (produces prose or a plan).
- `typing`: `typed`, `paste_then_instruct`, `instant`, `backspace`, `mid_edit`.
  For `paste_then_instruct`, `paste_file` names a file under `tree/` whose
  content is pasted first and `user` is the instruction typed after it.
- `core: true` sessions run in every config. Each workspace has exactly two core
  sessions of two turns each, and two more non-core sessions.
- `checks` types: `answer_contains_all`, `answer_contains_any`, `answer_regex`,
  `file_contains` (`path`, `values`), `file_not_contains`, `file_exists`.
  Matching is case-insensitive. Every check must be decidable from the final
  answer text and the sandbox tree, with no build step.
- A typed `user` text is at most 160 characters. Turns must be answerable with
  at most 6 tool round trips.

## Typing traces

`traces.generate(text, variant, wpm, seed, paste_text=None)` returns a list of
events `{"t_ms", "op", "text", "pos"}` with `op` in `insert`, `delete`,
`paste`, `enter`, sorted by `t_ms`, ending in exactly one `enter`. Generation is
seeded and deterministic. Typing has per-key jitter, word-boundary pauses and a
thinking pause of 0.6 to 2.0 s every 4 to 9 words. `instant` is a single paste
of the whole text followed by `enter` at +0 ms.

`traces.debounce(events, pause_ms=400)` yields the fire points: a fire at each
pause of at least `pause_ms` and immediately after each `paste`, each carrying
the draft text at that moment.

## Server endpoints the harness uses

- `POST /v1/chat/completions` (OpenAI, streaming) for every real request.
- `POST /v1/completions` (raw prompt) for throwaway warm-up reads.
- `GET /health`, `GET /slots`, `GET /metrics` for readiness and counters.
- `POST /v1/ahead/prefill` (added by this project, feature S1):
  - Request: the exact JSON body the real `/v1/chat/completions` call would
    carry, with the same `x-session-id` header. The last message is the user
    draft. No extra fields are required.
  - The server renders the prompt the same way as the real request, cuts it at
    the end of the draft (no end-of-turn token, no assistant header), holds back
    the trailing partial word, and reads the rest into the session's slot with
    no generation.
  - It answers when the read ends:
    `{"object": "ahead.prefill", "status": "done" | "cancelled" | "skipped",
      "prompt_tokens": N, "reused_tokens": R, "read_tokens": N - R, "ms": T}`.
  - A newer ahead call for the same session, a real request for the same
    session, or the client closing the connection ends an in-flight read at its
    next chunk boundary.
  - A server without the feature answers 404; the harness then reports S1 as
    unavailable instead of failing.
  - The idle-time reads (session open, turn end) send the conversation with an
    empty final user message. The server cuts the prompt where that empty text
    ends, so it reads up to and including the user message's header
    (`<|im_start|>user`), holding back the newline after it. When nothing new is
    readable it answers `"skipped"`, which the harness counts as success.
- The expert index (engine key `expert-index`, configs `S16` and `S16I`; the
  engine tree's `docs/configuration/expert-index.md`):
  - Every chat and ahead request carries `x-basalt-project: <workspace folder>`
    (the sandbox's resolved absolute path). The server learns the project's
    experts from those requests, and an ahead read whose project differs from
    the one the engine holds places that project's experts first; its reply
    then carries `"placement": {"status", "moved", "kept", "wanted", "ms",
    "stopped", "paths"}`.
  - `POST /v1/project/open {"path"}` at session open: the server places the
    project's experts and answers when that ends,
    `{"object": "project", "root", "indexed_files", "status"}` with status
    `placed` or `stopped` (plus the placement's facts), `kept` (already
    placed), `skipped` (the engine was busy) or `no_index` (nothing learned or
    indexed for the project yet). A 400 (the index is off, or no such folder)
    is reported as unavailable and fails the turn, as a 404 does for S1.
  - `POST /v1/project/index {"path"}` starts the indexer on a folder (202, the
    run's status); `GET /v1/project/index?path=` reports its progress,
    `{"state": "reading" | "done" | "stopped", "done", "total", "skipped",
    "unchanged", "tokens", "elapsed_s", "files", "bytes", ...}`. The indexer
    refuses a server without a conversation cache.
  - `GET /v1/status` carries `expert_index` (placements, moved, place_s,
    stopped, learned, current), and each `/metrics` request row carries the
    placement made since the request before it (`placement`).

## Result files

`results/<run_id>/manifest.json`: run id, start and end time, host facts (OS,
CPU, RAM), per GPU (index, name, VRAM, power limit, driver, PCIe link), engine
commit, harness commit, model file name and size, the full server config per
hardware profile, the effective server config per hardware profile and feature
config, the matrix, the executed order, the budget and everything the budget
dropped, and the preflight report.

`server_profiles` holds the effective server config of every (hardware profile,
config) of the matrix:
`{"H1": {"FULL": {"profile": "cache", "engine_overlay": {"conversation-cache-mib": 8192},
"config_file": "<run>/server-configs/H1-cache.json", "config": {...}}}}`.
A config on the `base` profile starts from `configs/hw/<hw>.json` itself; any
other profile's engine keys are laid over a copy written to
`results/<run_id>/server-configs/<hw>-<profile>.json` (never into `configs/`).
Every `executed_order` entry of a cell carries its `server_profile` and
`server_config_file`. A profile copy must keep the config's meaning: every key the
server resolves against the config file's folder (`model`, `tokenizer`,
`image-dir`, in the `server` or `engine` section or a model entry) must hold an
absolute path, and no model entry may set a key of the profile's overlay (a
model entry's settings win over the `engine` section). The copy is written once
per run and never overwritten with different bytes. A resumed run must compute
the same `server_profiles` as it recorded, and a run that has cells behind it
but recorded no `server_profiles` is not resumed.

A config with the expert index (`results.EXPERT_INDEX_CONFIGS`) has
`"expert-index": "<index folder>"` in its `engine_overlay` and starts from
`<run>/server-configs/<hw>-<profile>-index.json`. An `indexed` config's entry
also has `"indexer": {"engine_overlay", "config_file", "config"}`: the server
of its indexing pass, `<hw>-<profile>-indexer.json`, which adds the
conversation cache (`results.INDEXER_OVERLAY`) the indexer needs.

`results/<run_id>/turns.jsonl`: one object per user turn:

```json
{"run_id": "", "hw": "H1", "config": "B0", "rep": 1,
 "workspace": "cpp", "session": "cpp-qa-1", "turn": 0, "typing": "typed",
 "typing_ms": 0, "ttft_ms": 0.0, "wall_ms": 0.0, "round_trips": 0,
 "requests": [{"prompt_tokens": 0, "reused_tokens": 0, "read_tokens": 0,
               "prompt_ms": 0.0, "ttft_ms": 0.0, "completion_tokens": 0,
               "decode_ms": 0.0, "decode_tok_s": 0.0, "p5_roll32_tok_s": 0.0,
               "hit_rate": 0.0, "pcie_share": 0.0, "token_ms": [0.0]}],
 "tool_calls": [{"tool": "read", "args": {}, "cached": false, "ms": 0.0}],
 "speculation": {"ahead_calls": 0, "ahead_read_tokens": 0, "ahead_ms": 0.0,
                 "prefix_tokens_at_enter": 0, "speculator_runs": 0,
                 "speculator_ms": 0.0, "predicted": [{"path": "", "confidence": 0.0}],
                 "cache_hits": 0, "cache_misses": 0, "context_block_tokens": 0,
                 "warm_reads": 0, "wasted_ms": 0.0, "context_pointer_hits": 0,
                 "main_parked_at_enter": false, "ahead_in_flight_at_enter": false,
                 "index_lookups": 0, "index_level": "", "index_moved": 0,
                 "index_place_ms": 0.0, "index_stopped": 0},
 "checks": {"passed": 0, "total": 0, "failed": []},
 "energy_j": 0.0, "answer_sha256": "", "answer": ""}
```

- `ttft_ms`: from the `enter` event to the first streamed token of the first
  real request of the turn. `wall_ms`: from `enter` to the end of the last
  request of the turn, tool execution included.
- `energy_j`: GPU energy from the end of the previous turn's last request (for
  turn 0, from just before the session-open speculation) to the end of this
  turn's last request. The windows of a session's turns meet without a gap, so
  idle-time speculative work is paid for in the turn whose `ahead_*` counters
  hold it, over the same window in every config.
- `token_ms`: arrival time of each streamed chunk in ms since that request was
  sent. `p5_roll32_tok_s` is the 5th percentile of tokens per second over a
  32-token rolling window.
- `wasted_ms`: GPU wall time of speculative work whose result was not used.
- `ahead_calls`, `ahead_read_tokens`, `ahead_ms` include the idle-time ahead
  reads: the session-open read counts in turn 0, the read after turn k counts in
  turn k+1.
- `context_pointer_hits`: `read` calls of the turn answered with a one-line
  pointer because the whole file was already in a context block (see
  `Toolbox.context_pointer`). Those calls are recorded with `cached: true`.
- `main_parked_at_enter`: true when, at Enter, the last speculative request was
  a side request (a warm-up read or a search) with no answered ahead read of the
  main conversation after it, so the real request first has to bring the main
  conversation back into the slot. The speculator is not a side request: it
  rides the draft in the main session. So this is false whenever no warm-up
  read (or search) was the last request; with S1 on it is true only when Enter
  cut off the read that would have restored the main conversation.
- `ahead_in_flight_at_enter`: true when an ahead read (a draft's or an
  idle-time one) was still on the wire at Enter, so the real request had to wait
  for Enter to stop it before it could have the slot.
- `speculator_runs`, `speculator_ms`: the speculator requests of the turn and
  their client wall time (send to end of stream), decode included.
- `index_*`: what the server reported about the expert index for this turn's
  speculative requests (the session-open announce counts in turn 0, like the
  session-open ahead read). `index_lookups` counts the answers that looked the
  project up (`placed`, `stopped`, `kept`, `no_index`, from the announce or an
  ahead read's `placement`); `index_level` is the level the last of them used:
  `"project"` (the project's own vector), `"files"` (named files' vectors
  blended in), `"none"` (nothing indexed for the project yet), `""` (no
  lookup). `index_moved` and `index_place_ms` sum the experts the placements
  moved and their engine time; `index_stopped` counts placements a request cut
  short. Placements the server made between the turn's own requests are in
  the detail record (`speculation.jsonl` `request_placements`, one entry per
  request, from its `/metrics` row).
- `context_pointer_hits`, `main_parked_at_enter`, `ahead_in_flight_at_enter`
  and the `index_*` keys joined the schema after the first runs were recorded.
  Writers always send them; readers fill in `0`, `false`, `false`, `0`, `""`,
  `0`, `0.0` and `0` for a record written without them
  (`results.upgrade_turn`).

`results/<run_id>/index.jsonl` (runs with an expert-index config): one line per
cell of such a config at its end, `{"kind": "end", "hw", "config", "rep",
"cell", "mode", "status", "server": <the cell server's /v1/status
expert_index>, "projects": [<each project's meta.json: root, files, read,
learned, entries, bytes>], "kept_as"}`, and before it, for an `indexed` cell,
`{"kind": "pass", ..., "status": "ok" | "failed", "load_s", "stop_s",
"start_s", "read_s", "pass_s", "workspaces": [{"workspace", "root", "state",
"done", "total", "skipped", "unchanged", "tokens", "index_files", "bytes",
"server_s", "client_s"}]}`. Files indexed are `done - skipped`; `read_s` is
the reading time and `pass_s` adds the indexing server's start and stop. None
of it is part of any turn's `ttft_ms`, `wall_ms` or `energy_j`; the cell's
`cell_done` line in `state.jsonl` carries `index_s`, `index_read_s`,
`index_start_s` and `index_workspaces` beside its own start time.

`results/<run_id>/power.csv`: `t_ms,gpu,power_w,temp_c,util_pct,mem_mib`,
sampled every 500 ms for the whole run.

## Configs

`configs/hw/H1.json`, `configs/hw/H2.json`: complete server config files. Each
feature config runs on a server profile laid over them when its cells start
(see `server_profiles` above).
`configs/matrix/*.json`: `{"hw": [...], "configs": [...], "reps": N,
"sessions": "core" | "all" | [session ids], "budget_hours": X}`, optionally
`"session_order": "workspace" | "listed"`. Sessions run workspace by workspace
(`workloads.WORKSPACE_IDS` order, then file order) unless `"listed"` keeps a
list's own order, so a matrix can come back to a workspace after others
(`index-h1.json`: the core sessions, then each workspace's second visit).
Optionally `"max_round_trips": N` (1 to 64): the most requests one turn may
send, for every config of the run alike; absent, the agent's default of 8. A
turn that uses them all ends with an empty answer and fails its checks, so the
manifest's copy of the matrix says which cap a run's check counts were taken under.

Named feature configs:

| Name | S1 ahead | S2 speculator | S3 cache | S4 context | S5 warm-up | Expert index | Server profile |
|---|---|---|---|---|---|---|---|
| `B0` | | | | | | | base |
| `B0C` | | | | | | | cache |
| `S1` | x | | | | | | base |
| `S23` | | x | x | | | | base |
| `S5` | | | | | x | | cache |
| `S123` | x | x | x | | | | base |
| `FULL` | x | x | x | x | x | | cache |
| `S15` | x | | | | x | | cache |
| `S16` | x | | | | | learned | base + index |
| `S16I` | x | | | | | indexed | base + index |
| `S16F` | x | | | | | learned, per-file lookup | base + index |
| `S123F` | x | x | x | | | learned, per-file lookup | base + index |
| `S16K` | x | | | | | learned, lookup by place in the turn | base + index |
| `S123K` | x | x | x | | | learned, lookup by place in the turn | base + index |
| `S137` | x | S7 rehearsal instead | x | | | | base |
| `S137K` | x | S7 rehearsal instead | x | | | learned, lookup by place in the turn | base + index |

S7, the rehearsal ("Prediction++", `SpecConfig.rehearse`), takes the
speculator's place in a draft cycle and is due by the speculator's rules. It
sends the real request for the draft (`agent.build_messages(history, draft,
block)`, the agent's tools and request parameters) with `"fork": true` and
`max_tokens` the smaller of the request's own and `rehearse_max_tokens` (256).
Its reply is the opening reply the turn would get if Enter came now. The read
tools the reply calls (`read`, `grep`, `glob`, `ls`) are run ahead through the
read-only toolbox with the reply's own arguments, when those parse to a JSON
object; `edit` and `write` are never run ahead. A run is recorded among the
speculator runs with `"kind": "rehearsal"`, the reply's finish reason and the
number of calls it made and of calls that could run ahead; the files its `read`
calls name are the turn's `predicted` files at confidence 1. The speculator and
the rehearsal cannot both be on. The two lookups of the index are server
switches (`expert-index-files`, `expert-index-kinds`, `results.server_overlay`).

Server profiles (`results.SERVER_PROFILES`):

- `base`: the hardware profile's config unchanged.
- `cache`: the same with `"conversation-cache-mib": 8192` in the `engine`
  section. Configs that send requests under a second session id (the warm-up
  reads of S5 and FULL) run on it, so the main conversation is parked in system
  RAM rather than wiped when a side request takes the one slot. `B0C` is the
  baseline on this server. The speculator rides the main session, so a config
  with the speculator but no warm-up (`S23`, `S123`) runs on `base`.

The expert index (`S16`, `S16I`): both run on `base` with
`"expert-index": "<index folder>"` laid over the `engine` section as well, and
differ only in how a cell's index starts:

- `learned` (`S16`): empty; it learns only from the cell's own requests, so a
  workspace's first session finds nothing (`index_level` `"none"`) and a later
  session of the same workspace finds what the earlier one taught it.
- `indexed` (`S16I`): before the cell's first session, a server of its own
  (`<hw>-<profile>-indexer.json`, the cell's config plus the conversation
  cache the indexer requires) indexes a fresh sandbox of every workspace the
  cell's sessions use, at the very folder those sessions will use, then stops;
  the cell's own server (the same as `S16`'s) loads that index from the folder.
  Then a preflight runs again (with retries) before the cell's server starts.

How a run controls the index: the folder is
`work/expert-index/<run_id>/engine` (absolute; `Bench(index_root=...)` moves
the root), named in the run's config copies, never the model cache folder the
user's own server shares (`expert-index: true`) and never an expert profile.
Before every cell of an index config the folder is deleted and made again, so
every cell, every repetition and both configs start from an empty index;
nothing carries over between cells. When the cell ends, `index.jsonl` records
what it left there and the folder is moved to
`work/expert-index/<run_id>/cells/<cell>` for inspection (nothing reads it
back). Every measurement made this way starts from an empty index; a
measurement of reuse across cells would need its own run design.

Sandboxes: each session gets a fresh copy of its workspace at
`work/sandboxes/<run_id>/<cell>/<workspace>`, one folder per workspace in the
cell for every config, so a later session of the same workspace opens the
same project (the index keys a project by its folder).

Kill-criteria baselines (`report.evaluate_kill`): S1 against B0, the S2+S3
wall time as S123 against S1 (all base), S5 against B0C (both cache), and the
S4+S5 row as FULL (cache) against S123 (base), marked cross-profile.

## Method: session open

A session is opened up to `speculate.SESSION_OPEN_WAIT_S` (8 s) before the
first keystroke. abbench and microbench call `on_session_open()`, then wait
until the speculation worker is idle, at most 8 s, before turn 0's typing
replay starts. They do it in every config (a config with nothing queued
returns at once) and record the wait in turn 0's detail record
(`speculation.jsonl` `session_open_wait`: `{"ms", "idle", "limit_s"}`; in
microbench's ttft records the same object, null for an arm that opened no
session). Work still queued after the wait is dropped by the first draft.
With the expert index on, the session-open work starts with the announce
(`POST /v1/project/open`), before the open ahead read, so the placement runs
before the first keystroke; Enter hangs up on an announce still running.

## Module interfaces (`harness/specbench/`)

```python
# client.py
class ChatResult: ...   # t_send, t_first, token_ms, content, tool_calls,
                        # finish_reason, usage, server_row, error
class ChatClient:
    def __init__(self, base_url: str, model: str, session_id: str, project=None): ...
        # project: sent as x-basalt-project on chat and ahead requests (printable ASCII)
    def chat(self, messages, tools=None, max_tokens=512, **params) -> ChatResult
    def ahead_prefill(self, messages, tools=None, cancel=None, **params) -> dict
    def raw_complete(self, prompt: str, max_tokens: int, session_id=None) -> ChatResult
    def project_open(self, path, cancel=None) -> dict      # never raises; 400/404 -> "unavailable"
    def project_index(self, path, max_files=None) -> dict  # starts the indexer; ClientError on refusal
    def project_index_status(self, path) -> dict
    def slots(self) -> list; def metrics(self) -> dict; def health(self) -> dict; def status(self) -> dict

# launcher.py
class Server:           # one cold server process per use
    def __init__(self, engine_dir, config_path, port, log_dir): ...
    def start(self) -> float   # seconds until /health reports the model loaded
    def stop(self) -> None

# hygiene.py
def preflight(gpus) -> dict    # raises PreflightError when the box is not quiet
class GpuLock: ...             # exclusive lock file; context manager
class PowerSampler: ...        # background nvidia-smi sampler writing power.csv
class KeepAwake: ...           # stops the machine sleeping during a run

# tools.py
class Toolbox:
    def __init__(self, root, read_only=False, deny=DEFAULT_DENY, caps=...): ...
    def schema(self) -> list             # OpenAI tool definitions, stable order
    def call(self, name, args) -> str    # never raises; errors come back as text
    def key(self, name, args) -> str     # normalised cache key incl. content hash
    def context_pointer(self, args, loaded) -> str | None
        # loaded: {path: sha256} of files whole in a context block. A read without
        # offset/limit of such a file, unchanged on disk, gets
        # "<path> is already loaded in <workspace_context> above (sha256 <12 hex>,
        # unchanged). Use that copy."; otherwise None and the real read runs

# agent.py
class Agent:
    def __init__(self, client, toolbox, system_prompt, max_round_trips=8,
                 tool_cache=None): ...
    def build_messages(self, history, user_text, context_block="") -> list
    def run_turn(self, history, user_text, context_block="") -> "TurnResult"
        # TurnResult.context_pointer_hits: reads answered with the pointer
def context_block_files(text) -> dict   # {path: sha256} of files whole in a block
def loaded_files(messages) -> dict      # the same over every user message

# speculate.py
class SpecConfig: ...   # ahead, speculator, tool_cache, context, warmup, expert_index + limits
SESSION_OPEN_WAIT_S = 8.0   # the session-open wait before turn 0's first keystroke
class Speculation:      # one per session
    def __init__(self, cfg, client_factory, agent, workspace_root): ...
        # expert_index: the resolved workspace_root is the project, set on agent.client
        # and on every client the factory makes
    def on_session_open(self) -> None   # expert index announce, S5 open warm-up reads,
                                        # then S1: ahead read of build_messages([], "")
    def wait_idle(self, timeout=None) -> bool   # False when work is still queued or running at the timeout
    def speculator_messages(self, history, draft, block="") -> list
        # agent.build_messages(history, draft + speculator_suffix(history), block)
    def on_draft(self, history, draft_text) -> None   # returns at once
    def on_enter(self, history, final_text) -> "EnterState"  # .context_block
    def on_turn_end(self, actual=None, history=None) -> dict
        # right after the turn's last request; scores the turn. With history
        # (another turn follows) and S1 on: ahead read of build_messages(history, "")
    def stats(self) -> dict

# abbench.py     python -m specbench.abbench --matrix F --engine DIR --out DIR
# microbench.py  python -m specbench.microbench ...   (prefill curve, TTFT cases)
# report.py      python -m specbench.report RESULTS_DIR --paper paper/
```

`Agent.build_messages` is the only place a prompt is assembled. Both the ahead
call and the real request use it, so the prefix is byte-identical. The context
block, when present, is the first thing in the final user message, wrapped in
`<workspace_context>` tags, and is append-only within a turn.

All speculative requests go out from one worker thread. One draft cycle runs,
in order: (a) the ahead read of the draft with the current context block (S1);
(b) the speculator riding it (S2), when the draft is long enough and changed
enough since the last run; (c) tool-cache fills and the context block update
(no GPU); (d) when (c) grew the block, one more ahead read. Then at most one
low-confidence warm-up read (S5) may follow, only while no draft waits.

The speculator is an ordinary `/v1/chat/completions` request in the MAIN
session: `messages = agent.build_messages(history, draft + suffix, block)` with
the agent's own tools and request parameters, `max_tokens` small and
`response_format` set to the speculator's strict JSON schema. The suffix starts
with a blank line and a separator line, says the text above is an unfinished
draft not to be answered or acted on and that no tool may be called, asks for
one JSON object (likely_request, intent, complete, files, greps, searches, each
with a confidence), then gives a capped workspace summary (file tree with sizes,
build and config files, recent commit subjects and paths) and the recently
mentioned files. With S1 on it is sent only after an answered ahead read of the
same draft and block, so it reads only the suffix (its `cached_tokens` equal
what that ahead read left), and nothing has to follow it: the engine keeps a
checkpoint at the draft's end, from which the next ahead read or the real
request resumes. `tool_choice` is not sent: the server's `"none"` drops the
tools from the rendered prompt, which would change the prefix. With tools
offered, the strict schema lets the reply be the JSON object or a tool call; a
tool call is recorded as an unusable run (status `tool_call`) and never run.

The speculator never starts once Enter has come or while a newer draft waits,
and a newer draft that arrives while it still reads its suffix drops it (status
`superseded`); one that already decodes is left to finish. With S1 on, an ahead
read of the main conversation follows every warm-up read or search before the
worker goes idle (forced past the skip rules if need be), and no speculator or
warm-up request starts after Enter.

## Rules for speculative reads

Read-only tools only. Paths are resolved (symlinks included) and must stay under
the workspace root. Deny list: `.env*`, `*.pem`, `*.key`, `id_*`, `.ssh/`,
`.aws/`, `.gnupg/`, anything matching `*secret*` or `*credential*`, and `.git/`.
Caps: 64 KiB per file, 256 KiB per turn. Web search is off unless a config turns
it on, and then it only ever sends the derived query.

## GPU discipline

Only `abbench`, `microbench` and a human-run server may load the model, and all
of them take `GpuLock` first. Tests never load the model; they use the server's
`--mock-engine` mode.
