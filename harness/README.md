# specbench harness

The measurement harness for basalt-spec-decode. It drives a Basalt server as one local user would:
typing is replayed in real time, the real OpenAI-style requests go out, and raw results are written for
the report. `docs/CONTRACT.md` fixes every interface and file format; this file covers how the core
modules behave and the choices they make.

## Running it

Every command runs from `harness/` (the package is `specbench`, imported from the current folder), with
Python 3.10 and no GPU unless the command says so. Paths below are relative to `harness/`.

| Step | Command |
|---|---|
| Tests | `python -m unittest discover -s tests -t .` |
| Fixtures | `python -m specbench.workloads validate --all --materialise` |
| Smoke run (mock) | `python -m specbench.abbench --matrix ../configs/matrix/smoke.json --engine L:/models/basalt-speculative --out ../work/mock-results --mock --port 18105` |
| Six configs (mock) | `python -m specbench.abbench --matrix ../configs/matrix/six-configs.json --engine L:/models/basalt-speculative --out ../work/mock-results --mock --port 18105 --mock-script ../configs/mock/cpp-grep-loop.txt` |
| Report | `python -m specbench.report ../work/mock-results --paper ../paper --include-mock` (real runs: `../results/<run_id>`, no flag; mock and real runs never share a report) |
| Paper | from the repository root: `tectonic paper/main.tex` |
| Real run (GPU) | `python -m specbench.abbench --matrix ../configs/matrix/night-h1.json --engine L:/models/basalt-speculative --out ../results` |

The same commands work from anywhere with `harness/` on `PYTHONPATH`. The tests are also runnable from the
repository root as `python -m unittest discover -s harness/tests -t harness`.

The launcher, client, agent, speculate, microbench and abbench tests start the engine tree's mock server
(`python -m serve.server --mock-engine`, from `L:\modelsasalt-speculative`) on ports 18101, 18102, 18104
and 18117 and stop it again. They skip if that tree is missing or the port is taken. Tests write scratch
files under `work/test-tmp/` and remove them afterwards.

`validate --all` also checks that the core sessions of the seven workspaces together use every typing
variant: the matrices run core sessions only, and the S1 kill criterion needs the instant case.
`--materialise` replays each workspace into git twice (in a temp folder under `work/`) and fails when the
two head commits differ.

### Mock runs

`--mock` starts the mock server (a scripted engine, byte tokenizer, 32768-token context) instead of the
engine, and skips the preflight, the power sampler and the real GPU lock. By default every reply is the
mock's own greeting, so the agent answers at once and the speculator's replies do not parse.
`--mock-script FILE` (repeatable; one reply per request in order, the last repeating) replaces it.
`configs/mock/cpp-grep-loop.txt` is a speculator prediction for `cpp-qa-1` followed by a `grep` tool call:
every request gets it, so the speculator parses, the tool cache prefetches, the context block fills, the
warm-up reads the low-confidence file, and the agent calls `grep` until the round-trip limit, taking its
results from the tool cache in S23, S123 and FULL. Its checks fail by design (the answer is the prediction
text). Each request counts the reply against `max_tokens` in bytes, so a script must stay under the
smallest cap it meets (the speculator's 256).

## Modules

| Module | What it does |
|---|---|
| `client.py` | `ChatClient`: streamed `/v1/chat/completions`, `/v1/ahead/prefill`, raw `/v1/completions`, `/health`, `/slots`, `/metrics`, `/tokenize` |
| `launcher.py` | `Server`: one cold server process tree per use. Waits for the model to load, then stops the whole tree and confirms the port is closed and the VRAM is released |
| `hygiene.py` | `preflight()`, `GpuLock`, `PowerSampler`, `KeepAwake`, plus the process and nvidia-smi helpers the launcher uses |
| `traces.py` | `generate()` seeded typing traces, `debounce()` fire points, `replay()` in real time against a clock |
| `workloads.py` | fixture loading and strict validation, `materialise()` into git, `sandbox()` per session, `evaluate_checks()` |
| `results.py` | run ids, `manifest.json`, the append-only `turns.jsonl` writer with validation, statistics, the loader |
| `tools.py` | `Toolbox`: the agent's six workspace tools, confined to the sandbox, with the deny list and caps |
| `agent.py` | `Agent`: the one place prompts are assembled, and the tool-calling turn loop |
| `speculate.py` | `SpecConfig`, `Speculation`: features S1 to S5 on one background worker per session |
| `abbench.py` | the A/B runner: cold cells, balanced order, budget, resume, `turns.jsonl` |
| `microbench.py` | focused measurements: load, prefill curve, TTFT cases, warm-up effect, switch cost |
| `report.py` | tables and figures for `paper/` from run folders |

## One clock

Everything is timed on `time.perf_counter()`: trace replay, request send and chunk arrival, and power samples.
`PowerSampler` maps nvidia-smi's own timestamps onto that clock. That makes `energy_between(t0, t1)` take the
same values as `ChatResult.t_send`, and pipe buffering in nvidia-smi cannot shift the sample times. The `t_ms`
column of `power.csv` is ms since the sampler started.

## Server facts the client relies on

Read from the engine tree (`serve/handler.py`, `serve/api/openai.py`, `serve/service.py`,
`serve/engine/process.py`):

- The server speaks HTTP/1.0. A stream ends when the server closes the connection, after `data: [DONE]`.
  Keep-alives are SSE comments (`: keep-alive`).
- The session goes out as the `x-session-id` header, one of the headers the server reads.
- The last chunk carries `usage` whether or not `stream_options.include_usage` is set. It has
  `prompt_tokens`, `completion_tokens` and `prompt_tokens_details.cached_tokens` (prompt tokens reused from
  the conversation cache). With the real engine it also carries llama.cpp-style `timings`. The client
  records both.
- `/metrics` (JSON) holds the most recent per-request rows under `requests`, newest first. Each row has:
  `id, path, slot, time, duration_s, finish, prompt_tokens, reused, output_tokens, prompt_ms, decode_tok_s,
  hit_rate, pcie_share, ssd_share, drafts_offered, drafts_accepted, ttft_s, draft_len`. The server
  appends the row before it sends the last chunk. The client matches a row to its request by path,
  start time and token counts, then attaches it as `server_row`.
- The raw `/v1/completions` stream reports no usage. For raw requests, `usage` is built from the matching
  row.
- A server without `/v1/ahead/prefill` answers 404, and `ahead_prefill()` returns `{"status": "unavailable"}`.

## Per-token timeline and `p5_roll32_tok_s`

The engine writes one `T <id>` line per generated token. The server turns each token into at most one SSE
chunk, so the stream is per token, not per draft window. With MTP drafting on, the tokens of one accepted
verify window are written back to back. Their chunks arrive in a burst: the timeline has one entry per
token, and its gaps fall between windows.

Chunks and tokens do not match one to one:

- A chunk can carry several tokens, when the tool-call parser or a stop string held text back, or when a
  character spans several tokens.
- Some tokens produce no chunk at all: `</think>`, tool-call markup and the end-of-turn token.

`ChatClient.count_chunk_tokens(result)` counts the tokens of each chunk after the turn, using the server's
own tokenizer (`POST /tokenize`, which runs in the server process and does not touch the engine). For each
channel (reasoning, content, each tool call), it tokenizes the streamed text accumulated after every chunk
and takes the difference. A chunk's count is the number of tokens its text adds to everything streamed
before it. Tokens the stream never showed are reported as `untimed_tokens` and left off the timeline.

`results.p5_roll32(token_ms, counts)` expands each chunk into its tokens at the chunk's arrival time. It
then takes the 5th percentile of `32 / (t[j] - t[j-32])` over every window of 32 tokens. A window that
arrived in a single burst has no finite rate and is skipped. The result is None when fewer than 33 tokens
have arrival times.

Counting costs one `/tokenize` call per chunk, so it is a separate call made after the turn, never inside a
measured turn. `ChatResult.request_record()` builds the contract's `requests[]` entry. It prefers the
engine's figures from the `/metrics` row and falls back to `usage` and `timings`, then to the client clock.
`decode_ms` is always measured on the client clock, from the first to the last text-carrying chunk.

## Ahead prefill

`ahead_prefill(messages, tools, cancel, **params)` builds its body with the same `chat_body()` as `chat()`,
so a call with the same arguments sends a byte-identical body and the same session header. Pass the
`max_tokens` and sampling parameters of the real request. While waiting for the reply it polls the socket
every `CANCEL_POLL_S` (2 ms; the speculative streams in `speculate.py` use the same step). When another
thread sets the `cancel` event, the call shuts down and closes the socket; the server treats that as the
client leaving. A blocked `recv` is not reliably woken by another thread closing the socket on Windows, so
the waiting thread does the closing itself.

Enter waits for that poll before the real request goes out, so the step sits on the critical path. On
Windows the 1 ms timer resolution is per process and only held while a `RealClock` is open; abbench and
microbench hold it from the first key to the end of the turn. With the poll at 20 ms and the clock closed
at Enter, a mock instant-Enter turn with S1 on waited 11 ms at Enter and lost 17 ms of TTFT to the client
alone, more than the S1 kill criterion's 5 ms.

The reply's `read_tokens` is what the engine actually read. It is at most `prompt_tokens - reused_tokens`,
and usually a little less: the server holds back the draft's unfinished last word, and a cancelled read stops
at a chunk boundary. The contract's `N - R` is that upper bound, not an identity, so nothing in the harness
derives `read_tokens` from the other two.

### Idle-time reads and the slot

With S1 on, `Speculation` also reads while nobody types. `on_session_open()` queues an ahead read of
`agent.build_messages([], "")` (system prompt and tools), behind any session-open warm-up reads.
`on_turn_end(actual, history=...)`, which abbench calls right after a turn's last request when another turn
follows (and microbench's ttft cases after their warm-up conversation), queues one of
`build_messages(history, "")`. For the empty draft the server reads up to the final user message's header
and holds back the newline after it; it answers `skipped` when nothing new is readable, which counts as
success. Both run on the same single worker, count in `ahead_calls` and `ahead_ms` of the turn they
precede, are dropped by a draft that arrives while they are queued (one already running finishes, since its
prompt is a prefix of the draft's), and are cancelled by Enter.

Session open precedes typing: abbench and microbench call `on_session_open()` and then wait until the worker
is idle, at most `speculate.SESSION_OPEN_WAIT_S` (8 s), before turn 0's first keystroke, in every config (it
returns at once when nothing is queued). The wait goes into turn 0's detail as `session_open_wait`
(`{"ms", "idle", "limit_s"}`). Session-open warm-up reads still queued when the first draft arrives are
dropped, and a running one is cancelled.

### One draft cycle, and the speculator riding the draft

Each draft is one cycle on the single worker, in this order:

1. (S1) the ahead read of the draft with the current context block, always first. When the speculator is due
   it goes out even for a growth under `min_new_chars`, so the speculator finds the whole draft in the slot.
2. (S2) the speculator, when the draft has at least `min_chars` characters and changed by
   `spec_min_new_chars` (24) since the turn's last run. It is never started once Enter has come or while a
   newer draft waits; a newer draft that arrives while it still reads its suffix drops it (`superseded`), one
   that arrives while it decodes lets it finish.
3. (S3, S4) tool-cache fills for confident predictions and the context block update. No GPU.
4. (S1) when step 3 grew the block, one more ahead read (forced), so the block and the draft are in the slot in
   their final order. The block precedes the draft in the user message, so this re-reads the draft after the
   block: the price of an accepted file, paid in idle time.

The speculator is an ordinary chat request in the main session: `agent.build_messages(history, draft +
suffix, block)` with the agent's tools and request parameters, `max_tokens` 256 and the strict JSON schema
as `response_format`. The suffix (`Speculation.speculator_suffix`) is a blank line, a separator line, the
instruction (the text above is an unfinished draft; do not answer it, act on it or call tools; one JSON
object only, in the schema), the workspace summary capped at `summary_max_chars` (3000) and the recently
mentioned files. Up to the end of the draft the prompt is the ahead read's, so the run reads only the
suffix; each run records the server's `prompt_tokens`, `reused_tokens` and `read_tokens` and `ahead_left`,
the reused + read tokens of the ahead read before it, which `reused_tokens` should equal (in
`speculation.jsonl`, `speculation.speculator.runs`). Nothing must follow a run: a finished draft read leaves
a checkpoint at the draft's end, and the next ahead read or the real request resumes there.

`tool_choice` is not sent: the server's `"none"` offers no tools (`serve/frontend.py forced_call`), so the
prompt would render without them and the prefix would change. With tools offered, the strict schema lets the
grammar take either the JSON value or a tool call (`serve/api/grammar.py`); a run that calls a tool is
recorded with status `tool_call` and its call is never run.

### Warm-up reads and the slot

Warm-up reads (S5) are the lowest priority. At session open they run only until the first draft of the first
turn arrives. During a turn, a draft cycle with a prediction leaves at most one read of its low-confidence
files behind; it is started only when the worker would otherwise go idle and no draft waits, and a new draft
or Enter drops it. Each read is at most `warm_request_chars` (8000) characters.

The server has one slot. A warm-up read (its own session id) or a search pushes the main conversation out of
it. With S1 on, each is followed by an ahead read of the main conversation before the worker goes idle,
forced past the skip rules when the draft did not change, and no speculator or warm-up request starts once
Enter has come. With S1 off nothing brings the main conversation back, and the turn records
`main_parked_at_enter: true` (the report's Parked column). The speculator rides the main session and never
parks it. `ahead_in_flight_at_enter` records an ahead read still on the wire at Enter, which Enter has to
stop before the real request goes out.

### Files already in the context block

A whole-file `read` (no `offset` or `limit`) of a file whose full content sits in a `<workspace_context>`
block of this turn or an earlier one, unchanged on disk since (same sha256), is answered with one line
instead of the content: `<path> is already loaded in <workspace_context> above (sha256 <12 hex>,
unchanged). Use that copy.` (`Toolbox.context_pointer`, `agent.loaded_files`). The pointer is charged to the
turn's read budget like any result. When it fits, the call is recorded as cached and counted in
`context_pointer_hits`; when the budget refuses it, the model gets the refusal and the call is a plain error
result, neither cached nor counted. A partial read returns the real lines, and a file changed on
disk returns the real content. The system prompt's "Files already loaded" section tells the model the same.

## Launcher

- Real mode runs `<engine>\bin\basalt.exe serve --config <cfg> --python <sys.executable> --port <port>`.
  The command line's `--port` wins over the config, as the server documents. For that process tree only,
  PATH starts with the CUDA 13.5 `bin\x64` and `bin` folders.
- Mock mode runs `python -m serve.server --mock-engine --port <port>` from the engine tree, with an optional
  `--script` per scripted reply.
- `start()` polls `/health` until `loaded` is true and `loading` is false, and returns the seconds since
  spawn. stdout and stderr go to one log file in `log_dir`. If the server exits early, the error includes
  the log tail.
- `stop()` first asks the server to `/unload` (real mode), so the engine shuts itself down cleanly. It then
  sends Ctrl+Break to the process group (SIGTERM on Linux), waits, and force-kills anything left in the
  process tree it recorded: the launcher, the Python server and the engine child. Before returning, it
  confirms the port is closed. In real mode it also polls nvidia-smi until no process from the tree is on a
  GPU and each card's used memory is within 1 GiB of the figure recorded before start.

## Hygiene

- `preflight(gpus)` refuses a box with any of these:
  - a compute process using memory on the run's GPUs. Desktop entries that report no memory figure are
    ignored; on WDDM, every desktop app is listed that way.
  - more than 3 GiB in use on the main card.
  - `bztransmit*` or `bzfilelist*` running.
  - another `basalt*` process running.
  - less than 110 GiB of available RAM.
  - a card above 70 C.

  It reports, without judging, power limits, driver version and PCIe link (an idle card drops its link
  generation).
- `GpuLock` is `work/gpu.lock`, created with `O_EXCL` and holding JSON `{pid, started, started_unix, label}`.
  A lock is stale when its pid is dead, or when a live process with that pid started after the lock was
  written (pid reuse). Stale locks are moved aside atomically before they are removed.
- `PowerSampler` runs one `nvidia-smi --loop-ms=500` process and writes `power.csv`.
  `energy_between(t0, t1)` integrates with the trapezoid rule. It returns None for a stretch the samples do
  not cover to within two sampling intervals.
- `KeepAwake` calls `SetThreadExecutionState`. Enter it and exit it on the benchmark thread.

## Traces

- Typing speed: words per minute at 5 characters per word.
- Each key gap is drawn from a log-normal around the mean gap and clamped.
- A pause follows every word, and a thinking pause of 0.6 to 2.0 s comes every 4 to 9 words.
- Variants:
  - `backspace`: two to four typo runs (1 to 3 wrong keys, sometimes a correct key or two more, then a
    pause, backspaces and the right text).
  - `mid_edit`: the text is typed with one middle word wrong. After a pause, that word is backspaced and
    retyped, and the cursor goes back to the end before Enter.
  - `paste_then_instruct`: the instruction is sent as `paste + "\n\n" + instruction`.
- `debounce()` follows the contract literally. A paste fires at once, and a following pause of 400 ms or
  more fires again with the same draft. Consumers skip repeated drafts.
- `replay()` runs on an absolute schedule from its start, so a slow callback delays only what it overlaps.
  `RealClock` raises the Windows timer resolution to 1 ms while in use.

## Workloads

- `answer_regex` takes `values` (a list of patterns that must all match, the form the other checks use) or
  `pattern` (one pattern). Both may be given only if `values == [pattern]`.
- Matching is case-insensitive. Regex checks also use multiline mode.
- "The last three commits change existing files" is enforced as follows: each of the three must give at
  least one existing file new content. It may also add new files.
- `materialise()` replays `history.json` with the user's and the system's git configuration shut out:
  `core.autocrlf` false, no signing, fixed author and dates. The same fixture gives the same commit hashes,
  and the work tree is checked byte for byte against `tree/`.
- `sandbox()` copies a cached materialised repository (`work/materialised/<id>`). The cache is rebuilt when
  the fixture's fingerprint changes. Each copy is checked against `tree/` before a session gets it.

## Hardware configs

`configs/hw/H1.json` (RTX 5090 alone, `gpu "1"`) and `H2.json` (`gpu "1,0"`, `gpu-mode "peer"`) are
version-2 server configs. The engine's own `load_config_file` accepts both, and the engine binary accepts
every flag in them.

- `"totals-file": "none"` stops the server from writing a lifetime totals file beside the config.
- No `expert-profile-save`, so no learned placement carries over between runs.
- No sampling defaults: requests send greedy decoding and the seed themselves.

### Server profiles

Each feature config runs on a server profile (`results.CONFIG_SERVER_PROFILE`). `B0`, `S1`, `S23` and `S123`
run on `base`, the hardware profile unchanged: the speculator rides the main session and sends nothing under
a second session id. `B0C`, `S5` and `FULL` run on `cache`, which adds `"conversation-cache-mib": 8192` to the
`engine` section, so a main conversation pushed out of the one slot by a warm-up read is parked in RAM rather
than wiped. `B0C` is the no-feature baseline on that server. When
a run starts, abbench writes the `cache` copy once per hardware profile to
`<run>/server-configs/<hw>-cache.json` (never into `configs/`), and every cell's server starts from its
config's file. The manifest's `server_profiles` records the profile, the overlay, the file and the full
effective config per (hardware profile, config), each `executed_order` entry names its cell's profile, and
the report labels every config with it, e.g. `S5 (cache)`.

A copy must mean what the hardware profile means, so abbench refuses one when:

- a key the server resolves against the config's own folder (`model`, `tokenizer`, `image-dir`, under any
  spelling the server accepts, in the `server` or `engine` section or a model entry) holds a relative path;
  it would point into the run folder for the cache-profile configs only.
- a model entry sets a key of the overlay (`conversation-cache-mib`): a model entry's settings win over the
  `engine` section, so the overlay would not apply to that model.

An existing copy is never rewritten. On resume abbench computes every (hardware profile, config) entry again
and refuses the run unless all of them equal what the manifest recorded, and an existing copy with different
bytes is refused with its path, so a changed `configs/hw/<hw>.json` or `results.SERVER_PROFILES` cannot move
the remaining cells onto another server. A run with cells behind it but no recorded `server_profiles` (one
started before profiles existed) is refused too: report it as it is and start a new run with `--new`.

The report keeps each kill criterion on one server profile where it can: S1 against B0 and the S2+S3
wall-time criterion as S123 against S1 (all base), and S5 against B0C (both cache), so the cache's own effect
is not credited to a feature. FULL (cache) against S123 (base) cannot stay on one profile and its wall part
says `cross-profile`; so does S5 against B0 when B0C did not run.

## Energy per turn

`energy_j` integrates GPU power from the end of the previous turn's last request (turn 0: from just before
`on_session_open()`) to the end of the turn's last request. The windows of a session's turns meet, so the
turn-end ahead read, which starts right after a turn's last request and runs while that turn is counted and
checked, is paid for in the next turn, where its `ahead_calls` and `ahead_ms` are counted. Every config gets
the same windows; B0 simply spends nothing extra in the gap. `speculation.jsonl` keeps the Enter-to-end
figure as `energy_enter_j`.

## Older result files

`results.load_turns` (and with it `load_run`, the report and a resumed run's writer) reads a record written
before `context_pointer_hits`, `main_parked_at_enter` and `ahead_in_flight_at_enter` existed with `0`,
`false` and `false` for them (`results.upgrade_turn`), so the committed `results/20261201T142219Z-b0-core` run
still loads. New records are always written with all three keys.
