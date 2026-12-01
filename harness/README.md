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
| All six configs (mock) | `python -m specbench.abbench --matrix ../configs/matrix/six-configs.json --engine L:/models/basalt-speculative --out ../work/mock-results --mock --port 18105 --mock-script ../configs/mock/cpp-grep-loop.txt` |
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
smallest cap it meets (the speculator's 384).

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
