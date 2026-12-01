"""specbench: the measurement harness for basalt-spec-decode.

The package drives a Basalt server the way a single local user would: it
replays typing in real time, sends the real OpenAI-style requests, runs the
speculative work in the gaps, and writes raw results that the report turns
into figures.  docs/CONTRACT.md fixes every interface and file format.

Module map (harness core):

    client     HTTP client for the server (streaming chat, ahead prefill,
               raw completions, health/slots/metrics)
    launcher   one cold server process per use, started and fully stopped
    hygiene    preflight checks, the GPU lock, the power sampler, keep-awake
    traces     seeded typing traces, debounce fire points, real-time replay
    workloads  fixture loading and validation, git materialisation,
               per-session sandboxes, answer and file checks
    results    run ids, manifest and turns.jsonl writers, statistics, loader

Everything is standard library only (numpy and friends are reserved for the
report module).
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Repository anchors.  The package lives at <repo>/harness/specbench, so the
# repository root is two levels above this file.  Every default path in the
# harness (work/, results/, fixtures/) hangs off this one constant.
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]

# Scratch space: materialised repos, sandboxes, logs, the GPU lock file.
WORK_DIR = REPO_ROOT / "work"

# The seven synthetic workspaces live here, one folder per workspace id.
FIXTURES_DIR = REPO_ROOT / "fixtures" / "workspaces"

# Raw results, one folder per run id.
RESULTS_DIR = REPO_ROOT / "results"

__all__ = ["REPO_ROOT", "WORK_DIR", "FIXTURES_DIR", "RESULTS_DIR"]
