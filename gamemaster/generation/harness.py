"""Generation harness (DESIGN.md §8): local models write Othello players with opencode.

For each model and generation number:
  1. Prepare a fresh workspace (PLAYER_SPEC.md + the template player.py) and a
     fresh opencode home whose config points only at the local Ollama server.
  2. Load the model in Ollama before the clock starts (loading is not timed).
  3. Run opencode headless in the agent sandbox with the generation prompt.
  4. When opencode stops, run the full conformance suite on player.py. If it
     fails and time is left, send the report back to the model (at most
     ``feedback_turns`` times).
  5. Record metrics and copy the player to players/generated/<slug>/gen-<n>/.

Everything the model does happens in the agent sandbox (see sandbox.py).
Transcripts and workspaces are kept under data/generation/ (git-ignored).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .models import ModelEntry, Ollama, Registry
from .sandbox import HostServices, agent_command, find_opencode, run_checker

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "docs" / "PLAYER_SPEC.md"
TEMPLATE = ROOT / "templates" / "python-player" / "player.py"
PROMPT = Path(__file__).with_name("prompt.md")
DATA_ROOT = ROOT / "data" / "generation"
OUTPUT_ROOT = ROOT / "players" / "generated"

Progress = Callable[[str], None]

FEEDBACK = """The conformance self-test still FAILS. This is the report from `arena conformance . --full`:

```
{report}
```

Fix `player.py` so that every check passes, then run `arena conformance . --full` yourself to confirm. \
Remember: implement the Othello rules yourself (requests usually have no `legal_moves`), use only the \
standard library, and answer every move well within the time limit."""


@dataclass
class GenerationSettings:
    timeout_min: float = 60
    feedback_turns: int = 3
    force: bool = False
    trial_s: float = 60     # trial games per passing player after the model is unloaded; 0 = off
    data_root: Path = DATA_ROOT
    output_root: Path = OUTPUT_ROOT


def sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def opencode_config(model: ModelEntry, ollama_url: str) -> dict[str, Any]:
    """opencode config for the agent sandbox: one provider, one model, nothing online."""
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"ollama/{model.id}",
        "autoupdate": False,
        "share": "disabled",
        "permission": {"external_directory": "deny", "webfetch": "deny", "websearch": "deny"},
        "provider": {
            "ollama": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Ollama (local)",
                # Inside the sandbox Ollama is reached through the relay on 127.0.0.1.
                "options": {"baseURL": f"http://127.0.0.1:{_port(ollama_url)}/v1", "timeout": 1_800_000},
                "models": {model.id: {"name": model.id,
                                      **({"options": model.options} if model.options else {}),
                                      **({"limit": model.limit} if model.limit else {})}},
            }
        },
    }


def _port(url: str) -> int:
    tail = url.rsplit(":", 1)[-1].strip("/")
    return int(tail) if tail.isdigit() else 11434


class TranscriptStats:
    """Summarises opencode's --format json event stream."""

    def __init__(self) -> None:
        self.steps = 0
        self.tools: dict[str, int] = {}
        self.tool_errors = 0
        self.tokens = {"input": 0, "output": 0, "reasoning": 0}
        self.retries = 0
        self.errors: list[str] = []
        self.last_text = ""

    def feed(self, event: dict[str, Any]) -> str | None:
        """Update the counters; return a one-line progress message, if any."""
        kind = event.get("type")
        part = event.get("part") or {}
        if kind == "step_finish" or part.get("type") == "step-finish":
            self.steps += 1
            for k in self.tokens:
                self.tokens[k] += int((part.get("tokens") or {}).get(k) or 0)
            return None
        if part.get("type") == "tool":
            state = part.get("state") or {}
            if state.get("status") in ("completed", "error"):
                name = part.get("tool", "?")
                self.tools[name] = self.tools.get(name, 0) + 1
                if state.get("status") == "error":
                    self.tool_errors += 1
                detail = _tool_detail(name, state.get("input") or {})
                return f"{name}{' (error)' if state.get('status') == 'error' else ''}{detail}"
            return None
        if kind == "text":
            self.last_text = part.get("text", "")
            return None
        if kind == "retry":
            self.retries += 1
            return f"retry: {(event.get('error') or {}).get('message', '')[:120]}"
        if isinstance(kind, str) and kind.endswith("error"):
            msg = json.dumps(event.get("error") or event)[:300]
            self.errors.append(msg)
            return f"error: {msg}"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {"steps": self.steps, "tools": self.tools, "tool_errors": self.tool_errors,
                "tokens": self.tokens, "retries": self.retries, "errors": self.errors[:20],
                "final_text": self.last_text[-2000:]}


def _tool_detail(name: str, inp: dict[str, Any]) -> str:
    for key in ("command", "filePath", "path", "pattern"):
        if key in inp:
            value = str(inp[key]).replace("\n", " ")
            return f": {value[:100]}"
    return ""


async def _run_agent(cmd: list[str], transcript: Path, stderr_path: Path, timeout_s: float,
                     progress: Progress) -> tuple[str, int | None, TranscriptStats]:
    """Run one opencode invocation. Returns (outcome, exit code, stats)."""
    stats = TranscriptStats()
    with stderr_path.open("wb") as err:
        proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE, stderr=err,
                                                    start_new_session=True, limit=16 * 1024 * 1024)

        async def consume() -> None:
            assert proc.stdout
            with transcript.open("ab") as out:
                async for line in proc.stdout:
                    out.write(line)
                    out.flush()
                    try:
                        msg = stats.feed(json.loads(line))
                    except ValueError:
                        continue
                    if msg:
                        progress(f"    {msg}")

        try:
            await asyncio.wait_for(asyncio.gather(consume(), proc.wait()), timeout=timeout_s)
            return "exited", proc.returncode, stats
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
            await proc.wait()
            return "timeout", None, stats


def _summarise_report(text: str) -> dict[str, Any]:
    lines = text.strip().splitlines()
    failed = [line.strip()[7:] for line in lines if line.strip().startswith("[FAIL]")]
    passed = any(line.startswith("RESULT: PASS") for line in lines)
    return {"passed": passed, "failed_checks": failed, "result_line": lines[-1] if lines else ""}


def _environment(opencode: Path, ollama: Ollama) -> dict[str, Any]:
    try:
        oc_version = subprocess.run([str(opencode), "--version"], capture_output=True, text=True,
                                    timeout=30).stdout.strip()
    except Exception:
        oc_version = None
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    return {"host": socket.gethostname(), "platform": platform.platform(), "opencode": oc_version,
            "ollama": ollama.version(), "git_commit": commit}


FALLBACK_CANDIDATES = 3


async def _fallback(snapshots: list[dict[str, Any]], final_sha: str | None, run_dir: Path,
                    progress: Progress, label: str) -> dict[str, Any]:
    """Re-check versions that passed a self-test, newest first, with the full suite.

    The model may have passed only the fast self-test with a version, and the full suite
    plays games, so every candidate is checked again before it can be submitted. At most
    FALLBACK_CANDIDATES distinct versions are tried; identical copies and the final file
    itself (already known to fail) are skipped.
    """
    seen = {final_sha}
    candidates = []
    for snap in reversed(snapshots):
        if snap["sha256"] not in seen:
            seen.add(snap["sha256"])
            candidates.append(snap)
    tried: list[dict[str, Any]] = []
    check_dir = run_dir / "fallback-check"
    for snap in candidates[:FALLBACK_CANDIDATES]:
        progress(f"{label}: final player.py fails; re-checking {snap['path'].name} "
                 f"(passed self-test{' --full' if snap['full'] else ''} at {snap['t'] / 60:.1f} min) ...")
        shutil.rmtree(check_dir, ignore_errors=True)
        check_dir.mkdir()
        shutil.copy(snap["path"], check_dir / "player.py")
        _, report = await run_checker(check_dir, full=True)
        (run_dir / f"check-{snap['path'].stem}.txt").write_text(report)
        summary = _summarise_report(report)
        tried.append({"snapshot": snap["path"].name, "passed": summary["passed"]})
        if summary["passed"]:
            progress(f"{label}: {snap['path'].name} passes; submitting it instead of the final file")
            return {"passed": True, "snapshot": snap["path"].name, "selftest_t": snap["t"],
                    "selftest_full": snap["full"], "sha256": snap["sha256"], "check": summary,
                    "tried": tried, "player": check_dir / "player.py"}
    return {"passed": False, "tried": tried}


async def generate_one(model: ModelEntry, n: int, registry: Registry, settings: GenerationSettings,
                       progress: Progress = print) -> dict[str, Any]:
    out_dir = settings.output_root / model.slug / f"gen-{n}"
    meta_path = out_dir / "generation.json"
    if meta_path.exists() and not settings.force:
        progress(f"{model.slug} gen-{n}: already generated ({meta_path}); use --force to redo")
        return json.loads(meta_path.read_text())

    ollama = Ollama(registry.ollama_url)
    opencode = find_opencode()
    installed = ollama.installed()
    meta: dict[str, Any] = {
        "model": model.id, "slug": model.slug, "generation": n,
        "model_digest": (installed.get(model.id) or {}).get("digest"),
        "environment": _environment(opencode, ollama),
        "settings": {"timeout_min": settings.timeout_min, "feedback_turns": settings.feedback_turns,
                     "model_options": model.options, "model_limit": model.limit},
        "prompt_sha256": sha256(PROMPT), "spec_sha256": sha256(SPEC), "template_sha256": sha256(TEMPLATE),
        "started_at": time.time(),
    }
    if model.id not in installed:
        progress(f"{model.slug} gen-{n}: model {model.id} is not installed in Ollama; skipped")
        meta.update(status="not_installed")
        return meta

    # Fresh workspace and opencode home.
    run_dir = settings.data_root / model.slug / f"gen-{n}"
    shutil.rmtree(run_dir, ignore_errors=True)
    work, home = run_dir / "work", run_dir / "home"
    work.mkdir(parents=True)
    (home / ".config" / "opencode").mkdir(parents=True)
    shutil.copy(SPEC, work / "PLAYER_SPEC.md")
    shutil.copy(TEMPLATE, work / "player.py")
    (home / ".config" / "opencode" / "opencode.json").write_text(
        json.dumps(opencode_config(model, registry.ollama_url), indent=2))

    progress(f"{model.slug} gen-{n}: loading {model.id} in Ollama (not timed) ...")
    meta["model_load_s"] = round(await asyncio.to_thread(ollama.load, model.id), 1)

    prompt = PROMPT.read_text().replace("{model_id}", model.id)
    budget_s = settings.timeout_min * 60
    start = time.monotonic()
    turns: list[dict[str, Any]] = []
    selftests: list[dict[str, Any]] = []
    status = "failed_conformance"

    snapshots: list[dict[str, Any]] = []
    snap_dir = run_dir / "snapshots"

    def on_selftest(full: bool, code: int, output: str, source: bytes | None) -> None:
        summary = _summarise_report(output)
        entry = {"t": round(time.monotonic() - start, 1), "full": full, "passed": summary["passed"]}
        selftests.append(entry)
        if summary["passed"] and source is not None:
            # Keep every version that passed a self-test, as a fallback (see _fallback).
            snap_dir.mkdir(exist_ok=True)
            path = snap_dir / f"selftest-{len(selftests):02d}.py"
            path.write_bytes(source)
            entry["snapshot"] = path.name
            snapshots.append({**entry, "path": path, "sha256": hashlib.sha256(source).hexdigest()})
        progress(f"    [model ran self-test{' --full' if full else ''}: "
                 f"{'PASS' if summary['passed'] else 'FAIL'}]")

    async with HostServices(work, ollama_port=_port(registry.ollama_url), on_selftest=on_selftest) as hs:
        message = prompt
        for turn in range(1 + settings.feedback_turns):
            remaining = budget_s - (time.monotonic() - start)
            if remaining < 30:
                status = "timeout"
                break
            label = "initial prompt" if turn == 0 else f"feedback {turn}/{settings.feedback_turns}"
            progress(f"{model.slug} gen-{n}: opencode run {turn + 1} ({label}), "
                     f"{remaining / 60:.0f} min left")
            argv = ["run", "--standalone", "--auto", "--archived", "--format", "json",
                    "-m", f"ollama/{model.id}", *(["--continue"] if turn else []), message]
            cmd = agent_command(work, home, hs.rundir, opencode, argv, ollama_port=_port(registry.ollama_url))
            t0 = time.monotonic()
            outcome, code, stats = await _run_agent(cmd, run_dir / f"run-{turn + 1}.jsonl",
                                                    run_dir / f"run-{turn + 1}.stderr", remaining, progress)
            turn_info = {"turn": turn + 1, "kind": label, "outcome": outcome, "exit_code": code,
                         "seconds": round(time.monotonic() - t0, 1), **stats.to_dict()}
            turns.append(turn_info)
            if outcome == "timeout":
                status = "timeout"
                progress(f"{model.slug} gen-{n}: time budget used up")
                break
            progress(f"{model.slug} gen-{n}: checking player.py (full conformance) ...")
            check_code, report = await run_checker(work, full=True)
            (run_dir / f"check-{turn + 1}.txt").write_text(report)
            summary = _summarise_report(report)
            turn_info["check"] = summary
            progress(f"{model.slug} gen-{n}: {'PASS' if summary['passed'] else 'FAIL: ' + '; '.join(summary['failed_checks'][:4])}")
            if summary["passed"]:
                status = "passed"
                break
            message = FEEDBACK.format(report=report.strip()[-6000:])
        selftest_calls = hs.selftest_calls

    elapsed = time.monotonic() - start
    # Final check (not timed) so every generation has a definitive result.
    if status == "timeout":
        _, report = await run_checker(work, full=True)
        (run_dir / "check-final.txt").write_text(report)
        final = _summarise_report(report)
    else:
        final = turns[-1].get("check") or {"passed": False, "failed_checks": [], "result_line": ""}

    player = work / "player.py"
    final_sha = sha256(player) if player.exists() else None
    fallback = None
    if not final["passed"] and snapshots:
        fallback = await _fallback(snapshots, final_sha, run_dir, progress, f"{model.slug} gen-{n}")
    if fallback and fallback["passed"]:
        # The model's last file fails, but an earlier version passed: submit that one.
        player = fallback.pop("player")
        status = "passed_snapshot"
        changed = True
    else:
        changed = player.exists() and final_sha != sha256(TEMPLATE)
        if not changed:
            status = "no_player"
        elif status == "timeout" and final["passed"]:
            status = "passed_after_timeout"
        if fallback:
            fallback.pop("player", None)

    totals = {"tokens": {k: sum(t["tokens"][k] for t in turns) for k in ("input", "output", "reasoning")},
              "steps": sum(t["steps"] for t in turns),
              "tool_calls": sum(sum(t["tools"].values()) for t in turns)}
    meta.update(
        status=status, finished_at=time.time(), wall_s=round(elapsed, 1),
        opencode_runs=len(turns), feedback_used=max(0, len(turns) - 1),
        selftest_calls=selftest_calls, selftests=selftests, totals=totals, turns=turns, final_check=final,
        final_player_sha256=final_sha, fallback=fallback,
        player_sha256=sha256(player) if changed else None,
        player_lines=len(player.read_text().splitlines()) if changed else None,
        run_dir=str(run_dir),
    )

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    if changed:
        shutil.copy(player, out_dir / "player.py")
    if status == "passed_snapshot" and (work / "player.py").exists():
        # Keep the model's last (failing) file next to the submitted one, for inspection.
        shutil.copy(work / "player.py", out_dir / "final-player.py.txt")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    progress(f"{model.slug} gen-{n}: {status} in {elapsed / 60:.1f} min "
             f"({len(turns)} opencode run(s), {selftest_calls} self-test call(s) by the model, "
             f"{totals['tokens']['output']} output tokens) -> {out_dir}")
    return meta


async def generate(registry: Registry, settings: GenerationSettings, models: list[ModelEntry],
                   generations: list[int], progress: Progress = print) -> list[dict[str, Any]]:
    results = []
    for model in models:
        for n in generations:
            try:
                results.append(await generate_one(model, n, registry, settings, progress))
            except Exception as e:  # keep going with the next generation
                progress(f"{model.slug} gen-{n}: ERROR {type(e).__name__}: {e}")
                results.append({"model": model.id, "slug": model.slug, "generation": n,
                                "status": "error", "error": f"{type(e).__name__}: {e}"})
        try:
            Ollama(registry.ollama_url).unload(model.id)
        except Exception:
            pass
        if settings.trial_s > 0:
            await _trial_model(model, generations, settings, progress)
    return results


PASSED_STATUSES = ("passed", "passed_after_timeout", "passed_snapshot")


async def _trial_model(model: ModelEntry, generations: list[int], settings: GenerationSettings,
                       progress: Progress) -> None:
    """Trial games for this model's passing players (DESIGN.md D23). Runs after the model is
    unloaded, so Ollama does not slow the players down. A measurement only: the model never
    sees it. The result is added to each generation.json as "trial"."""
    from ..players.docker import docker_available
    from ..trial import TrialSettings, trial_players

    todo = []
    for n in generations:
        out = settings.output_root / model.slug / f"gen-{n}"
        meta_path = out / "generation.json"
        if not meta_path.exists() or not (out / "player.py").exists():
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("status") in PASSED_STATUSES and "trial" not in meta:
            todo.append((f"{model.slug}/gen-{n}", out))
    if not todo:
        return
    docker = docker_available()
    progress(f"{model.slug}: trial games for {len(todo)} passing player(s), "
             f"{settings.trial_s:g} s each ({'docker' if docker else 'subprocess'}) ...")
    try:
        results = await trial_players(todo, TrialSettings(budget_s=settings.trial_s), docker=docker,
                                      progress=lambda msg: progress(f"  trial {msg}"))
    except Exception as e:
        progress(f"{model.slug}: trial games failed: {type(e).__name__}: {e}")
        return
    for name, out in todo:
        meta_path = out / "generation.json"
        meta = json.loads(meta_path.read_text())
        r = dict(results.get(name) or {"error": "no result"})
        r.pop("game_list", None)
        r["launcher"] = "docker" if docker else "subprocess"
        meta["trial"] = r
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def load_reports(output_root: Path = OUTPUT_ROOT) -> list[dict[str, Any]]:
    out = []
    for meta in sorted(output_root.glob("*/gen-*/generation.json")):
        try:
            out.append(json.loads(meta.read_text()))
        except ValueError:
            continue
    return out
