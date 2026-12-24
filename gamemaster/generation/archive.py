"""Archive a finished generation run: `arena archive NAME`.

A generation run writes players to players/generated/ and raw logs to data/generation/.
Archiving turns that into a self-contained, publishable record and clears both, so the
next run starts fresh:

  results/NAME/                        (committed)
    README.md                          overall report (generated)
    generations.csv, generations.json  one row / record per generation
    inputs/                            prompt, player spec, template and model registries used
    players/<slug>/gen-<n>/            player.py (if any), generation.json, final-player.py.txt
  data/runs/NAME/generation/           raw logs, opencode homes, work dirs (local, git-ignored)

Everything under results/NAME is scrubbed: the repository path becomes relative, the home
directory becomes ~, and the host name becomes "local". The archive is checked afterwards and
refused if any of them is still present.
"""

from __future__ import annotations

import csv
import io
import json
import os
import platform
import shutil
import socket
import statistics
import time
from pathlib import Path
from typing import Any

from .harness import DATA_ROOT, OUTPUT_ROOT, PROMPT, ROOT, SPEC, TEMPLATE, load_reports, sha256

RESULTS_ROOT = ROOT / "results"
RUNS_ROOT = ROOT / "data" / "runs"

STATUS_MEANING = {
    "passed": "the final player.py passed the full conformance check",
    "passed_after_timeout": "the time budget ran out, but the file left behind passed the full conformance check",
    "passed_snapshot": "the final file failed, but an earlier self-tested version passed the full check and was kept",
    "failed_conformance": "a player.py was written but failed the full conformance check",
    "timeout": "the time budget ran out and the file left behind failed the full check",
    "no_player": "no usable player.py was written",
    "not_installed": "the model was not installed in Ollama, so nothing ran",
}

PASSED = ("passed", "passed_after_timeout", "passed_snapshot")


# ---------------------------------------------------------------- scrubbing

class Scrubber:
    def __init__(self, root: Path = ROOT, home: Path | None = None, host: str | None = None):
        self.pairs = [(str(root) + "/", ""), (str(root), "."),
                      (str(home or Path.home()), "~")]
        self.host = host or socket.gethostname()
        self.pairs.append((self.host, "local"))
        self.forbidden = [str(home or Path.home()), self.host]

    def text(self, s: str) -> str:
        for old, new in self.pairs:
            if old:
                s = s.replace(old, new)
        return s

    def obj(self, o: Any) -> Any:
        if isinstance(o, str):
            return self.text(o)
        if isinstance(o, list):
            return [self.obj(x) for x in o]
        if isinstance(o, dict):
            return {self.text(k): self.obj(v) for k, v in o.items()}
        return o

    def leaks(self, folder: Path) -> list[str]:
        found = []
        for p in folder.rglob("*"):
            if p.is_file():
                data = p.read_text(errors="replace")
                found += [f"{p.relative_to(folder)}: {bad!r}" for bad in self.forbidden if bad and bad in data]
        return found


# ---------------------------------------------------------------- token rates

MIN_TIMED_TOKENS = 300   # shorter steps are dominated by prompt reading and timing noise


def token_rate(run_dir: Path, min_tokens: int = MIN_TIMED_TOKENS) -> dict[str, Any]:
    """Output tokens per second over completed model steps, from opencode's event logs.

    A step runs from step_start to step_finish; tool execution time inside it is subtracted.
    The remainder still includes reading the prompt, so this slightly understates pure
    decoding speed. Only steps with at least `min_tokens` output tokens are timed.
    Responses that never finished (stalls) have no step_finish and are left out.
    """
    out_tokens, seconds, steps = 0, 0.0, 0
    for log in sorted(run_dir.glob("run-*.jsonl")):
        start, tool_ms = None, 0
        for line in log.read_text(errors="replace").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            t = e.get("type")
            if t == "step_start":
                start, tool_ms = e.get("timestamp"), 0
            elif t == "tool_use":
                tm = (e.get("part", {}).get("state") or {}).get("time") or {}
                if "start" in tm and "end" in tm:
                    tool_ms += tm["end"] - tm["start"]
            elif t == "step_finish" and start is not None:
                tk = e.get("part", {}).get("tokens") or {}
                out = (tk.get("output") or 0) + (tk.get("reasoning") or 0)
                dur = (e.get("timestamp", start) - start - tool_ms) / 1000
                if out >= min_tokens and dur > 0:
                    out_tokens += out
                    seconds += dur
                    steps += 1
                start = None
    return {"tok_per_s": round(out_tokens / seconds, 1) if seconds else None,
            "timed_steps": steps}


# ---------------------------------------------------------------- rows

def condition(meta: dict[str, Any]) -> str:
    s = meta.get("settings") or {}
    parts = [f"{k}={v}" for k, v in (s.get("model_options") or {}).items()]
    parts += [f"max output {v}" if k == "output" else f"{k} limit {v}"
              for k, v in (s.get("model_limit") or {}).items()]
    return ", ".join(parts) if parts else "as packaged"


def row(meta: dict[str, Any], rate: dict[str, Any]) -> dict[str, Any]:
    st = meta.get("selftests") or []
    totals = meta.get("totals") or {}
    tokens = totals.get("tokens") or {}
    fc = meta.get("final_check") or {}
    return {
        "model": meta.get("model"),
        "slug": meta.get("slug"),
        "condition": condition(meta),
        "generation": meta.get("generation"),
        "status": meta.get("status"),
        "minutes": round((meta.get("wall_s") or 0) / 60, 1),
        "opencode_runs": meta.get("opencode_runs"),
        "feedback_used": meta.get("feedback_used"),
        "selftests": len(st),
        "selftests_passed": sum(1 for s in st if s.get("passed")),
        "steps": totals.get("steps"),
        "tool_calls": totals.get("tool_calls"),
        "input_tokens": tokens.get("input"),
        "output_tokens": tokens.get("output"),
        "tok_per_s": rate.get("tok_per_s"),
        "player_lines": meta.get("player_lines"),
        "final_check_passed": fc.get("passed"),
        "first_failed_check": ((fc.get("failed_checks") or [""])[0] or "")[:200],
        "model_digest": meta.get("model_digest"),
        **_trial_columns(meta.get("trial")),
    }


def _trial_columns(trial: dict[str, Any] | None) -> dict[str, Any]:
    """Trial games (DESIGN.md D23) recorded by the harness, as W-D-L from the player's side."""
    out: dict[str, Any] = {"trial_games": None}
    for opp in ("random", "positional"):
        for key, label in (("all", ""), ("B", "_as_black"), ("W", "_as_white")):
            out[f"trial_{opp}{label}"] = None
    if not trial or "opponents" not in trial:
        return out
    out["trial_games"] = trial.get("games")
    for opp, t in trial["opponents"].items():
        for key, label in (("all", ""), ("B", "_as_black"), ("W", "_as_white")):
            x = t.get(key) or {}
            if x:
                out[f"trial_{opp}{label}"] = f"{x['wins']}-{x['draws']}-{x['losses']}"
    return out


# ---------------------------------------------------------------- report

def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    fmt = lambda v: "–" if v is None or v == "" else str(v)
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def _hardware() -> dict[str, str]:
    hw = {"platform": platform.platform()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                hw["cpu"] = line.split(":", 1)[1].strip()
                break
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                hw["memory"] = f"{int(line.split()[1]) / 1024 / 1024:.1f} GiB"
                break
    except OSError:
        pass
    return hw


def report(name: str, metas: list[dict[str, Any]], rows: list[dict[str, Any]],
           inputs: dict[str, dict[str, Any]]) -> str:
    started = min(m.get("started_at") or 0 for m in metas)
    finished = max(m.get("finished_at") or 0 for m in metas)
    day = lambda t: time.strftime("%Y-%m-%d %H:%M", time.localtime(t))
    tools = sorted({(e.get("opencode", "?").replace("opencode ", ""), e.get("ollama", "?"))
                    for e in (m.get("environment") or {} for m in metas)})
    commits = sorted({((m.get("environment") or {}).get("git_commit") or "?")[:7] for m in metas})
    hw = _hardware()

    out = [f"# Generation run: {name}", "",
           f"{len(metas)} generations, {day(started)} to {day(finished)} (local time). "
           "Generated by `arena archive`; the per-generation data is in "
           "[generations.csv](generations.csv) and [generations.json](generations.json), "
           "and each player with its full metadata is under [players/](players/).", ""]

    # per model and condition
    out += ["## Results by model", ""]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["model"], r["condition"]), []).append(r)
    table = []
    for (model, cond), rs in groups.items():
        rs.sort(key=lambda r: r["generation"])
        passed = sum(1 for r in rs if r["status"] in PASSED)
        rates = [r["tok_per_s"] for r in rs if r["tok_per_s"]]
        table.append([model, cond, f"{passed} / {len(rs)}", ", ".join(r["status"] for r in rs),
                      statistics.median(r["minutes"] for r in rs),
                      sum(r["output_tokens"] or 0 for r in rs),
                      round(statistics.median(rates), 1) if rates else None])
    out += [_md_table(["model", "condition", "passed", "statuses (gen 1..n)", "median minutes",
                       "output tokens (all gens)", "median tok/s"], table), ""]

    trials = any(r.get("trial_games") for r in rows)
    out += ["## Every generation", ""]
    out += [_md_table(["model", "condition", "gen", "status", "minutes", "runs", "self-tests (passed)",
                       "output tokens", "tok/s", "lines"]
                      + (["trial vs random", "trial vs positional"] if trials else []),
                      [[r["model"], r["condition"], r["generation"], r["status"], r["minutes"],
                        r["opencode_runs"], f'{r["selftests"]} ({r["selftests_passed"]})',
                        r["output_tokens"], r["tok_per_s"], r["player_lines"]]
                       + ([r["trial_random"], r["trial_positional"]] if trials else [])
                       for r in rows]), ""]
    if trials:
        out += ["Trial games (W-D-L from the player's side) are played by the harness after the "
                "model is unloaded, for players that passed: as many games as fit in the time "
                "budget against random and positional, alternating openings and colours. A "
                "measurement only; the model never sees it.", ""]

    out += ["Statuses:", ""]
    out += [f"- **{s}**: {m}" for s, m in STATUS_MEANING.items() if any(r["status"] == s for r in rows)]
    out += ["", "tok/s is output tokens per second over completed model responses, from opencode's "
            "event logs, with tool time subtracted, counting only responses of at least "
            f"{MIN_TIMED_TOKENS} tokens; it includes prompt reading, so it slightly "
            "understates decoding speed. Responses that never completed are not counted.", ""]

    out += ["## Setup", ""]
    s0 = metas[0].get("settings") or {}
    out += [f"- Time budget {s0.get('timeout_min', 0):g} min per generation, up to "
            f"{s0.get('feedback_turns', '?')} self-test feedback turns (see docs/DESIGN.md).",
            "- Every generation is independent: fresh workspace, fresh opencode home, no shared state.",
            f"- Hardware: {hw.get('cpu', '?')}, {hw.get('memory', '?')} RAM; {hw.get('platform', '?')}."]
    out += [f"- Software: opencode {oc}, Ollama {ol}." for oc, ol in tools]
    out.append("- Game master commit(s) checked out when generations started: "
               + ", ".join(f"`{c}`" for c in commits) + ".")
    out += ["", "Inputs the agents saw (copied to [inputs/](inputs/); sha256 checked against the "
            "hashes each generation recorded):", ""]
    out += [_md_table(["file", "sha256", "matches all generations"],
                      [[f"[{n}](inputs/{n})", i["sha256"][:12], i["matches"]] for n, i in inputs.items()]), ""]
    digests = {}
    for m in metas:
        digests.setdefault(m.get("model"), m.get("model_digest"))
    out += ["Models (Ollama digests):", ""]
    out += [_md_table(["model", "digest"], [[k, (v or "?")[:12]] for k, v in digests.items()]), ""]
    return "\n".join(out)


# ---------------------------------------------------------------- archive

def archive(name: str, *, output_root: Path = OUTPUT_ROOT, data_root: Path = DATA_ROOT,
            results_root: Path = RESULTS_ROOT, runs_root: Path = RUNS_ROOT, clear: bool = True,
            registries: list[Path] | None = None, scrubber: Scrubber | None = None,
            inputs: dict[str, Path] | None = None) -> Path:
    if not name or "/" in name or name.startswith("."):
        raise ValueError(f"bad archive name {name!r}")
    metas = load_reports(output_root)
    if not metas:
        raise ValueError(f"no generations in {output_root}")
    dest = results_root / name
    if dest.exists():
        raise ValueError(f"{dest} already exists")
    if clear and (runs_root / name).exists():
        raise ValueError(f"{runs_root / name} already exists")
    sc = scrubber or Scrubber()
    tmp = results_root / f".{name}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    rows, clean_metas = [], []
    for meta in metas:
        slug, n = meta["slug"], meta["generation"]
        src = output_root / slug / f"gen-{n}"
        dst = tmp / "players" / slug / f"gen-{n}"
        dst.mkdir(parents=True)
        # Code is copied byte for byte, so the archived player is exactly the one that was
        # tested (the leak check below refuses the archive if a player holds private strings).
        for f in sorted(src.iterdir()):
            if f.is_file() and f.name != "generation.json":
                shutil.copyfile(f, dst / f.name)
        want = meta.get("player_sha256")
        if want and (dst / "player.py").exists() and sha256(dst / "player.py") != want:
            raise ValueError(f"{src / 'player.py'} does not match the player_sha256 in its generation.json")
        clean = sc.obj(meta)
        clean.pop("run_dir", None)
        clean.setdefault("environment", {})["host"] = "local"
        (dst / "generation.json").write_text(json.dumps(clean, indent=2) + "\n")
        clean_metas.append(clean)
        rows.append(row(clean, token_rate(data_root / slug / f"gen-{n}")))
    order = {m["slug"]: i for i, m in enumerate(metas)}
    rows.sort(key=lambda r: (r["condition"] != "as packaged", order[r["slug"]], r["generation"]))

    # inputs
    (tmp / "inputs").mkdir()
    sources = inputs or {"prompt.md": PROMPT, "PLAYER_SPEC.md": SPEC, "player-template.py": TEMPLATE}
    keys = {"prompt.md": "prompt_sha256", "PLAYER_SPEC.md": "spec_sha256", "player-template.py": "template_sha256"}
    info: dict[str, dict[str, Any]] = {}
    for n, p in sources.items():
        shutil.copyfile(p, tmp / "inputs" / n)
        h = sha256(p)
        recorded = {m.get(keys.get(n, "")) for m in metas}
        info[n] = {"sha256": h, "matches": "yes" if recorded == {h} else
                   f"no: {len(recorded)} distinct hash(es) recorded"}
    for reg in registries or sorted(p for p in (ROOT / "configs").glob("models*.yaml") if ".local." not in p.name):
        reg_name = sc.text(reg.name)   # a machine-specific registry may carry the host name
        (tmp / "inputs" / reg_name).write_text(sc.text(reg.read_text()))
        info[reg_name] = {"sha256": sha256(reg), "matches": "(registry)"}

    with io.StringIO() as buf:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        (tmp / "generations.csv").write_text(buf.getvalue())
    (tmp / "generations.json").write_text(json.dumps(clean_metas, indent=2) + "\n")
    (tmp / "README.md").write_text(report(name, clean_metas, rows, info) + "\n")

    leaks = sc.leaks(tmp)
    if leaks:
        raise ValueError("archive still contains private strings (left in "
                         f"{tmp}): " + "; ".join(leaks[:5]))
    os.replace(tmp, dest)

    if clear:
        runs = runs_root / name
        runs.mkdir(parents=True)
        if data_root.exists():
            shutil.move(str(data_root), str(runs / "generation"))
        shutil.move(str(output_root), str(runs / "players-generated"))
        output_root.mkdir(parents=True)
    return dest
