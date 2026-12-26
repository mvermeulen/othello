import csv
import hashlib
import json
from pathlib import Path

from gamemaster.generation.archive import Scrubber, archive, condition, token_rate


def _gen(root: Path, slug: str, n: int, status: str, home: Path, repo: Path, options=None, player=True):
    d = root / slug / f"gen-{n}"
    d.mkdir(parents=True)
    meta = {
        "model": f"{slug}:x", "slug": slug, "generation": n, "status": status,
        "model_digest": "abc123", "started_at": 1000.0 + n, "finished_at": 2000.0 + n, "wall_s": 600.0,
        "environment": {"host": "secrethost", "platform": "Linux", "opencode": "opencode v1",
                        "ollama": "0.1", "git_commit": "deadbeef"},
        "settings": {"timeout_min": 60, "feedback_turns": 3, **(options or {})},
        "prompt_sha256": "p", "spec_sha256": "s", "template_sha256": "t",
        "opencode_runs": 1, "feedback_used": 0,
        "selftests": [{"t": 1, "full": True, "passed": status == "passed"}],
        "totals": {"tokens": {"input": 10, "output": 500}, "steps": 3, "tool_calls": 2},
        "turns": [{"final_text": f"wrote {repo}/players/x and {home}/notes on secrethost"}],
        "final_check": {"passed": status == "passed", "failed_checks": []},
        "player_lines": 12 if player else None,
        "run_dir": f"{repo}/data/generation/{slug}/gen-{n}",
    }
    (d / "generation.json").write_text(json.dumps(meta))
    if player:
        (d / "player.py").write_text("print('hi')\n")
        meta["player_sha256"] = hashlib.sha256(b"print('hi')\n").hexdigest()
        (d / "generation.json").write_text(json.dumps(meta))


def test_archive_scrubs_reports_and_clears(tmp_path: Path):
    home = tmp_path / "home" / "someone"
    repo = home / "repo"
    out, data = repo / "players" / "generated", repo / "data" / "generation"
    _gen(out, "alpha", 1, "passed", home, repo)
    _gen(out, "alpha", 2, "no_player", home, repo, player=False)
    _gen(out, "alpha-pp15", 1, "timeout", home, repo,
         {"model_options": {"presence_penalty": 1.5}, "model_limit": {"output": 16384}})
    log = data / "alpha" / "gen-1" / "run-1.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("\n".join(json.dumps(e) for e in [
        {"type": "step_start", "timestamp": 0},
        {"type": "tool_use", "timestamp": 1, "part": {"state": {"time": {"start": 1000, "end": 3000}}}},
        {"type": "step_finish", "timestamp": 12000, "part": {"tokens": {"output": 400, "reasoning": 0}}},
        {"type": "step_start", "timestamp": 20000},  # a stall: never finished
    ]) + "\n")
    inputs = {}
    for n in ("prompt.md", "PLAYER_SPEC.md", "player-template.py"):
        inputs[n] = tmp_path / n
        inputs[n].write_text(n)
    reg = tmp_path / "models.yaml"
    reg.write_text(f"# see {home}\nmodels: []\n")

    dest = archive("run-1", output_root=out, data_root=data, results_root=repo / "results",
                   runs_root=repo / "data" / "runs", registries=[reg], inputs=inputs,
                   scrubber=Scrubber(root=repo, home=home, host="secrethost"))

    assert dest == repo / "results" / "run-1"
    every = "".join(p.read_text() for p in dest.rglob("*") if p.is_file())
    assert "secrethost" not in every and str(home) not in every
    meta = json.loads((dest / "players" / "alpha" / "gen-1" / "generation.json").read_text())
    assert "run_dir" not in meta and meta["environment"]["host"] == "local"
    assert "~/notes" in meta["turns"][0]["final_text"]
    assert (dest / "players" / "alpha" / "gen-1" / "player.py").exists()
    assert not (dest / "players" / "alpha" / "gen-2" / "player.py").exists()

    rows = list(csv.DictReader((dest / "generations.csv").open()))
    assert [(r["slug"], r["generation"], r["condition"]) for r in rows] == [
        ("alpha", "1", "as packaged"), ("alpha", "2", "as packaged"),
        ("alpha-pp15", "1", "presence_penalty=1.5, max output 16384")]
    assert rows[0]["tok_per_s"] == "40.0"   # 400 tokens over 12 s minus 2 s of tool time
    readme = (dest / "README.md").read_text()
    assert "| alpha:x | as packaged | 1 / 2 |" in readme
    assert "inputs/PLAYER_SPEC.md" in readme

    # cleared for the next run, raw data kept locally
    assert out.exists() and not any(out.iterdir())
    assert not data.exists()
    assert (repo / "data" / "runs" / "run-1" / "generation" / "alpha" / "gen-1" / "run-1.jsonl").exists()
    assert (repo / "data" / "runs" / "run-1" / "players-generated" / "alpha" / "gen-1" / "player.py").exists()


def test_archive_refuses_a_player_with_private_strings(tmp_path: Path):
    home = tmp_path / "home" / "someone"
    repo = home / "repo"
    out = repo / "players" / "generated"
    _gen(out, "alpha", 1, "passed", home, repo, player=False)
    (out / "alpha" / "gen-1" / "player.py").write_text(f"LOG = '{home}/log.txt'\n")
    inputs = {n: tmp_path / n for n in ("prompt.md", "PLAYER_SPEC.md", "player-template.py")}
    for p in inputs.values():
        p.write_text("x")
    try:
        archive("run-1", output_root=out, data_root=repo / "data" / "generation",
                results_root=repo / "results", runs_root=repo / "data" / "runs", registries=[],
                inputs=inputs, scrubber=Scrubber(root=repo, home=home, host="secrethost"))
    except ValueError as e:
        assert "player.py" in str(e)
    else:
        raise AssertionError("archive accepted a player containing the home path")
    assert not (repo / "results" / "run-1").exists()
    assert (out / "alpha" / "gen-1" / "player.py").exists()   # nothing cleared


def test_condition_and_token_rate_edge_cases(tmp_path: Path):
    assert condition({}) == "as packaged"
    assert token_rate(tmp_path) == {"tok_per_s": None, "timed_steps": 0}


def test_cli_archive_registry_uses_its_output_dir(monkeypatch):
    import gamemaster.cli as cli
    import gamemaster.generation.archive as arc
    from gamemaster.generation.models import ROOT

    seen = {}
    monkeypatch.setattr(cli, "_generation_running", lambda: False)
    monkeypatch.setattr(arc, "archive", lambda name, **kw: seen.update(name=name, **kw) or ROOT / "results" / name)
    args = cli.build_parser().parse_args(["archive", "run-x", "--keep", "--registry", "configs/models-niwot.yaml"])
    assert args.func(args) == 0
    assert seen["output_root"] == ROOT / "players" / "generated-niwot"
    assert [p.name for p in seen["registries"]] == ["models-niwot.yaml"]
    assert seen["clear"] is False
