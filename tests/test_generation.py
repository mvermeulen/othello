"""Phase 5: generation harness pieces that do not need a model."""

import asyncio
import json
import shutil
import textwrap
from pathlib import Path

import pytest

from gamemaster.generation.harness import TranscriptStats, _fallback, _summarise_report, opencode_config
from gamemaster.generation.models import ModelEntry, load_registry, slugify
from gamemaster.generation.sandbox import HostServices, agent_command, bwrap_available, run_checker
from gamemaster.tournament import load_config

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "players" / "reference" / "player.py"
TEMPLATE = ROOT / "templates" / "python-player" / "player.py"
needs_bwrap = pytest.mark.skipif(not bwrap_available(), reason="bubblewrap not installed")


# ---- registry ----------------------------------------------------------------

def test_default_registry():
    reg = load_registry()
    assert len(reg.models) == 9
    assert {"gemma4-12b", "qwen35-9b", "qwen25-coder-7b", "llama32-3b"} <= {m.slug for m in reg.models}
    assert reg.generations_per_model == 3 and reg.generation_timeout_min == 60 and reg.feedback_turns == 3
    assert reg.find("gemma4-12b").id == "gemma4:12b-ctx256k"
    assert reg.find("gemma4:12b-ctx256k").slug == "gemma4-12b"
    with pytest.raises(KeyError):
        reg.find("nope")


def test_local_override(tmp_path):
    base = tmp_path / "models.yaml"
    base.write_text("models:\n  - id: a:1\n  - id: b:2\n    slug: bee\n")
    assert [m.slug for m in load_registry(base).models] == ["a-1", "bee"]
    (tmp_path / "models.local.yaml").write_text("generations_per_model: 1\nmodels:\n  - c:3\n")
    reg = load_registry(base)
    assert [m.id for m in reg.models] == ["c:3"] and reg.generations_per_model == 1
    assert len(reg.sources) == 2


def test_registry_output_dir(tmp_path):
    assert load_registry().output_dir == ROOT / "players" / "generated"
    p = tmp_path / "models.yaml"
    p.write_text("output_dir: players/generated-x\nmodels: [a]\n")
    assert load_registry(p).output_dir == ROOT / "players" / "generated-x"


def test_niwot_registry():
    reg = load_registry(ROOT / "configs" / "models-niwot.yaml")
    assert len(reg.models) == 22
    assert reg.output_dir == ROOT / "players" / "generated-niwot"
    assert reg.find("qwen3-coder-30b").id == "qwen3-coder:30b-ctx192k"


def test_registry_rejects_bad_slugs(tmp_path):
    p = tmp_path / "models.yaml"
    p.write_text("models:\n  - id: a\n    slug: Bad Slug\n")
    with pytest.raises(ValueError):
        load_registry(p)
    p.write_text("models:\n  - id: a:1\n  - id: a-1\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_registry(p)


def test_slugify():
    assert slugify("qwen2.5-coder:latest-ctx32k") == "qwen2-5-coder-latest-ctx32k"


# ---- opencode config and transcripts ---------------------------------------------

def test_opencode_config_is_offline_and_single_model():
    cfg = opencode_config(ModelEntry("gemma4:12b", "g", {"temperature": 0.2}), "http://127.0.0.1:11434")
    assert cfg["model"] == "ollama/gemma4:12b"
    assert cfg["permission"] == {"external_directory": "deny", "webfetch": "deny", "websearch": "deny"}
    prov = cfg["provider"]["ollama"]
    assert prov["options"]["baseURL"] == "http://127.0.0.1:11434/v1"
    assert list(prov["models"]) == ["gemma4:12b"]
    assert prov["models"]["gemma4:12b"]["options"] == {"temperature": 0.2}


def test_transcript_stats():
    events = [
        {"type": "step_start", "part": {"type": "step-start"}},
        {"type": "tool_use", "part": {"type": "tool", "tool": "write",
                                      "state": {"status": "completed", "input": {"path": "player.py"}}}},
        {"type": "tool_use", "part": {"type": "tool", "tool": "shell",
                                      "state": {"status": "error", "input": {"command": "arena conformance ."}}}},
        {"type": "retry", "error": {"message": "Timed out"}},
        {"type": "text", "part": {"type": "text", "text": "Done."}},
        {"type": "step_finish", "part": {"type": "step-finish", "tokens": {"input": 100, "output": 20}}},
        {"type": "session.error", "error": {"message": "boom"}},
    ]
    stats = TranscriptStats()
    messages = [stats.feed(e) for e in events]
    assert messages[1] == "write: player.py"
    assert messages[2] == "shell (error): arena conformance ."
    d = stats.to_dict()
    assert d["steps"] == 1 and d["tools"] == {"write": 1, "shell": 1} and d["tool_errors"] == 1
    assert d["tokens"] == {"input": 100, "output": 20, "reasoning": 0}
    assert d["retries"] == 1 and len(d["errors"]) == 1 and d["final_text"] == "Done."


def test_summarise_report():
    text = "Conformance report\n  [PASS] a\n  [FAIL] positions [trap] (5/7 legal): x\nRESULT: FAIL (1 of 2 checks failed)\n"
    s = _summarise_report(text)
    assert not s["passed"] and s["failed_checks"] == ["positions [trap] (5/7 legal): x"]
    assert _summarise_report("RESULT: PASS\n")["passed"]


# ---- tournament integration --------------------------------------------------------

def test_tournament_glob_skips_generations_without_player(tmp_path):
    for slug, n, has_player in (("m1", 1, True), ("m1", 2, False), ("m2", 1, True)):
        d = tmp_path / "generated" / slug / f"gen-{n}"
        d.mkdir(parents=True)
        (d / "generation.json").write_text("{}")
        if has_player:
            shutil.copy(REFERENCE, d / "player.py")
    cfg_path = tmp_path / "t.yaml"
    cfg_path.write_text(textwrap.dedent(f"""
        name: gen
        players:
          - baseline: random
          - glob: {tmp_path}/generated/*/gen-*
            group_from: parent
    """))
    names = [p.name for p in load_config(cfg_path).players]
    assert names == ["random", "m1/gen-1", "m2/gen-1"]


# ---- sandboxes ---------------------------------------------------------------------

def _workspace(tmp_path: Path, player: Path) -> tuple[Path, Path]:
    work, home = tmp_path / "work", tmp_path / "home"
    work.mkdir()
    home.mkdir()
    shutil.copy(player, work / "player.py")
    return work, home


async def _run(cmd):
    p = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE,
                                             stderr=asyncio.subprocess.STDOUT)
    out, _ = await p.communicate()
    return p.returncode, out.decode()


@needs_bwrap
def test_checker_sandbox(tmp_path):
    work, _ = _workspace(tmp_path, REFERENCE)
    code, out = asyncio.run(run_checker(work, full=False))
    assert code == 0 and "RESULT: PASS" in out
    (work / "player.py").write_text(TEMPLATE.read_text())
    code, out = asyncio.run(run_checker(work, full=False))
    assert code == 1 and "RESULT: FAIL" in out


@needs_bwrap
def test_agent_sandbox_isolation_and_stub(tmp_path):
    work, home = _workspace(tmp_path, REFERENCE)
    probe = ("import os, json, urllib.request\n"
             "r = {'home': sorted(os.listdir('/home')), 'cwd': os.getcwd(), 'HOME': os.environ['HOME'],\n"
             "     'repo': os.path.exists(%r), 'docker': os.path.exists('/var/run/docker.sock')}\n"
             "try:\n    urllib.request.urlopen('http://1.1.1.1', timeout=3); r['internet'] = True\n"
             "except Exception:\n    r['internet'] = False\n"
             "open('/home/player/probe.json', 'w').write(json.dumps(r))\n") % str(ROOT)

    async def go():
        calls = []
        async with HostServices(work, on_selftest=lambda full, code, out, src: calls.append((full, code))) as hs:
            code, out = await _run(agent_command(work, home, hs.rundir, Path("/usr/bin/python3"), ["-c", probe]))
            assert code == 0, out
            # Exactly what the prompt tells the model to type, through a shell, relying on PATH.
            code, out = await _run(agent_command(work, home, hs.rundir, Path("/bin/sh"),
                                                 ["-c", "arena conformance ."]))
            return code, out, calls, hs.selftest_calls

    code, out, calls, n = asyncio.run(go())
    probe_result = json.loads((work / "probe.json").read_text())
    assert probe_result == {"home": ["agent", "player"], "cwd": "/home/player", "HOME": "/home/agent",
                            "repo": False, "docker": False, "internet": False}
    assert code == 0 and "RESULT: PASS" in out
    assert calls == [(False, 0)] and n == 1


@needs_bwrap
def test_fallback_submits_newest_snapshot_that_passes_full_check(tmp_path):
    import hashlib
    snaps = tmp_path / "run" / "snapshots"
    snaps.mkdir(parents=True)

    def snap(name, src, t):
        path = snaps / name
        path.write_text(src)
        return {"t": t, "full": False, "passed": True, "path": path,
                "sha256": hashlib.sha256(src.encode()).hexdigest()}

    good = REFERENCE.read_text()
    # Newest snapshot "passed" a self-test but is broken in later positions.
    slow = good.replace("    best, best_score = None, None\n",
                        "    if request.get('move_number', 0) > 20: raise RuntimeError('broken')\n"
                        "    best, best_score = None, None\n", 1)
    assert slow != good
    snapshots = [snap("selftest-01.py", good, 60), snap("selftest-02.py", good, 90),
                 snap("selftest-03.py", slow, 120)]
    log = []
    result = asyncio.run(_fallback(snapshots, final_sha="0" * 64, run_dir=tmp_path / "run",
                                   progress=log.append, label="t"))
    assert result["passed"] and result["snapshot"] == "selftest-02.py"
    # Duplicate copies are checked once: the slow one, then the newest good one.
    assert [x["snapshot"] for x in result["tried"]] == ["selftest-03.py", "selftest-02.py"]
    assert result["player"].read_text() == good


@needs_bwrap
def test_fallback_skips_the_final_file_itself(tmp_path):
    import hashlib
    path = tmp_path / "selftest-01.py"
    path.write_text(REFERENCE.read_text())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    result = asyncio.run(_fallback([{"t": 1, "full": True, "passed": True, "path": path, "sha256": sha}],
                                   final_sha=sha, run_dir=tmp_path, progress=lambda m: None, label="t"))
    assert result == {"passed": False, "tried": []}
