"""Phase 2: HTTP adapter, subprocess launcher and conformance suite."""

import asyncio
import os
import signal
import textwrap
from pathlib import Path

import pytest

from gamemaster.conformance import run_conformance
from gamemaster.match import CRASH, MALFORMED, NORMAL, TIMEOUT, MatchConfig, play_game
from gamemaster.players.baselines import RandomPlayer
from gamemaster.players.http import PlayerUnavailable, SubprocessPlayer
from gamemaster.players.registry import make_player

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "templates" / "python-player" / "player.py"
REFERENCE = ROOT / "players" / "reference"

# Rule helpers shared by the fixture players. ``flat_index`` reproduces the
# classic bug of stepping through a flat 0..63 array without column checks.
RULES = textwrap.dedent('''
    DIRS2D = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

    def legal_2d(board, me):
        them = "W" if me == "B" else "B"
        out = []
        for r in range(8):
            for c in range(8):
                if board[r][c] != ".":
                    continue
                for dr, dc in DIRS2D:
                    rr, cc, n = r + dr, c + dc, 0
                    while 0 <= rr < 8 and 0 <= cc < 8 and board[rr][cc] == them:
                        rr, cc, n = rr + dr, cc + dc, n + 1
                    if n and 0 <= rr < 8 and 0 <= cc < 8 and board[rr][cc] == me:
                        out.append(r * 8 + c)
                        break
        return out

    def legal_flat(board, me):
        flat = "".join(board)
        them = "W" if me == "B" else "B"
        out = []
        for i in range(64):
            if flat[i] != ".":
                continue
            for d in (-9, -8, -7, -1, 1, 7, 8, 9):
                j, n = i + d, 0
                while 0 <= j < 64 and flat[j] == them:
                    j, n = j + d, n + 1
                if n and 0 <= j < 64 and flat[j] == me:
                    out.append(i)
                    break
        return out

    def name(i):
        return "abcdefgh"[i % 8] + str(i // 8 + 1)
''')


def write_player(tmp_path: Path, choose_body: str, extra: str = "", dirname: str = "p") -> Path:
    """Create a player from the template with a custom choose_move body."""
    src = TEMPLATE.read_text()
    stub = 'raise NotImplementedError("TODO: implement choose_move")'
    assert stub in src
    src = src.replace(stub, textwrap.indent(textwrap.dedent(choose_body).strip(), "    ").lstrip())
    src = src.replace("# HTTP plumbing", RULES + extra + "\n# HTTP plumbing", 1)
    d = tmp_path / dirname
    d.mkdir()
    (d / "player.py").write_text(src)
    return d


def run(coro):
    return asyncio.run(coro)


def failed(report):
    return [c.name for c in report.checks if not c.passed]


# ---------------------------------------------------------------------------


def test_reference_player_passes_full_conformance():
    report = run(run_conformance(SubprocessPlayer(REFERENCE)))
    assert report.passed, report.text()
    assert report.info["name"] == "reference-positional"
    assert report.latency_ms["p95"] < 500


def test_unmodified_template_fails():
    report = run(run_conformance(SubprocessPlayer(TEMPLATE.parent), games=False))
    assert not report.passed
    names = failed(report)
    assert "startup and /health" not in names and "/info" not in names
    assert any(n.startswith("positions [basic]") for n in names)


def test_flat_index_bug_is_caught_by_trap_positions(tmp_path):
    d = write_player(tmp_path, "return name(max(legal_flat(board, to_move)))")
    report = run(run_conformance(SubprocessPlayer(d), games=False))
    names = failed(report)
    assert any(n.startswith("positions [trap]") for n in names), report.text()
    assert not any(n.startswith("positions [basic]") for n in names)


def test_correct_minimal_player_passes(tmp_path):
    d = write_player(tmp_path, "return name(legal_2d(board, to_move)[0])")
    report = run(run_conformance(SubprocessPlayer(d)))
    assert report.passed, report.text()


def test_player_crashing_at_startup(tmp_path):
    d = write_player(tmp_path, "return 'd3'", extra="\nraise SystemExit(3)\n")
    report = run(run_conformance(SubprocessPlayer(d, startup_timeout_s=5)))
    assert failed(report) == ["startup and /health"]
    assert "exited with code 3" in report.checks[0].detail


def test_slow_player_times_out(tmp_path):
    d = write_player(tmp_path, "import time; time.sleep(0.5); return name(legal_2d(board, to_move)[0])")
    report = run(run_conformance(SubprocessPlayer(d), time_per_move_ms=200, games=False))
    assert any("timeout" in c.detail for c in report.checks if not c.passed), report.text()


def test_http_game_against_baseline():
    async def go():
        p = SubprocessPlayer(REFERENCE)
        await p.start()
        try:
            return await play_game(p, RandomPlayer(seed=5))
        finally:
            await p.stop()

    rec = run(go())
    assert rec.termination == NORMAL
    assert rec.black == "reference-positional"


def test_killed_player_forfeits_with_crash():
    async def go():
        p = SubprocessPlayer(REFERENCE)
        await p.start()
        calls = {"n": 0}
        original = p.move

        async def move_then_die(request):
            calls["n"] += 1
            if calls["n"] == 3:
                os.killpg(p.process.pid, signal.SIGKILL)
                await p.process.wait()
            return await original(request)

        p.move = move_then_die
        try:
            return await play_game(p, RandomPlayer(seed=1))
        finally:
            await p.stop()

    rec = run(go())
    assert rec.termination == CRASH
    assert rec.result == "W"


def test_non_json_response_is_malformed(tmp_path):
    # Replace the JSON response with plain text.
    d = write_player(tmp_path, "return name(legal_2d(board, to_move)[0])")
    src = (d / "player.py").read_text()
    src = src.replace('self._send(200, {"move": move})',
                      'self.send_response(200); self.send_header("Content-Length", "2"); '
                      'self.end_headers(); self.wfile.write(b"d3")')
    (d / "player.py").write_text(src)

    async def go():
        p = SubprocessPlayer(d)
        await p.start()
        try:
            return await play_game(p, RandomPlayer(seed=1), config=MatchConfig())
        finally:
            await p.stop()

    rec = run(go())
    assert rec.termination == MALFORMED
    assert "not valid JSON" in rec.infraction["detail"]


def test_start_fails_cleanly_for_missing_command(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    p = SubprocessPlayer(d, command=["/nonexistent/binary"])
    with pytest.raises(PlayerUnavailable):
        run(p.start())


def test_make_player_specs(tmp_path):
    assert make_player("greedy").name == "greedy"
    assert make_player("http://127.0.0.1:9").base_url == "http://127.0.0.1:9"
    assert isinstance(make_player(str(REFERENCE)), SubprocessPlayer)
    with pytest.raises(ValueError):
        make_player("no-such-player")
    with pytest.raises(ValueError):
        make_player(str(tmp_path))  # directory without player.py
