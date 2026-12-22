"""Sandboxes for the generation harness (bubblewrap).

Two sandboxes are used, both with no network and a read-only view of the
system where /home, /run and /tmp are replaced by empty tmpfs mounts (so the
user's files and the Docker socket are invisible):

* the **agent sandbox** runs opencode and everything the model does. It sees
  only its workspace (read-write, at /home/player), a fresh opencode home
  (/home/agent), and the opencode binary and ``arena`` stub (/opt/arena). Ollama is reachable on
  127.0.0.1:11434 through a relay; nothing else is.
* the **checker sandbox** runs the conformance suite against the workspace's
  player.py. It sees the game master (read-only) and the workspace
  (read-only), but the model never runs in it.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Awaitable, Callable

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
WORKSPACE = "/home/player"   # the model's working directory inside the sandbox
AGENT_HOME = "/home/agent"   # opencode's (fresh, per-generation) home
OPENCODE_CANDIDATES = [Path.home() / ".opencode" / "bin" / "opencode"]

SYSTEM_VIEW = [
    "--ro-bind", "/", "/",
    "--dev", "/dev",
    "--proc", "/proc",
    "--tmpfs", "/tmp",
    "--tmpfs", "/run",
    "--tmpfs", "/home",
    "--tmpfs", "/root",
    "--tmpfs", "/opt",
    "--unshare-all",          # includes the network: only loopback inside
    "--die-with-parent",
    "--new-session",
    "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
]


def find_opencode() -> Path:
    found = shutil.which("opencode")
    for p in ([Path(found)] if found else []) + OPENCODE_CANDIDATES:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError("opencode not found on PATH or in ~/.opencode/bin")


def bwrap_available() -> bool:
    return shutil.which("bwrap") is not None


def agent_command(work: Path, home: Path, rundir: Path, opencode: Path, argv: list[str],
                  ollama_port: int = 11434) -> list[str]:
    """bwrap command line that runs ``opencode <argv>`` inside the agent sandbox."""
    return [
        "bwrap", *SYSTEM_VIEW,
        "--ro-bind", str(opencode), "/opt/arena/bin/opencode",
        "--ro-bind", str(HERE / "arena_stub.py"), "/opt/arena/bin/arena",
        "--ro-bind", str(HERE / "inner_relay.py"), "/opt/arena/lib/inner_relay.py",
        "--bind", str(rundir), "/opt/arena/run",
        "--bind", str(home), AGENT_HOME,
        "--bind", str(work), WORKSPACE,
        "--chdir", WORKSPACE,
        "--setenv", "HOME", AGENT_HOME,
        "--setenv", "PATH", "/opt/arena/bin:/usr/local/bin:/usr/bin:/bin",
        "--setenv", "TMPDIR", "/tmp",
        "--unsetenv", "XDG_CONFIG_HOME", "--unsetenv", "XDG_DATA_HOME",
        "--unsetenv", "XDG_CACHE_HOME", "--unsetenv", "XDG_STATE_HOME",
        "--unsetenv", "XDG_RUNTIME_DIR", "--unsetenv", "VIRTUAL_ENV",
        "--",
        "/usr/bin/python3", "/opt/arena/lib/inner_relay.py", f"127.0.0.1:{ollama_port}",
        "/opt/arena/run/ollama.sock", "--",
        "/opt/arena/bin/opencode", *argv,
    ]


def checker_command(work: Path, full: bool, time_per_move_ms: int = 5000) -> list[str]:
    """bwrap command line that runs the conformance suite on ``work/player.py``.

    The checker binds the repository (venv, gamemaster, conformance) at its real
    path under /home, which is a tmpfs here, so nothing else in /home is visible.
    """
    venv = ROOT / ".venv"
    python = venv / "bin" / "python"
    if not python.exists():
        python = Path(sys.executable)
    cmd = [
        "bwrap", *SYSTEM_VIEW,
        "--ro-bind", str(venv), str(venv),
        "--ro-bind", str(ROOT / "gamemaster"), str(ROOT / "gamemaster"),
        "--ro-bind", str(ROOT / "conformance"), str(ROOT / "conformance"),
        "--ro-bind", str(work), WORKSPACE,
        "--chdir", "/tmp",
        "--",
        str(python), "-m", "gamemaster.cli", "conformance", WORKSPACE, "--time-ms", str(time_per_move_ms),
    ]
    if not full:
        cmd.append("--quick")
    return cmd


async def run_checker(work: Path, full: bool, timeout_s: float = 900) -> tuple[int, str]:
    """Run the conformance suite in the checker sandbox. Returns (exit code, report text)."""
    proc = await asyncio.create_subprocess_exec(
        *checker_command(work, full), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        start_new_session=True)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        _kill_group(proc)
        await proc.wait()
        return 124, f"self-test timed out after {timeout_s:.0f} s\n"
    text = out.decode(errors="replace")
    # The suite refers to the player by its sandbox path; keep the report readable.
    return proc.returncode, text


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, 9)
    except (ProcessLookupError, PermissionError):
        pass


class HostServices:
    """Host side of the agent sandbox: the Ollama relay and the self-test service.

    Both listen on Unix sockets in a private temporary directory that is
    bind-mounted into the sandbox at /opt/arena/run.
    """

    def __init__(self, work: Path, ollama_host: str = "127.0.0.1", ollama_port: int = 11434,
                 on_selftest: Callable[[bool, int, str, bytes | None], Awaitable[None] | None] | None = None):
        self.work = work
        self.ollama = (ollama_host, ollama_port)
        self.on_selftest = on_selftest
        self.rundir = Path(tempfile.mkdtemp(prefix="arena-run-"))
        self._servers: list[asyncio.base_events.Server] = []
        self.selftest_calls = 0

    async def __aenter__(self) -> "HostServices":
        self._servers.append(await asyncio.start_unix_server(self._relay, path=str(self.rundir / "ollama.sock")))
        self._servers.append(await asyncio.start_unix_server(self._selftest,
                                                             path=str(self.rundir / "selftest.sock")))
        return self

    async def __aexit__(self, *exc) -> None:
        for s in self._servers:
            s.close()
        for s in self._servers:
            try:
                await asyncio.wait_for(s.wait_closed(), timeout=2)
            except asyncio.TimeoutError:
                pass
        shutil.rmtree(self.rundir, ignore_errors=True)

    async def _relay(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            up_reader, up_writer = await asyncio.open_connection(*self.ollama)
        except OSError:
            writer.close()
            return

        async def pump(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
            try:
                while data := await src.read(65536):
                    dst.write(data)
                    await dst.drain()
                if dst.can_write_eof():
                    dst.write_eof()
            except (ConnectionError, OSError):
                pass

        await asyncio.gather(pump(reader, up_writer), pump(up_reader, writer))
        for w in (writer, up_writer):
            w.close()

    async def _selftest(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = json.loads((await reader.readline()).decode() or "{}")
        except ValueError:
            request = {}
        full = bool(request.get("full"))
        self.selftest_calls += 1
        # Read the file before checking, so the callback gets exactly the source that was
        # tested even if the agent rewrites player.py while the suite runs.
        try:
            source = (self.work / "player.py").read_bytes()
        except OSError:
            source = None
        code, output = await run_checker(self.work, full=full)
        if self.on_selftest:
            r = self.on_selftest(full, code, output, source)
            if asyncio.iscoroutine(r):
                await r
        try:
            writer.write(json.dumps({"exit": code, "output": output}).encode())
            await writer.drain()
        except (ConnectionError, OSError):
            pass
        writer.close()
