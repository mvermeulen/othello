"""Players reached over Player Protocol v1 (HTTP/JSON, DESIGN.md §4).

* ``HttpPlayer``: a player that is already running at some URL.
* ``SubprocessPlayer``: starts ``player.py`` (or any command) as a local
  process on a free port, then talks to it over HTTP. This is the launcher
  used before Docker is available, and by the conformance self-test.
"""

from __future__ import annotations

import asyncio
import collections
import os
import shlex
import socket
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import httpx

from .base import MalformedResponse, Player

STARTUP_TIMEOUT_S = 10.0


class PlayerUnavailable(RuntimeError):
    """The player could not be started or never became healthy."""


class HttpPlayer(Player):
    def __init__(self, base_url: str, name: str | None = None,
                 startup_timeout_s: float = STARTUP_TIMEOUT_S):
        self.base_url = base_url.rstrip("/")
        self.name = name or self.base_url
        self._fixed_name = name is not None
        self.startup_timeout_s = startup_timeout_s
        self.info_body: dict[str, Any] | None = None
        self._client: httpx.AsyncClient | None = None

    @property
    def client(self) -> httpx.AsyncClient:
        if self._client is None:
            # Timeouts are enforced by the match runner; this is only a backstop.
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=60.0)
        return self._client

    async def wait_healthy(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        last_error = "no response"
        while time.monotonic() < deadline:
            self._check_alive()
            try:
                r = await self.client.get("/health", timeout=1.0)
                if r.status_code == 200:
                    return
                last_error = f"HTTP {r.status_code}"
            except httpx.HTTPError as e:
                last_error = f"{type(e).__name__}"
            await asyncio.sleep(0.1)
        raise PlayerUnavailable(f"{self.name}: /health not OK after {self.startup_timeout_s:.0f}s ({last_error})")

    def _check_alive(self) -> None:
        """Hook for subclasses that own a process."""

    async def start(self) -> None:
        await self.wait_healthy()
        try:
            self.info_body = await self.info()
        except Exception:
            self.info_body = None
        if not self._fixed_name and self.info_body and isinstance(self.info_body.get("name"), str):
            self.name = self.info_body["name"]

    async def stop(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def info(self) -> dict[str, Any]:
        r = await self.client.get("/info", timeout=5.0)
        r.raise_for_status()
        return r.json()

    async def move(self, request: dict[str, Any]) -> Any:
        r = await self.client.post("/move", json=request)
        if r.status_code != 200:
            raise MalformedResponse(f"HTTP {r.status_code} from /move", r.text[:500])
        try:
            return r.json()
        except ValueError:
            raise MalformedResponse("response body is not valid JSON", r.text[:500]) from None

    async def game_over(self, message: dict[str, Any]) -> None:
        try:
            await self.client.post("/game_over", json=message, timeout=2.0)
        except httpx.HTTPError:
            pass


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SubprocessPlayer(HttpPlayer):
    """Runs a player as a local process: ``PORT=<port> <command>`` in ``cwd``.

    ``command`` defaults to ``python player.py``. Output from the process is
    kept (last 200 lines) for diagnostics.
    """

    def __init__(self, path: str | os.PathLike, command: Sequence[str] | str | None = None,
                 name: str | None = None, startup_timeout_s: float = STARTUP_TIMEOUT_S):
        path = Path(path)
        if path.is_file():
            cwd, default_cmd = path.parent, [sys.executable, path.name]
        else:
            cwd, default_cmd = path, [sys.executable, "player.py"]
        if isinstance(command, str):
            command = shlex.split(command)
        self.cwd = cwd.resolve()
        self.command = list(command or default_cmd)
        self.port = free_port()
        self.process: asyncio.subprocess.Process | None = None
        self.output: collections.deque[str] = collections.deque(maxlen=200)
        self._reader: asyncio.Task | None = None
        super().__init__(f"http://127.0.0.1:{self.port}", name=name or self.cwd.name,
                         startup_timeout_s=startup_timeout_s)
        self._fixed_name = name is not None

    def _check_alive(self) -> None:
        if self.process is not None and self.process.returncode is not None:
            tail = "\n".join(list(self.output)[-20:])
            raise PlayerUnavailable(f"{self.name}: process exited with code {self.process.returncode}\n{tail}")

    async def _drain(self) -> None:
        assert self.process and self.process.stdout
        async for line in self.process.stdout:
            self.output.append(line.decode(errors="replace").rstrip())

    async def start(self) -> None:
        env = {**os.environ, "PORT": str(self.port), "PYTHONUNBUFFERED": "1"}
        try:
            self.process = await asyncio.create_subprocess_exec(
                *self.command, cwd=self.cwd, env=env,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as e:
            raise PlayerUnavailable(f"{self.name}: cannot start {self.command}: {e}") from e
        self._reader = asyncio.create_task(self._drain())
        try:
            await super().start()
        except BaseException:
            await self.stop()
            raise

    async def stop(self) -> None:
        await super().stop()
        proc = self.process
        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        if self._reader is not None:
            try:
                await asyncio.wait_for(self._reader, timeout=1)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._reader.cancel()
            self._reader = None
