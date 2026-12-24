"""Docker launcher for LLM-written players (DESIGN.md §5, D3).

Each ``DockerPlayer`` is one container running ``player.py`` from the shared
base image, with:

* the player file bind-mounted read-only at /player/player.py
* an internal Docker network (no route to the internet or the host's LAN);
  the game master reaches the container by its IP on that network
* CPU, memory and process limits, a read-only root filesystem, no
  capabilities, and an unprivileged user
* optionally pinned to one CPU core (tournaments pin both players of a game to
  one of the fastest cores; see gamemaster/cpus.py)

Tournaments start fresh containers for every game.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .http import HttpPlayer, PlayerUnavailable

BASE_IMAGE = "othello-player-python:2"
NETWORK = "othello-players"
CONTAINER_PORT = 8000
DOCKERFILE_DIR = Path(__file__).resolve().parents[2] / "docker" / "player-base"


@dataclass
class DockerLimits:
    cpus: float = 1.0
    memory: str = "512m"
    pids: int = 64


async def _docker(*args: str, check: bool = True) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        "docker", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    out, _ = await proc.communicate()
    text = out.decode(errors="replace").strip()
    if check and proc.returncode != 0:
        raise PlayerUnavailable(f"docker {' '.join(args[:2])} failed: {text}")
    return proc.returncode, text


def docker_available() -> bool:
    return shutil.which("docker") is not None


async def ensure_network(name: str = NETWORK) -> None:
    code, _ = await _docker("network", "inspect", name, check=False)
    if code != 0:
        await _docker("network", "create", "--internal", name)


async def ensure_base_image(image: str = BASE_IMAGE, rebuild: bool = False) -> str:
    """Build the base image if missing; return its image ID."""
    code, _ = await _docker("image", "inspect", image, check=False)
    if code != 0 or rebuild:
        await _docker("build", "-q", "-t", image, str(DOCKERFILE_DIR))
    _, image_id = await _docker("image", "inspect", "-f", "{{.Id}}", image)
    return image_id


def player_file(path: str | Path) -> Path:
    path = Path(path)
    f = path / "player.py" if path.is_dir() else path
    if not f.is_file():
        raise ValueError(f"no player.py at {path}")
    return f.resolve()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class DockerPlayer(HttpPlayer):
    def __init__(self, path: str | Path, name: str | None = None, image: str = BASE_IMAGE,
                 network: str = NETWORK, limits: DockerLimits | None = None,
                 startup_timeout_s: float = 10.0, cpuset: int | None = None):
        self.cpuset = cpuset
        self.file = player_file(path)
        self.sha256 = file_sha256(self.file)
        self.image = image
        self.network = network
        self.limits = limits or DockerLimits()
        self.container: str | None = None
        self.container_name = f"othello-{(name or self.file.parent.name)[:40]}-{uuid.uuid4().hex[:8]}"
        self.container_name = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in self.container_name)
        # base_url is set once the container has an IP.
        super().__init__("http://0.0.0.0", name=name or self.file.parent.name,
                         startup_timeout_s=startup_timeout_s)
        self._fixed_name = name is not None

    async def start(self) -> None:
        args = [
            "run", "-d",
            "--name", self.container_name,
            "--network", self.network,
            f"--cpus={self.limits.cpus}",
            *([f"--cpuset-cpus={self.cpuset}"] if self.cpuset is not None else []),
            f"--memory={self.limits.memory}", f"--memory-swap={self.limits.memory}",
            f"--pids-limit={self.limits.pids}",
            "--read-only", "--tmpfs", "/tmp:size=16m",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "-e", f"PORT={CONTAINER_PORT}",
            "-v", f"{self.file}:/player/player.py:ro",
            "--label", "othello-arena=player",
            "--label", f"othello-arena.owner={_owner()}",
            self.image,
        ]
        _, self.container = await _docker(*args)
        try:
            _, ip = await _docker("inspect", "-f",
                                  "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", self.container)
            if not ip:
                raise PlayerUnavailable(f"{self.name}: container has no IP address")
            self.base_url = f"http://{ip}:{CONTAINER_PORT}"
            await super().start()
        except BaseException:
            await self.stop()
            raise

    async def _container_running(self) -> bool:
        if not self.container:
            return False
        code, out = await _docker("inspect", "-f", "{{.State.Running}}", self.container, check=False)
        return code == 0 and out == "true"

    async def wait_healthy(self) -> None:
        try:
            await super().wait_healthy()
        except PlayerUnavailable as e:
            raise PlayerUnavailable(f"{e}\n{await self.logs()}") from None

    async def logs(self, tail: int = 20) -> str:
        if not self.container:
            return ""
        _, out = await _docker("logs", "--tail", str(tail), self.container, check=False)
        return out

    async def info(self) -> dict[str, Any]:
        if not await self._container_running():
            raise PlayerUnavailable(f"{self.name}: container exited\n{await self.logs()}")
        return await super().info()

    async def stop(self) -> None:
        await super().stop()
        if self.container:
            await _docker("rm", "-f", self.container, check=False)
            self.container = None


def _owner() -> str:
    """Owner label for this process's containers: host-unique pid plus its start time,
    so a recycled pid is not mistaken for the original owner."""
    return f"{os.getpid()}-{_start_time(os.getpid())}"


def _start_time(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return "?"


def _owner_alive(owner: str) -> bool:
    pid, _, started = owner.partition("-")
    return pid.isdigit() and _start_time(int(pid)) == started != "?"


async def cleanup_containers(scope: str = "mine") -> int:
    """Remove player containers. scope "mine": this process's own, plus leftovers whose
    owning process is gone (e.g. after an interrupted run). Containers of other live runs
    are never touched: a tournament or test starting or ending must not kill another
    tournament's games. scope "all": every player container (arena docker cleanup --all)."""
    _, out = await _docker("ps", "-a", "--filter", "label=othello-arena=player",
                           "--format", '{{.ID}} {{.Label "othello-arena.owner"}}', check=False)
    me = _owner()
    ids = []
    for line in out.splitlines():
        cid, _, owner = line.strip().partition(" ")
        if not cid:
            continue
        if scope == "all" or owner == me or not owner or not _owner_alive(owner):
            ids.append(cid)
    if ids:
        await _docker("rm", "-f", *ids, check=False)
    return len(ids)
