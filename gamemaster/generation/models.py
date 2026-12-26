"""Model registry (configs/models.yaml, DESIGN.md D8) and a small Ollama client."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY = ROOT / "configs" / "models.yaml"
DEFAULT_OUTPUT_DIR = ROOT / "players" / "generated"


@dataclass
class ModelEntry:
    id: str                       # Ollama model name, e.g. "gemma4:12b-ctx256k"
    slug: str                     # directory-safe name, e.g. "gemma4-12b"
    options: dict[str, Any] = field(default_factory=dict)   # extra request fields, e.g. presence_penalty
    limit: dict[str, int] = field(default_factory=dict)     # opencode model limit: context / output tokens


@dataclass
class Registry:
    ollama_url: str
    models: list[ModelEntry]
    generations_per_model: int = 3
    generation_timeout_min: float = 60
    feedback_turns: int = 3
    sources: list[str] = field(default_factory=list)
    output_dir: Path = DEFAULT_OUTPUT_DIR    # where players go: <output_dir>/<slug>/gen-<n>/

    def find(self, key: str) -> ModelEntry:
        for m in self.models:
            if key in (m.slug, m.id):
                return m
        raise KeyError(f"model {key!r} is not in the registry ({', '.join(m.slug for m in self.models)})")


def slugify(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model_id.lower()).strip("-")


def load_registry(path: str | Path | None = None) -> Registry:
    path = Path(path) if path else DEFAULT_REGISTRY
    data = yaml.safe_load(path.read_text()) or {}
    sources = [str(path)]
    local = path.with_name(path.stem + ".local" + path.suffix)
    if local.exists():
        data.update(yaml.safe_load(local.read_text()) or {})
        sources.append(str(local))
    if data.get("provider", "ollama") != "ollama":
        raise ValueError("only the 'ollama' provider is supported")
    models = []
    for item in data.get("models") or []:
        if isinstance(item, str):
            item = {"id": item}
        slug = item.get("slug") or slugify(item["id"])
        if slugify(slug) != slug:
            raise ValueError(f"slug {slug!r} may only contain lowercase letters, digits and '-'")
        models.append(ModelEntry(item["id"], slug, dict(item.get("options") or {}),
                                 {k: int(v) for k, v in (item.get("limit") or {}).items()}))
    slugs = [m.slug for m in models]
    if len(set(slugs)) != len(slugs):
        raise ValueError("duplicate model slugs in the registry")
    return Registry(
        ollama_url=str(data.get("ollama_url", "http://127.0.0.1:11434")).rstrip("/"),
        models=models,
        generations_per_model=int(data.get("generations_per_model", 3)),
        generation_timeout_min=float(data.get("generation_timeout_min", 60)),
        feedback_turns=int(data.get("feedback_turns", 3)),
        sources=sources,
        output_dir=ROOT / data["output_dir"] if data.get("output_dir") else DEFAULT_OUTPUT_DIR,
    )


class Ollama:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def installed(self) -> dict[str, dict[str, Any]]:
        """Installed models by name: size, digest, details."""
        r = httpx.get(f"{self.url}/api/tags", timeout=10)
        r.raise_for_status()
        return {m["name"]: m for m in r.json().get("models", [])}

    def running(self) -> list[str]:
        r = httpx.get(f"{self.url}/api/ps", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def version(self) -> str | None:
        try:
            return httpx.get(f"{self.url}/api/version", timeout=5).json().get("version")
        except Exception:
            return None

    def load(self, model: str, keep_alive: str = "2h", timeout_s: float = 900) -> float:
        """Load ``model`` into memory (unloading the others first); return seconds taken."""
        import time

        for other in self.running():
            if other != model:
                httpx.post(f"{self.url}/api/generate", json={"model": other, "keep_alive": 0}, timeout=60)
        start = time.monotonic()
        r = httpx.post(f"{self.url}/api/generate", json={"model": model, "prompt": "", "keep_alive": keep_alive},
                       timeout=timeout_s)
        r.raise_for_status()
        return time.monotonic() - start

    def unload(self, model: str) -> None:
        httpx.post(f"{self.url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
