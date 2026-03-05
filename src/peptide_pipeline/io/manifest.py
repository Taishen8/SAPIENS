from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _compute_sha256(file_path: Path) -> str:
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def _get_environment_metadata() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
    }
    
    try:
        import torch
        env["torch_version"] = torch.__version__
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["cuda_version"] = torch.version.cuda
            env["cuda_device_count"] = torch.cuda.device_count()
    except ImportError:
        env["torch_version"] = None
        env["cuda_available"] = False
    
    return env


@dataclass
class FileRecord:
    path: str
    sha256: str
    
    @classmethod
    def from_path(cls, file_path: Path | str) -> FileRecord:
        path = Path(file_path)
        return cls(
            path=str(path.resolve()),
            sha256=_compute_sha256(path)
        )
    
    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass
class Manifest:
    stage: str
    timestamp: str
    seed: int | None
    config: dict[str, Any]
    inputs: list[FileRecord] = field(default_factory=list)
    outputs: list[FileRecord] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def create(
        cls,
        stage: str,
        seed: int | None = None,
        config: dict[str, Any] | None = None,
    ) -> Manifest:
        return cls(
            stage=stage,
            timestamp=datetime.now(timezone.utc).isoformat(),
            seed=seed,
            config=config or {},
            inputs=[],
            outputs=[],
            environment=_get_environment_metadata(),
        )
    
    def add_input(self, file_path: Path | str) -> Manifest:
        self.inputs.append(FileRecord.from_path(file_path))
        return self
    
    def add_output(self, file_path: Path | str) -> Manifest:
        self.outputs.append(FileRecord.from_path(file_path))
        return self
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "timestamp": self.timestamp,
            "seed": self.seed,
            "config": self.config,
            "inputs": [inp.to_dict() for inp in self.inputs],
            "outputs": [out.to_dict() for out in self.outputs],
            "environment": self.environment,
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Manifest:
        return cls(
            stage=data["stage"],
            timestamp=data["timestamp"],
            seed=data["seed"],
            config=data["config"],
            inputs=[FileRecord(**inp) for inp in data["inputs"]],
            outputs=[FileRecord(**out) for out in data["outputs"]],
            environment=data["environment"],
        )
    
    @classmethod
    def from_json(cls, json_str: str) -> Manifest:
        return cls.from_dict(json.loads(json_str))


class ManifestWriter:
    def __init__(self, run_dir: Path | str):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
    
    def write(self, manifest: Manifest, filename: str = "manifest.json") -> Path:
        manifest_path = self.run_dir / filename
        manifest_path.write_text(manifest.to_json())
        return manifest_path
    
    def read(self, filename: str = "manifest.json") -> Manifest:
        manifest_path = self.run_dir / filename
        return Manifest.from_json(manifest_path.read_text())
