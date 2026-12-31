"""Paths and experiment records for the standalone server project."""
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from pyxis.config import MORL_ROOT as ROOT

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def make_run(kind, output=None):
    path = Path(output).resolve() if output else ROOT / "output" / (kind + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    path.mkdir(parents=True, exist_ok=False)
    return path

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

def append_json(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")

def load_config(path=None):
    path = Path(path) if path else ROOT / "configs" / "default.json"
    return json.loads(path.read_text())

def environment():
    import importlib.metadata
    import platform
    import torch
    versions = {}
    for name in ("torch", "rdkit", "transformers", "admet-ai"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "packages": versions,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
