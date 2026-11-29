from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_params(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "params.yaml"
    with open(p) as f:
        return yaml.safe_load(f)
