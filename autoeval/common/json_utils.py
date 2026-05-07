from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any


def safe_json_load(text: str) -> dict[str, Any] | list[Any] | None:
    if not text:
        return None
    candidate = text.strip()
    fenced = re.search(r"```json(.*?)```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
    probes = [candidate]
    for opener in ("{", "["):
        if opener in candidate:
            probes.append(candidate[candidate.find(opener) :])
    for probe in probes:
        try:
            return json.loads(probe)
        except Exception:
            continue
    return None


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    return value


def write_json(path: str | Path, payload: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=True))


def read_json(path: str | Path) -> dict[str, Any] | list[Any]:
    return json.loads(Path(path).read_text())

