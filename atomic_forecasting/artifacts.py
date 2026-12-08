"""Portable numeric archives: JSON structure plus NumPy arrays, without pickle.

These helpers preserve the nested dictionaries, integer horizon keys, tuples,
lists, and numeric arrays used by the original experimental pipeline.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def save_artifact(obj: Any, path_base: str | Path) -> None:
    """Write ``path_base.json`` and ``path_base.npz`` without executable objects."""
    base = Path(path_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}

    def array_ref(value: np.ndarray, kind: str = "array") -> dict:
        if value.dtype.hasobject:
            raise TypeError("Object arrays are not supported.")
        key = f"a{len(arrays):05d}"
        arrays[key] = value
        return {"kind": kind, "key": key}

    def encode(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return array_ref(value)
        if isinstance(value, np.generic):
            return encode(value.item())
        if isinstance(value, dict):
            return {"kind": "dict", "items": [[encode(k), encode(v)] for k, v in value.items()]}
        if isinstance(value, tuple):
            return {"kind": "tuple", "items": [encode(v) for v in value]}
        if isinstance(value, list):
            if value and all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in value):
                return array_ref(np.asarray(value), "numeric_list")
            if value and all(isinstance(v, np.ndarray) for v in value):
                try:
                    return array_ref(np.stack(value), "array_list")
                except ValueError:
                    pass
            return {"kind": "list", "items": [encode(v) for v in value]}
        if isinstance(value, float) and not np.isfinite(value):
            return {"kind": "nonfinite", "value": "nan" if np.isnan(value) else ("inf" if value > 0 else "-inf")}
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"Unsupported artifact value: {type(value).__name__}")

    tree = {"format": "atomic-forecasting-numeric-v1", "tree": encode(obj)}
    base.with_suffix(".json").write_text(json.dumps(tree, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(base.with_suffix(".npz"), **arrays)


def load_artifact(path_base: str | Path) -> Any:
    """Read an archive; NumPy deserialization explicitly disables pickle."""
    base = Path(path_base)
    meta = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("format") != "atomic-forecasting-numeric-v1":
        raise ValueError("Unsupported numeric archive format.")
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as arrays:
        def decode(value: Any) -> Any:
            if not isinstance(value, dict):
                return value
            kind = value["kind"]
            if kind == "array":
                return arrays[value["key"]].copy()
            if kind == "numeric_list":
                return arrays[value["key"]].tolist()
            if kind == "array_list":
                return [row.copy() for row in arrays[value["key"]]]
            if kind == "dict":
                return {decode(k): decode(v) for k, v in value["items"]}
            if kind in ("list", "tuple"):
                result = [decode(v) for v in value["items"]]
                return tuple(result) if kind == "tuple" else result
            if kind == "nonfinite":
                return float(value["value"])
            raise ValueError(f"Unknown artifact node: {kind}")
        return decode(meta["tree"])
