#!/usr/bin/env python3
"""Export an ORIGIN cached-v1 PyTorch checkpoint to the on-device binary format.

No PyTorch required: the checkpoint zip is parsed with a restricted unpickler
that only materializes plain data and float32 tensors (as numpy arrays).
Output layout:
  magic "ORIGINOD" + uint32 LE header length + JSON header + float32 tensors
Tensors are stored in the fixed order listed in the header ("tensors").
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import struct
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np


class _Storage:
    def __init__(self, key: str, dtype: str = "float32"):
        self.key = key
        self.dtype = dtype


class _RestrictedUnpickler(pickle.Unpickler):
    def __init__(self, data: bytes, storages: dict[str, bytes]):
        super().__init__(io.BytesIO(data))
        self._storages = storages

    def persistent_load(self, pid):
        # torch zip format: ('storage', storage_type, key, location, numel)
        if isinstance(pid, tuple) and len(pid) >= 3 and pid[0] == "storage":
            dtype = getattr(pid[1], "__name__", str(pid[1])) if len(pid) > 1 else "float32"
            return _Storage(str(pid[2]), dtype)
        raise pickle.UnpicklingError(f"unsupported persistent id: {pid!r}")

    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return self._rebuild_tensor
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, requires_grad=False, backward_hooks=None: data
        if module in ("torch", "torch.storage") and name.endswith("Storage"):
            # Keep the original class name: persistent ids carry this class and
            # _rebuild_tensor uses it to pick the element dtype.
            return type(name, (_Storage,), {})
        if module == "torch" and name in ("float32", "float", "long", "int64", "int32", "int"):
            return name
        if module == "torch.torch_version" and name == "TorchVersion":
            return str
        raise pickle.UnpicklingError(f"forbidden global: {module}.{name}")

    def _rebuild_tensor(self, storage, storage_offset, size, stride, *rest):
        if not isinstance(storage, _Storage):
            raise pickle.UnpicklingError("tensor without storage")
        raw = self._storages[storage.key]
        np_dtype = {"FloatStorage": "<f4", "float32": "<f4",
                    "float": "<f4"}.get(storage.dtype, "u1")
        array = np.frombuffer(raw, dtype=np_dtype)
        size = tuple(int(s) for s in size)
        count = 1
        for s in size:
            count *= s
        flat = array[int(storage_offset):int(storage_offset) + count]
        if flat.size != count:
            raise ValueError(f"storage {storage.key} too small for {size}")
        tensor = flat.reshape(size) if size else flat.reshape(())
        if stride is not None and tuple(stride) != _contiguous_stride(size):
            # Rebuild via strided view over the full storage.
            full = array[int(storage_offset):]
            tensor = np.lib.stride_tricks.as_strided(
                full, shape=size,
                strides=tuple(int(s) * array.itemsize for s in stride)).copy()
        return np.ascontiguousarray(tensor)


def _contiguous_stride(size: tuple[int, ...]) -> tuple[int, ...]:
    stride, acc = [], 1
    for s in reversed(size):
        stride.append(acc)
        acc *= s
    return tuple(reversed(stride))


def load_checkpoint(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        pkl_name = next(n for n in names if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]
        storages = {}
        for name in names:
            if name.startswith(prefix + "data/"):
                storages[name[len(prefix + "data/"):]] = archive.read(name)
        payload = _RestrictedUnpickler(archive.read(pkl_name), storages).load()
    if not isinstance(payload, dict) or payload.get("format") != "origin-torch-sft-checkpoint":
        raise ValueError("not an ORIGIN PyTorch SFT checkpoint")
    return payload


def tensor_order(config: dict) -> list[str]:
    names = ["token_embedding.weight", "position_embedding.weight"]
    for i in range(config["num_layers"]):
        base = f"blocks.{i}"
        names += [
            f"{base}.norm1.weight", f"{base}.norm1.bias",
            f"{base}.attention.qkv.weight", f"{base}.attention.qkv.bias",
            f"{base}.attention.output.weight", f"{base}.attention.output.bias",
            f"{base}.norm2.weight", f"{base}.norm2.bias",
            f"{base}.feed_forward.0.weight", f"{base}.feed_forward.0.bias",
            f"{base}.feed_forward.3.weight", f"{base}.feed_forward.3.bias",
        ]
    names += ["final_norm.weight", "final_norm.bias",
              "output.weight", "output.bias"]
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cycle", type=int, required=True)
    args = parser.parse_args()

    payload = load_checkpoint(args.checkpoint)
    config = payload["model_config"]
    if config.get("architecture") != "cached-v1":
        raise ValueError(f"unsupported architecture: {config.get('architecture')}")
    state = payload["model_state"]
    order = tensor_order(config)
    missing = [n for n in order if n not in state]
    if missing:
        raise ValueError(f"missing tensors: {missing}")

    header = {
        "format": "origin-ondevice-v1",
        "cycle": args.cycle,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "config": {k: config[k] for k in (
            "vocabulary_size", "context_size", "model_dimension", "num_heads",
            "num_layers", "feed_forward_dimension")},
        "tokenizer": payload["tokenizer"],
        "generation_config": payload.get("generation_config"),
        "tensors": [{"name": n, "shape": list(state[n].shape)} for n in order],
    }
    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode()
    with args.output.open("wb") as out:
        out.write(b"ORIGINOD")
        out.write(struct.pack("<I", len(header_bytes)))
        out.write(header_bytes)
        for name in order:
            out.write(np.ascontiguousarray(state[name], dtype="<f4").tobytes())
    print(json.dumps({
        "output": str(args.output), "bytes": args.output.stat().st_size,
        "cycle": args.cycle, "config": header["config"],
        "checkpoint_sha256": header["checkpoint_sha256"],
        "tensors": len(order),
        "special_tokens": payload["tokenizer"].get("special_tokens"),
        "generation_config": payload.get("generation_config"),
        "payload_keys": sorted(payload.keys()),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
