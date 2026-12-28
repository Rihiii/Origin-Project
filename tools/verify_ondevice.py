#!/usr/bin/env python3
"""NumPy reference for the on-device binary: greedy generation + logits check.

Used to prove the exported binary (and, in CI, the Swift runtime) reproduces
the checkpoint. Prints JSON with greedy token IDs for fixed prompts.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np


def load(path: Path):
    data = path.read_bytes()
    assert data[:8] == b"ORIGINOD"
    header_len = struct.unpack("<I", data[8:12])[0]
    header = json.loads(data[12:12 + header_len])
    offset = 12 + header_len
    weights = {}
    for tensor in header["tensors"]:
        count = int(np.prod(tensor["shape"]))
        weights[tensor["name"]] = np.frombuffer(
            data, dtype="<f4", count=count, offset=offset).reshape(tensor["shape"])
        offset += count * 4
    return header, weights


def encode(text: str, tokenizer: dict) -> list[int]:
    specials = tokenizer["special_tokens"]
    base = len(tokenizer["pieces"])
    ids: list[int] = []
    rest = text
    while rest:
        matched = next((s for s in specials if rest.startswith(s)), None)
        if matched:
            ids.append(base + specials.index(matched))
            rest = rest[len(matched):]
            continue
        chunk = rest
        for s in specials:
            pos = rest.find(s)
            if pos > 0:
                chunk = rest[:pos]
                break
        seq = [b + 1 for b in chunk.encode()]
        for index, (left, right) in enumerate(tokenizer["merges"]):
            merged, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == left and seq[i + 1] == right:
                    merged.append(257 + index)
                    i += 2
                else:
                    merged.append(seq[i])
                    i += 1
            seq = merged
        ids.extend(seq)
        rest = rest[len(chunk):]
    return ids


def layer_norm(x, weight, bias):
    mean = x.mean()
    var = x.var()
    return (x - mean) / math.sqrt(var + 1e-5) * weight + bias


def gelu(x):
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


class Reference:
    def __init__(self, header, weights):
        self.header = header
        self.w = weights
        self.cfg = header["config"]
        self.cache_k = [[] for _ in range(self.cfg["num_layers"])]
        self.cache_v = [[] for _ in range(self.cfg["num_layers"])]

    def forward(self, token: int, position: int):
        cfg, w = self.cfg, self.w
        d, heads = cfg["model_dimension"], cfg["num_heads"]
        head_dim = d // heads
        hidden = (w["token_embedding.weight"][token]
                  + w["position_embedding.weight"][position]).astype(np.float64)
        for layer in range(cfg["num_layers"]):
            base = f"blocks.{layer}"
            normed = layer_norm(hidden, w[f"{base}.norm1.weight"], w[f"{base}.norm1.bias"])
            qkv = w[f"{base}.attention.qkv.weight"] @ normed + w[f"{base}.attention.qkv.bias"]
            query, key, value = qkv[:d], qkv[d:2 * d], qkv[2 * d:]
            self.cache_k[layer].append(key)
            self.cache_v[layer].append(value)
            keys = np.stack(self.cache_k[layer])
            values = np.stack(self.cache_v[layer])
            attended = np.zeros(d)
            for head in range(heads):
                sl = slice(head * head_dim, (head + 1) * head_dim)
                scores = keys[:, sl] @ query[sl] / math.sqrt(head_dim)
                scores = np.exp(scores - scores.max())
                scores /= scores.sum()
                attended[sl] = scores @ values[:, sl]
            hidden = hidden + w[f"{base}.attention.output.weight"] @ attended \
                + w[f"{base}.attention.output.bias"]
            normed2 = layer_norm(hidden, w[f"{base}.norm2.weight"], w[f"{base}.norm2.bias"])
            mid = gelu(w[f"{base}.feed_forward.0.weight"] @ normed2
                       + w[f"{base}.feed_forward.0.bias"])
            hidden = hidden + w[f"{base}.feed_forward.3.weight"] @ mid \
                + w[f"{base}.feed_forward.3.bias"]
        final = layer_norm(hidden, w["final_norm.weight"], w["final_norm.bias"])
        return w["output.weight"] @ final + w["output.bias"]

    def greedy(self, user: str, max_tokens: int = 32):
        prompt = f"### ユーザー:\n{user}\n### ORIGIN:\n"
        ids = encode(prompt, self.header["tokenizer"])
        context = [0] * (320 - len(ids)) + ids
        logits = None
        for position, token in enumerate(context):
            logits = self.forward(token, position)
        eos = len(self.header["tokenizer"]["pieces"])
        pieces = self.header["tokenizer"]["pieces"]
        generated, pending = [], b""
        for step in range(max_tokens):
            scored = logits.copy()
            for tid in range(len(scored)):
                if tid == eos:
                    if pending:
                        scored[tid] = -np.inf
                    continue
                if tid >= len(pieces) or pieces[tid] is None:
                    scored[tid] = -np.inf
                    continue
                candidate = pending + bytes.fromhex(pieces[tid])
                try:
                    candidate.decode("utf-8")
                    suffix = b""
                except UnicodeDecodeError as error:
                    if error.reason != "unexpected end of data":
                        scored[tid] = -np.inf
                        continue
                    suffix = candidate[error.start:]
                if step == max_tokens - 1 and suffix:
                    scored[tid] = -np.inf
            nxt = int(np.argmax(scored))
            if nxt == eos:
                break
            generated.append(nxt)
            candidate = pending + bytes.fromhex(pieces[nxt])
            try:
                candidate.decode("utf-8")
                pending = b""
            except UnicodeDecodeError as error:
                pending = candidate[error.start:]
            if step + 1 < max_tokens:
                logits = self.forward(nxt, 320 + step)
        text = b"".join(bytes.fromhex(pieces[t]) for t in generated).decode(
            "utf-8", errors="replace")
        return generated, text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--prompt", action="append",
                        default=["こんにちは", "あなたは誰ですか？", "最近つらいんだよね、、"])
    parser.add_argument("--max-tokens", type=int, default=32)
    args = parser.parse_args()
    header, weights = load(args.binary)
    results = []
    for prompt in args.prompt:
        reference = Reference(header, weights)
        ids, text = reference.greedy(prompt, args.max_tokens)
        results.append({"prompt": prompt, "token_ids": ids, "text": text})
    print(json.dumps({"cycle": header["cycle"],
                      "checkpoint_sha256": header["checkpoint_sha256"],
                      "results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
