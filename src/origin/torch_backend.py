"""Optional PyTorch accelerator backend for ORIGIN assistant-only SFT.

The standard-library backend remains the reference implementation. Importing this
module does not require PyTorch; calling its training functions does.
"""
from __future__ import annotations

import json
import math
import os
import random
import tempfile
from array import array
from pathlib import Path
from typing import Any


def _torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as error:
        raise RuntimeError(
            "PyTorch backend is optional. Install it with: "
            "python -m pip install -r requirements-torch.txt"
        ) from error
    return torch, nn, DataLoader, TensorDataset


def _build_model_class():
    torch, nn, _, _ = _torch()

    class TorchTransformerLanguageModel(nn.Module):
        """Decoder-only causal Transformer predicting the next token."""

        def __init__(
            self,
            vocabulary_size: int,
            context_size: int,
            model_dimension: int = 128,
            num_heads: int = 4,
            num_layers: int = 4,
            feed_forward_dimension: int | None = None,
            dropout: float = 0.0,
        ) -> None:
            super().__init__()
            if vocabulary_size < 2 or context_size <= 0:
                raise ValueError("vocabulary_size and context_size must be positive")
            if model_dimension <= 0 or num_heads <= 0 or model_dimension % num_heads:
                raise ValueError("model_dimension must be positive and divisible by num_heads")
            if num_layers <= 0 or not 0.0 <= dropout < 1.0:
                raise ValueError("num_layers must be positive and dropout must be in [0, 1)")
            hidden = feed_forward_dimension or model_dimension * 4
            if hidden <= 0:
                raise ValueError("feed_forward_dimension must be positive")
            self.vocabulary_size = vocabulary_size
            self.context_size = context_size
            self.model_dimension = model_dimension
            self.num_heads = num_heads
            self.num_layers = num_layers
            self.feed_forward_dimension = hidden
            self.token_embedding = nn.Embedding(vocabulary_size, model_dimension)
            self.position_embedding = nn.Embedding(context_size, model_dimension)
            layer = nn.TransformerEncoderLayer(
                d_model=model_dimension,
                nhead=num_heads,
                dim_feedforward=hidden,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.final_norm = nn.LayerNorm(model_dimension)
            self.output = nn.Linear(model_dimension, vocabulary_size)

        def forward(self, token_ids):
            if token_ids.ndim != 2:
                raise ValueError("token_ids must have shape [batch, sequence]")
            batch, length = token_ids.shape
            if length != self.context_size:
                raise ValueError(f"sequence length must equal context_size={self.context_size}")
            positions = torch.arange(length, device=token_ids.device).unsqueeze(0)
            hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
            causal_mask = torch.triu(
                torch.ones((length, length), dtype=torch.bool, device=token_ids.device),
                diagonal=1,
            )
            hidden = self.transformer(hidden, mask=causal_mask, is_causal=True)
            return self.output(self.final_norm(hidden[:, -1, :]))

    return TorchTransformerLanguageModel



def _build_cached_model_class():
    """Build a decoder Transformer with explicit per-layer KV-cache support."""
    torch, nn, _, _ = _torch()

    class CachedCausalSelfAttention(nn.Module):
        def __init__(self, dimension: int, heads: int):
            super().__init__()
            self.dimension = dimension
            self.heads = heads
            self.head_dimension = dimension // heads
            self.qkv = nn.Linear(dimension, dimension * 3)
            self.output = nn.Linear(dimension, dimension)

        def forward(self, hidden, past_key_value=None, use_cache=False):
            batch, length, dimension = hidden.shape
            qkv = self.qkv(hidden).view(
                batch, length, 3, self.heads, self.head_dimension
            )
            query, key, value = qkv.unbind(dim=2)
            query = query.transpose(1, 2)
            key = key.transpose(1, 2)
            value = value.transpose(1, 2)
            past_length = 0
            if past_key_value is not None:
                past_key, past_value = past_key_value
                past_length = past_key.shape[2]
                key = torch.cat((past_key, key), dim=2)
                value = torch.cat((past_value, value), dim=2)
            # SDPA dispatches to FlashAttention / memory-efficient kernels when supported.
            if past_length == 0:
                attended = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, is_causal=True, dropout_p=0.0
                )
            elif length == 1:
                attended = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, is_causal=False, dropout_p=0.0
                )
            else:
                key_positions = torch.arange(key.shape[2], device=hidden.device)
                query_positions = past_length + torch.arange(length, device=hidden.device)
                causal = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
                attended = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, attn_mask=causal, is_causal=False, dropout_p=0.0
                )
            attended = attended.transpose(1, 2).contiguous().view(batch, length, dimension)
            result = self.output(attended)
            present = (key, value) if use_cache else None
            return result, present

    class CachedTransformerBlock(nn.Module):
        def __init__(self, dimension: int, heads: int, hidden_dimension: int, dropout: float = 0.0):
            super().__init__()
            self.norm1 = nn.LayerNorm(dimension)
            self.attention = CachedCausalSelfAttention(dimension, heads)
            self.attention_dropout = nn.Dropout(dropout)
            self.norm2 = nn.LayerNorm(dimension)
            self.feed_forward = nn.Sequential(
                nn.Linear(dimension, hidden_dimension),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dimension, dimension),
                nn.Dropout(dropout),
            )

        def forward(self, hidden, past_key_value=None, use_cache=False):
            attended, present = self.attention(
                self.norm1(hidden), past_key_value=past_key_value, use_cache=use_cache
            )
            hidden = hidden + self.attention_dropout(attended)
            hidden = hidden + self.feed_forward(self.norm2(hidden))
            return hidden, present

    class TorchCachedTransformerLanguageModel(nn.Module):
        """Causal Transformer whose incremental path reuses each layer's K/V."""

        def __init__(
            self, vocabulary_size: int, context_size: int,
            model_dimension: int = 128, num_heads: int = 4,
            num_layers: int = 4, feed_forward_dimension: int | None = None,
            dropout: float = 0.0,
        ):
            super().__init__()
            if vocabulary_size < 2 or context_size <= 0:
                raise ValueError("vocabulary_size and context_size must be positive")
            if model_dimension <= 0 or num_heads <= 0 or model_dimension % num_heads:
                raise ValueError("model_dimension must be positive and divisible by num_heads")
            if num_layers <= 0 or not 0.0 <= dropout < 1.0:
                raise ValueError("num_layers must be positive and dropout must be in [0, 1)")
            hidden_dimension = feed_forward_dimension or model_dimension * 4
            if hidden_dimension <= 0:
                raise ValueError("feed_forward_dimension must be positive")
            self.vocabulary_size = vocabulary_size
            self.context_size = context_size
            self.model_dimension = model_dimension
            self.num_heads = num_heads
            self.num_layers = num_layers
            self.feed_forward_dimension = hidden_dimension
            self.dropout = dropout
            self.token_embedding = nn.Embedding(vocabulary_size, model_dimension)
            self.position_embedding = nn.Embedding(context_size, model_dimension)
            self.blocks = nn.ModuleList([
                CachedTransformerBlock(model_dimension, num_heads, hidden_dimension, dropout)
                for _ in range(num_layers)
            ])
            self.final_norm = nn.LayerNorm(model_dimension)
            self.output = nn.Linear(model_dimension, vocabulary_size)

        def forward_with_cache(self, token_ids, past_key_values=None):
            if token_ids.ndim != 2 or token_ids.shape[1] < 1:
                raise ValueError("token_ids must have shape [batch, non-empty sequence]")
            past_key_values = past_key_values or [None] * self.num_layers
            if len(past_key_values) != self.num_layers:
                raise ValueError("past_key_values must contain one entry per transformer layer")
            past_length = 0
            if past_key_values[0] is not None:
                past_length = past_key_values[0][0].shape[2]
            total_length = past_length + token_ids.shape[1]
            if total_length > self.context_size:
                raise ValueError("cached sequence exceeds model context_size")
            positions = torch.arange(
                past_length, total_length, device=token_ids.device
            ).unsqueeze(0)
            hidden = self.token_embedding(token_ids) + self.position_embedding(positions)
            presents = []
            for block, past in zip(self.blocks, past_key_values):
                hidden, present = block(hidden, past_key_value=past, use_cache=True)
                presents.append(present)
            logits = self.output(self.final_norm(hidden))
            return logits, presents

        def forward(self, token_ids):
            logits, _ = self.forward_with_cache(token_ids)
            return logits[:, -1, :]

    return TorchCachedTransformerLanguageModel

def _make_samples_tensor(samples, context_size, vocabulary_size, torch):
    if not samples:
        raise ValueError("sample collection must not be empty")
    contexts, targets = [], []
    for context, target in samples:
        if len(context) != context_size:
            raise ValueError(f"each context must contain exactly {context_size} token IDs")
        if any(not isinstance(token, int) or isinstance(token, bool)
               or token < 0 or token >= vocabulary_size for token in context):
            raise ValueError("context contains an invalid token ID")
        if not isinstance(target, int) or isinstance(target, bool) or not 0 <= target < vocabulary_size:
            raise ValueError("target contains an invalid token ID")
        contexts.append(context)
        targets.append(target)
    return (
        torch.tensor(contexts, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )


def _make_samples_mmap_dataset(samples, context_size, vocabulary_size, torch, *, chunk_size=4096):
    """Stream validated samples into a disk-backed fixed-width tensor dataset."""
    if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
        raise ValueError("context_size must be a positive integer")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    descriptor, path = tempfile.mkstemp(prefix="origin-samples-", suffix=".bin")
    sample_count = 0
    width = context_size + 1
    pending = array("q")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            for index, (context, target) in enumerate(samples):
                if len(context) != context_size:
                    raise ValueError(f"sample {index} context must contain exactly {context_size} token IDs")
                if any(not isinstance(token, int) or isinstance(token, bool) or token < 0 or token >= vocabulary_size for token in context):
                    raise ValueError(f"sample {index} context contains an invalid token ID")
                if not isinstance(target, int) or isinstance(target, bool) or not 0 <= target < vocabulary_size:
                    raise ValueError(f"sample {index} target contains an invalid token ID")
                pending.extend((*context, target))
                sample_count += 1
                if sample_count % chunk_size == 0:
                    handle.write(pending.tobytes())
                    pending = array("q")
            # Flush the final partial chunk; otherwise mmap reads zero-filled rows.
            if pending:
                handle.write(pending.tobytes())
        if sample_count == 0:
            raise ValueError("sample collection must not be empty")
        mapped = torch.from_file(path, shared=True, size=sample_count * width, dtype=torch.long).view(sample_count, width)
    except Exception:
        try:
            os.close(descriptor)
        except OSError:
            pass
        try:
            os.unlink(path)
        except OSError:
            pass
        raise

    class MemoryMappedSamples(torch.utils.data.Dataset):
        def __init__(self, storage, file_path):
            self.storage = storage
            self.file_path = file_path
        def __len__(self):
            return self.storage.shape[0]
        def __getitem__(self, index):
            row = self.storage[index]
            return row[:-1], row[-1]
        def __del__(self):
            self.storage = None
            try:
                os.unlink(self.file_path)
            except (OSError, AttributeError):
                pass
    return MemoryMappedSamples(mapped, path)

def _make_buffered_shuffle_sampler(dataset, torch, *, buffer_size=65536, seed=42):
    """Bound shuffle memory for disk-backed datasets; avoids randperm(dataset_size)."""
    if not isinstance(buffer_size, int) or isinstance(buffer_size, bool) or buffer_size <= 0:
        raise ValueError("shuffle buffer size must be a positive integer")
    class BufferedShuffleSampler(torch.utils.data.Sampler):
        def __init__(self):
            self.dataset = dataset
            self.generator = torch.Generator()
            self.generator.manual_seed(seed)
        def __len__(self):
            return len(self.dataset)
        def __iter__(self):
            size = len(self.dataset)
            buffer = list(range(min(size, buffer_size)))
            next_index = len(buffer)
            while next_index < size and buffer:
                slot = int(torch.randint(len(buffer), (1,), generator=self.generator).item())
                yield buffer[slot]
                buffer[slot] = next_index
                next_index += 1
            if buffer:
                for slot in torch.randperm(len(buffer), generator=self.generator).tolist():
                    yield buffer[slot]
    return BufferedShuffleSampler()


def _evaluate(model, loader, device, torch):
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for contexts, targets in loader:
            contexts = contexts.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(contexts)
            loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
            total_loss += float(loss.item())
            correct += int((logits.argmax(dim=-1) == targets).sum().item())
            count += int(targets.numel())
    if count == 0:
        raise ValueError("evaluation dataset must not be empty")
    return {"loss": total_loss / count, "accuracy": correct / count, "samples": count}


def _atomic_save(payload: dict, destination: Path, torch) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def train_torch_sft(
    train_samples,
    validation_samples,
    test_samples,
    tokenizer,
    checkpoint_path: str | Path,
    *,
    context_size: int = 128,
    model_dimension: int = 128,
    num_heads: int = 4,
    num_layers: int = 4,
    feed_forward_dimension: int | None = None,
    dropout: float = 0.0,
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 3e-4,
    weight_decay: float = 0.01,
    gradient_clip: float = 1.0,
    seed: int = 42,
    device: str = "auto",
    num_workers: int = 0,
    gradient_accumulation_steps: int = 1,
    precision: str = "auto",
    resume_from: str | Path | None = None,
    latest_checkpoint_path: str | Path | None = None,
    quality_gate: bool = True,
    use_kv_cache: bool = True,
    shuffle_buffer_size: int = 65536,
) -> dict[str, Any]:
    """Train bounded next-token samples and save the best validation checkpoint.

    The caller chooses the target stream: assistant spans for SFT or all text
    tokens for autoregressive language-model pretraining.
    """
    torch, nn, DataLoader, TensorDataset = _torch()
    if epochs < 0 or batch_size <= 0 or num_workers < 0:
        raise ValueError("epochs must be non-negative, batch_size positive, and num_workers non-negative")
    if not isinstance(gradient_accumulation_steps, int) or isinstance(gradient_accumulation_steps, bool) or gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be a positive integer")
    if precision not in {"auto", "fp32", "fp16", "bf16"}:
        raise ValueError("precision must be one of: auto, fp32, fp16, bf16")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be a finite positive number")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if not math.isfinite(gradient_clip) or gradient_clip <= 0:
        raise ValueError("gradient_clip must be finite and positive")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch installation")
    target_device = torch.device(device)
    if target_device.type != "cuda" and precision in {"fp16", "bf16"}:
        raise ValueError("fp16/bf16 precision is currently supported only on CUDA; use auto or fp32")
    if precision == "auto":
        if target_device.type == "cuda":
            precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            precision = "fp32"
    if precision == "bf16" and target_device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("bf16 precision was requested but this CUDA device does not support it")
    autocast_enabled = target_device.type == "cuda" and precision in {"fp16", "bf16"}
    autocast_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(autocast_enabled and precision == "fp16"))
    torch.manual_seed(seed)
    random.seed(seed)
    if target_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    vocabulary_size = tokenizer.vocabulary_size
    train_dataset = _make_samples_mmap_dataset(train_samples, context_size, vocabulary_size, torch)
    validation_dataset = _make_samples_mmap_dataset(validation_samples, context_size, vocabulary_size, torch)
    test_dataset = _make_samples_mmap_dataset(test_samples, context_size, vocabulary_size, torch)
    train_sampler = _make_buffered_shuffle_sampler(
        train_dataset, torch, buffer_size=shuffle_buffer_size, seed=seed
    )
    loader_options = {
        "num_workers": num_workers,
        "pin_memory": target_device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_options["prefetch_factor"] = 2
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler, **loader_options
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=batch_size, shuffle=False, **loader_options
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, **loader_options
    )

    architecture = "cached-v1" if use_kv_cache else "encoder-v1"
    model_class = _build_cached_model_class() if use_kv_cache else _build_model_class()
    config = {
        "vocabulary_size": vocabulary_size,
        "context_size": context_size,
        "model_dimension": model_dimension,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "feed_forward_dimension": feed_forward_dimension or model_dimension * 4,
        "dropout": dropout,
        "architecture": architecture,
    }
    checkpoint = Path(checkpoint_path)
    start_epoch = 0
    history = []
    def make_optimizer():
        return torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay,
            fused=(target_device.type == "cuda"),
        )

    if resume_from is not None:
        payload = torch.load(resume_from, map_location=target_device, weights_only=False)
        if payload.get("format") != "origin-torch-sft-checkpoint":
            raise ValueError("resume file is not an ORIGIN PyTorch SFT checkpoint")
        if payload.get("tokenizer") != tokenizer.to_dict():
            raise ValueError("resume checkpoint tokenizer does not match current train split")
        saved_config = payload["model_config"]
        saved_architecture = saved_config.get("architecture", "encoder-v1")
        normalized_saved_config = dict(saved_config)
        normalized_saved_config["architecture"] = saved_architecture
        if normalized_saved_config != config:
            raise ValueError("resume checkpoint model configuration does not match")
        if saved_architecture not in {"cached-v1", "encoder-v1"}:
            raise ValueError("checkpoint uses an unsupported ORIGIN model architecture")
        if saved_architecture != architecture:
            raise ValueError("resume checkpoint architecture does not match use_kv_cache")
        model_config = {key: value for key, value in saved_config.items() if key != "architecture"}
        model = model_class(**model_config).to(target_device)
        model.load_state_dict(payload["model_state"])
        optimizer = make_optimizer()
        optimizer.load_state_dict(payload["optimizer_state"])
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
            group["weight_decay"] = weight_decay
        start_epoch = int(payload.get("epoch", 0))
        history = list(payload.get("history", []))
        if "torch_rng_state" in payload:
            torch.set_rng_state(payload["torch_rng_state"].cpu())
        if target_device.type == "cuda" and payload.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all(payload["cuda_rng_states"])
    else:
        model_config = {key: value for key, value in config.items() if key != "architecture"}
        model = model_class(**model_config).to(target_device)
        optimizer = make_optimizer()

    baseline = _evaluate(model, validation_loader, target_device, torch)
    best_validation_loss = baseline["loss"]
    baseline_payload = {
        "format": "origin-torch-sft-checkpoint",
        "version": 1,
        "model_config": config,
        "tokenizer": tokenizer.to_dict(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "epoch": start_epoch,
        "history": history,
        "validation_loss": best_validation_loss,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if target_device.type == "cuda" else None,
    }
    _atomic_save(baseline_payload, checkpoint, torch)
    best_epoch = start_epoch
    best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    best_optimizer_state = optimizer.state_dict()
    accepted = False

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_count = 0
        optimizer.zero_grad(set_to_none=True)
        for batch_index, (contexts, targets) in enumerate(train_loader):
            contexts = contexts.to(target_device, non_blocking=True)
            targets = targets.to(target_device, non_blocking=True)
            group_start = (batch_index // gradient_accumulation_steps) * gradient_accumulation_steps
            group_end = min(group_start + gradient_accumulation_steps, len(train_loader))
            group_sample_count = sum(
                min(batch_size, len(train_dataset) - index * batch_size)
                for index in range(group_start, group_end)
            )
            with torch.autocast(
                device_type=target_device.type, dtype=autocast_dtype,
                enabled=autocast_enabled,
            ):
                logits = model(contexts)
                loss = nn.functional.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss detected")
            # Cross-entropy is a per-microbatch mean. Weight it by the actual
            # number of samples so a short final batch cannot dominate a group.
            scaled_loss = loss * (targets.numel() / group_sample_count)
            scaler.scale(scaled_loss).backward()
            should_step = (
                (batch_index + 1) % gradient_accumulation_steps == 0
                or batch_index + 1 == len(train_loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            count = int(targets.numel())
            total_loss += float(loss.detach().float().item()) * count
            total_count += count
        validation = _evaluate(model, validation_loader, target_device, torch)
        row = {
            "epoch": start_epoch + epoch + 1,
            "train_loss": total_loss / max(total_count, 1),
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
        }
        history.append(row)
        # Keep the most recent completed epoch separately from the best-validation
        # checkpoint so an interrupted later epoch can resume without losing progress.
        if latest_checkpoint_path is not None:
            latest_payload = {
                "format": "origin-torch-sft-checkpoint",
                "version": 1,
                "model_config": config,
                "tokenizer": tokenizer.to_dict(),
                "model_state": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },
                "optimizer_state": optimizer.state_dict(),
                "epoch": start_epoch + epoch + 1,
                "history": list(history),
                "validation_loss": validation["loss"],
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": (
                    torch.cuda.get_rng_state_all()
                    if target_device.type == "cuda" else None
                ),
            }
            _atomic_save(latest_payload, Path(latest_checkpoint_path), torch)

        if validation["loss"] < best_validation_loss:
            best_validation_loss = validation["loss"]
            best_epoch = start_epoch + epoch + 1
            accepted = True
            best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_optimizer_state = optimizer.state_dict()
            payload = {
                "format": "origin-torch-sft-checkpoint",
                "version": 1,
                "model_config": config,
                "tokenizer": tokenizer.to_dict(),
                "model_state": best_model_state,
                "optimizer_state": best_optimizer_state,
                "epoch": best_epoch,
                "history": history,
                "validation_loss": best_validation_loss,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all() if target_device.type == "cuda" else None,
            }
            _atomic_save(payload, checkpoint, torch)

    if not accepted and not quality_gate and epochs:
        best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        best_optimizer_state = optimizer.state_dict()
        best_epoch = start_epoch + epochs
        payload = {
            "format": "origin-torch-sft-checkpoint",
            "version": 1,
            "model_config": config,
            "tokenizer": tokenizer.to_dict(),
            "model_state": best_model_state,
            "optimizer_state": best_optimizer_state,
            "epoch": best_epoch,
            "history": history,
            "validation_loss": history[-1]["validation_loss"],
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if target_device.type == "cuda" else None,
        }
        _atomic_save(payload, checkpoint, torch)
        accepted = True

    # Restore the selected checkpoint weights even when the quality gate rejects
    # every epoch; reports and test metrics must describe the saved model.
    model.load_state_dict(best_model_state)
    final_validation = _evaluate(model, validation_loader, target_device, torch)
    final_test = _evaluate(model, test_loader, target_device, torch)
    return {
        "backend": "pytorch",
        "model_architecture": architecture,
        "device": str(target_device),
        "precision": precision,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "attention_kernel": "pytorch_scaled_dot_product_attention",
        "optimizer_fused": target_device.type == "cuda",
        "shuffle_strategy": "bounded_buffer",
        "shuffle_buffer_size": shuffle_buffer_size,
        "effective_batch_size": batch_size * gradient_accumulation_steps,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(target_device) if target_device.type == "cuda" else None,
        "model_config": config,
        "sample_counts": {
            "train": len(train_dataset), "validation": len(validation_dataset), "test": len(test_dataset),
        },
        "baseline_validation": baseline,
        "final_validation": final_validation,
        "test": final_test,
        "history": history,
        "best_epoch": best_epoch,
        "accepted": accepted,
        "checkpoint_path": str(checkpoint),
        "resume_from": str(resume_from) if resume_from is not None else None,
        "limitations": [
            "This checkpoint format is separate from the pure-Python ORIGIN checkpoint format.",
            "The test split is evaluated once after training and is never used for model selection.",
            "Validation next-token loss does not prove factuality, helpfulness, safety or fluent Japanese.",
            "CUDA speed and memory depend on the user's drivers, GPU and PyTorch build.",
            "Gradient accumulation increases effective batch size but does not reduce the memory needed for one micro-batch.",
        ],
    }


def generation_context_tokens(model) -> int:
    """Prompt-token budget that generation actually uses for this model.

    Packed SFT checkpoints generate from a fixed context window
    (``generation_context_tokens``, e.g. 320 of a 384-token context) and
    left-truncate anything longer, so prompt builders must fit history to
    this budget -- not to ``model.context_size`` -- or whole exchanges get
    cut in the middle. Non-packed models use the full context.
    """
    context_size = getattr(model, "context_size", None)
    if not isinstance(context_size, int) or isinstance(context_size, bool) or context_size <= 0:
        raise ValueError("model.context_size must be a positive integer")
    packed = getattr(model, "generation_context_tokens", None)
    if packed is None:
        return context_size
    if (
        not isinstance(packed, int) or isinstance(packed, bool)
        or packed <= 0 or packed > context_size
    ):
        raise ValueError("model.generation_context_tokens is incompatible with context_size")
    return packed


def load_torch_checkpoint(path: str | Path, device: str = "cpu"):
    """Load an ORIGIN PyTorch checkpoint and return (model, tokenizer payload)."""
    torch, _, _, _ = _torch()
    from .byte_bpe_tokenizer import ByteBPETokenizer

    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("format") != "origin-torch-sft-checkpoint":
        raise ValueError("not an ORIGIN PyTorch SFT checkpoint")
    saved_config = payload["model_config"]
    architecture = saved_config.get("architecture", "encoder-v1")
    if architecture == "cached-v1":
        model_class = _build_cached_model_class()
    elif architecture == "encoder-v1":
        model_class = _build_model_class()
    else:
        raise ValueError(f"unsupported ORIGIN model architecture: {architecture}")
    model_config = {key: value for key, value in saved_config.items() if key != "architecture"}
    model = model_class(**model_config).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    tokenizer = ByteBPETokenizer.from_dict(payload["tokenizer"])

    # Packed SFT trains a fixed context window followed by a target block.
    # Generation must start at the same position used for the first target.
    generation_config = payload.get("generation_config")
    if generation_config is None and payload.get("training_stage") in {
        "assistant_only_sft_packed", "japanese_document_pretraining_packed"
    }:
        # Backward compatibility for existing packed checkpoints created before
        # generation_config was serialized. The ORIGIN 12L Kaggle pipeline uses 64.
        target_block = int(payload.get("target_block", 64))
        generation_config = {
            "context_tokens": model.context_size - target_block,
            "target_block": target_block,
        }
    if generation_config is not None:
        context_tokens = int(generation_config["context_tokens"])
        target_block = int(generation_config["target_block"])
        if (
            context_tokens <= 0
            or target_block <= 0
            or context_tokens + target_block - 1 > model.context_size
        ):
            raise ValueError("checkpoint has an invalid packed-generation configuration")
        model.generation_context_tokens = context_tokens
        model.generation_target_block = target_block
    return model, tokenizer


def iter_generate_torch_text(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int | None = 40,
    seed: int | None = None,
    use_kv_cache: bool | None = None,
):
    """Yield decoded text, matching the training layout for packed checkpoints.

    Packed SFT places a fixed context window before each target block. Generation
    starts at the end of that context window and appends generated tokens at the
    positions used during training. At each target-block boundary, the context is
    rebased to the latest context window.
    """
    torch, _, _, _ = _torch()
    import codecs

    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt must be a non-empty string")
    if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a non-negative integer")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if top_k is not None and (not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0):
        raise ValueError("top_k must be a positive integer or None")
    if use_kv_cache not in (None, True, False):
        raise ValueError("use_kv_cache must be True, False, or None")
    supports_kv_cache = callable(getattr(model, "forward_with_cache", None))
    if use_kv_cache is True and not supports_kv_cache:
        raise ValueError("use_kv_cache=True requires a cache-capable model")
    if tokenizer.vocabulary_size != model.vocabulary_size:
        raise ValueError("tokenizer vocabulary size must match the model")

    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("prompt must encode to at least one token")
    context_size = model.context_size

    packed_context_tokens = getattr(model, "generation_context_tokens", None)
    packed_target_block = getattr(model, "generation_target_block", None)
    packed_generation = (
        isinstance(packed_context_tokens, int)
        and not isinstance(packed_context_tokens, bool)
        and isinstance(packed_target_block, int)
        and not isinstance(packed_target_block, bool)
    )
    if packed_generation:
        if (
            packed_context_tokens <= 0
            or packed_target_block <= 0
            or packed_context_tokens + packed_target_block - 1 > context_size
        ):
            raise ValueError("packed generation window is incompatible with model context_size")
        base_context = (
            [0] * max(0, packed_context_tokens - len(prompt_ids))
            + prompt_ids
        )[-packed_context_tokens:]
        generated_in_block = []
        context = None
    else:
        context = ([0] * max(0, context_size - len(prompt_ids)) + prompt_ids)[-context_size:]
        base_context = None
        generated_in_block = None

    device = next(model.parameters()).device
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    byte_pieces = getattr(tokenizer, "generation_byte_pieces", None)
    decoder = codecs.getincrementaldecoder("utf-8")("strict") if byte_pieces is not None else None
    generated = []
    previous_decoded = ""
    utf8_transition_cache = {}

    # A valid Markdown bold marker uses at most two consecutive asterisks.
    # The training corpus audit found no runs longer than three; hard-limit
    # generation to three so a collapsed token distribution cannot emit
    # hundreds of repeated '*' characters.
    asterisk_run = 0
    if byte_pieces is not None:
        for token_id in prompt_ids:
            piece = byte_pieces[token_id]
            if piece is not None:
                for value in piece:
                    asterisk_run = asterisk_run + 1 if value == 0x2A else 0

    model.eval()

    cached_inference = supports_kv_cache and use_kv_cache is not False
    past_key_values = None
    cached_length = 0

    for step in range(max_new_tokens):
        if packed_generation:
            current_sequence = base_context + generated_in_block
            if cached_inference:
                if past_key_values is None:
                    input_ids = torch.tensor([current_sequence], dtype=torch.long, device=device)
                    with torch.inference_mode():
                        cached_logits, past_key_values = model.forward_with_cache(input_ids)
                    cached_length = len(current_sequence)
                else:
                    # The cache already contains the context and all previous
                    # tokens in this target block. Only feed the newest token.
                    input_ids = torch.tensor(
                        [[generated_in_block[-1]]], dtype=torch.long, device=device
                    )
                    with torch.inference_mode():
                        cached_logits, past_key_values = model.forward_with_cache(
                            input_ids, past_key_values
                        )
                    cached_length += 1
                logits = cached_logits[0, -1, :].float()
            else:
                input_ids = torch.tensor([current_sequence], dtype=torch.long, device=device)
                with torch.inference_mode():
                    logits = model(input_ids)[0].float()
        elif cached_inference:
            if past_key_values is None or cached_length >= context_size:
                input_ids = torch.tensor([context], dtype=torch.long, device=device)
                with torch.inference_mode():
                    cached_logits, past_key_values = model.forward_with_cache(input_ids)
                cached_length = len(context)
            else:
                input_ids = torch.tensor([[context[-1]]], dtype=torch.long, device=device)
                with torch.inference_mode():
                    cached_logits, past_key_values = model.forward_with_cache(
                        input_ids, past_key_values
                    )
                cached_length += 1
            logits = cached_logits[0, -1, :].float()
        else:
            input_ids = torch.tensor([context], dtype=torch.long, device=device)
            with torch.inference_mode():
                logits = model(input_ids)[0].float()

        if temperature > 0:
            logits = logits / temperature
        if byte_pieces is not None:
            pending = decoder.getstate()[0]
            cache_key = (pending, step == max_new_tokens - 1)
            valid = utf8_transition_cache.get(cache_key)
            if valid is None:
                valid_ids = []
                for token_id, piece in enumerate(byte_pieces):
                    if piece is None:
                        if token_id == eos_id and not pending:
                            valid_ids.append(token_id)
                        continue
                    candidate_decoder = codecs.getincrementaldecoder("utf-8")("strict")
                    candidate_decoder.setstate((pending, 0))
                    try:
                        candidate_decoder.decode(piece, final=False)
                        remaining = candidate_decoder.getstate()[0]
                    except UnicodeDecodeError:
                        continue
                    if step == max_new_tokens - 1 and remaining:
                        continue
                    valid_ids.append(token_id)
                valid = torch.zeros_like(logits, dtype=torch.bool)
                if valid_ids:
                    valid[valid_ids] = True
                utf8_transition_cache[cache_key] = valid
            logits = logits.masked_fill(~valid, float("-inf"))

        if byte_pieces is not None:
            blocked_asterisk_tokens = []
            for token_id, piece in enumerate(byte_pieces):
                if piece is None:
                    continue
                run = asterisk_run
                exceeded = False
                for value in piece:
                    if value == 0x2A:
                        run += 1
                        if run > 3:
                            exceeded = True
                            break
                    else:
                        run = 0
                if exceeded:
                    blocked_asterisk_tokens.append(token_id)
            if blocked_asterisk_tokens:
                logits[blocked_asterisk_tokens] = float("-inf")

        if top_k is not None and top_k < logits.numel():
            threshold = torch.topk(logits, top_k).values[-1]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        if not torch.isfinite(logits).any():
            break
        if temperature == 0:
            next_id = int(torch.argmax(logits).item())
        else:
            probabilities = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probabilities, 1, generator=generator).item())
        if next_id == eos_id:
            break

        generated.append(next_id)
        if byte_pieces is not None:
            piece = byte_pieces[next_id]
            if piece is not None:
                for value in piece:
                    asterisk_run = asterisk_run + 1 if value == 0x2A else 0
        if packed_generation:
            generated_in_block.append(next_id)
            if len(generated_in_block) >= packed_target_block:
                base_context = (
                    base_context + generated_in_block
                )[-packed_context_tokens:]
                generated_in_block = []
                # Rebase the KV cache because the next packed training block
                # restarts positions at the end of its fixed context window.
                past_key_values = None
                cached_length = 0
        else:
            context = (context + [next_id])[-context_size:]

        if byte_pieces is not None:
            piece = byte_pieces[next_id]
            if piece is not None:
                text_piece = decoder.decode(piece, final=False)
                if text_piece:
                    yield text_piece
        else:
            decoded = tokenizer.decode(generated)
            if decoded.startswith(previous_decoded):
                text_piece = decoded[len(previous_decoded):]
            else:
                text_piece = decoded
            previous_decoded = decoded
            if text_piece:
                yield text_piece

def generate_torch_text(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_k: int | None = 40,
    seed: int | None = None,
    use_kv_cache: bool | None = None,
) -> str:
    """Return the original prompt followed by its generated continuation.

    The iterator is intentionally continuation-only for streaming API use;
    this wrapper preserves the historical full-text helper contract.
    """
    continuation = "".join(iter_generate_torch_text(
        model, tokenizer, prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        use_kv_cache=use_kv_cache,
    ))
    return prompt + continuation


def benchmark_torch_generation(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 80,
    temperature: float = 0.0,
    top_k: int | None = 40,
    warmup: int = 1,
    repeats: int = 3,
    seed: int = 42,
    use_kv_cache: bool | None = None,
) -> dict[str, Any]:
    """Measure first-chunk latency and throughput for the PyTorch generator.

    This is a local diagnostic, not a quality score. Run it on the same device
    and checkpoint when comparing changes.
    """
    import statistics
    from time import perf_counter

    if not isinstance(warmup, int) or isinstance(warmup, bool) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats <= 0:
        raise ValueError("repeats must be a positive integer")

    for index in range(warmup):
        for _ in iter_generate_torch_text(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens,
            temperature=temperature, top_k=top_k, seed=seed + index,
            use_kv_cache=use_kv_cache,
        ):
            pass

    elapsed_rows = []
    first_chunk_rows = []
    character_counts = []
    for index in range(repeats):
        started = perf_counter()
        first_chunk = None
        chunks = []
        for piece in iter_generate_torch_text(
            model, tokenizer, prompt, max_new_tokens=max_new_tokens,
            temperature=temperature, top_k=top_k, seed=seed + warmup + index,
            use_kv_cache=use_kv_cache,
        ):
            if first_chunk is None:
                first_chunk = perf_counter() - started
            chunks.append(piece)
        elapsed = perf_counter() - started
        elapsed_rows.append(elapsed)
        first_chunk_rows.append(first_chunk)
        character_counts.append(len("".join(chunks)))

    total_chars = sum(character_counts)
    total_seconds = sum(elapsed_rows)
    return {
        "format": "origin-torch-generation-benchmark",
        "version": 1,
        "device": str(next(model.parameters()).device),
        "warmup_runs": warmup,
        "measured_runs": repeats,
        "max_new_tokens": max_new_tokens,
        "kv_cache_enabled": (supports_cache if False else (callable(getattr(model, "forward_with_cache", None)) if use_kv_cache is None else bool(use_kv_cache))),
        "generated_characters_per_run": character_counts,
        "mean_seconds": statistics.mean(elapsed_rows),
        "median_seconds": statistics.median(elapsed_rows),
        "mean_time_to_first_chunk_seconds": (
            statistics.mean(value for value in first_chunk_rows if value is not None)
            if any(value is not None for value in first_chunk_rows) else None
        ),
        "characters_per_second": total_chars / total_seconds if total_seconds > 0 else 0.0,
        "note": "Speed diagnostics only; this benchmark does not measure response quality.",
    }


def benchmark_torch_kv_cache(
    model, tokenizer, prompt: str, *, max_new_tokens: int = 80,
    temperature: float = 0.0, top_k: int | None = 40,
    warmup: int = 1, repeats: int = 3, seed: int = 42,
) -> dict[str, Any]:
    """Compare cache and full-context decoding using exactly the same weights."""
    if not callable(getattr(model, "forward_with_cache", None)):
        raise ValueError("KV-cache comparison requires a cache-capable model")
    common = dict(max_new_tokens=max_new_tokens, temperature=temperature,
                  top_k=top_k, warmup=warmup, repeats=repeats, seed=seed)
    cached = benchmark_torch_generation(model, tokenizer, prompt,
                                        use_kv_cache=True, **common)
    recompute = benchmark_torch_generation(model, tokenizer, prompt,
                                           use_kv_cache=False, **common)
    cached_output = "".join(iter_generate_torch_text(
        model, tokenizer, prompt, max_new_tokens=max_new_tokens,
        temperature=temperature, top_k=top_k, seed=seed, use_kv_cache=True))
    recomputed_output = "".join(iter_generate_torch_text(
        model, tokenizer, prompt, max_new_tokens=max_new_tokens,
        temperature=temperature, top_k=top_k, seed=seed, use_kv_cache=False))
    baseline = recompute["mean_seconds"]
    accelerated = cached["mean_seconds"]
    return {
        "format": "origin-torch-kv-cache-comparison", "version": 1,
        "same_model_weights": True,
        "outputs_match": cached_output == recomputed_output,
        "speedup_ratio": baseline / accelerated if accelerated > 0 else None,
        "kv_cache": cached, "full_context_recompute": recompute,
        "note": "Speed diagnostics only; short runs and small models may be dominated by measurement noise.",
    }
