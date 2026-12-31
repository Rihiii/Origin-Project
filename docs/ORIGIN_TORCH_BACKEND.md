# ORIGIN Optional PyTorch SFT Backend

## What it is

The original ORIGIN Transformer remains the dependency-free reference backend. This optional backend is a separate decoder-only Transformer implemented with PyTorch. It can use CPU or CUDA when the installed PyTorch build and NVIDIA driver support it.

It reuses ORIGIN's existing ByteBPE tokenizer, prepared conversation splits, and assistant-only sample builder. User/system messages remain context; only assistant response tokens and the end-of-turn token are targets.

## Install on Windows

First activate the same Python environment used for ORIGIN. Install PyTorch using the official selector at https://pytorch.org/get-started/locally/ so the selected wheel matches your Python version and CUDA setup. If the selector command already installed PyTorch, do **not** run the requirements file afterward: its generic dependency may replace a CUDA-specific build. The requirements file is only a convenient option when you intentionally want pip's default compatible build.

```powershell
# Optional: use this only if you did not install PyTorch with the official selector.
python -m pip install -r requirements-torch.txt

# Verify the installed build.
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

A CPU-only PyTorch installation is valid and will run the same backend more slowly.

## Train

Prepare and audit the dialogue splits with the existing commands, then run:

```powershell
python -m examples.train_origin_torch_sft --split-dir data/dialogues/processed --checkpoint checkpoints/origin-torch-sft.pt --report reports/torch_sft_run.json --device auto
```

To force CPU or a specific CUDA device, use `--device cpu`, `--device cuda`, or `--device cuda:0`.

The default model uses incremental KV-cache decoding. The cache reduces repeated attention work during token generation, but training still uses full causal sequences. The default model is larger than the pure-Python teaching model. Start with `--model-dimension 64 --heads 4 --layers 2 --context-size 128 --batch-size 8` if GPU memory is limited.

## Checkpoints and continuation

The `.pt` checkpoint is a distinct format; it is not compatible with the pure-Python JSON checkpoint. It stores model configuration, tokenizer data, model weights, AdamW state, epoch/history, and RNG state. Resume with `--resume-from checkpoints/origin-torch-sft.pt` and the same train split, tokenizer configuration, and model configuration.

A best-validation checkpoint is retained. The test split is evaluated only after training and is never used for selecting weights. The optional quality gate rejects a run that does not improve validation loss over its starting checkpoint.

## Current limitations

- This first PyTorch implementation preserves the existing fixed-context next-token objective and assistant-only targets; it is not yet a full production LLM training stack.
- Training now yields assistant-only next-token samples one at a time and writes them to a disk-backed fixed-width tensor file in bounded chunks. The DataLoader shuffles indices over the mapped file, avoiding a full in-memory sample list and a second tensor copy. The prepared-split audit and tokenizer fitting still load dialogue text into memory; streaming raw-source ingestion and distributed training remain future work.
- Mixed precision supports CUDA FP16/BF16 and CPU FP32. Distributed training and a learning-rate scheduler are not implemented yet.
- The checkpoint format is separate from the pure-Python backend.
- Validation loss and token accuracy do not establish factuality, safety, helpfulness, or fluent Japanese. Review held-out generations manually.



## Experimental KV-cache architecture

The repository also contains an experimental cache-capable causal Transformer implementation in `src/origin/torch_backend.py`, created by `_build_cached_model_class()`. Its `forward_with_cache(token_ids, past_key_values)` method returns logits and one Key/Value cache per layer. It supports token-by-token incremental inference while the sequence remains within `context_size`.

New PyTorch SFT runs now use this architecture by default and save `architecture: cached-v1` in the checkpoint. The checkpoint loader selects the matching model implementation automatically, and token generation uses incremental cached decoding. Older checkpoints without an architecture marker remain supported as `encoder-v1`. Use `use_kv_cache=False` in the Python training API to create the legacy encoder architecture. Numerical equivalence and checkpoint round-trip tests cover both paths. The actual speed gain depends on prompt length, device and model size. Use `benchmark_torch_kv_cache(model, tokenizer, prompt)` to compare cached decoding with full-context recomputation using the **same model weights**. Check `outputs_match` before interpreting timing; this is a diagnostic, not a response-quality measure.

## Interactive chat

After training, start a terminal conversation:

```powershell
python -m examples.chat_origin_torch --checkpoint checkpoints/origin-torch-sft.pt --device auto
```

Enter `/exit` to quit. This is a local smoke-test interface, not the production API server. The prompt is formatted with ORIGIN's existing Japanese role markers, and generation enforces valid UTF-8 for ByteBPE output.

## Packed generation context and evaluation profile (2026-12-31)

Packed SFT checkpoints train a fixed context window followed by a target
block (320 + 64 inside the 384-token context for the 12L pipeline).
`load_torch_checkpoint` restores this as `model.generation_context_tokens` /
`model.generation_target_block`, and `iter_generate_torch_text` generates at
the packed positions, rebasing at each target-block boundary. This logic
previously existed only on the `feature/api-cors-for-chat` branch; main now
matches it, so local evaluation uses the same generation layout as
production.

Prompt builders must fit history to `generation_context_tokens(model)`
(320 for packed checkpoints), not `model.context_size` (384): fitting to
384 lets generation left-truncate the prompt and cut exchanges in the
middle. `TorchConversationSession.build_prompt` and the API's
`_fit_torch_dialogue_prompt` both drop oldest complete exchanges against
the generation budget.

`benchmark_conversations` now defaults to the `api_like` evaluation
profile, matching production generation: no system prompt (the API drops
client system text for torch checkpoints), temperature 0.2, top_k 20, at
most 64 new tokens, full multi-turn history, seeds 42/43/44. The previous
defaults remain as `profile="legacy"` (session system prompt, temperature
0.7, top_k 40, 96 tokens, one seed) for comparison with older reports;
numbers from the two profiles are not directly comparable. The production
collapse-guard retry is not replicated in the benchmark, and the
autonomous loop's selection scoring (outside this repository) is unchanged.

Known remaining gap, deliberately not changed here: the Kaggle training
kernel applies cosine LR scheduling that `train_torch_sft` in this
repository does not have. Adding it changes training conditions, so it
should be introduced as a controlled comparison experiment rather than
silently, to keep cycle-to-cycle comparability.
