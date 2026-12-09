"""Measure CPU training throughput for several mini-batch sizes.

Run with: python -m examples.benchmark_training
Results are descriptive only; CI hardware and local Windows hardware differ.
"""
from time import perf_counter

from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel, encode_contexts


corpus = ("ORIGIN learns patterns from character sequences. " * 4)
tokenizer = CharacterTokenizer([corpus])
context_size = 4
samples = encode_contexts(tokenizer, corpus, context_size)

print(f"Samples: {len(samples)} | vocabulary: {tokenizer.vocabulary_size}")
for batch_size in (1, 2, 4, 8):
    model = TransformerLanguageModel(
        vocabulary_size=tokenizer.vocabulary_size,
        context_size=context_size,
        model_dimension=4,
        num_heads=2,
        learning_rate=0.005,
        seed=2026,
        num_layers=1,
    )
    started = perf_counter()
    history = model.train(
        samples, epochs=1, batch_size=batch_size, max_gradient_norm=1.0
    )
    elapsed = perf_counter() - started
    throughput = len(samples) / elapsed if elapsed else float("inf")
    print(
        f"batch_size={batch_size}: seconds={elapsed:.4f}, "
        f"samples_per_second={throughput:.2f}, loss={history[-1]:.4f}"
    )
