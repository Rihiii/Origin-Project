"""Train a tiny BPE Transformer and generate a continuation."""
from src.origin import (BPETokenizer, TransformerLanguageModel, evaluate_generation, generate_text, compare_generation_to_references)
from src.origin.sequence_dataset import create_next_character_samples

texts = [
    "ORIGINは自分で文章の続きを予測するAIを目指します。",
    "小さなデータから学習し、次のトークンを予測します。",
    "学習を繰り返すことで、文章のパターンを少しずつ覚えます。",
]
tokenizer = BPETokenizer(texts, vocab_size=80, min_frequency=2)
training_text = "".join(texts)
context_size = 4
samples = create_next_character_samples(tokenizer, training_text, context_size)
model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=context_size,
    model_dimension=8, num_heads=2, seed=2026,
)
print("Initial loss:", round(model.evaluate_loss(samples), 4))
model.train(samples, epochs=12, batch_size=4, optimizer="adam")
generated = generate_text(
    model, tokenizer, "ORIGINは", max_new_tokens=24,
    temperature=0.8, top_k=8, seed=7,
)
print("Generated:", generated)
print("Diagnostics:", evaluate_generation(generated))
print("Reference comparison:", compare_generation_to_references(generated, texts))
