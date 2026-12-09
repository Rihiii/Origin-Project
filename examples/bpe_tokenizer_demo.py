"""Compare character and BPE tokenization, then train the existing Transformer."""
from src.origin import BPETokenizer, CharacterTokenizer, TransformerLanguageModel
from src.origin.sequence_dataset import create_next_character_samples

training_texts = [
    "ORIGINは文章のパターンを学習します。ORIGINは文字列を予測します。",
    "文章を小さなトークンに分け、次のトークンを予測します。",
    "同じ表現が何度も現れると、BPEはそれらをまとめて扱えます。",
]
evaluation_text = "ORIGINは文章を学習し、次のトークンを予測します。"

character_tokenizer = CharacterTokenizer(training_texts)
bpe_tokenizer = BPETokenizer(training_texts, vocab_size=96, min_frequency=2)

character_count = len(character_tokenizer.encode(evaluation_text))
bpe_ids = bpe_tokenizer.encode(evaluation_text)
print(f"CharacterTokenizer: {character_count} tokens")
print(f"BPETokenizer:       {len(bpe_ids)} tokens")
print(f"BPE vocabulary:     {bpe_tokenizer.vocabulary_size}")
print("BPE round-trip:", bpe_tokenizer.decode(bpe_ids) == evaluation_text)

context_size = 4
samples = create_next_character_samples(
    bpe_tokenizer,
    " ".join(training_texts),
    context_size,
)
model = TransformerLanguageModel(
    vocabulary_size=bpe_tokenizer.vocabulary_size,
    context_size=context_size,
    model_dimension=8,
    num_heads=2,
    seed=42,
)
print("Before training:", model.evaluate(samples))
losses = model.train(samples, epochs=5, batch_size=4, optimizer="adam")
print("Training losses:", [round(loss, 4) for loss in losses])
print("After training:", model.evaluate(samples))
model.save_checkpoint("origin_bpe_checkpoint.json", bpe_tokenizer)
print("Checkpoint saved: origin_bpe_checkpoint.json")
