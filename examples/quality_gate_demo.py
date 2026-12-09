"""Demonstrate accepting or rolling back a training candidate."""
from src.origin import BPETokenizer, TransformerLanguageModel, train_with_quality_gate
from src.origin.sequence_dataset import create_next_character_samples

texts = [
    "ORIGINは学習データから次のトークンを予測します。",
    "検証データで学習結果を確認します。",
    "改善しなければモデルの状態を元に戻します。",
]
tokenizer = BPETokenizer(texts, vocab_size=80, min_frequency=2)
all_samples = create_next_character_samples(tokenizer, "".join(texts), 4)
split = max(1, int(len(all_samples) * 0.8))
train_samples, validation_samples = all_samples[:split], all_samples[split:]
model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=4,
    model_dimension=8, num_heads=2, seed=2030,
)
result = train_with_quality_gate(
    model, train_samples, validation_samples,
    epochs=8, batch_size=4, optimizer="adam",
    checkpoint_path="origin_accepted_checkpoint.json",
    tokenizer=tokenizer,
)
print("Quality gate:", result)
