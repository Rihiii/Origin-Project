"""Run a small ORIGIN self-diagnosis and targeted learning cycle."""
from src.origin import CharacterTokenizer, TransformerLanguageModel
from src.origin.self_improvement import run_self_improvement_cycle

corpus = "ORIGIN learns patterns. ORIGIN predicts the next token. " * 8
tokenizer = CharacterTokenizer([corpus])
ids = tokenizer.encode(corpus)
samples = [(ids[index - 5:index], ids[index]) for index in range(5, len(ids))]
split = int(len(samples) * 0.8)
train_samples, validation_samples = samples[:split], samples[split:]

model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=5,
    model_dimension=8, num_heads=2, seed=41,
)
result = run_self_improvement_cycle(
    model,
    train_samples,
    validation_samples,
    tokenizer=tokenizer,
    epochs=1,
    batch_size=4,
    max_repeats=2,
    max_extra_samples=200,
    audit_log_path="origin_self_improvement_runs.jsonl",
)
print("Weak tokens:", result["diagnosis"]["weak_tokens"][:5])
print("Training samples:", result["original_training_samples"],
      "->", result["targeted_training_samples"])
print("Accepted:", result["improvement_accepted"])
print("Final validation:", result["final_validation"])
