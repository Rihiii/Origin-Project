"""Run a bounded ORIGIN self-diagnosis and targeted-learning campaign."""
from src.origin import CharacterTokenizer, TransformerLanguageModel
from src.origin.self_improvement import run_self_improvement_campaign

corpus = "ORIGIN learns patterns. ORIGIN predicts the next token. " * 12
tokenizer = CharacterTokenizer([corpus])
ids = tokenizer.encode(corpus)
raw_samples = [
    (tuple(ids[index - 5:index]), ids[index])
    for index in range(5, len(ids))
]
samples = list(dict.fromkeys(raw_samples))
split = int(len(samples) * 0.8)
train_samples, validation_samples = samples[:split], samples[split:]

model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=5,
    model_dimension=8, num_heads=2, seed=41,
)
result = run_self_improvement_campaign(
    model,
    train_samples,
    validation_samples,
    tokenizer=tokenizer,
    max_cycles=3,
    epochs_per_cycle=1,
    batch_size=4,
    max_repeats=2,
    max_extra_samples=200,
    audit_log_path="origin_self_improvement_runs.jsonl",
)
print("Campaign:", result["format"])
print("Cycles:", result["cycles_completed"], "/", result["cycles_requested"])
print("Stop reason:", result["stop_reason"])
print("Initial validation:", result["initial_validation"])
print("Final validation:", result["final_validation"])
print("Validation loss change:", result["validation_loss_change"])
