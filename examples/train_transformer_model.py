"""Train, evaluate, save, and reload the ORIGIN transformer model."""
from tempfile import TemporaryDirectory
from pathlib import Path

from src.origin.data_split import split_text_corpus
from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel, encode_contexts
from src.origin.training_analysis import (
    analyze_overfitting,
    export_history_csv,
    export_training_graphs,
    save_experiment,
)


corpus = ("ORIGINは自分で学ぶ小さなAIです。ORIGINは文字の並びを学習します。\n" * 3)
train_text, validation_text, test_text = split_text_corpus(corpus, 0.8, 0.1)
tokenizer = CharacterTokenizer([train_text])
context_size = 4
train_samples = encode_contexts(tokenizer, train_text, context_size)
validation_samples = encode_contexts(tokenizer, validation_text, context_size)
test_samples = encode_contexts(tokenizer, test_text, context_size)

model = TransformerLanguageModel(
    vocabulary_size=tokenizer.vocabulary_size,
    context_size=context_size,
    model_dimension=4,
    num_heads=2,
    learning_rate=0.02,
    seed=42,
    num_layers=2,
)

print(f"語彙数: {tokenizer.vocabulary_size}")
print(f"Transformer Block数: {model.num_layers}")
print(f"サンプル数 train/validation/test: {len(train_samples)}/{len(validation_samples)}/{len(test_samples)}")
print("学習前 train:", model.evaluate(train_samples))
print("学習前 validation:", model.evaluate(validation_samples))
history = model.fit(
    train_samples,
    validation_samples,
    epochs=30,
    batch_size=4,
    optimizer="adam",
    learning_rate=0.001,
    plateau_patience=3,
    plateau_factor=0.5,
    min_learning_rate=0.0001,
    early_stopping_patience=6,
    history_path="origin_training_history.json",
)
print("学習後 train:", model.evaluate(train_samples))
print("学習後 validation:", model.evaluate(validation_samples))
print(f"実行epoch数: {len(history)}")
print(f"最終epoch train loss: {history[-1]['train_loss']:.4f}")
print("学習履歴: origin_training_history.json")
print("過学習診断:", analyze_overfitting(history))
print("グラフ:", export_training_graphs(history, "origin_training_reports"))
export_history_csv(history, "origin_training_reports/history.csv")
save_experiment(
    history,
    "origin_training_reports/experiment.json",
    metadata={
        "name": "ORIGIN baseline",
        "optimizer": "adam",
        "model_dimension": model.model_dimension,
        "num_layers": model.num_layers,
        "context_size": model.context_size,
    },
)
print("実験レポート: origin_training_reports/experiment.json")

# Test set is held out from training and is evaluated only after training.
print("test:", model.evaluate(test_samples))

with TemporaryDirectory() as directory:
    checkpoint = Path(directory) / "origin_transformer.json"
    model.save_checkpoint(checkpoint, tokenizer)
    restored_model, restored_tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint)
    start_text = train_text[-context_size:]
    generated = restored_model.generate(
        restored_tokenizer.encode(start_text), length=80, temperature=0.8, seed=1
    )
    print("復元後の生成:", restored_tokenizer.decode(generated))
