"""Document-level corpus preparation and streaming Transformer training."""
from src.origin.data_pipeline import (
    TextBatchLoader,
    clean_text_documents,
    iter_next_character_samples,
    split_document_corpus,
)
from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel
from src.origin.training_analysis import (
    analyze_overfitting,
    export_history_csv,
    export_training_graphs,
    save_experiment,
)

raw_documents = [
    "ORIGINは自分で学ぶ小さなAIです。文字の並びを学習します。",
    "ORIGINは文章を読み、次に来る文字を予測する練習をします。",
    "小さなTransformerを積み重ねて、文章のパターンを学びます。",
    "学習用の文章と検証用の文章を分けて、性能を測定します。",
    "未知の文章でも予測できるか、最後にテストデータで確認します。",
    "データの重複を除き、品質を確認してから学習を始めます。",
    "ORIGINは学習履歴を保存し、結果をあとから比較できます。",
    "一度にすべての学習サンプルを保持せず、少しずつ処理します。",
]
documents = clean_text_documents(raw_documents, min_characters=8)
train_documents, validation_documents, test_documents = split_document_corpus(
    documents, train_ratio=0.7, validation_ratio=0.15
)

# Vocabulary is built only from training documents to prevent data leakage.
tokenizer = CharacterTokenizer(train_documents)
context_size = 4
validation_samples = list(
    iter_next_character_samples(tokenizer, validation_documents, context_size)
)
test_samples = list(
    iter_next_character_samples(tokenizer, test_documents, context_size)
)
train_loader = TextBatchLoader(
    train_documents,
    tokenizer,
    context_size=context_size,
    batch_size=8,
    shuffle_buffer_size=32,
    seed=42,
)

model = TransformerLanguageModel(
    vocabulary_size=tokenizer.vocabulary_size,
    context_size=context_size,
    model_dimension=8,
    num_heads=2,
    learning_rate=0.001,
    seed=42,
    num_layers=2,
)

print(f"文書数 train/validation/test: {len(train_documents)}/{len(validation_documents)}/{len(test_documents)}")
print(f"語彙数: {tokenizer.vocabulary_size}")
print("学習前 validation:", model.evaluate(validation_samples))

# Streaming batches are re-created for every epoch. The shuffle buffer is bounded.
history = []
for epoch in range(1, 31):
    train_loader.seed = 42 + epoch
    train_loss = model.train_streaming(
        train_loader,
        epochs=1,
        optimizer="adam",
        learning_rate=0.001,
    )[0]
    validation_metrics = model.evaluate(validation_samples)
    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": validation_metrics["loss"],
        "validation_accuracy": validation_metrics["accuracy"],
        "learning_rate": 0.001,
    })
    print(
        f"epoch={epoch:02d} train={train_loss:.4f} "
        f"validation={validation_metrics['loss']:.4f}"
    )

print("未知データ test:", model.evaluate(test_samples))
print("過学習診断:", analyze_overfitting(history))
print("グラフ:", export_training_graphs(history, "origin_training_reports"))
export_history_csv(history, "origin_training_reports/history.csv")
save_experiment(
    history,
    "origin_training_reports/experiment.json",
    metadata={
        "name": "ORIGIN streaming baseline",
        "optimizer": "adam",
        "model_dimension": model.model_dimension,
        "num_layers": model.num_layers,
        "context_size": model.context_size,
        "train_documents": len(train_documents),
        "validation_documents": len(validation_documents),
        "test_documents": len(test_documents),
    },
)
print("実験レポート: origin_training_reports/experiment.json")
