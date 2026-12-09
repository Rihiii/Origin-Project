"""Small CPU-only demonstration of conversation-level training."""
from src.origin import CharacterTokenizer, TransformerLanguageModel
from src.origin.dialogue_pipeline import split_dialogues, train_dialogues

dialogues = [
    {"messages": [
        {"role": "user", "content": f"質問{index}"},
        {"role": "assistant", "content": f"回答{index}です。"},
    ]}
    for index in range(12)
]
splits = split_dialogues(dialogues, seed=7)
training_text = [
    message["content"]
    for dialogue in splits["train"]
    for message in dialogue["messages"]
]
tokenizer = CharacterTokenizer(training_text + ["### ユーザー:\n### ORIGIN:\n"])
model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=16,
    model_dimension=4, num_heads=2, seed=7,
)
result = train_dialogues(
    model, tokenizer, splits["train"], splits["validation"], splits["test"],
    epochs=1, batch_size=4,
)
print("dialogues:", result["train_dialogues"], "train /",
      result["validation_dialogues"], "validation /",
      result["test_dialogues"], "test")
print("assistant target tokens:", result["train_target_tokens"])
print("held-out test loss:", round(result["test_metrics"]["loss"], 4))
print("quality gate accepted:", result["accepted"])
print("CPU demo only; this does not establish meaningful conversation ability.")
