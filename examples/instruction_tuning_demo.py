"""Small instruction-tuning demonstration; not a capable chatbot benchmark."""
from src.origin import (
    CharacterTokenizer, TransformerLanguageModel, create_instruction_samples,
    evaluate_instruction_model, generate_instruction_response, train_instructions,
    format_instruction_prompt,
)

training_examples = [
    {"instruction": "あいさつして", "output": "こんにちは。"},
    {"instruction": "日本の首都は？", "output": "東京です。"},
    {"instruction": "2足す3は？", "output": "5です。"},
    {"instruction": "空の色は？", "output": "青です。"},
]
validation_examples = [
    {"instruction": "1足す1は？", "output": "2です。"},
]

training_texts = [
    format_instruction_prompt(item["instruction"]) + item["output"]
    for item in training_examples
]
tokenizer = CharacterTokenizer(training_texts + [
    format_instruction_prompt(item["instruction"]) + item["output"]
    for item in validation_examples
])
model = TransformerLanguageModel(
    tokenizer.vocabulary_size, context_size=16,
    model_dimension=8, num_heads=2, seed=35,
)
train_samples = create_instruction_samples(tokenizer, training_examples, model.context_size)
print("Before:", model.evaluate(train_samples))
result = train_instructions(
    model, tokenizer, training_examples,
    epochs=20, batch_size=8, optimizer="adam",
)
print("Training:", result)
print("Validation:", evaluate_instruction_model(model, tokenizer, validation_examples))
print("Generated:", generate_instruction_response(
    model, tokenizer, "あいさつして", max_new_tokens=12,
    temperature=0, seed=35,
))
print("Note: this tiny demonstration does not establish general instruction following.")
