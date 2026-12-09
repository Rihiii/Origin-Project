"""Train, evaluate, save, and reload the ORIGIN transformer model."""
from tempfile import TemporaryDirectory
from pathlib import Path

from src.origin.data_split import split_text_corpus
from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel, encode_contexts


corpus = ("ORIGINは自分で学ぶ小さなAIです。ORIGINは文字の並びを学習します。\n" * 8)
train_text, validation_text, test_text = split_text_corpus(corpus, 0.8, 0.1)
tokenizer = CharacterTokenizer([train_text])
context_size = 6
train_samples = encode_contexts(tokenizer, train_text, context_size)
validation_samples = encode_contexts(tokenizer, validation_text, context_size)
test_samples = encode_contexts(tokenizer, test_text, context_size)

model = TransformerLanguageModel(
    vocabulary_size=tokenizer.vocabulary_size,
    context_size=context_size,
    model_dimension=8,
    num_heads=2,
    learning_rate=0.02,
    seed=42,
)

print(f"語彙数: {tokenizer.vocabulary_size}")
print(f"サンプル数 train/validation/test: {len(train_samples)}/{len(validation_samples)}/{len(test_samples)}")
print(f"学習前 train loss: {model.evaluate_loss(train_samples):.4f}")
print(f"学習前 validation loss: {model.evaluate_loss(validation_samples):.4f}")
history = model.train(train_samples, epochs=120)
print(f"学習後 train loss: {model.evaluate_loss(train_samples):.4f}")
print(f"学習後 validation loss: {model.evaluate_loss(validation_samples):.4f}")
print(f"最終epoch loss: {history[-1]:.4f}")

# Test set is held out from training and is evaluated only after training.
print(f"test loss: {model.evaluate_loss(test_samples):.4f}")

with TemporaryDirectory() as directory:
    checkpoint = Path(directory) / "origin_transformer.json"
    model.save_checkpoint(checkpoint, tokenizer)
    restored_model, restored_tokenizer = TransformerLanguageModel.load_checkpoint(checkpoint)
    start_text = train_text[-context_size:]
    generated = restored_model.generate(
        restored_tokenizer.encode(start_text), length=80, temperature=0.8, seed=1
    )
    print("復元後の生成:", restored_tokenizer.decode(generated))
