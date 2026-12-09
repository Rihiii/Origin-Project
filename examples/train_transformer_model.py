"""小さな文字コーパスでTransformer言語モデルを学習する例。"""
from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel, encode_contexts


corpus = "ORIGINは自分で学ぶ小さなAIです。ORIGINは文字の並びを学習します。"
context_size = 6
tokenizer = CharacterTokenizer([corpus])
samples = encode_contexts(tokenizer, corpus, context_size)

model = TransformerLanguageModel(
    vocabulary_size=tokenizer.vocabulary_size,
    context_size=context_size,
    model_dimension=8,
    num_heads=2,
    learning_rate=0.05,
)

print(f"語彙数: {tokenizer.vocabulary_size}")
print(f"学習サンプル数: {len(samples)}")
print(f"学習前loss: {model.evaluate_loss(samples):.4f}")
history = model.train(samples, epochs=120)
print(f"学習後loss: {model.evaluate_loss(samples):.4f}")
print(f"最終epoch loss: {history[-1]:.4f}")

seed_text = corpus[:context_size]
generated = model.generate(tokenizer.encode(seed_text), length=60, temperature=0.8, seed=1)
print("生成:", tokenizer.decode(generated))
