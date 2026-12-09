"""EmbeddingLanguageModelを小さなテキストで学習・評価する実行例。

リポジトリのルートで:
    python examples/train_embedding_model.py
"""
from src.origin import (
    EmbeddingLanguageModel,
    CharacterTokenizer,
    create_next_character_samples,
    split_text_corpus,
)


def main() -> None:
    corpus = (
        "こんにちは。ORIGINは自分で学びます。"
        "ニューラルネットワークはデータから規則を学びます。"
        "こんにちは。小さな実験を繰り返して賢くなります。"
    ) * 30
    context_size = 6

    train_text, validation_text, test_text = split_text_corpus(corpus)
    # Vocabulary is built from training text only to avoid looking ahead.
    tokenizer = CharacterTokenizer([train_text])

    train_samples = create_next_character_samples(
        tokenizer, train_text, context_size
    )
    validation_samples = create_next_character_samples(
        tokenizer, validation_text, context_size
    )
    test_samples = create_next_character_samples(
        tokenizer, test_text, context_size
    )

    model = EmbeddingLanguageModel(
        vocabulary_size=tokenizer.vocabulary_size,
        context_size=context_size,
        embedding_size=8,
        hidden_size=48,
        learning_rate=0.04,
        seed=42,
    )

    print("語彙数:", tokenizer.vocabulary_size)
    print("学習サンプル:", len(train_samples))
    print("検証サンプル:", len(validation_samples))
    print("テストサンプル:", len(test_samples))
    print("学習前 train loss:", round(model.evaluate_loss(train_samples), 4))
    print("学習前 validation loss:", round(model.evaluate_loss(validation_samples), 4))

    history = model.train(train_samples, epochs=120)
    print("学習epoch数:", len(history))
    print("学習後 train loss:", round(model.evaluate_loss(train_samples), 4))
    print("学習後 validation loss:", round(model.evaluate_loss(validation_samples), 4))
    print("最終test loss:", round(model.evaluate_loss(test_samples), 4))

    prompt = "こんにちは。"
    prompt_ids = tokenizer.encode(prompt)[-context_size:]
    if len(prompt_ids) == context_size:
        generated = model.generate(prompt_ids, length=60, temperature=0.8, seed=7)
        print("生成結果:", prompt + tokenizer.decode(generated))


if __name__ == "__main__":
    main()
