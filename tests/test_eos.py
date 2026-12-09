"""Dedicated EOS token and vocabulary migration tests."""
import tempfile
import unittest
from pathlib import Path

from src.origin import BPETokenizer, CharacterTokenizer, EOS_TOKEN, TransformerLanguageModel
from src.origin.generation import generate_text


class _FixedModel:
    def __init__(self, vocabulary_size, context_size, tokens):
        self.vocabulary_size = vocabulary_size
        self.context_size = context_size
        self.tokens = list(tokens)

    def generate(self, context, length, **kwargs):
        return self.tokens[:length]


class EOSTokenTests(unittest.TestCase):
    def test_character_token_is_atomic_and_round_trips(self):
        tokenizer = CharacterTokenizer(["ABC"])
        old_vocab = tokenizer.vocabulary
        self.assertEqual(tokenizer.add_special_tokens([EOS_TOKEN]), 1)
        self.assertEqual(tokenizer.add_special_tokens([EOS_TOKEN]), 0)
        encoded = tokenizer.encode("A" + EOS_TOKEN + "B")
        self.assertEqual(encoded, [tokenizer.encode("A")[0], tokenizer.eos_token_id, tokenizer.encode("B")[0]])
        self.assertEqual(tokenizer.decode(encoded), "A" + EOS_TOKEN + "B")
        self.assertEqual(tokenizer.vocabulary[:len(old_vocab)], old_vocab)
        restored = CharacterTokenizer.from_dict(tokenizer.to_dict())
        self.assertEqual(restored.eos_token_id, tokenizer.eos_token_id)
        self.assertEqual(restored.encode("A" + EOS_TOKEN), encoded[:2])

    def test_bpe_special_token_is_atomic_and_checkpoint_serializable(self):
        tokenizer = BPETokenizer(["ABABAB"], vocab_size=8)
        tokenizer.add_special_tokens([EOS_TOKEN])
        encoded = tokenizer.encode("AB" + EOS_TOKEN)
        self.assertEqual(encoded[-1], tokenizer.eos_token_id)
        restored = BPETokenizer.from_dict(tokenizer.to_dict())
        self.assertEqual(restored.encode("AB" + EOS_TOKEN), encoded)

    def test_model_vocabulary_resize_preserves_existing_rows(self):
        tokenizer = CharacterTokenizer(["ABC"])
        model = TransformerLanguageModel(tokenizer.vocabulary_size, context_size=2,
                                         model_dimension=4, num_heads=2)
        old_embeddings = [row[:] for row in model.embeddings]
        old_output = [row[:] for row in model.output_weights]
        tokenizer.add_special_tokens([EOS_TOKEN])
        model.resize_vocabulary(tokenizer.vocabulary_size)
        self.assertEqual(model.embeddings[:len(old_embeddings)], old_embeddings)
        self.assertEqual(model.output_weights[:len(old_output)], old_output)
        self.assertEqual(model.vocabulary_size, tokenizer.vocabulary_size)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "origin.json"
            model.save_checkpoint(path, tokenizer)
            loaded, loaded_tokenizer = TransformerLanguageModel.load_checkpoint(path)
            self.assertEqual(loaded.vocabulary_size, tokenizer.vocabulary_size)
            self.assertEqual(loaded_tokenizer.eos_token_id, tokenizer.eos_token_id)

    def test_model_generation_stops_immediately_when_eos_is_selected(self):
        tokenizer = CharacterTokenizer(["AB"])
        tokenizer.add_special_tokens([EOS_TOKEN])
        model = TransformerLanguageModel(tokenizer.vocabulary_size, context_size=2,
                                         model_dimension=4, num_heads=2)
        def predict(_context):
            probabilities = [0.0] * model.vocabulary_size
            probabilities[tokenizer.eos_token_id] = 1.0
            return probabilities
        model.predict_proba = predict
        self.assertEqual(model.generate([0, 0], length=12, eos_token_id=tokenizer.eos_token_id),
                         [tokenizer.eos_token_id])

    def test_generate_text_stops_before_eos(self):
        tokenizer = CharacterTokenizer(["AB"])
        tokenizer.add_special_tokens([EOS_TOKEN])
        model = _FixedModel(tokenizer.vocabulary_size, 2,
                            [tokenizer.encode("A")[0], tokenizer.eos_token_id,
                             tokenizer.encode("B")[0]])
        self.assertEqual(generate_text(model, tokenizer, "B", max_new_tokens=3), "BA")

    def test_conversation_stops_on_eos_id(self):
        from src.origin import ConversationSession
        tokenizer = CharacterTokenizer(["質問回答"])
        tokenizer.add_special_tokens([EOS_TOKEN])
        model = TransformerLanguageModel(tokenizer.vocabulary_size, context_size=8,
                                          model_dimension=4, num_heads=2)
        model.generate = lambda context, length, **kwargs: [tokenizer.eos_token_id]
        session = ConversationSession(model, tokenizer)
        result = session.reply("質問", max_new_tokens=10, temperature=0, stop_sequences=())
        self.assertEqual(result["stopped_by"], EOS_TOKEN)
        self.assertEqual(result["answer"], "（回答を生成できませんでした）")


if __name__ == "__main__":
    unittest.main()
