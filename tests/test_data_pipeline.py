"""大規模テキストデータパイプラインのテスト。"""
import unittest

from src.origin.data_pipeline import (
    TextBatchLoader,
    clean_text_documents,
    iter_next_character_samples,
    split_document_corpus,
)
from src.origin.tokenizer import CharacterTokenizer
from src.origin.transformer_language_model import TransformerLanguageModel


class DataPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [
            "ABABACABABAC",
            "CABACACABACA",
            "BCABABACABAB",
            "ACACABABACAB",
            "BACABACABACA",
        ]
        self.tokenizer = CharacterTokenizer(self.documents[:3])

    def test_clean_documents_removes_duplicates_and_short_rows(self) -> None:
        cleaned = clean_text_documents(
            ["  Hello  \r\n world ", "hello\nworld", "", "x", "Another text"],
            min_characters=2,
        )
        self.assertEqual(cleaned, ["Hello\nworld", "Another text"])

    def test_clean_documents_validates_inputs(self) -> None:
        with self.assertRaises(TypeError):
            clean_text_documents(["valid", 42])
        with self.assertRaises(ValueError):
            clean_text_documents(["valid"], min_characters=0)

    def test_document_split_keeps_three_nonempty_partitions(self) -> None:
        train, validation, test = split_document_corpus(self.documents)
        self.assertTrue(train and validation and test)
        self.assertEqual(len(train) + len(validation) + len(test), len(self.documents))
        self.assertFalse(set(train) & set(validation))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(validation) & set(test))

    def test_split_supports_minimum_three_documents(self) -> None:
        train, validation, test = split_document_corpus(self.documents[:3])
        self.assertEqual((len(train), len(validation), len(test)), (1, 1, 1))

    def test_samples_do_not_cross_document_boundaries(self) -> None:
        tokenizer = CharacterTokenizer(["ABCD", "WXYZ"])
        samples = list(iter_next_character_samples(tokenizer, ["ABCD", "WXYZ"], 2))
        decoded = [
            (tokenizer.decode(context), tokenizer.decode([target]))
            for context, target in samples
        ]
        self.assertEqual(decoded, [("AB", "C"), ("BC", "D"), ("WX", "Y"), ("XY", "Z")])

    def test_loader_is_reiterable_and_respects_batch_size(self) -> None:
        loader = TextBatchLoader(
            self.documents, self.tokenizer, context_size=3, batch_size=4, seed=17
        )
        first_epoch = list(loader)
        second_epoch = list(loader)
        self.assertEqual(first_epoch, second_epoch)
        self.assertTrue(all(0 < len(batch) <= 4 for batch in first_epoch))
        self.assertEqual(sum(map(len, first_epoch)), sum(len(doc) - 3 for doc in self.documents))

    def test_bounded_shuffle_is_reproducible_and_keeps_all_samples(self) -> None:
        first = TextBatchLoader(
            self.documents, self.tokenizer, 3, 5, shuffle_buffer_size=7, seed=19
        )
        second = TextBatchLoader(
            self.documents, self.tokenizer, 3, 5, shuffle_buffer_size=7, seed=19
        )
        self.assertEqual(list(first), list(second))
        self.assertEqual(
            sum(len(batch) for batch in first),
            sum(len(doc) - 3 for doc in self.documents),
        )

    def test_loader_reopens_document_factory_without_materializing_documents(self) -> None:
        factory_calls = []

        def documents():
            factory_calls.append("opened")
            return iter(self.documents)

        loader = TextBatchLoader(
            documents, self.tokenizer, context_size=3,
            batch_size=4, shuffle_buffer_size=7, seed=37,
        )
        self.assertIsNone(loader.documents)
        first_epoch = list(loader)
        second_epoch = list(loader)
        self.assertEqual(first_epoch, second_epoch)
        self.assertEqual(
            sum(len(batch) for batch in first_epoch),
            sum(len(document) - 3 for document in self.documents),
        )
        # Two independent factory iterators are checked at construction, then
        # a fresh iterator is opened for each epoch.
        self.assertGreaterEqual(len(factory_calls), 4)

    def test_loader_rejects_factory_that_reuses_one_shot_iterator(self) -> None:
        one_shot = iter(self.documents)
        with self.assertRaisesRegex(ValueError, "fresh iterable"):
            TextBatchLoader(
                lambda: one_shot,
                self.tokenizer,
                context_size=3,
                batch_size=4,
            )

    def test_loader_rejects_invalid_configuration(self) -> None:
        with self.assertRaises(ValueError):
            TextBatchLoader(self.documents, self.tokenizer, 3, 0)
        with self.assertRaises(ValueError):
            TextBatchLoader(self.documents, self.tokenizer, 3, 2, -1)

    def test_streaming_training_updates_model_and_repeats_loader(self) -> None:
        loader = TextBatchLoader(
            self.documents, self.tokenizer, 3, 4, shuffle_buffer_size=8, seed=23
        )
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3,
            model_dimension=4, num_heads=2, learning_rate=0.005, seed=29,
        )
        before = [row[:] for row in model.output_weights]
        losses = model.train_streaming(loader, epochs=2, optimizer="adam")
        self.assertEqual(len(losses), 2)
        self.assertNotEqual(model.output_weights, before)
        self.assertTrue(all(loss > 0 for loss in losses))

    def test_streaming_training_rejects_one_shot_generator(self) -> None:
        loader = TextBatchLoader(self.documents, self.tokenizer, 3, 4)
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3,
            model_dimension=4, num_heads=2,
        )
        with self.assertRaises(ValueError):
            model.train_streaming(iter(loader), epochs=2)

    def test_streaming_training_rejects_empty_batches(self) -> None:
        model = TransformerLanguageModel(
            self.tokenizer.vocabulary_size, context_size=3,
            model_dimension=4, num_heads=2,
        )
        with self.assertRaises(ValueError):
            model.train_streaming([], epochs=1)


if __name__ == "__main__":
    unittest.main()
