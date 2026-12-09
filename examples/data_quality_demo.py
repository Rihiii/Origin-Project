"""Demonstrate screening a small corpus before splitting and training."""
from src.origin import filter_training_documents, split_document_corpus

documents = [
    "ORIGIN learns language patterns from examples.",
    "A transformer predicts the next token in a sequence.",
    "Training data should be cleaned before model optimization.",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
    "ORIGIN learns language patterns from examples.",
    "Validation data helps monitor generalization.",
]
report = filter_training_documents(documents, min_characters=12)
print("Quality summary:", report["summary"])
print("Rejected:", report["rejected"])
train, validation, test = split_document_corpus(report["accepted"])
print("Split sizes:", len(train), len(validation), len(test))
