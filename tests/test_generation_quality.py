from src.origin.generation_quality import repeated_phrase_metrics


def test_detects_phrase_repeated_with_punctuation_between():
    result = repeated_phrase_metrics("す：、す：、す：")
    assert result["max_repeated_phrase_count"] >= 3


def test_normal_sentence_does_not_report_large_repetition():
    result = repeated_phrase_metrics("こんにちは。今日は何を話しましょうか？")
    assert result["max_repeated_phrase_count"] < 4


def test_rejects_invalid_inputs():
    import pytest

    with pytest.raises(TypeError):
        repeated_phrase_metrics(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        repeated_phrase_metrics("abc", max_phrase_width=0)
