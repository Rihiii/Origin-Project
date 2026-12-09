"""Demonstrate the Phase 37 multi-turn dialogue dataset pipeline."""
from src.origin import CharacterTokenizer, create_dialogue_samples
from src.origin.dialogue_data import END_TURN_TEXT, format_dialogue_prompt

dialogues = [{
    "messages": [
        {"role": "system", "content": "短く丁寧に答える"},
        {"role": "user", "content": "ORIGINとは？"},
        {"role": "assistant", "content": "ゼロから開発している言語モデルです。"},
        {"role": "user", "content": "会話学習は？"},
        {"role": "assistant", "content": "役割付き会話データで学習します。"},
    ]
}]
corpus = [
    format_dialogue_prompt(dialogues[0]["messages"])
    + END_TURN_TEXT
]
tokenizer = CharacterTokenizer(corpus)
samples = create_dialogue_samples(tokenizer, dialogues, context_size=48)
print("dialogues:", len(dialogues))
print("vocabulary:", tokenizer.vocabulary_size)
print("assistant-only next-token samples:", len(samples))
print("first context length:", len(samples[0][0]))
print("end marker:", repr(END_TURN_TEXT))
