"""CPU-only byte BPE demo, including unseen Japanese and emoji characters."""
from src.origin.byte_bpe_tokenizer import ByteBPETokenizer
from src.origin.tokenizer import EOS_TOKEN

corpus = [
    "ORIGINは日本語を学習します。",
    "日本語の文章をトークンに分割します。",
    "ORIGINは文章を生成するAIです。",
]
tokenizer = ByteBPETokenizer(corpus, vocab_size=320, min_frequency=2)
tokenizer.add_special_tokens([EOS_TOKEN])
sample = "未学習の𠮷文字や絵文字🧠も扱えます。" + EOS_TOKEN
ids = tokenizer.encode(sample)
print("vocabulary:", tokenizer.vocabulary_size)
print("UTF-8 bytes:", len(sample.encode("utf-8")))
print("tokens:", len(ids))
print("round trip:", tokenizer.decode(ids) == sample)
print("unknown byte fallback used:", 0 in ids)
print("No pretrained tokenizer or external library is used.")
