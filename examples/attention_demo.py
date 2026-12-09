"""位置情報と因果Attentionの小さな動作例。"""
from src.origin.attention import positional_encoding, scaled_dot_product_attention


tokens = ["ORIGIN", "は", "学ぶ"]
positions = positional_encoding(len(tokens), 4)
print("位置エンコーディング:")
for token, vector in zip(tokens, positions):
    print(f"{token}: {[round(value, 4) for value in vector]}")

# デモ用のQ/K/V。実際のTransformerではEmbeddingから学習可能な
# 線形変換でQ/K/Vを作ります。この例ではAttention計算を単独確認します。
query = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
key = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
value = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
output, weights = scaled_dot_product_attention(query, key, value, causal=True)
print("\n因果Attentionの重み:")
for row in weights:
    print([round(weight, 4) for weight in row])
print("\nAttention出力:")
for row in output:
    print([round(number, 4) for number in row])
