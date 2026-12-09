import Foundation

enum ORIGINRuntimeError: LocalizedError {
    case invalidCheckpoint(String)
    case unsupportedTokenizer(String)
    case invalidInput

    var errorDescription: String? {
        switch self {
        case .invalidCheckpoint(let reason): return "チェックポイントを読み込めません: \(reason)"
        case .unsupportedTokenizer(let type): return "未対応のTokenizerです: \(type)"
        case .invalidInput: return "入力文が空です。"
        }
    }
}

private struct ORIGINConfig: Decodable {
    let vocabulary_size: Int
    let context_size: Int
    let model_dimension: Int
    let num_heads: Int
    let feed_forward_dimension: Int
    let num_layers: Int
}

private struct ORIGINTokenizerPayload: Decodable {
    let type: String
    let pieces: [String?]?
    let merges: [[Int]]?
    let special_tokens: [String]?
}

private struct ORIGINBlockParameters: Decodable {
    let attention_query: [[[Double]]]
    let attention_key: [[[Double]]]
    let attention_value: [[[Double]]]
    let attention_output: [[Double]]
    let feed_forward_in: [[Double]]
    let feed_forward_in_bias: [Double]
    let feed_forward_out: [[Double]]
    let feed_forward_out_bias: [Double]
    let attention_gamma: [Double]
    let attention_beta: [Double]
    let ffn_gamma: [Double]
    let ffn_beta: [Double]
}

private struct ORIGINParameters: Decodable {
    let embeddings: [[Double]]
    let output_weights: [[Double]]
    let output_biases: [Double]
    let blocks: [ORIGINBlockParameters]
}

private struct ORIGINCheckpoint: Decodable {
    let format: String
    let version: Int
    let tokenizer: ORIGINTokenizerPayload
    let config: ORIGINConfig
    let vocabulary: [String]
    let parameters: ORIGINParameters
}

private struct ORIGINByteTokenizer {
    let pieces: [String?]
    let merges: [(Int, Int)]
    let specialTokens: [String]
    let specialIDs: [String: Int]

    init(payload: ORIGINTokenizerPayload, vocabularyCount: Int) throws {
        guard payload.type == "byte_bpe",
              let pieces = payload.pieces,
              let mergePayload = payload.merges else {
            throw ORIGINRuntimeError.unsupportedTokenizer(payload.type)
        }
        guard pieces.count >= 257, pieces[0] == nil,
              pieces.count + (payload.special_tokens ?? []).count == vocabularyCount else {
            throw ORIGINRuntimeError.invalidCheckpoint("Byte BPE語彙数が一致しません")
        }
        for byte in 0..<256 {
            guard pieces[byte + 1] == String(format: "%02x", byte) else {
                throw ORIGINRuntimeError.invalidCheckpoint("Byte BPE基本語彙が不正です")
            }
        }
        let specials = payload.special_tokens ?? []
        guard mergePayload.count == pieces.count - 257 else {
            throw ORIGINRuntimeError.invalidCheckpoint("Byte BPE merge数が不正です")
        }
        var parsed: [(Int, Int)] = []
        for (index, pair) in mergePayload.enumerated() {
            let expected = 257 + index
            guard pair.count == 2, pair[0] > 0, pair[1] > 0,
                  pair[0] < expected, pair[1] < expected,
                  pieces[expected] == (pieces[pair[0]] ?? "") + (pieces[pair[1]] ?? "") else {
                throw ORIGINRuntimeError.invalidCheckpoint("Byte BPE mergeルールが不正です")
            }
            parsed.append((pair[0], pair[1]))
        }
        self.pieces = pieces
        self.merges = parsed
        self.specialTokens = specials
        self.specialIDs = Dictionary(uniqueKeysWithValues: specials.enumerated().map {
            ($0.element, pieces.count + $0.offset)
        })
    }

    var vocabularySize: Int { pieces.count + specialTokens.count }
    var eosID: Int? { specialIDs["<|end_turn|>"] }

    func encode(_ text: String) -> [Int] {
        if specialTokens.isEmpty { return encodePlain(text) }
        let ordered = specialTokens.sorted { $0.count > $1.count }
        var result: [Int] = []
        var plain = ""
        var cursor = text.startIndex
        while cursor < text.endIndex {
            if let token = ordered.first(where: { text[cursor...].hasPrefix($0) }) {
                if !plain.isEmpty {
                    result.append(contentsOf: encodePlain(plain))
                    plain = ""
                }
                if let id = specialIDs[token] { result.append(id) }
                cursor = text.index(cursor, offsetBy: token.count)
            } else {
                plain.append(text[cursor])
                cursor = text.index(after: cursor)
            }
        }
        if !plain.isEmpty { result.append(contentsOf: encodePlain(plain)) }
        return result
    }

    private func encodePlain(_ text: String) -> [Int] {
        var ids = Array(text.utf8).map { Int($0) + 1 }
        for (offset, pair) in merges.enumerated() {
            let newID = 257 + offset
            var merged: [Int] = []
            var index = 0
            while index < ids.count {
                if index + 1 < ids.count && ids[index] == pair.0 && ids[index + 1] == pair.1 {
                    merged.append(newID)
                    index += 2
                } else {
                    merged.append(ids[index])
                    index += 1
                }
            }
            ids = merged
        }
        return ids
    }

    func decode(_ ids: [Int]) -> String {
        var output = ""
        var pending = Data()
        func flush(_ bytes: inout Data, into output: inout String) {
            if !bytes.isEmpty {
                output += String(decoding: bytes, as: UTF8.self)
                bytes.removeAll(keepingCapacity: true)
            }
        }
        for id in ids {
            guard id >= 0 && id < vocabularySize else { continue }
            if id < pieces.count {
                if id == 0 {
                    pending.append(contentsOf: [0xEF, 0xBF, 0xBD])
                } else if let hex = pieces[id] {
                    var index = hex.startIndex
                    while index < hex.endIndex {
                        let next = hex.index(index, offsetBy: 2)
                        if let byte = UInt8(hex[index..<next], radix: 16) {
                            pending.append(byte)
                        }
                        index = next
                    }
                }
            } else {
                flush(&pending, into: &output)
                output += specialTokens[id - pieces.count]
            }
        }
        flush(&pending, into: &output)
        return output
    }
}

final class ORIGINRuntime {
    let vocabularySize: Int
    let contextSize: Int
    let modelDimension: Int
    let layerCount: Int
    let tokenizerType: String
    private let tokenizer: ORIGINByteTokenizer
    private let embeddings: [[Double]]
    private let outputWeights: [[Double]]
    private let outputBiases: [Double]
    private let blocks: [ORIGINBlockParameters]
    private let positions: [[Double]]

    init(data: Data) throws {
        let checkpoint: ORIGINCheckpoint
        do {
            checkpoint = try JSONDecoder().decode(ORIGINCheckpoint.self, from: data)
        } catch {
            throw ORIGINRuntimeError.invalidCheckpoint(error.localizedDescription)
        }
        guard checkpoint.format == "origin-transformer-checkpoint",
              (1...5).contains(checkpoint.version) else {
            throw ORIGINRuntimeError.invalidCheckpoint("形式またはバージョンが未対応です")
        }
        let config = checkpoint.config
        guard config.vocabulary_size == checkpoint.vocabulary.count,
              config.context_size > 0, config.model_dimension > 0,
              config.num_heads > 0, config.model_dimension % config.num_heads == 0,
              config.num_layers == checkpoint.parameters.blocks.count,
              checkpoint.parameters.embeddings.count == config.vocabulary_size,
              checkpoint.parameters.output_weights.count == config.vocabulary_size,
              checkpoint.parameters.output_biases.count == config.vocabulary_size else {
            throw ORIGINRuntimeError.invalidCheckpoint("モデル設定と重みの形状が一致しません")
        }
        guard checkpoint.tokenizer.type == "byte_bpe" else {
            throw ORIGINRuntimeError.unsupportedTokenizer(checkpoint.tokenizer.type)
        }
        let tokenizer = try ORIGINByteTokenizer(
            payload: checkpoint.tokenizer, vocabularyCount: config.vocabulary_size
        )
        guard tokenizer.vocabularySize == config.vocabulary_size else {
            throw ORIGINRuntimeError.invalidCheckpoint("Tokenizerとモデルの語彙数が一致しません")
        }
        self.vocabularySize = config.vocabulary_size
        self.contextSize = config.context_size
        self.modelDimension = config.model_dimension
        self.layerCount = config.num_layers
        self.tokenizerType = checkpoint.tokenizer.type
        self.tokenizer = tokenizer
        self.embeddings = checkpoint.parameters.embeddings
        self.outputWeights = checkpoint.parameters.output_weights
        self.outputBiases = checkpoint.parameters.output_biases
        self.blocks = checkpoint.parameters.blocks
        self.positions = (0..<config.context_size).map { position in
            (0..<config.model_dimension).map { dimension in
                let exponent = Double(2 * (dimension / 2)) / Double(config.model_dimension)
                let angle = Double(position) / pow(10000.0, exponent)
                return dimension % 2 == 0 ? sin(angle) : cos(angle)
            }
        }
        try validateParameterShapes(config: config)
    }

    private func validateParameterShapes(config: ORIGINConfig) throws {
        let d = config.model_dimension
        let h = config.feed_forward_dimension
        let headDim = d / config.num_heads
        guard embeddings.allSatisfy({ $0.count == d }),
              outputWeights.allSatisfy({ $0.count == d }) else {
            throw ORIGINRuntimeError.invalidCheckpoint("Embeddingまたは出力重みの形状が不正です")
        }
        for block in blocks {
            guard block.attention_query.count == config.num_heads,
                  block.attention_key.count == config.num_heads,
                  block.attention_value.count == config.num_heads,
                  block.attention_query.allSatisfy({ $0.count == d && $0.allSatisfy({ $0.count == headDim }) }),
                  block.attention_key.allSatisfy({ $0.count == d && $0.allSatisfy({ $0.count == headDim }) }),
                  block.attention_value.allSatisfy({ $0.count == d && $0.allSatisfy({ $0.count == headDim }) }),
                  block.attention_output.count == d && block.attention_output.allSatisfy({ $0.count == d }),
                  block.feed_forward_in.count == d && block.feed_forward_in.allSatisfy({ $0.count == h }),
                  block.feed_forward_in_bias.count == h,
                  block.feed_forward_out.count == h && block.feed_forward_out.allSatisfy({ $0.count == d }),
                  block.feed_forward_out_bias.count == d,
                  block.attention_gamma.count == d, block.attention_beta.count == d,
                  block.ffn_gamma.count == d, block.ffn_beta.count == d else {
                throw ORIGINRuntimeError.invalidCheckpoint("Transformer Blockの重み形状が不正です")
            }
        }
    }

    func reply(to message: String, history: [(role: String, content: String)], maxNewTokens: Int = 80) throws -> String {
        let clean = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty else { throw ORIGINRuntimeError.invalidInput }
        let prefixes = ["system": "### システム:\n", "user": "### ユーザー:\n", "assistant": "### ORIGIN:\n"]
        var prompt = ""
        for turn in history {
            guard let prefix = prefixes[turn.role] else { continue }
            prompt += prefix + turn.content
            if turn.role == "assistant" {
                prompt += "<|end_turn|>"
            } else {
                prompt += "\n"
            }
        }
        prompt += prefixes["user"]! + clean + "\n" + prefixes["assistant"]!
        var context = tokenizer.encode(prompt)
        if context.count > contextSize { context = Array(context.suffix(contextSize)) }
        if context.count < contextSize {
            context = Array(repeating: 0, count: contextSize - context.count) + context
        }
        var generated: [Int] = []
        var decodedOutput = ""
        for _ in 0..<max(0, maxNewTokens) {
            let next = try predictNext(context)
            if next == tokenizer.eosID { break }
            generated.append(next)
            context.removeFirst()
            context.append(next)
            decodedOutput = tokenizer.decode(generated)
            let stopMarker = "\n### ユーザー:"
            if decodedOutput.hasSuffix(stopMarker) {
                decodedOutput = String(decodedOutput.dropLast(stopMarker.count))
                break
            }
        }
        let answer = decodedOutput.trimmingCharacters(in: .whitespacesAndNewlines)
        return answer.isEmpty ? "（回答を生成できませんでした）" : answer
    }

    func encodeForTesting(_ text: String) -> [Int] { tokenizer.encode(text) }
    func decodeForTesting(_ ids: [Int]) -> String { tokenizer.decode(ids) }

    private func predictNext(_ tokenIDs: [Int]) throws -> Int {
        guard tokenIDs.count == contextSize else {
            throw ORIGINRuntimeError.invalidCheckpoint("入力Context長が一致しません")
        }
        var sequence = tokenIDs.enumerated().map { position, token -> [Double] in
            guard token >= 0 && token < vocabularySize else { return Array(repeating: 0, count: modelDimension) }
            return (0..<modelDimension).map { embeddings[token][$0] + positions[position][$0] }
        }
        for block in blocks {
            sequence = forwardBlock(sequence, block: block, numHeads: block.attention_query.count)
        }
        guard let features = sequence.last else {
            throw ORIGINRuntimeError.invalidCheckpoint("空のモデル出力です")
        }
        var logits = outputBiases
        for token in 0..<vocabularySize {
            for dimension in 0..<modelDimension {
                logits[token] += outputWeights[token][dimension] * features[dimension]
            }
        }
        guard let best = logits.indices.max(by: { logits[$0] < logits[$1] }) else {
            throw ORIGINRuntimeError.invalidCheckpoint("出力語彙が空です")
        }
        return best
    }

    private func linear(_ input: [[Double]], _ weights: [[Double]], bias: [Double]? = nil) -> [[Double]] {
        input.map { row in
            (0..<weights[0].count).map { column in
                var value = bias?[column] ?? 0
                for index in 0..<weights.count { value += row[index] * weights[index][column] }
                return value
            }
        }
    }

    private func layerNorm(_ input: [[Double]], gamma: [Double], beta: [Double]) -> [[Double]] {
        input.map { row in
            let mean = row.reduce(0, +) / Double(row.count)
            let variance = row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(row.count)
            let inverse = 1.0 / sqrt(variance + 1e-5)
            return row.indices.map { (row[$0] - mean) * inverse * gamma[$0] + beta[$0] }
        }
    }

    private func forwardBlock(_ input: [[Double]], block: ORIGINBlockParameters, numHeads: Int) -> [[Double]] {
        let length = input.count
        let dimension = modelDimension
        let headDimension = dimension / numHeads
        var concatenated = Array(repeating: Array(repeating: 0.0, count: dimension), count: length)
        for head in 0..<numHeads {
            let q = linear(input, block.attention_query[head])
            let k = linear(input, block.attention_key[head])
            let v = linear(input, block.attention_value[head])
            let scale = sqrt(Double(headDimension))
            var headOutput = Array(repeating: Array(repeating: 0.0, count: headDimension), count: length)
            for queryIndex in 0..<length {
                let scores = (0...queryIndex).map { keyIndex in
                    (0..<headDimension).reduce(0.0) { $0 + q[queryIndex][$1] * k[keyIndex][$1] } / scale
                }
                let maxScore = scores.max() ?? 0
                let exps = scores.map { exp($0 - maxScore) }
                let total = exps.reduce(0, +)
                let weights = exps.map { $0 / total }
                for d in 0..<headDimension {
                    for keyIndex in 0...queryIndex {
                        headOutput[queryIndex][d] += weights[keyIndex] * v[keyIndex][d]
                    }
                }
            }
            for position in 0..<length {
                for d in 0..<headDimension {
                    concatenated[position][head * headDimension + d] = headOutput[position][d]
                }
            }
        }
        let attentionOutput = linear(concatenated, block.attention_output)
        let residual1 = zip(input, attentionOutput).map { left, right in zip(left, right).map { $0 + $1 } }
        let normalized1 = layerNorm(residual1, gamma: block.attention_gamma, beta: block.attention_beta)
        let hiddenPre = linear(normalized1, block.feed_forward_in, bias: block.feed_forward_in_bias)
        let hidden = hiddenPre.map { $0.map { max(0, $0) } }
        let ffnOutput = linear(hidden, block.feed_forward_out, bias: block.feed_forward_out_bias)
        let residual2 = zip(normalized1, ffnOutput).map { left, right in zip(left, right).map { $0 + $1 } }
        return layerNorm(residual2, gamma: block.ffn_gamma, beta: block.ffn_beta)
    }
}
