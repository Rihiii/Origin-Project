import Accelerate
import Foundation

/// On-device ORIGIN inference (cached-v1 Transformer, Swift + Accelerate).
/// Mirrors the packed generation condition used in training/evaluation/API:
/// the prompt is left-padded with token 0 to 320 tokens and up to 64 tokens
/// are generated at positions 320...383 with a per-layer KV cache.
final class ORIGINOnDeviceRuntime {
    struct Message {
        let role: String
        let content: String
    }

    private struct Header: Decodable {
        struct Config: Decodable {
            let vocabulary_size: Int
            let context_size: Int
            let model_dimension: Int
            let num_heads: Int
            let num_layers: Int
            let feed_forward_dimension: Int
        }
        struct Tokenizer: Decodable {
            let pieces: [String?]
            let merges: [[Int]]
            let special_tokens: [String]
        }
        struct TensorInfo: Decodable {
            let name: String
            let shape: [Int]
        }
        let format: String
        let cycle: Int
        let checkpoint_sha256: String
        let config: Config
        let tokenizer: Tokenizer
        let tensors: [TensorInfo]
    }

    let cycle: Int
    private let config: Header.Config
    private let weights: [String: [Float]]
    private let pieces: [[UInt8]?]          // byte piece per token id (nil = special/unknown)
    private let merges: [(Int, Int)]
    private let specialTokens: [String]
    private let eosID: Int
    private let promptTokens = 320
    private let maxGenerated = 64

    private var dim: Int { config.model_dimension }
    private var heads: Int { config.num_heads }
    private var headDim: Int { config.model_dimension / config.num_heads }

    init(data: Data) throws {
        func fail(_ message: String) -> NSError {
            NSError(domain: "ORIGINOnDevice", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: message])
        }
        guard data.count > 12,
              String(bytes: data[0..<8], encoding: .ascii) == "ORIGINOD" else {
            throw fail("端末内モデルの形式が正しくありません。")
        }
        let headerLength = data.withUnsafeBytes {
            Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self)))
        }
        guard 12 + headerLength <= data.count else { throw fail("端末内モデルが壊れています。") }
        let header = try JSONDecoder().decode(
            Header.self, from: data.subdata(in: 12..<(12 + headerLength)))
        guard header.format == "origin-ondevice-v1" else {
            throw fail("未対応の端末内モデル形式です。")
        }
        cycle = header.cycle
        config = header.config
        var offset = 12 + headerLength
        var loaded: [String: [Float]] = [:]
        for tensor in header.tensors {
            let count = tensor.shape.reduce(1, *)
            let byteCount = count * MemoryLayout<Float>.size
            guard offset + byteCount <= data.count else {
                throw fail("端末内モデルが壊れています（\(tensor.name)）。")
            }
            var values = [Float](repeating: 0, count: count)
            _ = values.withUnsafeMutableBytes { dst in
                data.copyBytes(to: dst, from: offset..<(offset + byteCount))
            }
            loaded[tensor.name] = values
            offset += byteCount
        }
        weights = loaded
        var bytePieces: [[UInt8]?] = header.tokenizer.pieces.map { piece in
            guard let piece else { return nil }
            var bytes: [UInt8] = []
            var index = piece.startIndex
            while index < piece.endIndex {
                let next = piece.index(index, offsetBy: 2)
                bytes.append(UInt8(piece[index..<next], radix: 16) ?? 0)
                index = next
            }
            return bytes
        }
        bytePieces.append(contentsOf: header.tokenizer.special_tokens.map { _ in nil })
        pieces = bytePieces
        merges = header.tokenizer.merges.map { ($0[0], $0[1]) }
        specialTokens = header.tokenizer.special_tokens
        eosID = header.tokenizer.pieces.count
            + (header.tokenizer.special_tokens.firstIndex(of: "<|end_turn|>") ?? 0)
    }

    static func loadBundled() throws -> ORIGINOnDeviceRuntime {
        guard let url = Bundle.main.url(forResource: "origin-ondevice-cycle154",
                                        withExtension: "bin") else {
            throw NSError(domain: "ORIGINOnDevice", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "端末内モデルがアプリに含まれていません。"])
        }
        return try ORIGINOnDeviceRuntime(data: Data(contentsOf: url, options: .mappedIfSafe))
    }

    // MARK: - Tokenizer (byte BPE, same rules as ByteBPETokenizer)

    func encode(_ text: String) -> [Int] {
        var result: [Int] = []
        var rest = Substring(text)
        while !rest.isEmpty {
            if let special = specialTokens.first(where: { rest.hasPrefix($0) }) {
                result.append(pieces.count - specialTokens.count
                              + (specialTokens.firstIndex(of: special) ?? 0))
                rest = rest.dropFirst(special.count)
                continue
            }
            // Consume up to the next special token occurrence.
            var chunk = rest
            for special in specialTokens {
                if let range = rest.range(of: special), range.lowerBound > rest.startIndex {
                    chunk = rest[..<range.lowerBound]
                    break
                }
            }
            result.append(contentsOf: encodeBytes(String(chunk)))
            rest = rest.dropFirst(chunk.count)
        }
        return result
    }

    private func encodeBytes(_ text: String) -> [Int] {
        var ids = Array(text.utf8).map { Int($0) + 1 }
        for (index, merge) in merges.enumerated() {
            if ids.count < 2 { break }
            var merged: [Int] = []
            merged.reserveCapacity(ids.count)
            var i = 0
            while i < ids.count {
                if i + 1 < ids.count, ids[i] == merge.0, ids[i + 1] == merge.1 {
                    merged.append(257 + index)
                    i += 2
                } else {
                    merged.append(ids[i])
                    i += 1
                }
            }
            ids = merged
        }
        return ids
    }

    // MARK: - Forward (single token, KV cache)

    private final class Cache {
        var keys: [[[Float]]]    // [layer][position][dim]
        var values: [[[Float]]]
        init(layers: Int) {
            keys = Array(repeating: [], count: layers)
            values = Array(repeating: [], count: layers)
        }
    }

    private func matvec(_ weight: [Float], rows: Int, cols: Int,
                        _ x: [Float], bias: [Float]?) -> [Float] {
        var y = bias ?? [Float](repeating: 0, count: rows)
        weight.withUnsafeBufferPointer { w in
            x.withUnsafeBufferPointer { xv in
                y.withUnsafeMutableBufferPointer { yv in
                    cblas_sgemv(CblasRowMajor, CblasNoTrans,
                                Int32(rows), Int32(cols), 1.0,
                                w.baseAddress, Int32(cols),
                                xv.baseAddress, 1, 1.0, yv.baseAddress, 1)
                }
            }
        }
        return y
    }

    private func layerNorm(_ x: [Float], weight: [Float], bias: [Float]) -> [Float] {
        let n = Float(x.count)
        let mean = x.reduce(0, +) / n
        let variance = x.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / n
        let inv = 1.0 / sqrt(variance + 1e-5)
        return (0..<x.count).map { (x[$0] - mean) * inv * weight[$0] + bias[$0] }
    }

    private func forward(token: Int, position: Int, cache: Cache) -> [Float] {
        let d = dim
        let tokenEmb = weights["token_embedding.weight"]!
        let posEmb = weights["position_embedding.weight"]!
        var hidden = (0..<d).map { tokenEmb[token * d + $0] + posEmb[position * d + $0] }

        for layer in 0..<config.num_layers {
            let base = "blocks.\(layer)"
            let normed = layerNorm(hidden, weight: weights["\(base).norm1.weight"]!,
                                   bias: weights["\(base).norm1.bias"]!)
            let qkv = matvec(weights["\(base).attention.qkv.weight"]!, rows: 3 * d, cols: d,
                             normed, bias: weights["\(base).attention.qkv.bias"]!)
            // qkv layout: view(3, heads, headDim) -> q = [0..<d], k = [d..<2d], v = [2d..<3d]
            let query = Array(qkv[0..<d])
            cache.keys[layer].append(Array(qkv[d..<(2 * d)]))
            cache.values[layer].append(Array(qkv[(2 * d)..<(3 * d)]))
            var attended = [Float](repeating: 0, count: d)
            let scale = 1.0 / sqrt(Float(headDim))
            let positions = cache.keys[layer].count
            for head in 0..<heads {
                let start = head * headDim
                var scores = [Float](repeating: 0, count: positions)
                for pos in 0..<positions {
                    var dot: Float = 0
                    let key = cache.keys[layer][pos]
                    for i in 0..<headDim { dot += query[start + i] * key[start + i] }
                    scores[pos] = dot * scale
                }
                let maxScore = scores.max() ?? 0
                var sum: Float = 0
                for pos in 0..<positions {
                    scores[pos] = exp(scores[pos] - maxScore)
                    sum += scores[pos]
                }
                for pos in 0..<positions {
                    let weight = scores[pos] / sum
                    let value = cache.values[layer][pos]
                    for i in 0..<headDim {
                        attended[start + i] += weight * value[start + i]
                    }
                }
            }
            let projected = matvec(weights["\(base).attention.output.weight"]!,
                                   rows: d, cols: d, attended,
                                   bias: weights["\(base).attention.output.bias"]!)
            for i in 0..<d { hidden[i] += projected[i] }

            let normed2 = layerNorm(hidden, weight: weights["\(base).norm2.weight"]!,
                                    bias: weights["\(base).norm2.bias"]!)
            let ff = config.feed_forward_dimension
            var mid = matvec(weights["\(base).feed_forward.0.weight"]!, rows: ff, cols: d,
                             normed2, bias: weights["\(base).feed_forward.0.bias"]!)
            for i in 0..<ff {  // exact GELU
                mid[i] = 0.5 * mid[i] * (1 + erf(mid[i] / Float(2).squareRoot()))
            }
            let ffOut = matvec(weights["\(base).feed_forward.3.weight"]!, rows: d, cols: ff,
                               mid, bias: weights["\(base).feed_forward.3.bias"]!)
            for i in 0..<d { hidden[i] += ffOut[i] }
        }
        let final = layerNorm(hidden, weight: weights["final_norm.weight"]!,
                              bias: weights["final_norm.bias"]!)
        return matvec(weights["output.weight"]!, rows: config.vocabulary_size, cols: d,
                      final, bias: weights["output.bias"]!)
    }

    // MARK: - UTF-8 validity

    /// Returns the incomplete trailing byte suffix if `bytes` is a valid UTF-8
    /// prefix, or nil if it can never become valid UTF-8.
    private func utf8PendingSuffix(_ bytes: [UInt8]) -> [UInt8]? {
        var i = 0
        while i < bytes.count {
            let lead = bytes[i]
            let length: Int
            let minValue: UInt32
            var value: UInt32
            switch lead {
            case 0x00...0x7F: length = 1; value = UInt32(lead); minValue = 0
            case 0xC2...0xDF: length = 2; value = UInt32(lead & 0x1F); minValue = 0x80
            case 0xE0...0xEF: length = 3; value = UInt32(lead & 0x0F); minValue = 0x800
            case 0xF0...0xF4: length = 4; value = UInt32(lead & 0x07); minValue = 0x10000
            default: return nil
            }
            if i + length > bytes.count {
                // Incomplete sequence: remaining bytes must be continuations.
                for j in (i + 1)..<bytes.count where bytes[j] & 0xC0 != 0x80 { return nil }
                return Array(bytes[i...])
            }
            for j in 1..<length {
                let cont = bytes[i + j]
                guard cont & 0xC0 == 0x80 else { return nil }
                value = (value << 6) | UInt32(cont & 0x3F)
            }
            guard value >= minValue, value <= 0x10FFFF,
                  !(0xD800...0xDFFF).contains(value) else { return nil }
            i += length
        }
        return []
    }

    // MARK: - Generation

    private func promptIDs(messages: [Message]) -> [Int] {
        var history = messages
        func compose() -> String {
            var text = ""
            for message in history {
                let prefix: String
                switch message.role {
                case "user": prefix = "### ユーザー:\n"
                case "assistant": prefix = "### ORIGIN:\n"
                default: continue
                }
                text += prefix + message.content.trimmingCharacters(
                    in: .whitespacesAndNewlines) + "\n"
            }
            return text + "### ORIGIN:\n"
        }
        var ids = encode(compose())
        while ids.count > promptTokens, history.count >= 3 {
            history.removeFirst(2)
            ids = encode(compose())
        }
        if ids.count > promptTokens { ids = Array(ids.suffix(promptTokens)) }
        return Array(repeating: 0, count: promptTokens - ids.count) + ids
    }

    /// Greedy token IDs for verification against the Python reference.
    func greedyTokenIDs(messages: [Message], maxTokens: Int) -> [Int] {
        generateTokenIDs(messages: messages, maxTokens: maxTokens,
                         temperature: 0, topK: 20, onText: nil).ids
    }

    func generate(messages: [Message], maxTokens: Int = 64,
                  temperature: Double = 0.2,
                  onDelta: @escaping (String) -> Void) -> String {
        generateTokenIDs(messages: messages, maxTokens: min(maxTokens, maxGenerated),
                         temperature: temperature, topK: 20, onText: onDelta).text
    }

    private func generateTokenIDs(messages: [Message], maxTokens: Int,
                                  temperature: Double, topK: Int,
                                  onText: ((String) -> Void)?)
        -> (ids: [Int], text: String) {
        let context = promptIDs(messages: messages)
        let cache = Cache(layers: config.num_layers)
        var logits: [Float] = []
        for (position, token) in context.enumerated() {
            logits = forward(token: token, position: position, cache: cache)
        }
        var generated: [Int] = []
        var pending: [UInt8] = []
        var text = ""
        var repeatRun = 0
        var lastToken = -1

        for step in 0..<maxTokens {
            var scored = logits
            if temperature > 0 {
                for i in scored.indices { scored[i] /= Float(temperature) }
            }
            // UTF-8 validity mask (same rule as the API/evaluation generator).
            for id in scored.indices {
                if id == eosID {
                    if !pending.isEmpty { scored[id] = -Float.infinity }
                    continue
                }
                guard let piece = pieces[id] else {
                    scored[id] = -Float.infinity
                    continue
                }
                guard let suffix = utf8PendingSuffix(pending + piece) else {
                    scored[id] = -Float.infinity
                    continue
                }
                if step == maxTokens - 1, !suffix.isEmpty {
                    scored[id] = -Float.infinity
                }
            }
            let ranked = scored.indices.sorted { scored[$0] > scored[$1] }
            let candidates = Array(ranked.prefix(topK)).filter { scored[$0].isFinite }
            guard let first = candidates.first else { break }
            let next: Int
            if temperature == 0 || candidates.count == 1 {
                next = first
            } else {
                let maxScore = scored[first]
                var weights: [Double] = []
                var total = 0.0
                for id in candidates {
                    let w = exp(Double(scored[id] - maxScore))
                    weights.append(w)
                    total += w
                }
                var draw = Double.random(in: 0..<total)
                var chosen = first
                for (index, id) in candidates.enumerated() {
                    draw -= weights[index]
                    if draw <= 0 { chosen = id; break }
                }
                next = chosen
            }
            if next == eosID { break }
            generated.append(next)
            repeatRun = next == lastToken ? repeatRun + 1 : 1
            lastToken = next
            if let piece = pieces[next] {
                let combined = pending + piece
                if let suffix = utf8PendingSuffix(combined) {
                    let complete = Array(combined.dropLast(suffix.count))
                    pending = suffix
                    if !complete.isEmpty,
                       let decoded = String(bytes: complete, encoding: .utf8) {
                        text += decoded
                        if let marker = ["### ユーザー:", "### ORIGIN:", "### システム:"]
                            .compactMap({ text.range(of: $0) }).min(by: {
                                $0.lowerBound < $1.lowerBound }) {
                            text = String(text[..<marker.lowerBound])
                            return (generated, text.trimmingCharacters(
                                in: .whitespacesAndNewlines))
                        }
                        onText?(decoded)
                    }
                }
            }
            if repeatRun >= 10 { break }  // collapse early-stop
            if step + 1 < maxTokens {
                logits = forward(token: next,
                                 position: promptTokens + step, cache: cache)
            }
        }
        return (generated, text.trimmingCharacters(in: .whitespacesAndNewlines))
    }
}
