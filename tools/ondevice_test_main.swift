import Foundation

// CI verification: greedy token IDs from the Swift runtime must match the
// NumPy reference (tools/verify_ondevice.py) for the bundled model.
// Usage: ondevice_test <model.bin> <expected.json>
@main
struct OnDeviceTest {
    static func main() {
        let args = CommandLine.arguments
        guard args.count == 3 else {
            FileHandle.standardError.write(Data("usage: ondevice_test <model.bin> <expected.json>\n".utf8))
            exit(2)
        }
        do {
            let runtime = try ORIGINOnDeviceRuntime(
                data: Data(contentsOf: URL(fileURLWithPath: args[1])))
            let expectedData = try Data(contentsOf: URL(fileURLWithPath: args[2]))
            let root = try JSONSerialization.jsonObject(with: expectedData) as? [String: Any]
            guard let results = root?["results"] as? [[String: Any]] else {
                FileHandle.standardError.write(Data("invalid expected json\n".utf8))
                exit(2)
            }
            var failed = false
            for result in results {
                guard let prompt = result["prompt"] as? String,
                      let expected = result["token_ids"] as? [Int] else { continue }
                let started = Date()
                let ids = runtime.greedyTokenIDs(
                    messages: [.init(role: "user", content: prompt)], maxTokens: 32)
                let elapsed = Date().timeIntervalSince(started)
                let match = ids == expected
                print("\(match ? "MATCH" : "MISMATCH") prompt=\(prompt) "
                      + "tokens=\(ids.count) seconds=\(String(format: "%.3f", elapsed))")
                if !match {
                    print("  expected: \(expected)")
                    print("  actual:   \(ids)")
                    failed = true
                }
            }
            exit(failed ? 1 : 0)
        } catch {
            FileHandle.standardError.write(Data("error: \(error)\n".utf8))
            exit(1)
        }
    }
}
