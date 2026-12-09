import SwiftUI
import UniformTypeIdentifiers

@main
struct ORIGINApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
                .preferredColorScheme(.dark)
        }
    }
}

struct ChatMessage: Identifiable {
    enum Role { case user, assistant, system }
    let id = UUID()
    let role: Role
    let text: String
}

struct CheckpointSummary {
    let version: Int
    let vocabularySize: Int
    let contextSize: Int
    let modelDimension: Int
    let layers: Int
    let tokenizerType: String

    static func read(from data: Data) throws -> CheckpointSummary {
        let root = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        guard let root, root["format"] as? String == "origin-transformer-checkpoint",
              let config = root["config"] as? [String: Any],
              let tokenizer = root["tokenizer"] as? [String: Any] else {
            throw NSError(domain: "ORIGIN", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "ORIGINのチェックポイント形式ではありません。"
            ])
        }
        return CheckpointSummary(
            version: root["version"] as? Int ?? 0,
            vocabularySize: config["vocabulary_size"] as? Int ?? 0,
            contextSize: config["context_size"] as? Int ?? 0,
            modelDimension: config["model_dimension"] as? Int ?? 0,
            layers: config["num_layers"] as? Int ?? 1,
            tokenizerType: tokenizer["type"] as? String ?? "unknown"
        )
    }
}

@MainActor
final class ChatViewModel: ObservableObject {
    @Published var messages: [ChatMessage] = [
        ChatMessage(role: .system, text: "ORIGIN iOS版へようこそ。チェックポイントを読み込むとモデル情報を確認できます。")
    ]
    @Published var draft = ""
    @Published var checkpoint: CheckpointSummary?
    @Published var checkpointName: String?
    @Published var showImporter = false
    @Published var alertText: String?
    @Published var isImporting = false
    private var runtime: ORIGINRuntime?
    @Published var isGenerating = false

    var runtimeReady: Bool { runtime != nil }

    func importCheckpoint(_ result: Result<[URL], Error>) {
        do {
            let url = try result.get().first
            guard let url else { return }
            let access = url.startAccessingSecurityScopedResource()
            defer { if access { url.stopAccessingSecurityScopedResource() } }
            let data = try Data(contentsOf: url)
            let loadedRuntime = try ORIGINRuntime(data: data)
            runtime = loadedRuntime
            checkpoint = CheckpointSummary(
                version: 5,
                vocabularySize: loadedRuntime.vocabularySize,
                contextSize: loadedRuntime.contextSize,
                modelDimension: loadedRuntime.modelDimension,
                layers: loadedRuntime.layerCount,
                tokenizerType: loadedRuntime.tokenizerType
            )
            checkpointName = url.lastPathComponent
            messages.append(ChatMessage(role: .system, text: "ORIGINモデルを読み込みました。語彙数: \(loadedRuntime.vocabularySize)、Context: \(loadedRuntime.contextSize)、Layers: \(loadedRuntime.layerCount)。この端末内で推論します。"))
        } catch {
            alertText = error.localizedDescription
        }
    }

    func send() {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !isGenerating else { return }
        guard let runtime else {
            alertText = "先にORIGINのByte BPEチェックポイントを読み込んでください。"
            return
        }
        let previousHistory: [(role: String, content: String)] = messages.compactMap { item in
            switch item.role {
            case .user: return ("user", item.text)
            case .assistant: return ("assistant", item.text)
            case .system: return nil
            }
        }
        messages.append(ChatMessage(role: .user, text: text))
        draft = ""
        isGenerating = true
        DispatchQueue.global(qos: .userInitiated).async {
            let answer: String
            do {
                answer = try runtime.reply(to: text, history: previousHistory, maxNewTokens: 96)
            } catch {
                DispatchQueue.main.async {
                    self.isGenerating = false
                    self.alertText = error.localizedDescription
                }
                return
            }
            DispatchQueue.main.async {
                self.messages.append(ChatMessage(role: .assistant, text: answer))
                self.isGenerating = false
            }
        }
    }
}

struct ContentView: View {
    @StateObject private var viewModel = ChatViewModel()
    @FocusState private var inputFocused: Bool

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider().overlay(Color.white.opacity(0.12))
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 16) {
                        ForEach(viewModel.messages) { message in
                            messageBubble(message)
                                .id(message.id)
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 20)
                }
                .onChange(of: viewModel.messages.count) { _, _ in
                    if let last = viewModel.messages.last { proxy.scrollTo(last.id, anchor: .bottom) }
                }
            }
            inputBar
        }
        .background(Color(red: 0.035, green: 0.04, blue: 0.055).ignoresSafeArea())
        .fileImporter(isPresented: $viewModel.showImporter, allowedContentTypes: [.json], allowsMultipleSelection: false) {
            viewModel.importCheckpoint($0)
        }
        .alert("ORIGIN", isPresented: Binding(
            get: { viewModel.alertText != nil },
            set: { if !$0 { viewModel.alertText = nil } }
        )) {
            Button("OK", role: .cancel) { viewModel.alertText = nil }
        } message: {
            Text(viewModel.alertText ?? "")
        }
    }

    private var header: some View {
        HStack(spacing: 12) {
            Image(systemName: "sparkles")
                .font(.title2.weight(.semibold))
                .foregroundStyle(.green)
                .frame(width: 40, height: 40)
                .background(.white.opacity(0.07), in: RoundedRectangle(cornerRadius: 13))
            VStack(alignment: .leading, spacing: 3) {
                Text("ORIGIN").font(.headline)
                Text(viewModel.checkpointName ?? "モデル未読み込み")
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer()
            Button { viewModel.showImporter = true } label: {
                Image(systemName: "folder")
                    .font(.title3)
                    .foregroundStyle(.white)
                    .frame(width: 42, height: 42)
                    .background(.white.opacity(0.09), in: Circle())
            }
            .accessibilityLabel("チェックポイントを読み込む")
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
    }

    private func messageBubble(_ message: ChatMessage) -> some View {
        HStack {
            if message.role == .user { Spacer(minLength: 40) }
            Text(message.text)
                .font(.body)
                .foregroundStyle(message.role == .user ? Color.white : Color.white.opacity(0.9))
                .padding(13)
                .background {
                    RoundedRectangle(cornerRadius: 18)
                        .fill(message.role == .user ? Color.green.opacity(0.22) : Color.white.opacity(0.07))
                }
            if message.role != .user { Spacer(minLength: 24) }
        }
    }

    private var inputBar: some View {
        HStack(alignment: .bottom, spacing: 10) {
            TextField("ORIGINにメッセージを送る", text: $viewModel.draft, axis: .vertical)
                .lineLimit(1...5)
                .focused($inputFocused)
                .padding(.horizontal, 15)
                .padding(.vertical, 11)
                .background(.white.opacity(0.09), in: RoundedRectangle(cornerRadius: 22))
            Button {
                viewModel.send()
                inputFocused = false
            } label: {
                Image(systemName: "arrow.up")
                    .font(.system(size: 17, weight: .bold))
                    .foregroundStyle(.black)
                    .frame(width: 42, height: 42)
                    .background(Color.green, in: Circle())
            }
            .disabled(viewModel.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || viewModel.isGenerating)
            .opacity(viewModel.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || viewModel.isGenerating ? 0.45 : 1)
        }
        .padding(.horizontal, 14)
        .padding(.top, 10)
        .padding(.bottom, 8)
        .background(.ultraThinMaterial)
    }
}
