import SwiftUI
import UniformTypeIdentifiers
import UIKit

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
    var text: String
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

struct ORIGINModelOption: Identifiable {
    let id: String
    let label: String
    let detail: String
    static let curated: [ORIGINModelOption] = [
        .init(id: "origin-cycle122", label: "第122サイクル（おすすめ）", detail: "最良・自己認識＋能力説明・スコア74.10"),
        .init(id: "origin-cycle63", label: "第63サイクル", detail: "安定・崩壊率0.0。自己認識はまだ"),
        .init(id: "origin-cycle82", label: "第82サイクル", detail: "安定・崩壊率0.0"),
        .init(id: "origin-cycle99", label: "第99サイクル", detail: "自己認識あり・崩壊率0.1"),
        .init(id: "origin-cycle114", label: "第114サイクル", detail: "自己認識＋挨拶あり・崩壊率0.2"),
    ]
}

@MainActor
final class ChatViewModel: ObservableObject {
    @Published var messages: [ChatMessage] = [
        ChatMessage(role: .system, text: "ORIGIN APIに接続して会話を始めましょう。ショートカットで発行したAPIキーを設定から貼り付けてください。")
    ]
    @Published var draft = ""
    @Published var checkpoint: CheckpointSummary?
    @Published var checkpointName: String?
    @Published var showImporter = false
    @Published var showSettings = false
    @Published var alertText: String?
    @Published var isGenerating = false
    @Published var isTestingConnection = false
    @Published var connectionMessage = ""
    static let renderAPIURL = "https://origin-api-aghy.onrender.com"
    @Published var serverURL: String = {
        let saved = UserDefaults.standard.string(forKey: "origin.api.baseURL")
        let oldSupabaseFunctionURL = "https://wxwcirlohijvzsxyrwpt.supabase.co/functions/v1/origin-api"
        if saved == oldSupabaseFunctionURL { return ChatViewModel.renderAPIURL }
        return saved ?? ChatViewModel.renderAPIURL
    }()
    @Published var apiKey = ORIGINAPIKeychain.load() ?? ""
    @Published var selectedModelID: String = {
        let saved = UserDefaults.standard.string(forKey: "origin.selectedModelID.v2")
        return ORIGINModelOption.curated.contains { $0.id == saved } ? saved! : "origin-cycle122"
    }() {
        didSet { UserDefaults.standard.set(selectedModelID, forKey: "origin.selectedModelID.v2") }
    }
    @Published var inferenceMode: String = {
        UserDefaults.standard.string(forKey: "origin.inferenceMode") ?? "api"
    }() {
        didSet { UserDefaults.standard.set(inferenceMode, forKey: "origin.inferenceMode") }
    }
    var useOnDevice: Bool { inferenceMode == "ondevice" }
    var selectedModelLabel: String {
        if useOnDevice { return "第154サイクル（端末内）" }
        return ORIGINModelOption.curated.first { $0.id == selectedModelID }?.label ?? selectedModelID
    }

    private let apiClient = ORIGINAPIClient()
    private let conversationID = UUID().uuidString
    private var runtime: ORIGINRuntime?
    private var onDeviceRuntime: ORIGINOnDeviceRuntime?

    var apiConfigured: Bool {
        !serverURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var serverLabel: String {
        if useOnDevice { return "端末内推論（第154サイクル）" }
        guard let url = URL(string: serverURL), let host = url.host else {
            return "API未設定"
        }
        return host
    }

    func saveAPISettings() {
        let normalizedURL = serverURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalizedURL.isEmpty, URL(string: normalizedURL)?.host != nil else {
            alertText = "有効なAPIサーバーURLを入力してください。"
            return
        }
        do {
            if apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                ORIGINAPIKeychain.delete()
                apiKey = ""
            } else {
                try ORIGINAPIKeychain.save(apiKey.trimmingCharacters(in: .whitespacesAndNewlines))
            }
            serverURL = normalizedURL
            UserDefaults.standard.set(normalizedURL, forKey: "origin.api.baseURL")
            showSettings = false
            if !messages.contains(where: { $0.role == .system && $0.text.contains("Supabase接続先とAPIキー") }) {
                messages.append(ChatMessage(role: .system, text: "Supabase接続先とAPIキーを保存しました。APIキー認証後、利用可能なORIGIN推論ランタイムへ接続します。"))
            }
        } catch {
            alertText = "APIキーをKeychainへ保存できませんでした: \(error.localizedDescription)"
        }
    }

    private func onDeviceEngine() throws -> ORIGINOnDeviceRuntime {
        if let onDeviceRuntime { return onDeviceRuntime }
        let loaded = try ORIGINOnDeviceRuntime.loadBundled()
        onDeviceRuntime = loaded
        return loaded
    }

    func testAPIConnection() {
        guard apiConfigured else {
            connectionMessage = "サーバーURLとAPIキーを入力してください。"
            return
        }
        isTestingConnection = true
        connectionMessage = "接続を確認しています…"
        let url = serverURL
        let key = apiKey
        Task {
            do {
                connectionMessage = try await apiClient.testConnection(baseURL: url, apiKey: key)
            } catch {
                connectionMessage = error.localizedDescription
            }
            isTestingConnection = false
        }
    }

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
            messages.append(ChatMessage(role: .system, text: "ローカルチェックポイントを検証しました。通常のチャット応答は設定済みのORIGIN APIサーバーで生成します。"))
        } catch {
            alertText = error.localizedDescription
        }
    }

    func send() {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !isGenerating else { return }
        guard useOnDevice || apiConfigured else {
            showSettings = true
            alertText = "ショートカットで発行したORIGIN APIキーを設定してください。"
            return
        }

        var requestMessages: [ORIGINAPIMessage] = messages.compactMap { item in
            switch item.role {
            case .user: return ORIGINAPIMessage(role: "user", content: item.text)
            case .assistant: return ORIGINAPIMessage(role: "assistant", content: item.text)
            case .system: return nil
            }
        }
        requestMessages.append(ORIGINAPIMessage(role: "user", content: text))
        messages.append(ChatMessage(role: .user, text: text))
        let assistantPlaceholder = ChatMessage(role: .assistant, text: "")
        messages.append(assistantPlaceholder)
        draft = ""
        isGenerating = true

        let configuredURL = serverURL
        let configuredKey = apiKey
        let configuredModel = selectedModelID
        let assistantID = assistantPlaceholder.id
        if useOnDevice {
            let history = requestMessages.map {
                ORIGINOnDeviceRuntime.Message(role: $0.role, content: $0.content)
            }
            Task.detached(priority: .userInitiated) { [weak self] in
                guard let self else { return }
                do {
                    let engine = try await self.onDeviceEngine()
                    let answer = engine.generate(messages: history) { delta in
                        Task { @MainActor in
                            if let index = self.messages.firstIndex(where: { $0.id == assistantID }) {
                                self.messages[index].text += delta
                            }
                        }
                    }
                    await MainActor.run {
                        if let index = self.messages.firstIndex(where: { $0.id == assistantID }) {
                            self.messages[index].text = answer.isEmpty ? "…" : answer
                        }
                        self.isGenerating = false
                    }
                } catch {
                    await MainActor.run {
                        if let index = self.messages.firstIndex(where: { $0.id == assistantID }),
                           self.messages[index].text.isEmpty {
                            self.messages.remove(at: index)
                        }
                        self.alertText = error.localizedDescription
                        self.isGenerating = false
                    }
                }
            }
            return
        }
        Task {
            do {
                let answer = try await apiClient.sendStreaming(
                    model: configuredModel,
                    baseURL: configuredURL,
                    apiKey: configuredKey,
                    messages: requestMessages,
                    conversationID: conversationID,
                    maxTokens: 96,
                    temperature: 0.2
                ) { delta in
                    if let index = self.messages.firstIndex(where: { $0.id == assistantID }) {
                        self.messages[index].text += delta
                    }
                }
                if let index = self.messages.firstIndex(where: { $0.id == assistantID }) {
                    self.messages[index].text = answer
                }
            } catch {
                if let index = self.messages.firstIndex(where: { $0.id == assistantID }),
                   self.messages[index].text.isEmpty {
                    self.messages.remove(at: index)
                }
                alertText = error.localizedDescription
            }
            isGenerating = false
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
                        if viewModel.isGenerating {
                            HStack(spacing: 8) {
                                ProgressView().tint(.green)
                                Text("ORIGINが考えています…")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .id("origin-generating")
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.top, 20)
                    .padding(.bottom, 124)
                }
                .onChange(of: viewModel.messages.count) { _, _ in
                    if let last = viewModel.messages.last { proxy.scrollTo(last.id, anchor: .bottom) }
                }
                .onChange(of: viewModel.messages.last?.text ?? "") { _, _ in
                    if let last = viewModel.messages.last { proxy.scrollTo(last.id, anchor: .bottom) }
                }
            }
        }
        .overlay(alignment: .bottom) {
            inputBar
                .padding(.horizontal, 14)
                .padding(.bottom, 8)
                .zIndex(10)
        }
        .background(Color(red: 0.035, green: 0.04, blue: 0.055).ignoresSafeArea())
        .fileImporter(isPresented: $viewModel.showImporter, allowedContentTypes: [.json], allowsMultipleSelection: false) {
            viewModel.importCheckpoint($0)
        }
        .sheet(isPresented: $viewModel.showSettings) {
            APISettingsView(viewModel: viewModel)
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
                HStack(spacing: 5) {
                    Circle().fill(viewModel.useOnDevice || viewModel.apiConfigured ? Color.green : Color.orange).frame(width: 6, height: 6)
                    Text(viewModel.serverLabel).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            }
            Spacer()
            Menu {
                Picker("モデル", selection: $viewModel.selectedModelID) {
                    ForEach(ORIGINModelOption.curated) { option in
                        Text(option.label).tag(option.id)
                    }
                }
            } label: {
                Text(viewModel.selectedModelLabel.replacingOccurrences(of: "（おすすめ）", with: ""))
                    .font(.caption.weight(.semibold)).foregroundStyle(.white)
                    .padding(.horizontal, 10).frame(height: 38)
                    .background(.white.opacity(0.09), in: Capsule())
            }
            .accessibilityLabel("モデル選択")
            Button { viewModel.showImporter = true } label: {
                Image(systemName: "doc.badge.gearshape")
                    .font(.title3).foregroundStyle(.white)
                    .frame(width: 38, height: 38)
                    .background(.white.opacity(0.07), in: Circle())
            }
            .accessibilityLabel("ローカルチェックポイントを検証")
            Button { viewModel.showSettings = true } label: {
                Image(systemName: "slider.horizontal.3")
                    .font(.title3).foregroundStyle(.white)
                    .frame(width: 38, height: 38)
                    .background(.white.opacity(0.09), in: Circle())
            }
            .accessibilityLabel("API接続設定")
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

    @State private var composerExpanded = false

    private var inputBar: some View {
        HStack(alignment: .bottom, spacing: 10) {
            Button {
                viewModel.showImporter = true
            } label: {
                Image(systemName: "plus")
                    .font(.system(size: 18, weight: .medium))
                    .foregroundStyle(.primary)
                    .frame(width: 38, height: 42)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("ファイルを追加")

            TextField("ORIGINにメッセージを送る", text: $viewModel.draft, axis: .vertical)
                .lineLimit(1...6)
                .focused($inputFocused)
                .font(.body)
                .padding(.vertical, composerExpanded ? 13 : 10)
                .frame(minHeight: 42)

            Button {
                viewModel.send()
                inputFocused = false
                withAnimation(.spring(response: 0.32, dampingFraction: 0.82)) {
                    composerExpanded = false
                }
            } label: {
                Image(systemName: "arrow.up")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(.black)
                    .frame(width: 36, height: 36)
                    .background(Color.green, in: Circle())
            }
            .disabled(viewModel.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || viewModel.isGenerating)
            .opacity(viewModel.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || viewModel.isGenerating ? 0.42 : 1)
            .padding(.bottom, 3)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, composerExpanded ? 9 : 6)
        .liquidGlassBar(cornerRadius: composerExpanded ? 27 : 25, highlighted: inputFocused)
        .scaleEffect(inputFocused ? 1.03 : 1, anchor: .bottom)
        .animation(.spring(response: 0.32, dampingFraction: 0.82), value: inputFocused)
        .animation(.spring(response: 0.32, dampingFraction: 0.82), value: composerExpanded)
        .simultaneousGesture(
            LongPressGesture(minimumDuration: 0.16)
                .onEnded { _ in
                    composerExpanded = true
                    inputFocused = true
                }
        )
        .onTapGesture {
            composerExpanded = true
            inputFocused = true
        }
        .onChange(of: inputFocused) { _, focused in
            withAnimation(.spring(response: 0.32, dampingFraction: 0.82)) {
                composerExpanded = focused
            }
        }
        .accessibilityElement(children: .contain)
    }
}

struct APISettingsView: View {
    @ObservedObject var viewModel: ChatViewModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("推論方法") {
                    Picker("推論方法", selection: $viewModel.inferenceMode) {
                        Text("API（Render）").tag("api")
                        Text("端末内（第154サイクル）").tag("ondevice")
                    }
                    .pickerStyle(.segmented)
                    Text(viewModel.useOnDevice
                         ? "端末内で生成します。APIキーは不要で、通信も発生しません。"
                         : "Render上のORIGIN APIで生成します。")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                Section("モデル（厳選・API用）") {
                    Picker("使うモデル", selection: $viewModel.selectedModelID) {
                        ForEach(ORIGINModelOption.curated) { option in
                            Text(option.label).tag(option.id)
                        }
                    }
                    if let option = ORIGINModelOption.curated.first(where: { $0.id == viewModel.selectedModelID }) {
                        Text(option.detail).font(.footnote).foregroundStyle(.secondary)
                    }
                }
                Section("ORIGIN推論API") {
                    TextField("https://origin-api-aghy.onrender.com", text: $viewModel.serverURL)
                        .textInputAutocapitalization(.never)
                        .keyboardType(.URL)
                        .autocorrectionDisabled()
                    Button("既存のORIGIN推論APIを使う") {
                        viewModel.serverURL = ChatViewModel.renderAPIURL
                    }
                }
                Section("ショートカットで発行したAPIキー") {
                    SecureField("org_live_...", text: $viewModel.apiKey)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    Button {
                        let value = UIPasteboard.general.string?
                            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                        if value.hasPrefix("org_live_") {
                            viewModel.apiKey = value
                            viewModel.connectionMessage = "APIキーを貼り付けました。保存して接続テストを行ってください。"
                        } else {
                            viewModel.connectionMessage = "クリップボードにショートカット発行のorg_live_キーが見つかりません。"
                        }
                    } label: {
                        Label("クリップボードからAPIキーを貼り付け", systemImage: "doc.on.clipboard")
                    }
                    Label("APIキーは保存時にiOS Keychainへ保存されます。", systemImage: "lock.shield")
                }
                Section {
                    Text("APIキーは既存のiPhoneショートカットからSupabase経由で発行します。推論リクエストはRender上のORIGIN APIへ送信され、同じSupabase Postgresに保存されたキーのハッシュで照合されます。Supabaseの秘密鍵はアプリに保存しません。")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                Section {
                    Button {
                        viewModel.testAPIConnection()
                    } label: {
                        HStack {
                            Text("接続テスト")
                            Spacer()
                            if viewModel.isTestingConnection { ProgressView() }
                        }
                    }
                    .disabled(viewModel.isTestingConnection)
                    if !viewModel.connectionMessage.isEmpty {
                        Text(viewModel.connectionMessage)
                            .font(.footnote)
                            .foregroundStyle(
                                viewModel.connectionMessage.hasPrefix("接続成功")
                                || viewModel.connectionMessage.hasPrefix("APIキーを貼り付けました")
                                ? Color.green : Color.secondary
                            )
                    }
                    Button("接続設定を保存") { viewModel.saveAPISettings() }
                        .frame(maxWidth: .infinity, alignment: .center)
                    Button("APIキーを削除", role: .destructive) {
                        viewModel.apiKey = ""
                        ORIGINAPIKeychain.delete()
                    }
                }
            }
            .navigationTitle("API接続")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("閉じる") { dismiss() }
                }
            }
        }
    }
}


extension View {
    /// iOS 26 の純正 Liquid Glass を使い、古い iOS では material で近い透明感にする。
    @ViewBuilder
    func liquidGlassBar(cornerRadius: CGFloat, highlighted: Bool) -> some View {
        #if compiler(>=6.2)
        if #available(iOS 26.0, *) {
            self.glassEffect(.regular.interactive(), in: RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
                .shadow(color: .black.opacity(0.22), radius: highlighted ? 22 : 18, x: 0, y: 7)
        } else {
            liquidGlassFallback(cornerRadius: cornerRadius, highlighted: highlighted)
        }
        #else
        liquidGlassFallback(cornerRadius: cornerRadius, highlighted: highlighted)
        #endif
    }

    private func liquidGlassFallback(cornerRadius: CGFloat, highlighted: Bool) -> some View {
        self.background {
            RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                .fill(.ultraThinMaterial)
                .overlay {
                    RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                        .fill(
                            LinearGradient(
                                colors: [.white.opacity(highlighted ? 0.16 : 0.10), .white.opacity(0.02), .clear],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                        )
                }
                .overlay {
                    RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                        .strokeBorder(
                            LinearGradient(
                                colors: [.white.opacity(highlighted ? 0.38 : 0.24), .white.opacity(0.06)],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            ),
                            lineWidth: 0.8
                        )
                }
                .shadow(color: .black.opacity(0.22), radius: highlighted ? 22 : 18, x: 0, y: 7)
        }
    }
}
