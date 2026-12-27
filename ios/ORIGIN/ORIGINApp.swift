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
    var selectedModelLabel: String {
        ORIGINModelOption.curated.first { $0.id == selectedModelID }?.label ?? selectedModelID
    }

    private let apiClient = ORIGINAPIClient()
    private let conversationID = UUID().uuidString
    private var runtime: ORIGINRuntime?

    var apiConfigured: Bool {
        !serverURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !apiKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var serverLabel: String {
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
        guard apiConfigured else {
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
                            OriginThinkingView()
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
            OriginLogoMark()
                .frame(width: 40, height: 40)
                .accessibilityLabel("ORIGIN")
            VStack(alignment: .leading, spacing: 3) {
                Text("ORIGIN").font(.headline)
                HStack(spacing: 5) {
                    Circle().fill(viewModel.apiConfigured ? Color.green : Color.orange).frame(width: 6, height: 6)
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
                Section("モデル（厳選）") {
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


/// ORIGINのシンボル。シアンとバイオレットの流線が中央の光を包み込む。
struct OriginLogoMark: View {
    var breathing: CGFloat = 1

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.width, proxy.size.height)
            Canvas { context, size in
                let w = size.width
                let h = size.height
                let sx = w / 100
                let sy = h / 100
                func point(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x * sx, y: y * sy) }

                var left = Path()
                left.move(to: point(48, 12))
                left.addCurve(to: point(13, 78), control1: point(38, 37), control2: point(7, 52))
                left.addCurve(to: point(24, 89), control1: point(9, 89), control2: point(15, 96))
                left.addCurve(to: point(53, 67), control1: point(37, 78), control2: point(46, 67))
                left.addCurve(to: point(48, 12), control1: point(73, 42), control2: point(61, 12))
                left.closeSubpath()

                var right = Path()
                right.move(to: point(59, 22))
                right.addCurve(to: point(87, 79), control1: point(70, 43), control2: point(96, 59))
                right.addCurve(to: point(76, 89), control1: point(94, 96), control2: point(84, 95))
                right.addCurve(to: point(42, 68), control1: point(62, 75), control2: point(53, 65))
                right.addCurve(to: point(59, 22), control1: point(25, 49), control2: point(49, 28))
                right.closeSubpath()

                context.fill(left, with: .linearGradient(
                    Gradient(colors: [Color.cyan.opacity(0.28), Color(red: 0.32, green: 0.82, blue: 1).opacity(0.72), Color.cyan.opacity(0.12)]),
                    startPoint: point(15, 18), endPoint: point(52, 88)))
                context.stroke(left, with: .linearGradient(
                    Gradient(colors: [Color(red: 0.66, green: 0.94, blue: 1), .cyan, Color(red: 0.35, green: 0.72, blue: 1)]),
                    startPoint: point(14, 18), endPoint: point(52, 90)), lineWidth: max(1.2, side * 0.035))

                context.fill(right, with: .linearGradient(
                    Gradient(colors: [Color.purple.opacity(0.22), Color(red: 0.78, green: 0.43, blue: 1).opacity(0.68), Color.pink.opacity(0.12)]),
                    startPoint: point(58, 18), endPoint: point(87, 90)))
                context.stroke(right, with: .linearGradient(
                    Gradient(colors: [Color(red: 0.92, green: 0.64, blue: 1), Color.purple, Color(red: 0.72, green: 0.42, blue: 1)]),
                    startPoint: point(57, 18), endPoint: point(87, 90)), lineWidth: max(1.2, side * 0.035))

                var threads = Path()
                threads.move(to: point(25, 76)); threads.addQuadCurve(to: point(49, 53), control: point(31, 48))
                threads.move(to: point(22, 64)); threads.addQuadCurve(to: point(50, 42), control: point(31, 39))
                threads.move(to: point(76, 76)); threads.addQuadCurve(to: point(51, 53), control: point(70, 48))
                threads.move(to: point(79, 64)); threads.addQuadCurve(to: point(51, 42), control: point(69, 39))
                context.stroke(threads, with: .color(.white.opacity(0.45)), lineWidth: max(0.6, side * 0.012))

                for (x, y, color) in [(CGFloat(29),CGFloat(61),Color.cyan),(CGFloat(40),CGFloat(48),Color.cyan),(CGFloat(71),CGFloat(61),Color.purple),(CGFloat(60),CGFloat(48),Color.pink)] {
                    let r = max(1.8, side * 0.035)
                    let rect = CGRect(x: x * sx - r, y: y * sy - r, width: r * 2, height: r * 2)
                    context.fill(Path(ellipseIn: rect), with: .color(color.opacity(0.9)))
                }
                let orbR = side * 0.115 * breathing
                let orb = CGRect(x: w * 0.5 - orbR, y: h * 0.53 - orbR, width: orbR * 2, height: orbR * 2)
                context.addFilter(.blur(radius: max(2, side * 0.045)))
                context.fill(Path(ellipseIn: orb.insetBy(dx: -side * 0.045, dy: -side * 0.045)), with: .color(Color.orange.opacity(0.35)))
                context.addFilter(.blur(radius: 0))
                context.fill(Path(ellipseIn: orb), with: .radialGradient(
                    Gradient(colors: [.white, Color(red: 1, green: 0.84, blue: 0.55), Color.orange.opacity(0.78)]),
                    center: CGPoint(x: orb.midX, y: orb.midY), startRadius: 0, endRadius: orbR))
            }
            .scaleEffect(breathing)
        }
        .aspectRatio(1, contentMode: .fit)
    }
}

/// 思考中だけ動く、呼吸する光とゆっくり揺れるORIGINシンボル。
struct OriginThinkingView: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: reduceMotion)) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            let pulse = reduceMotion ? 1.0 : 1.0 + sin(t * 1.25) * 0.045
            let glow = reduceMotion ? 0.18 : 0.14 + (sin(t * 1.05) + 1) * 0.09
            HStack(spacing: 10) {
                ZStack {
                    Circle()
                        .fill(RadialGradient(colors: [Color.cyan.opacity(glow), Color.purple.opacity(glow * 0.8), .clear], center: .center, startRadius: 2, endRadius: 32))
                        .frame(width: 62, height: 62)
                        .blur(radius: 5)
                    // A continuous, slow 3D turn with a subtle breathing scale.
                    OriginLogoMark(breathing: pulse)
                        .frame(width: 50, height: 50)
                        .rotation3DEffect(
                            .degrees(reduceMotion ? 0 : (t * 24).truncatingRemainder(dividingBy: 360)),
                            axis: (x: 0.12, y: 1, z: 0.08),
                            perspective: 0.62
                        )
                        .shadow(color: .cyan.opacity(glow), radius: 12)
                    Ellipse()
                        .stroke(
                            AngularGradient(
                                colors: [.clear, .cyan.opacity(0.8), .white.opacity(0.8), .purple.opacity(0.9), .clear],
                                center: .center
                            ),
                            lineWidth: 1.1
                        )
                        .frame(width: 53, height: 19)
                        .rotation3DEffect(.degrees(62), axis: (x: 1, y: 0.15, z: 0))
                        .rotationEffect(.degrees(reduceMotion ? 0 : -t * 34))
                        .blur(radius: 0.35)
                        .opacity(reduceMotion ? 0.35 : 0.72)
                }
                .frame(width: 58, height: 58)
                VStack(alignment: .leading, spacing: 3) {
                    Text("ORIGINが考えています…")
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.white.opacity(0.9))
                    Text("THINKING")
                        .font(.system(size: 9, weight: .semibold, design: .rounded))
                        .tracking(1.8)
                        .foregroundStyle(.white.opacity(0.38))
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel("ORIGINが考えています")
        }
    }
}
