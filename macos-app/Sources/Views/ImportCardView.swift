import SwiftUI

struct ImportCardView: View {
    @EnvironmentObject var appState: AppState
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let probe: ProbeResult

    @State private var title: String
    @State private var writingMode: String
    @State private var bindingDirection: String
    @State private var layout: String
    @State private var pageSizePreset: String

    private let sizePresets: [(id: String, short: String, dims: String)] = [
        ("auto", "AUTO", "自動統一"),
        ("bunko", "文庫", "105×148"),
        ("shinsho", "新書", "103×182"),
        ("shiroku", "四六", "127×188"),
        ("a5", "A5", "148×210"),
        ("b5", "B5", "182×257"),
        ("a4", "A4", "210×297"),
    ]

    init(probe: ProbeResult, defaultTitle: String) {
        self.probe = probe
        _title = State(initialValue: defaultTitle)
        _writingMode = State(initialValue: probe.writing_mode)
        _bindingDirection = State(initialValue: probe.binding_direction)
        _layout = State(initialValue: probe.layout)
        _pageSizePreset = State(initialValue: probe.page_size_preset)
    }

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        let estPages = (layout == "spread") ? probe.photo_count * 2 : probe.photo_count

        VStack(alignment: .leading, spacing: 0) {
            // Swiss colophon header
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    SwissSectionLabel(code: "PROFILE", title: "書籍仕様（自動推定）")
                    Text("取り込み設定の確認")
                        .font(SwissType.ui(15, weight: .semibold))
                        .foregroundStyle(p.inkPrimary)
                    Text("原本は複製せずゼロコピー参照で管理します")
                        .font(SwissType.ui(11))
                        .foregroundStyle(p.inkSecondary)
                }
                Spacer()
                VStack(alignment: .trailing, spacing: 2) {
                    Text(String(format: "%03d", estPages))
                        .font(SwissType.monoDigits(22, weight: .bold))
                        .foregroundStyle(p.inkPrimary)
                        .contentTransition(.numericText())
                    Text("EST. PAGES")
                        .font(SwissType.monoLabel(8.5, weight: .semibold))
                        .tracking(1.0)
                        .foregroundStyle(p.inkTertiary)
                }
            }
            .padding(18)
            .background(p.chromeBg.opacity(0.65))

            Rectangle().fill(p.ruleLine).frame(height: 1)

            VStack(alignment: .leading, spacing: 14) {
                // Book Title field
                VStack(alignment: .leading, spacing: 5) {
                    Text("TITLE / 書籍タイトル")
                        .font(SwissType.monoLabel(9.5, weight: .semibold))
                        .foregroundStyle(p.inkTertiary)
                    TextField("書籍タイトル", text: $title)
                        .textFieldStyle(.plain)
                        .font(SwissType.ui(13, weight: .medium))
                        .foregroundStyle(p.inkPrimary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(p.cardBg)
                        .overlay(Rectangle().stroke(p.ruleLine, lineWidth: 1))
                }

                // Live mini book orientation diagram + controls
                HStack(spacing: 14) {
                    miniBookDiagram(p: p)
                        .frame(width: 72, height: 84)

                    VStack(alignment: .leading, spacing: 10) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("WRITING / 組方向")
                                .font(SwissType.monoLabel(9, weight: .semibold))
                                .foregroundStyle(p.inkTertiary)
                            SwissSegmentedControl(
                                selection: $writingMode,
                                options: [
                                    SwissSegmentedOption("horizontal", title: "横書き"),
                                    SwissSegmentedOption("vertical", title: "縦書き"),
                                ],
                                compact: true
                            )
                            .onChange(of: writingMode) { _, newVal in
                                withAnimation(SwissMotion.resolve(SwissMotion.detent, reduceMotion: reduceMotion)) {
                                    bindingDirection = (newVal == "vertical") ? "r2l" : "l2r"
                                }
                            }
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            Text("BINDING / 綴じ方向")
                                .font(SwissType.monoLabel(9, weight: .semibold))
                                .foregroundStyle(p.inkTertiary)
                            SwissSegmentedControl(
                                selection: $bindingDirection,
                                options: [
                                    SwissSegmentedOption("l2r", title: "左綴じ (L2R)"),
                                    SwissSegmentedOption("r2l", title: "右綴じ (R2L)"),
                                ],
                                compact: true
                            )
                        }
                    }
                }

                // Shooting layout
                VStack(alignment: .leading, spacing: 4) {
                    Text("CAPTURE / 撮影スタイル")
                        .font(SwissType.monoLabel(9, weight: .semibold))
                        .foregroundStyle(p.inkTertiary)
                    SwissSegmentedControl(
                        selection: $layout,
                        options: [
                            SwissSegmentedOption("single", title: "単ページ撮り (1枚=1頁)"),
                            SwissSegmentedOption("spread", title: "見開き撮り (自動分割)"),
                        ],
                        compact: true
                    )
                }

                // Page size preset matrix (Braun-like rectangular keys)
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("FORMAT / 出力判型 (300 DPI)")
                            .font(SwissType.monoLabel(9, weight: .semibold))
                            .foregroundStyle(p.inkTertiary)
                        Spacer()
                        Text("写真 \(probe.photo_count) 枚")
                            .font(SwissType.monoDigits(9.5))
                            .foregroundStyle(p.inkSecondary)
                    }
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 62), spacing: 6)], spacing: 6) {
                        ForEach(sizePresets, id: \.id) { preset in
                            let selected = (pageSizePreset == preset.id)
                            Button {
                                withAnimation(SwissMotion.resolve(SwissMotion.snappy, reduceMotion: reduceMotion)) {
                                    pageSizePreset = preset.id
                                }
                            } label: {
                                VStack(spacing: 2) {
                                    Text(preset.short)
                                        .font(SwissType.ui(11, weight: selected ? .semibold : .medium))
                                        .foregroundStyle(selected ? .white : p.inkPrimary)
                                    Text(preset.dims)
                                        .font(SwissType.monoDigits(8))
                                        .foregroundStyle(selected ? Color.white.opacity(0.82) : p.inkTertiary)
                                }
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 6)
                                .background(
                                    RoundedRectangle(cornerRadius: 3)
                                        .fill(selected ? p.signalOrange : p.cardBg)
                                )
                                .overlay(
                                    RoundedRectangle(cornerRadius: 3)
                                        .stroke(selected ? p.signalOrange : p.ruleLine, lineWidth: 1)
                                )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            }
            .padding(18)
            .background(p.canvasBg)

            Rectangle().fill(p.ruleLine).frame(height: 1)

            HStack {
                Button("キャンセル") {
                    appState.showImportSheet = false
                }
                .buttonStyle(SwissButtonStyle(variant: .secondary))
                .keyboardShortcut(.cancelAction)

                Spacer()

                Button {
                    Task {
                        await appState.createAndRunProject(
                            title: title.isEmpty ? "無題の書籍" : title,
                            writingMode: writingMode,
                            bindingDirection: bindingDirection,
                            layout: layout,
                            pageSizePreset: pageSizePreset
                        )
                    }
                } label: {
                    HStack(spacing: 7) {
                        Text("スキャンを開始")
                        SwissKeycap(text: "↩", onDarkSurface: true)
                    }
                }
                .buttonStyle(SwissButtonStyle(variant: .primary))
                .keyboardShortcut(.defaultAction)
                .disabled(appState.isBusy)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
            .background(p.chromeBg.opacity(0.65))
        }
        .frame(width: 520)
        .background(p.canvasBg)
    }

    /// Minimalist animated diagram showing writing direction and spine/binding side
    private func miniBookDiagram(p: SwissPalette) -> some View {
        let isVert = (writingMode == "vertical")
        let isR2L = (bindingDirection == "r2l")
        let spineX: CGFloat = isR2L ? 1.0 : 0.0

        return ZStack {
            RoundedRectangle(cornerRadius: 3)
                .fill(p.cardBg)
                .overlay(RoundedRectangle(cornerRadius: 3).stroke(p.ruleLine, lineWidth: 1))

            // Spine binding edge highlight
            GeometryReader { geo in
                Rectangle()
                    .fill(p.signalOrange)
                    .frame(width: 3, height: geo.size.height)
                    .position(x: spineX == 1.0 ? geo.size.width - 1.5 : 1.5, y: geo.size.height * 0.5)
                    .animation(SwissMotion.resolve(SwissMotion.detent, reduceMotion: reduceMotion), value: isR2L)

                // Ruled text lines reflecting horizontal vs vertical mode
                if isVert {
                    HStack(spacing: 6) {
                        ForEach(0..<4, id: \.self) { _ in
                            Rectangle()
                                .fill(p.inkTertiary.opacity(0.5))
                                .frame(width: 1.5, height: geo.size.height * 0.58)
                        }
                    }
                    .frame(width: geo.size.width, height: geo.size.height)
                    .transition(.opacity)
                } else {
                    VStack(spacing: 6) {
                        ForEach(0..<5, id: \.self) { i in
                            Rectangle()
                                .fill(p.inkTertiary.opacity(0.5))
                                .frame(width: geo.size.width * (i == 4 ? 0.38 : 0.62), height: 1.5)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                    .padding(.horizontal, 12)
                    .frame(width: geo.size.width, height: geo.size.height)
                    .transition(.opacity)
                }
            }

            VStack {
                Spacer()
                Text(isR2L ? "← R2L" : "L2R →")
                    .font(SwissType.monoLabel(8, weight: .bold))
                    .foregroundStyle(p.signalOrange)
                    .padding(.bottom, 5)
            }
        }
        .animation(SwissMotion.resolve(SwissMotion.detent, reduceMotion: reduceMotion), value: isVert)
    }
}
