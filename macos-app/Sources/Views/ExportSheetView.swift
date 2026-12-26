import SwiftUI
import AppKit

struct ExportSheetView: View {
    @EnvironmentObject var appState: AppState
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var exportMarkdown: Bool = true
    @State private var autoSlim: Bool = true
    @State private var includeOutlines: Bool = true
    @State private var ocrEngine: String = "best"
    @State private var normalizeVariants: Bool = false
    @State private var forceReOcr: Bool = false
    @State private var customOutputDir: URL? = nil
    @State private var showAdvancedOptions: Bool = false

    private var engineSpecLine: String {
        switch ocrEngine {
        case "ndlocr":
            return "日本語の縦書き・ルビ・旧字体に強い認識エンジン（国立国会図書館ベース）"
        case "vision":
            return "Apple標準の文字認識。処理が速く省メモリなため大量ページ向け"
        default:
            return "2つのエンジンを組み合わせて最高精度で文字・表を認識します（通常はこちらがおすすめ）"
        }
    }

    private var displayOutputPath: String {
        if let custom = customOutputDir {
            return (custom.path as NSString).abbreviatingWithTildeInPath
        }
        let bookName = appState.currentTitle.isEmpty ? "選択中の書籍" : appState.currentTitle
        return "書庫内 exports フォルダ（\(bookName)）"
    }

    var body: some View {
        let p = SwissPalette.forScheme(scheme)

        VStack(alignment: .leading, spacing: 0) {
            // Swiss colophon header
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    SwissSectionLabel(code: "EXPORT", title: "書き出し仕様")
                    Text(appState.currentTitle.isEmpty ? "書籍書き出し" : appState.currentTitle)
                        .font(SwissType.ui(15, weight: .semibold))
                        .foregroundStyle(p.inkPrimary)
                        .lineLimit(1)
                    Text("PDF / 構造化 Markdown (300 DPI)")
                        .font(SwissType.monoLabel(10))
                        .foregroundStyle(p.inkSecondary)
                }
                Spacer()
                VStack(alignment: .trailing, spacing: 2) {
                    Text(String(format: "%03d", appState.pages.count))
                        .font(SwissType.monoDigits(22, weight: .bold))
                        .foregroundStyle(p.inkPrimary)
                    Text(appState.currentBindingDirection == "r2l" ? "R2L · 右綴じ" : "L2R · 左綴じ")
                        .font(SwissType.monoLabel(8.5, weight: .semibold))
                        .foregroundStyle(p.signalOrange)
                }
            }
            .padding(18)
            .background(p.chromeBg.opacity(0.65))

            Rectangle().fill(p.ruleLine).frame(height: 1)

            VStack(alignment: .leading, spacing: 14) {
                if appState.needsReviewCount > 0 {
                    HStack(spacing: 8) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.system(size: 12))
                            .foregroundStyle(p.signalOrange)
                        Text("要確認ページが \(appState.needsReviewCount) 件残っています（このまま書き出すこともできます）")
                            .font(SwissType.ui(11, weight: .medium))
                            .foregroundStyle(p.inkPrimary)
                        Spacer()
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(p.signalOrangeSoft)
                    .overlay(Rectangle().stroke(p.signalOrange.opacity(0.45), lineWidth: 1))
                }

                // Basic export options
                VStack(spacing: 0) {
                    SwissToggleRow(
                        "目次しおり（章・見出しを自動検出）を埋め込む",
                        isOn: $includeOutlines
                    )
                    Rectangle().fill(p.ruleSubtle).frame(height: 1)
                    SwissToggleRow(
                        "テキストファイル (Markdown .md) を同時出力",
                        subtitle: "ページ内の表もテキスト形式でそのまま保存します",
                        isOn: $exportMarkdown
                    )
                    Rectangle().fill(p.ruleSubtle).frame(height: 1)
                    SwissToggleRow(
                        "旧字体・異体字を新字体に統一",
                        subtitle: "例：舊法 → 旧法、條文 → 条文（文字検索で見つけやすくなります）",
                        isOn: $normalizeVariants
                    )
                }
                .background(p.cardBg)
                .overlay(Rectangle().stroke(p.ruleLine, lineWidth: 1))

                // Output destination row
                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 10) {
                        Text("保存先")
                            .font(SwissType.ui(10.5, weight: .semibold))
                            .foregroundStyle(p.inkTertiary)
                        Text(displayOutputPath)
                            .font(SwissType.monoLabel(10))
                            .foregroundStyle(p.inkPrimary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .help(customOutputDir?.path ?? appState.defaultExportDisplayPath)
                        Spacer()
                        Button("変更...") {
                            let panel = NSOpenPanel()
                            panel.canChooseFiles = false
                            panel.canChooseDirectories = true
                            if panel.runModal() == .OK {
                                customOutputDir = panel.url
                            }
                        }
                        .buttonStyle(SwissButtonStyle(variant: .secondary, compact: true))
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 8)
                    .background(p.cardBg)
                    .overlay(Rectangle().stroke(p.ruleLine, lineWidth: 1))

                    Text("書き出し完了後、保存先フォルダをFinderで自動的に開きます")
                        .font(SwissType.ui(10))
                        .foregroundStyle(p.inkTertiary)
                        .padding(.horizontal, 2)
                }

                // Collapsible advanced options (OCR engine & cache hygiene)
                DisclosureGroup(isExpanded: $showAdvancedOptions) {
                    VStack(alignment: .leading, spacing: 12) {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("文字認識エンジン")
                                .font(SwissType.ui(10.5, weight: .semibold))
                                .foregroundStyle(p.inkSecondary)

                            SwissSegmentedControl(
                                selection: $ocrEngine,
                                options: [
                                    SwissSegmentedOption("best", title: "おすすめ（最高精度）"),
                                    SwissSegmentedOption("ndlocr", title: "日本語・縦書き重視"),
                                    SwissSegmentedOption("vision", title: "高速（省メモリ）"),
                                ],
                                compact: true
                            )

                            Text(engineSpecLine)
                                .font(SwissType.ui(10.5))
                                .foregroundStyle(p.inkSecondary)
                                .padding(.horizontal, 2)
                                .id(ocrEngine)
                                .transition(.opacity)
                                .animation(SwissMotion.resolve(.easeInOut(duration: 0.16), reduceMotion: reduceMotion), value: ocrEngine)
                        }

                        VStack(spacing: 0) {
                            SwissToggleRow(
                                "文字認識を最初からやり直す",
                                subtitle: "以前の認識結果を使わずに再実行します",
                                isOn: $forceReOcr
                            )
                            Rectangle().fill(p.ruleSubtle).frame(height: 1)
                            SwissToggleRow(
                                "完了後に一時ファイルを自動整理して容量を節約",
                                subtitle: "元の写真へのリンクと書き出しファイルはそのまま残ります",
                                isOn: $autoSlim
                            )
                        }
                        .background(p.cardBg)
                        .overlay(Rectangle().stroke(p.ruleLine, lineWidth: 1))
                    }
                    .padding(.top, 8)
                } label: {
                    Text("詳細設定（文字認識エンジン・容量節約）")
                        .font(SwissType.ui(11, weight: .medium))
                        .foregroundStyle(p.inkSecondary)
                }
                .tint(p.inkSecondary)

                // Live progress telemetry while exporting
                if appState.isBusy {
                    VStack(alignment: .leading, spacing: 6) {
                        let ratio = appState.batchTotal > 0
                            ? Double(appState.batchDone) / Double(appState.batchTotal)
                            : nil
                        SwissTelemetryBar(progress: ratio, isBusy: true)
                        HStack {
                            SwissStatusLED(state: .busy, size: 5)
                            Text(appState.statusMessage)
                                .font(SwissType.monoLabel(10))
                                .foregroundStyle(p.inkSecondary)
                            Spacer()
                            if appState.batchTotal > 0 {
                                Text(String(format: "%02d / %02d", appState.batchDone, appState.batchTotal))
                                    .font(SwissType.monoDigits(10, weight: .semibold))
                                    .foregroundStyle(p.signalOrange)
                                    .contentTransition(.numericText())
                            }
                        }
                    }
                    .transition(.opacity)
                }
            }
            .padding(18)
            .background(p.canvasBg)

            Rectangle().fill(p.ruleLine).frame(height: 1)

            HStack {
                Button("キャンセル") {
                    appState.showExportSheet = false
                }
                .buttonStyle(SwissButtonStyle(variant: .secondary))
                .keyboardShortcut(.cancelAction)
                .disabled(appState.isBusy)

                Spacer()

                Button {
                    Task {
                        await appState.exportCurrentBook(
                            exportMarkdown: exportMarkdown,
                            autoSlim: autoSlim,
                            includeOutlines: includeOutlines,
                            ocrEngine: ocrEngine,
                            normalizeVariants: normalizeVariants,
                            forceReOcr: forceReOcr,
                            outputDir: customOutputDir
                        )
                    }
                } label: {
                    HStack(spacing: 7) {
                        Text(appState.isBusy ? "書き出し中..." : "書き出しを実行")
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
        .frame(width: 548)
        .background(p.canvasBg)
    }
}
