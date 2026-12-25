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

    private var engineSpecLine: String {
        switch ocrEngine {
        case "ndlocr":
            return "DEIMv2 + PARSeq-30/50/100 + TableCenterNet / 縦書き・ルビ分離・旧字体に特化"
        case "vision":
            return "macOS 26 Vision (ロスレスPNG・ANE高速) / 省メモリ・大量一括処理向け"
        default:
            return "Vision 構造化認識 + NDLOCR v2 文字確率フュージョン + 表構造化 (精度最優先)"
        }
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
                // OCR engine selector
                VStack(alignment: .leading, spacing: 6) {
                    Text("OCR ENGINE / 認識エンジン")
                        .font(SwissType.monoLabel(9.5, weight: .semibold))
                        .foregroundStyle(p.inkTertiary)

                    SwissSegmentedControl(
                        selection: $ocrEngine,
                        options: [
                            SwissSegmentedOption("best", title: "最高精度ハイブリッド"),
                            SwissSegmentedOption("ndlocr", title: "NDLOCR v2"),
                            SwissSegmentedOption("vision", title: "Apple Vision"),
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

                // Hairline-ruled toggle specification list
                VStack(spacing: 0) {
                    SwissToggleRow(
                        "旧字体・異体字を新字体に正規化",
                        subtitle: "例：舊法 → 旧法、條文 → 条文（検索ヒット率向上）",
                        isOn: $normalizeVariants
                    )
                    Rectangle().fill(p.ruleSubtle).frame(height: 1)
                    SwissToggleRow(
                        "目次しおり（章・見出し自動検出）を埋め込む",
                        isOn: $includeOutlines
                    )
                    Rectangle().fill(p.ruleSubtle).frame(height: 1)
                    SwissToggleRow(
                        "構造化 Markdown (.md) を同時出力",
                        subtitle: "検出した表は GFM テーブルとしてインライン化",
                        isOn: $exportMarkdown
                    )
                    Rectangle().fill(p.ruleSubtle).frame(height: 1)
                    SwissToggleRow(
                        "OCRキャッシュを破棄して再認識",
                        isOn: $forceReOcr
                    )
                    Rectangle().fill(p.ruleSubtle).frame(height: 1)
                    SwissToggleRow(
                        "完了後に中間キャッシュを自動スリム化",
                        subtitle: "SSD容量を節約（元写真リンクは保持）",
                        isOn: $autoSlim
                    )
                }
                .background(p.cardBg)
                .overlay(Rectangle().stroke(p.ruleLine, lineWidth: 1))

                // Output destination row
                HStack(spacing: 10) {
                    Text("DEST")
                        .font(SwissType.monoLabel(9.5, weight: .semibold))
                        .foregroundStyle(p.inkTertiary)
                    Text(customOutputDir?.path ?? "プロジェクト内 exports/")
                        .font(SwissType.monoLabel(10))
                        .foregroundStyle(p.inkSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                    Button("選択...") {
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
