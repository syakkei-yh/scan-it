import SwiftUI
import AppKit

enum CurveEditorMode: Equatable {
    case page(PageItem)
    case calibration
}

struct CurveEditorCanvas: View {
    @EnvironmentObject var appState: AppState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    let mode: CurveEditorMode

    init(page: PageItem) {
        self.mode = .page(page)
    }

    init(mode: CurveEditorMode) {
        self.mode = mode
    }

    // Control points: 10 points for spread [0..4 top L->R, 5..9 bottom L->R] or 6 points for single [TL, TM, TR, BL, BM, BR]
    @State private var points: [CGPoint] = []
    @State private var initialPoints: [CGPoint] = []
    @State private var toneMode: String = "auto"
    @State private var initialToneMode: String = "auto"
    @State private var removeFingers: Bool = true
    @State private var initialRemoveFingers: Bool = true

    @State private var activeHandle: Int? = nil
    @State private var expandOriginalCanvas: Bool = false
    @State private var zoomScale: CGFloat = 1.0
    @State private var gestureZoomBase: CGFloat = 1.0
    @State private var panOffset: CGSize = .zero
    @State private var panDragBase: CGSize = .zero

    @State private var sourceCGImage: CGImage? = nil
    @State private var sourceNSImage: NSImage? = nil
    @State private var loadedSourceKey: String = ""

    @State private var resetSpinAngle: Double = 0
    @State private var rotateSpinAngle: Double = 0
    @State private var scanlineProgress: CGFloat = 0.0
    @State private var showDiscardAlert: Bool = false

    private static let spineCyan = Color(red: 0.16, green: 0.84, blue: 0.96)

    private let jpLabels6 = [
        "左上の角",
        "上辺のカーブ（紙のたわみ）",
        "右上の角",
        "左下の角",
        "下辺のカーブ（紙のたわみ）",
        "右下の角",
    ]

    private let jpLabels10 = [
        "L外角 (左上)",
        "左カーブ (上)",
        "中央ノド (上)",
        "右カーブ (上)",
        "R外角 (右上)",
        "L外角 (左下)",
        "左カーブ (下)",
        "中央ノド (下)",
        "右カーブ (下)",
        "R外角 (右下)",
    ]

    // MARK: - Resolved Mode Helpers

    private var isCalibration: Bool {
        if case .calibration = mode { return true }
        return false
    }

    private var currentPage: PageItem? {
        guard case .page(let initial) = mode else { return nil }
        if let active = appState.selectedPageForEdit,
           let latest = appState.pages.first(where: { $0.id == active.id }) {
            return latest
        }
        return appState.pages.first(where: { $0.id == initial.id }) ?? initial
    }

    private var pairedPage: PageItem? {
        guard let p = currentPage else { return nil }
        return appState.pairedPage(for: p)
    }

    private var isTenPointMode: Bool {
        if isCalibration {
            return (appState.calibrationDraft?.layout ?? "spread") == "spread"
        }
        return currentPage?.isSpreadEditable ?? false
    }

    private var currentBindingDirection: String {
        if isCalibration {
            return appState.calibrationDraft?.bindingDirection ?? "l2r"
        }
        return appState.currentBindingDirection
    }

    private var sourceImagePath: String? {
        if isCalibration {
            return appState.calibrationSourcePath
        }
        guard let p = currentPage else { return nil }
        if p.isSpreadEditable, let sp = p.spread_source_path, !sp.isEmpty {
            return sp
        }
        return p.editorSourcePath
    }

    private var sourceCacheVersion: Int {
        if isCalibration {
            return appState.calibrationCacheVersion
        }
        guard let p = currentPage else { return 0 }
        return appState.cacheVersion(for: p.id)
    }

    private var sourceLoadKey: String {
        "\(sourceImagePath ?? "")#2400#\(sourceCacheVersion)"
    }

    private var activePointLabels: [String] {
        isTenPointMode ? jpLabels10 : jpLabels6
    }

    private var hasUnsavedChanges: Bool {
        if isCalibration { return false }
        if toneMode != initialToneMode || removeFingers != initialRemoveFingers {
            return true
        }
        guard points.count == initialPoints.count else { return false }
        for (a, b) in zip(points, initialPoints) {
            if abs(a.x - b.x) > 0.002 || abs(a.y - b.y) > 0.002 {
                return true
            }
        }
        return false
    }

    private var liveCurvature: Double {
        if isTenPointMode, points.count == 10 {
            let lTopMid = 0.5 * (points[0].y + points[2].y)
            let rTopMid = 0.5 * (points[2].y + points[4].y)
            let lBotMid = 0.5 * (points[5].y + points[7].y)
            let rBotMid = 0.5 * (points[7].y + points[9].y)
            let sum = abs(points[1].y - lTopMid)
                + abs(points[3].y - rTopMid)
                + abs(points[6].y - lBotMid)
                + abs(points[8].y - rBotMid)
            return Double(sum * 0.25)
        }
        guard points.count == 6 else { return 0 }
        let topMidY = 0.5 * (points[0].y + points[2].y)
        let botMidY = 0.5 * (points[3].y + points[5].y)
        return Double(0.5 * (abs(points[1].y - topMidY) + abs(points[4].y - botMidY)))
    }

    private var prevEditablePage: PageItem? {
        guard let p = currentPage else { return nil }
        return appState.adjacentEditablePage(from: p, delta: -1)
    }

    private var nextEditablePage: PageItem? {
        guard let p = currentPage else { return nil }
        return appState.adjacentEditablePage(from: p, delta: 1)
    }

    private var spreadDisplayTitle: String {
        guard let p = currentPage else { return "" }
        if isTenPointMode, let sib = pairedPage {
            let lo = min(p.page_index, sib.page_index) + 1
            let hi = max(p.page_index, sib.page_index) + 1
            return String(format: "P.%03d–%03d", lo, hi)
        }
        return String(format: "P.%03d", p.page_index + 1)
    }

    // MARK: - Body

    var body: some View {
        VStack(spacing: 0) {
            topBar
            Rectangle().fill(SwissPalette.Darkroom.rule).frame(height: 1)

            // Main optical comparison bench (expandable original canvas)
            HStack(spacing: 16) {
                originalCanvasPane
                    .frame(maxWidth: .infinity, maxHeight: .infinity)

                if !expandOriginalCanvas {
                    outputPreviewPane
                        .frame(maxWidth: isTenPointMode ? 520 : 460, maxHeight: .infinity)
                        .transition(.move(edge: .trailing).combined(with: .opacity))
                }
            }
            .padding(16)
            .background(SwissPalette.Darkroom.canvas)
            .animation(SwissMotion.resolve(SwissMotion.detent, reduceMotion: reduceMotion), value: expandOriginalCanvas)

            Rectangle().fill(SwissPalette.Darkroom.rule).frame(height: 1)
            bottomDock
        }
        .frame(minWidth: 1220, idealWidth: 1420, minHeight: 760, idealHeight: 880)
        .background(SwissPalette.Darkroom.canvas)
        .onAppear {
            loadInitialPoints()
        }
        .task(id: sourceLoadKey) {
            await loadHighResSourceImage()
        }
        .onChange(of: currentPage?.id) { _, _ in
            resetZoom()
            loadInitialPoints()
        }
        .onChange(of: currentPage?.six_points_norm) { _, _ in
            if !isTenPointMode { loadInitialPoints() }
        }
        .onChange(of: currentPage?.ten_points_norm) { _, _ in
            if isTenPointMode { loadInitialPoints() }
        }
        .onChange(of: currentPage?.rotation_deg) { _, _ in
            loadInitialPoints()
        }
        .onChange(of: appState.calibrationCacheVersion) { _, _ in
            if isCalibration {
                loadInitialPoints()
            }
        }
        .alert("未適用の変更があります", isPresented: $showDiscardAlert) {
            Button("破棄して閉じる", role: .destructive) {
                closeEditor()
            }
            Button("キャンセル", role: .cancel) {}
        } message: {
            Text("「適用して反映」を押していない変更は保存されません。")
        }
    }

    // MARK: - Top Calibration / Navigation Bar

    private var topBar: some View {
        HStack(spacing: 12) {
            if isCalibration {
                HStack(spacing: 8) {
                    SwissStatusLED(state: appState.isBusy ? .busy : .ready, size: 6)
                    Text("CALIBRATION")
                        .font(SwissType.monoLabel(11, weight: .bold))
                        .foregroundStyle(SwissPalette.Darkroom.orange)
                    Text("— 初期キャリブレーション（\(isTenPointMode ? "見開き10点" : "単ページ6点")）")
                        .font(SwissType.ui(13, weight: .semibold))
                        .foregroundStyle(SwissPalette.Darkroom.ink)
                }

                if let draft = appState.calibrationDraft, draft.photoCount > 1 {
                    HStack(spacing: 6) {
                        Button {
                            let prevIdx = max(0, draft.sampleIndex - 1)
                            Task {
                                await appState.updateCalibrationPreview(
                                    tenPoints: nil,
                                    sixPoints: nil,
                                    toneMode: toneMode,
                                    removeFingers: removeFingers,
                                    sampleIndex: prevIdx
                                )
                            }
                        } label: {
                            HStack(spacing: 3) {
                                Image(systemName: "chevron.left")
                                Text("前のサンプル")
                            }
                            .foregroundStyle(SwissPalette.Darkroom.ink)
                        }
                        .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                        .disabled(appState.isBusy || draft.sampleIndex <= 0)

                        Text("サンプル \(draft.sampleIndex + 1) / \(draft.photoCount)")
                            .font(SwissType.monoDigits(10.5, weight: .semibold))
                            .foregroundStyle(SwissPalette.Darkroom.muted)
                            .padding(.horizontal, 6)

                        Button {
                            let nextIdx = min(draft.photoCount - 1, draft.sampleIndex + 1)
                            Task {
                                await appState.updateCalibrationPreview(
                                    tenPoints: nil,
                                    sixPoints: nil,
                                    toneMode: toneMode,
                                    removeFingers: removeFingers,
                                    sampleIndex: nextIdx
                                )
                            }
                        } label: {
                            HStack(spacing: 3) {
                                Text("次のサンプル")
                                Image(systemName: "chevron.right")
                            }
                            .foregroundStyle(SwissPalette.Darkroom.ink)
                        }
                        .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                        .disabled(appState.isBusy || draft.sampleIndex >= draft.photoCount - 1)
                    }
                    .padding(.leading, 8)
                }
            } else if let page = currentPage {
                HStack(spacing: 8) {
                    SwissStatusLED(state: appState.isBusy ? .busy : (page.needs_review ? .warning : .ready), size: 6)
                    Text(spreadDisplayTitle)
                        .font(SwissType.monoDigits(13, weight: .bold))
                        .foregroundStyle(SwissPalette.Darkroom.ink)
                    Text(isTenPointMode ? "— 見開き10点補正" : "— ゆがみ・色味の手動補正")
                        .font(SwissType.ui(13, weight: .medium))
                        .foregroundStyle(SwissPalette.Darkroom.ink.opacity(0.9))
                    if page.effectiveRotationDeg != 0 {
                        Text("\(page.effectiveRotationDeg)°")
                            .font(SwissType.monoDigits(10, weight: .semibold))
                            .foregroundStyle(SwissPalette.Darkroom.orange)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(SwissPalette.Darkroom.orange.opacity(0.16))
                            .clipShape(RoundedRectangle(cornerRadius: 3))
                    }
                }

                if !page.review_reasons.isEmpty {
                    Text(page.review_reasons.joined(separator: " · "))
                        .font(SwissType.ui(10.5))
                        .foregroundStyle(SwissPalette.Darkroom.orange)
                        .lineLimit(1)
                }

                // Prev / Next spread or page switcher
                HStack(spacing: 4) {
                    Button {
                        if let prev = prevEditablePage {
                            appState.selectedPageId = prev.id
                            appState.selectedPageForEdit = prev
                        }
                    } label: {
                        HStack(spacing: 3) {
                            Image(systemName: "chevron.left")
                            Text(isTenPointMode ? "前の見開き" : "前頁")
                        }
                        .foregroundStyle(SwissPalette.Darkroom.ink)
                    }
                    .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                    .keyboardShortcut("[", modifiers: [])
                    .disabled(appState.isBusy || prevEditablePage == nil)

                    Button {
                        if let next = nextEditablePage {
                            appState.selectedPageId = next.id
                            appState.selectedPageForEdit = next
                        }
                    } label: {
                        HStack(spacing: 3) {
                            Text(isTenPointMode ? "次の見開き" : "次頁")
                            Image(systemName: "chevron.right")
                        }
                        .foregroundStyle(SwissPalette.Darkroom.ink)
                    }
                    .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                    .keyboardShortcut("]", modifiers: [])
                    .disabled(appState.isBusy || nextEditablePage == nil)
                }
            }

            Spacer()

            // Expand original canvas / 2-pane comparison toggle
            Button {
                withAnimation(SwissMotion.resolve(SwissMotion.detent, reduceMotion: reduceMotion)) {
                    expandOriginalCanvas.toggle()
                }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: expandOriginalCanvas ? "rectangle.split.2x1" : "arrow.up.left.and.arrow.down.right")
                    Text(expandOriginalCanvas ? "2画面比較" : "原本を広く表示")
                }
                .foregroundStyle(expandOriginalCanvas ? SwissPalette.Darkroom.orange : SwissPalette.Darkroom.ink)
            }
            .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
            .help("原本メッシュ編集エリアを全幅に拡大／2画面比較を切り替え")

            if !isCalibration, let page = currentPage {
                if !isTenPointMode {
                    Button {
                        rotateSpinAngle += 90
                        let nextRot = (page.effectiveRotationDeg + 90) % 360
                        Task {
                            await appState.replayPage(
                                pageId: page.id,
                                sixPointsNorm: nil,
                                toneMode: nil,
                                rotationDeg: nextRot
                            )
                        }
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "rotate.right")
                                .rotationEffect(.degrees(rotateSpinAngle))
                                .animation(SwissMotion.resolve(SwissMotion.tactile, reduceMotion: reduceMotion), value: rotateSpinAngle)
                            Text("90°回転")
                        }
                        .foregroundStyle(SwissPalette.Darkroom.ink)
                    }
                    .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                    .disabled(appState.isBusy)
                }

                Button {
                    pickReplacementPhoto(for: page)
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "photo.on.rectangle")
                        Text("差替...")
                    }
                    .foregroundStyle(SwissPalette.Darkroom.ink)
                }
                .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                .disabled(appState.isBusy)
            }

            Button {
                if hasUnsavedChanges {
                    showDiscardAlert = true
                } else {
                    closeEditor()
                }
            } label: {
                HStack(spacing: 5) {
                    Text(isCalibration ? "キャンセル" : "閉じる")
                    SwissKeycap(text: "ESC", onDarkSurface: true)
                }
                .foregroundStyle(SwissPalette.Darkroom.ink)
            }
            .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
            .keyboardShortcut(.cancelAction)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 11)
        .background(SwissPalette.Darkroom.dock)
    }

    // MARK: - Original Canvas Pane (High-Res + Zoom/Pan + 10pt/6pt Mesh + 3x Loupe)

    private var originalCanvasPane: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                SwissSectionLabel(
                    code: isTenPointMode ? "SPREAD 10-PT" : "ORIGINAL 6-PT",
                    title: isTenPointMode ? "見開き原本（中央ノド共有）" : "原本写真",
                    darkSurface: true
                )

                Spacer()

                if let idx = activeHandle, idx < activePointLabels.count {
                    Text(activePointLabels[idx])
                        .font(SwissType.ui(10.5, weight: .semibold))
                        .foregroundStyle(handleAccentColor(for: idx))
                        .transition(.opacity)
                } else {
                    HStack(spacing: 8) {
                        HStack(spacing: 4) {
                            Circle().stroke(Color.white, lineWidth: 1.5).frame(width: 7, height: 7)
                            Text("白: 外角")
                        }
                        HStack(spacing: 4) {
                            Circle().fill(SwissPalette.Darkroom.orange).frame(width: 7, height: 7)
                            Text("橙: カーブ")
                        }
                        if isTenPointMode {
                            HStack(spacing: 4) {
                                Circle().fill(Self.spineCyan).frame(width: 7, height: 7)
                                Text("水色: 中央ノド")
                            }
                        }
                    }
                    .font(SwissType.ui(9.5))
                    .foregroundStyle(SwissPalette.Darkroom.muted)
                }

                // Zoom controls (100%..350%)
                HStack(spacing: 4) {
                    Button {
                        adjustZoom(delta: -0.25)
                    } label: {
                        Image(systemName: "minus.magnifyingglass")
                            .font(.system(size: 11))
                            .foregroundStyle(SwissPalette.Darkroom.ink)
                    }
                    .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                    .disabled(zoomScale <= 1.01)

                    Text("\(Int(round(zoomScale * 100)))%")
                        .font(SwissType.monoDigits(10, weight: .semibold))
                        .foregroundStyle(zoomScale > 1.01 ? SwissPalette.Darkroom.orange : SwissPalette.Darkroom.ink)
                        .frame(width: 40)

                    Button {
                        adjustZoom(delta: 0.25)
                    } label: {
                        Image(systemName: "plus.magnifyingglass")
                            .font(.system(size: 11))
                            .foregroundStyle(SwissPalette.Darkroom.ink)
                    }
                    .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                    .disabled(zoomScale >= 3.49)

                    if zoomScale > 1.01 || panOffset != .zero {
                        Button("Fit") {
                            resetZoom()
                        }
                        .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                        .foregroundStyle(SwissPalette.Darkroom.ink)
                    }
                }
            }

            GeometryReader { geo in
                ZStack {
                    Color.black.opacity(0.36)

                    if let nsImg = sourceNSImage {
                        let fittedSize = aspectFitSize(imageSize: nsImg.size, in: geo.size, inset: 14)

                        ZStack {
                            Image(nsImage: nsImg)
                                .resizable()
                                .interpolation(.high)
                                .frame(width: fittedSize.width, height: fittedSize.height)
                                .overlay {
                                    opticalMeshOverlay(in: fittedSize)
                                }
                        }
                        .frame(width: fittedSize.width, height: fittedSize.height)
                        .scaleEffect(zoomScale)
                        .offset(panOffset)
                        .gesture(
                            DragGesture(minimumDistance: 4)
                                .onChanged { val in
                                    guard zoomScale > 1.01, activeHandle == nil else { return }
                                    panOffset = CGSize(
                                        width: panDragBase.width + val.translation.width,
                                        height: panDragBase.height + val.translation.height
                                    )
                                }
                                .onEnded { _ in
                                    panDragBase = panOffset
                                }
                        )
                        .simultaneousGesture(
                            MagnificationGesture()
                                .onChanged { val in
                                    let clamped = min(3.5, max(1.0, gestureZoomBase * val))
                                    zoomScale = clamped
                                    if clamped <= 1.01 {
                                        panOffset = .zero
                                        panDragBase = .zero
                                    }
                                }
                                .onEnded { _ in
                                    gestureZoomBase = zoomScale
                                }
                        )
                    } else {
                        SwissCrosshairPlaceholder()
                            .frame(width: geo.size.width, height: geo.size.height)
                    }

                    // 3x Precision Loupe (Magnifier) while dragging any handle
                    if let idx = activeHandle, idx < points.count, let cgImg = sourceCGImage {
                        let placeOnRight = points[idx].x < 0.5
                        precisionLoupeOverlay(cgImage: cgImg, handleIndex: idx)
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: placeOnRight ? .topTrailing : .topLeading)
                            .padding(14)
                            .allowsHitTesting(false)
                            .transition(.opacity.combined(with: .scale(scale: 0.92)))
                    }
                }
                .clipped()
            }
            .frame(minHeight: 540)
            .overlay(Rectangle().stroke(SwissPalette.Darkroom.rule, lineWidth: 1))
        }
    }

    // MARK: - Output Preview Pane (Supports Dual Spread Left/Right Preview)

    private var outputPreviewPane: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                SwissSectionLabel(
                    code: "OUTPUT",
                    title: isTenPointMode ? "見開き仕上げプレビュー" : "仕上げプレビュー",
                    darkSurface: true
                )
                Spacer()
                if isCalibration {
                    Text(currentBindingDirection == "r2l" ? "右綴じ (R2L)" : "左綴じ (L2R)")
                        .font(SwissType.ui(10, weight: .medium))
                        .foregroundStyle(SwissPalette.Darkroom.muted)
                } else if let page = currentPage {
                    Text(page.is_color ? "カラー" : "グレー")
                        .font(SwissType.ui(10, weight: .medium))
                        .foregroundStyle(SwissPalette.Darkroom.muted)
                }
            }

            GeometryReader { geo in
                ZStack {
                    Color(white: 0.96)

                    if isCalibration {
                        calibrationOutputContent
                            .padding(8)
                    } else if isTenPointMode, let page = currentPage {
                        spreadPageOutputContent(primary: page, sibling: pairedPage)
                            .padding(8)
                    } else if let page = currentPage {
                        if let rpath = page.rendered_path {
                            AsyncThumbnailView(
                                path: rpath,
                                maxPixelSize: 1600,
                                cacheVersion: appState.cacheVersion(for: page.id)
                            )
                            .padding(8)
                        } else {
                            Text("未処理")
                                .font(SwissType.monoLabel(11))
                                .foregroundStyle(.gray)
                        }
                    }

                    // Crisp 1px optical scanline sweep while replaying
                    if appState.isBusy && !reduceMotion {
                        VStack(spacing: 0) {
                            LinearGradient(
                                colors: [SwissPalette.Darkroom.orange.opacity(0.0), SwissPalette.Darkroom.orange.opacity(0.20)],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                            .frame(height: 30)
                            Rectangle()
                                .fill(SwissPalette.Darkroom.orange)
                                .frame(height: 1.5)
                        }
                        .offset(y: (scanlineProgress - 0.5) * geo.size.height)
                        .allowsHitTesting(false)
                        .onAppear {
                            scanlineProgress = -0.1
                            withAnimation(.easeInOut(duration: 0.9).repeatForever(autoreverses: true)) {
                                scanlineProgress = 1.0
                            }
                        }
                        .onDisappear {
                            scanlineProgress = 0.0
                        }
                    }
                }
            }
            .frame(minHeight: 540)
            .overlay(Rectangle().stroke(SwissPalette.Darkroom.rule, lineWidth: 1))
        }
    }

    @ViewBuilder
    private var calibrationOutputContent: some View {
        let paths = appState.calibrationPreviewPaths
        if paths.isEmpty {
            Text("プレビュー未生成")
                .font(SwissType.monoLabel(11))
                .foregroundStyle(.gray)
        } else if paths.count >= 2 {
            // Order visually Left -> Right according to binding direction
            let isR2L = (currentBindingDirection == "r2l")
            let leftPath = isR2L ? paths[1] : paths[0]
            let rightPath = isR2L ? paths[0] : paths[1]
            let leftLabel = isR2L ? "左ページ (後)" : "左ページ (先)"
            let rightLabel = isR2L ? "右ページ (先)" : "右ページ (後)"

            HStack(spacing: 8) {
                previewPageTile(path: leftPath, label: leftLabel, cacheVersion: appState.calibrationCacheVersion)
                previewPageTile(path: rightPath, label: rightLabel, cacheVersion: appState.calibrationCacheVersion)
            }
        } else {
            previewPageTile(path: paths[0], label: "プレビュー", cacheVersion: appState.calibrationCacheVersion)
        }
    }

    @ViewBuilder
    private func spreadPageOutputContent(primary: PageItem, sibling: PageItem?) -> some View {
        if let sib = sibling {
            let first = (primary.split_side == "spread_first") ? primary : sib
            let second = (primary.split_side == "spread_first") ? sib : primary
            let isR2L = (currentBindingDirection == "r2l")
            let leftPage = isR2L ? second : first
            let rightPage = isR2L ? first : second

            HStack(spacing: 8) {
                previewPageTile(
                    path: leftPage.rendered_path,
                    label: String(format: "L · P.%03d", leftPage.page_index + 1),
                    cacheVersion: appState.cacheVersion(for: leftPage.id)
                )
                previewPageTile(
                    path: rightPage.rendered_path,
                    label: String(format: "R · P.%03d", rightPage.page_index + 1),
                    cacheVersion: appState.cacheVersion(for: rightPage.id)
                )
            }
        } else {
            previewPageTile(
                path: primary.rendered_path,
                label: String(format: "P.%03d", primary.page_index + 1),
                cacheVersion: appState.cacheVersion(for: primary.id)
            )
        }
    }

    private func previewPageTile(path: String?, label: String, cacheVersion: Int) -> some View {
        VStack(spacing: 4) {
            ZStack {
                Color.white
                if let path, !path.isEmpty {
                    AsyncThumbnailView(
                        path: path,
                        maxPixelSize: 1400,
                        cacheVersion: cacheVersion
                    )
                    .padding(4)
                } else {
                    Text("未処理")
                        .font(SwissType.monoLabel(10))
                        .foregroundStyle(.gray)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .overlay(Rectangle().stroke(Color.black.opacity(0.12), lineWidth: 1))

            Text(label)
                .font(SwissType.monoLabel(9.5, weight: .semibold))
                .foregroundStyle(Color.black.opacity(0.65))
        }
    }

    // MARK: - Bottom Instrument Dock

    private var bottomDock: some View {
        HStack(spacing: 14) {
            SwissSegmentedControl(
                selection: $toneMode,
                options: [
                    SwissSegmentedOption("auto", title: "自動"),
                    SwissSegmentedOption("color", title: "カラー"),
                    SwissSegmentedOption("gray", title: "グレー"),
                    SwissSegmentedOption("bw", title: "白黒"),
                ],
                darkSurface: true,
                compact: true
            )
            .frame(width: 268)

            Button {
                removeFingers.toggle()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: removeFingers ? "hand.raised.slash.fill" : "hand.raised")
                    Text(removeFingers ? "指消し ON" : "指消し OFF")
                }
                .foregroundStyle(removeFingers ? SwissPalette.Darkroom.orange : SwissPalette.Darkroom.muted)
            }
            .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))

            Button {
                resetSpinAngle -= 360
                withAnimation(SwissMotion.resolve(SwissMotion.detent, reduceMotion: reduceMotion)) {
                    loadInitialPoints()
                }
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "arrow.counterclockwise")
                        .rotationEffect(.degrees(resetSpinAngle))
                        .animation(SwissMotion.resolve(SwissMotion.instrument, reduceMotion: reduceMotion), value: resetSpinAngle)
                    Text("リセット")
                }
                .foregroundStyle(SwissPalette.Darkroom.ink)
            }
            .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))

            Spacer()

            HStack(spacing: 8) {
                Text("湾曲")
                    .font(SwissType.ui(10, weight: .medium))
                    .foregroundStyle(SwissPalette.Darkroom.muted)
                Text(liveCurvature > 0.04 ? "強め" : "標準")
                    .font(SwissType.ui(10.5, weight: .semibold))
                    .foregroundStyle(liveCurvature > 0.04 ? SwissPalette.Darkroom.orange : SwissPalette.Darkroom.ink)
                Text(String(format: "(%.3f)", liveCurvature))
                    .font(SwissType.monoDigits(10))
                    .foregroundStyle(SwissPalette.Darkroom.muted)
                    .contentTransition(.numericText())
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(SwissPalette.Darkroom.surface)
            .overlay(Rectangle().stroke(SwissPalette.Darkroom.rule, lineWidth: 1))

            if isCalibration {
                Button {
                    let payload = points.map { [Double($0.x), Double($0.y)] }
                    Task {
                        await appState.updateCalibrationPreview(
                            tenPoints: isTenPointMode ? payload : nil,
                            sixPoints: isTenPointMode ? nil : payload,
                            toneMode: toneMode,
                            removeFingers: removeFingers
                        )
                    }
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "arrow.triangle.2.circlepath")
                        Text(appState.isBusy ? "更新中..." : "プレビュー更新")
                    }
                }
                .buttonStyle(SwissButtonStyle(variant: .secondary))
                .disabled(appState.isBusy)

                Button {
                    let payload = points.map { [Double($0.x), Double($0.y)] }
                    Task {
                        await appState.commitCalibrationAndRun(
                            tenPoints: isTenPointMode ? payload : nil,
                            sixPoints: isTenPointMode ? nil : payload,
                            toneMode: toneMode,
                            removeFingers: removeFingers
                        )
                    }
                } label: {
                    HStack(spacing: 7) {
                        Text(appState.isBusy ? "処理中..." : "この設定で全ページ一括処理を開始")
                        SwissKeycap(text: "⌘↩", onDarkSurface: true)
                    }
                }
                .buttonStyle(SwissButtonStyle(variant: .primary))
                .keyboardShortcut(.return, modifiers: [.command])
                .disabled(appState.isBusy)
            } else if let page = currentPage {
                Button {
                    let payload = points.map { [Double($0.x), Double($0.y)] }
                    Task {
                        if isTenPointMode {
                            await appState.replaySpread(
                                pageId: page.id,
                                tenPointsNorm: payload,
                                toneMode: toneMode,
                                removeFingers: removeFingers
                            )
                        } else {
                            await appState.replayPage(
                                pageId: page.id,
                                sixPointsNorm: payload,
                                toneMode: toneMode,
                                removeFingers: removeFingers
                            )
                        }
                    }
                } label: {
                    HStack(spacing: 7) {
                        Text(appState.isBusy ? "処理中..." : (isTenPointMode ? "左右ページに適用" : "適用して反映"))
                        SwissKeycap(text: "⌘↩", onDarkSurface: true)
                    }
                }
                .buttonStyle(SwissButtonStyle(variant: .primary))
                .keyboardShortcut(.return, modifiers: [.command])
                .disabled(appState.isBusy)
            }
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 12)
        .background(SwissPalette.Darkroom.dock)
    }

    // MARK: - 3x Precision Loupe (Magnifier)

    @ViewBuilder
    private func precisionLoupeOverlay(cgImage: CGImage, handleIndex: Int) -> some View {
        let pt = points[handleIndex]
        let accent = handleAccentColor(for: handleIndex)
        let imgW = CGFloat(cgImage.width)
        let imgH = CGFloat(cgImage.height)
        // ~3x-4x magnification crop around dragged point
        let cropSide = max(80, min(imgW, imgH) * 0.11)
        let cx = pt.x * imgW
        let cy = pt.y * imgH
        let cropX = max(0, min(imgW - cropSide, cx - cropSide * 0.5))
        let cropY = max(0, min(imgH - cropSide, cy - cropSide * 0.5))
        let cropRect = CGRect(x: cropX, y: cropY, width: min(cropSide, imgW), height: min(cropSide, imgH))

        // Offset of actual point inside the clamped crop rect (so crosshair tracks accurately even near image edges!)
        let relX = (cx - cropRect.minX) / max(1, cropRect.width)
        let relY = (cy - cropRect.minY) / max(1, cropRect.height)

        let loupeSize: CGFloat = 168

        VStack(spacing: 0) {
            ZStack {
                if let cropped = cgImage.cropping(to: cropRect) {
                    Image(nsImage: NSImage(cgImage: cropped, size: NSSize(width: cropped.width, height: cropped.height)))
                        .resizable()
                        .interpolation(.high)
                        .frame(width: loupeSize, height: loupeSize)
                } else {
                    Color.black
                }

                // Optical crosshairs locked to exact handle pixel
                Canvas { ctx, size in
                    let px = relX * size.width
                    let py = relY * size.height
                    let gap: CGFloat = 6

                    var hLine = Path()
                    hLine.move(to: CGPoint(x: 0, y: py))
                    hLine.addLine(to: CGPoint(x: max(0, px - gap), y: py))
                    hLine.move(to: CGPoint(x: min(size.width, px + gap), y: py))
                    hLine.addLine(to: CGPoint(x: size.width, y: py))

                    var vLine = Path()
                    vLine.move(to: CGPoint(x: px, y: 0))
                    vLine.addLine(to: CGPoint(x: px, y: max(0, py - gap)))
                    vLine.move(to: CGPoint(x: px, y: min(size.height, py + gap)))
                    vLine.addLine(to: CGPoint(x: px, y: size.height))

                    ctx.stroke(hLine, with: .color(Color.black.opacity(0.65)), lineWidth: 2.2)
                    ctx.stroke(vLine, with: .color(Color.black.opacity(0.65)), lineWidth: 2.2)
                    ctx.stroke(hLine, with: .color(accent.opacity(0.95)), lineWidth: 1.0)
                    ctx.stroke(vLine, with: .color(accent.opacity(0.95)), lineWidth: 1.0)

                    let reticleRect = CGRect(x: px - gap, y: py - gap, width: gap * 2, height: gap * 2)
                    ctx.stroke(Path(ellipseIn: reticleRect), with: .color(Color.black.opacity(0.7)), lineWidth: 2.2)
                    ctx.stroke(Path(ellipseIn: reticleRect), with: .color(accent), lineWidth: 1.2)
                }
                .frame(width: loupeSize, height: loupeSize)
            }
            .frame(width: loupeSize, height: loupeSize)
            .clipped()

            HStack {
                Text(handleIndex < activePointLabels.count ? activePointLabels[handleIndex] : "")
                    .font(SwissType.ui(9.5, weight: .semibold))
                    .foregroundStyle(accent)
                    .lineLimit(1)
                Spacer(minLength: 4)
                Text(String(format: "%.3f, %.3f", pt.x, pt.y))
                    .font(SwissType.monoDigits(9, weight: .medium))
                    .foregroundStyle(SwissPalette.Darkroom.ink)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .frame(width: loupeSize)
            .background(Color.black.opacity(0.88))
        }
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(accent.opacity(0.85), lineWidth: 1.5)
        )
        .shadow(color: Color.black.opacity(0.65), radius: 12, y: 4)
    }

    // MARK: - Optical Mesh Overlay (10-Point Spread & 6-Point Single)

    private func handleAccentColor(for idx: Int) -> Color {
        if isTenPointMode {
            if idx == 2 || idx == 7 { return Self.spineCyan }
            if idx == 1 || idx == 3 || idx == 6 || idx == 8 { return SwissPalette.Darkroom.orange }
            return .white
        }
        return (idx == 1 || idx == 4) ? SwissPalette.Darkroom.orange : .white
    }

    private func isArchHandle(_ idx: Int) -> Bool {
        if isTenPointMode {
            return idx == 1 || idx == 3 || idx == 6 || idx == 8
        }
        return idx == 1 || idx == 4
    }

    private func isSpineHandle(_ idx: Int) -> Bool {
        isTenPointMode && (idx == 2 || idx == 7)
    }

    @ViewBuilder
    private func opticalMeshOverlay(in size: CGSize) -> some View {
        let pxPts = points.map { CGPoint(x: $0.x * size.width, y: $0.y * size.height) }
        let handleInvScale = 1.0 / max(1.0, sqrt(zoomScale))

        ZStack {
            Canvas { ctx, _ in
                let sampleCount = 41
                let guideStyle = StrokeStyle(lineWidth: 0.75 * handleInvScale, dash: [3, 4])

                if isTenPointMode, pxPts.count == 10 {
                    // Left half: [0, 1, 2] top, [5, 6, 7] bottom
                    // Right half: [2, 3, 4] top, [7, 8, 9] bottom
                    let lTop = evalAsymCurveArcLen(p0: pxPts[0], p1: pxPts[1], p2: pxPts[2], count: sampleCount)
                    let lBot = evalAsymCurveArcLen(p0: pxPts[5], p1: pxPts[6], p2: pxPts[7], count: sampleCount)
                    let rTop = evalAsymCurveArcLen(p0: pxPts[2], p1: pxPts[3], p2: pxPts[4], count: sampleCount)
                    let rBot = evalAsymCurveArcLen(p0: pxPts[7], p1: pxPts[8], p2: pxPts[9], count: sampleCount)

                    drawHalfMesh(ctx: &ctx, topCurve: lTop, botCurve: lBot, guideStyle: guideStyle, invScale: handleInvScale)
                    drawHalfMesh(ctx: &ctx, topCurve: rTop, botCurve: rBot, guideStyle: guideStyle, invScale: handleInvScale)

                    // Distinct cyan center spine line connecting point 2 and point 7
                    var spinePath = Path()
                    spinePath.move(to: pxPts[2])
                    spinePath.addLine(to: pxPts[7])
                    ctx.stroke(spinePath, with: .color(Color.black.opacity(0.6)), lineWidth: 4.0 * handleInvScale)
                    ctx.stroke(spinePath, with: .color(Self.spineCyan), lineWidth: 2.0 * handleInvScale)
                } else if pxPts.count == 6 {
                    let topCurve = evalAsymCurveArcLen(p0: pxPts[0], p1: pxPts[1], p2: pxPts[2], count: sampleCount)
                    let botCurve = evalAsymCurveArcLen(p0: pxPts[3], p1: pxPts[4], p2: pxPts[5], count: sampleCount)
                    drawHalfMesh(ctx: &ctx, topCurve: topCurve, botCurve: botCurve, guideStyle: guideStyle, invScale: handleInvScale)
                }
            }

            ForEach(0..<pxPts.count, id: \.self) { idx in
                let isArch = isArchHandle(idx)
                let isSpine = isSpineHandle(idx)
                let isActive = (activeHandle == idx)
                let dimmed = (activeHandle != nil && !isActive)
                let accent = handleAccentColor(for: idx)

                ZStack {
                    if isActive {
                        Circle()
                            .stroke(accent.opacity(0.8), lineWidth: 1.3)
                            .frame(width: 30, height: 30)
                            .transition(.scale(scale: 0.65).combined(with: .opacity))
                    }

                    if isSpine {
                        // Cyan center spine reticle
                        Circle()
                            .fill(Self.spineCyan)
                            .frame(width: 14, height: 14)
                            .overlay(Circle().stroke(Color.white, lineWidth: 1.6))
                            .overlay(
                                Rectangle()
                                    .fill(Color.black.opacity(0.75))
                                    .frame(width: 2, height: 7)
                            )
                            .shadow(color: Color.black.opacity(0.55), radius: 2, y: 1)
                    } else if isArch {
                        // Precision Braun-orange arch handle
                        Circle()
                            .fill(SwissPalette.Darkroom.orange)
                            .frame(width: 13, height: 13)
                            .overlay(Circle().stroke(Color.white, lineWidth: 1.5))
                            .shadow(color: Color.black.opacity(0.45), radius: 2, y: 1)
                    } else {
                        // Hollow Leica crosshair corner ring
                        Circle()
                            .fill(Color.black.opacity(0.35))
                            .frame(width: 14, height: 14)
                            .overlay(Circle().stroke(Color.white, lineWidth: 1.6))
                            .overlay(
                                Circle()
                                    .fill(Color.white)
                                    .frame(width: 2.5, height: 2.5)
                            )
                            .shadow(color: Color.black.opacity(0.45), radius: 2, y: 1)
                    }
                }
                .scaleEffect((isActive && !reduceMotion ? 1.12 : 1.0) * handleInvScale)
                // Enlarged 36x36pt hit target for effortless precision grabbing
                .frame(width: 36 * handleInvScale, height: 36 * handleInvScale)
                .contentShape(Rectangle())
                .opacity(dimmed ? 0.55 : 1.0)
                .animation(SwissMotion.resolve(SwissMotion.snappy, reduceMotion: reduceMotion), value: isActive)
                .position(pxPts[idx])
                .help(idx < activePointLabels.count ? activePointLabels[idx] : "")
                .highPriorityGesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { val in
                            if activeHandle != idx {
                                activeHandle = idx
                            }
                            let nx = max(0.0, min(1.0, val.location.x / max(1, size.width)))
                            let ny = max(0.0, min(1.0, val.location.y / max(1, size.height)))
                            points[idx] = CGPoint(x: nx, y: ny)
                        }
                        .onEnded { _ in
                            activeHandle = nil
                        }
                )
            }
        }
    }

    private func drawHalfMesh(
        ctx: inout GraphicsContext,
        topCurve: [CGPoint],
        botCurve: [CGPoint],
        guideStyle: StrokeStyle,
        invScale: CGFloat
    ) {
        let sampleCount = topCurve.count
        guard sampleCount >= 2, botCurve.count == sampleCount else { return }

        var outline = Path()
        outline.move(to: topCurve[0])
        for pt in topCurve.dropFirst() { outline.addLine(to: pt) }
        for pt in botCurve.reversed() { outline.addLine(to: pt) }
        outline.closeSubpath()

        ctx.stroke(outline, with: .color(Color.black.opacity(0.48)), lineWidth: 2.6 * invScale)
        ctx.stroke(outline, with: .color(Color.white.opacity(0.95)), lineWidth: 1.25 * invScale)

        // 3 interior horizontal guide curves (4x4 optical warp guide grid)
        for k in 1...3 {
            let v = CGFloat(k) / 4.0
            var hGuide = Path()
            for i in 0..<sampleCount {
                let tPt = topCurve[i]
                let bPt = botCurve[i]
                let pt = CGPoint(x: tPt.x + (bPt.x - tPt.x) * v, y: tPt.y + (bPt.y - tPt.y) * v)
                if i == 0 { hGuide.move(to: pt) } else { hGuide.addLine(to: pt) }
            }
            ctx.stroke(hGuide, with: .color(Color.white.opacity(0.36)), style: guideStyle)
        }

        // 3 interior vertical guide lines
        for k in 1...3 {
            let idx = k * (sampleCount - 1) / 4
            var vGuide = Path()
            vGuide.move(to: topCurve[idx])
            vGuide.addLine(to: botCurve[idx])
            ctx.stroke(vGuide, with: .color(Color.white.opacity(0.36)), style: guideStyle)
        }
    }

    // MARK: - Helpers & State Sync

    private func loadInitialPoints() {
        if isCalibration {
            toneMode = appState.calibrationDraft?.toneMode ?? "auto"
            removeFingers = appState.calibrationDraft?.removeFingers ?? true
            if isTenPointMode {
                if appState.calibrationTenPoints.count == 10 {
                    points = appState.calibrationTenPoints.map {
                        CGPoint(x: max(0.0, min(1.0, $0[0])), y: max(0.0, min(1.0, $0[1])))
                    }
                } else {
                    points = defaultTenPoints()
                }
            } else {
                if appState.calibrationSixPoints.count == 6 {
                    points = appState.calibrationSixPoints.map {
                        CGPoint(x: max(0.0, min(1.0, $0[0])), y: max(0.0, min(1.0, $0[1])))
                    }
                } else {
                    points = defaultSixPoints()
                }
            }
        } else if let page = currentPage {
            toneMode = page.overrides?.tone_mode ?? "auto"
            removeFingers = page.overrides?.remove_fingers ?? appState.currentRemoveFingers
            if isTenPointMode {
                if let ten = page.ten_points_norm, ten.count == 10 {
                    points = ten.map {
                        CGPoint(x: max(0.0, min(1.0, $0[0])), y: max(0.0, min(1.0, $0[1])))
                    }
                } else {
                    points = defaultTenPoints()
                }
            } else {
                if page.six_points_norm.count == 6 {
                    points = page.six_points_norm.map {
                        CGPoint(x: max(0.0, min(1.0, $0[0])), y: max(0.0, min(1.0, $0[1])))
                    }
                } else {
                    points = defaultSixPoints()
                }
            }
        }
        initialPoints = points
        initialToneMode = toneMode
        initialRemoveFingers = removeFingers
    }

    private func defaultSixPoints() -> [CGPoint] {
        [
            CGPoint(x: 0.02, y: 0.02),
            CGPoint(x: 0.50, y: 0.02),
            CGPoint(x: 0.98, y: 0.02),
            CGPoint(x: 0.02, y: 0.98),
            CGPoint(x: 0.50, y: 0.98),
            CGPoint(x: 0.98, y: 0.98),
        ]
    }

    private func defaultTenPoints() -> [CGPoint] {
        [
            CGPoint(x: 0.03, y: 0.04),
            CGPoint(x: 0.26, y: 0.03),
            CGPoint(x: 0.50, y: 0.05),
            CGPoint(x: 0.74, y: 0.03),
            CGPoint(x: 0.97, y: 0.04),
            CGPoint(x: 0.03, y: 0.96),
            CGPoint(x: 0.26, y: 0.97),
            CGPoint(x: 0.50, y: 0.95),
            CGPoint(x: 0.74, y: 0.97),
            CGPoint(x: 0.97, y: 0.96),
        ]
    }

    private func loadHighResSourceImage() async {
        let key = sourceLoadKey
        guard let path = sourceImagePath, !path.isEmpty else {
            sourceCGImage = nil
            sourceNSImage = nil
            loadedSourceKey = ""
            return
        }
        if loadedSourceKey == key, sourceNSImage != nil {
            return
        }
        let decoded = await Task.detached(priority: .userInitiated) { () -> CGImage? in
            if Task.isCancelled { return nil }
            return ThumbnailCache.downsampleCGImage(atPath: path, maxPixelSize: 2400)?.0
        }.value
        if Task.isCancelled { return }
        if let cg = decoded {
            sourceCGImage = cg
            sourceNSImage = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
            loadedSourceKey = key
        }
    }

    private func aspectFitSize(imageSize: CGSize, in container: CGSize, inset: CGFloat) -> CGSize {
        let availW = max(1, container.width - inset * 2)
        let availH = max(1, container.height - inset * 2)
        guard imageSize.width > 0, imageSize.height > 0 else {
            return CGSize(width: availW, height: availH)
        }
        let scale = min(availW / imageSize.width, availH / imageSize.height)
        return CGSize(width: imageSize.width * scale, height: imageSize.height * scale)
    }

    private func adjustZoom(delta: CGFloat) {
        withAnimation(SwissMotion.resolve(SwissMotion.snappy, reduceMotion: reduceMotion)) {
            let next = min(3.5, max(1.0, zoomScale + delta))
            zoomScale = next
            gestureZoomBase = next
            if next <= 1.01 {
                panOffset = .zero
                panDragBase = .zero
            }
        }
    }

    private func resetZoom() {
        withAnimation(SwissMotion.resolve(SwissMotion.snappy, reduceMotion: reduceMotion)) {
            zoomScale = 1.0
            gestureZoomBase = 1.0
            panOffset = .zero
            panDragBase = .zero
        }
    }

    private func closeEditor() {
        if isCalibration {
            appState.showCalibrationSheet = false
        } else {
            appState.selectedPageForEdit = nil
        }
    }

    /// Optimized C¹ zero-overshoot asymmetric chord-coordinate curve (48/41 samples for 120Hz drag).
    private func evalAsymCurveArcLen(p0: CGPoint, p1: CGPoint, p2: CGPoint, count: Int = 41) -> [CGPoint] {
        let dx = p2.x - p0.x
        let dy = p2.y - p0.y
        let chordLen = max(1e-6, hypot(dx, dy))
        let etX = dx / chordLen
        let etY = dy / chordLen
        let enX = -etY
        let enY = etX

        let relX = p1.x - p0.x
        let relY = p1.y - p0.y
        let s = min(0.92, max(0.08, (relX * etX + relY * etY) / chordLen))
        let h = relX * enX + relY * enY

        let denseSteps = 48
        var dense = [CGPoint]()
        dense.reserveCapacity(denseSteps + 1)
        var cum = [CGFloat]()
        cum.reserveCapacity(denseSteps + 1)

        var totalLen: CGFloat = 0
        for i in 0...denseSteps {
            let u = CGFloat(i) / CGFloat(denseSteps)
            let n: CGFloat
            if u <= s {
                let r = u / s
                n = h * (2.0 * r - r * r)
            } else {
                let r = (u - s) / (1.0 - s)
                n = h * (1.0 - r * r)
            }
            let pt = CGPoint(
                x: p0.x + u * chordLen * etX + n * enX,
                y: p0.y + u * chordLen * etY + n * enY
            )
            if let prev = dense.last {
                totalLen += hypot(pt.x - prev.x, pt.y - prev.y)
            }
            dense.append(pt)
            cum.append(totalLen)
        }

        guard totalLen > 1e-6, count >= 2 else {
            return Array(repeating: p0, count: max(2, count))
        }

        var out = [CGPoint]()
        out.reserveCapacity(count)
        var seg = 0
        for j in 0..<count {
            let target = totalLen * CGFloat(j) / CGFloat(count - 1)
            while seg < denseSteps - 1 && cum[seg + 1] < target {
                seg += 1
            }
            let segLen = max(1e-6, cum[seg + 1] - cum[seg])
            let alpha = min(1.0, max(0.0, (target - cum[seg]) / segLen))
            let a = dense[seg]
            let b = dense[seg + 1]
            out.append(CGPoint(x: a.x + (b.x - a.x) * alpha, y: a.y + (b.y - a.y) * alpha))
        }
        return out
    }

    private func pickReplacementPhoto(for page: PageItem) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.image]
        if panel.runModal() == .OK, let url = panel.url {
            Task {
                await appState.replacePage(pageId: page.id, newSourceURL: url)
            }
        }
    }
}
