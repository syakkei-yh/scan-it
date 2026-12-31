import SwiftUI
import UniformTypeIdentifiers
import AppKit

struct MainContentView: View {
    @EnvironmentObject var appState: AppState
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var sidebarNS

    @State private var isDropTargeted = false
    @State private var hasRevealedGrid = true
    @State private var rotateSpinAngle: Double = 0
    @State private var showRerunConfirm = false
    @State private var showSlimConfirm = false
    @State private var projectPendingEdit: ProjectSummary? = nil
    @State private var projectPendingDelete: ProjectSummary? = nil
    @State private var pagePendingDelete: PageItem? = nil
    @FocusState private var gridFocused: Bool

    private let gridColumns = [GridItem(.adaptive(minimum: 184, maximum: 238), spacing: 0)]

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        let inspectorBinding = Binding<Bool>(
            get: { appState.isInspectorPresented && !appState.pages.isEmpty },
            set: { newVal in
                if !appState.pages.isEmpty {
                    appState.isInspectorPresented = newVal
                }
            }
        )

        NavigationSplitView {
            sidebar(p: p)
        } detail: {
            detailArea(p: p)
                .inspector(isPresented: inspectorBinding) {
                    inspectorPanel(p: p)
                        .inspectorColumnWidth(min: 256, ideal: 280, max: 328)
                }
        }
        .navigationTitle("Scan It!")
        .toolbar {
            if #available(macOS 26.0, *) {
                ToolbarItem(placement: .navigation) {
                    ScanItToolbarLogo()
                }
                .sharedBackgroundVisibility(.hidden)
            } else {
                ToolbarItem(placement: .navigation) {
                    ScanItToolbarLogo()
                }
            }

            ToolbarItem(placement: .principal) {
                Spacer()
            }

            ToolbarItemGroup(placement: .primaryAction) {
                Button {
                    appState.openPhotoPicker()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "photo.badge.plus")
                        Text("取り込む")
                    }
                }
                .keyboardShortcut("i", modifiers: [.command])
                .help("写真またはフォルダから新しい書籍を作成 (⌘I)")

                if appState.selectedProjectId != nil {
                    Menu {
                        Button {
                            showRerunConfirm = true
                        } label: {
                            Label("全ページを再処理…", systemImage: "arrow.clockwise")
                        }
                        .disabled(appState.isBusy || appState.pages.isEmpty)

                        Button {
                            showSlimConfirm = true
                        } label: {
                            Label("一時ファイルを整理して容量を解放…", systemImage: "internaldrive")
                        }
                        .disabled(appState.isBusy)

                        Divider()

                        if let proj = appState.currentProject {
                            Button {
                                projectPendingEdit = proj
                            } label: {
                                Label("書籍名・綴じ方向を変更…", systemImage: "pencil")
                            }
                            .disabled(appState.isBusy)

                            Button {
                                NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: proj.project_dir)
                            } label: {
                                Label("保存フォルダをFinderで開く", systemImage: "folder")
                            }
                        }
                    } label: {
                        Label("その他", systemImage: "ellipsis.circle")
                    }
                    .help("再処理・容量整理・書籍設定")

                    if !appState.pages.isEmpty {
                        Button {
                            withAnimation(SwissMotion.resolve(SwissMotion.instrument, reduceMotion: reduceMotion)) {
                                appState.isInspectorPresented.toggle()
                            }
                        } label: {
                            Label("検品パネル", systemImage: "sidebar.right")
                        }
                        .keyboardShortcut("i", modifiers: [.command, .option])
                        .help("ページ検品パネルを開閉 (⌥⌘I)")
                    }

                    Button {
                        appState.showExportSheet = true
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "square.and.arrow.up")
                            Text("書き出し")
                            SwissKeycap(text: "⌘E", onDarkSurface: true)
                        }
                    }
                    .buttonStyle(SwissButtonStyle(variant: .primary, compact: true))
                    .keyboardShortcut("e", modifiers: [.command])
                    .disabled(appState.isBusy || appState.pages.isEmpty)
                }
            }
        }
        .sheet(isPresented: $appState.showImportSheet) {
            if let probe = appState.pendingProbe {
                let firstPath = appState.pendingImportPaths.first ?? ""
                let firstURL = URL(fileURLWithPath: firstPath)
                let defaultTitle: String = {
                    guard !firstPath.isEmpty else { return "" }
                    var isDir: ObjCBool = false
                    if FileManager.default.fileExists(atPath: firstPath, isDirectory: &isDir), isDir.boolValue {
                        return firstURL.lastPathComponent
                    }
                    return firstURL.deletingLastPathComponent().lastPathComponent
                }()
                ImportCardView(probe: probe, defaultTitle: defaultTitle.isEmpty ? "新規スキャン書籍" : defaultTitle)
                    .environmentObject(appState)
            }
        }
        .sheet(item: $appState.selectedPageForEdit) { page in
            CurveEditorCanvas(page: page)
                .environmentObject(appState)
        }
        .sheet(isPresented: $appState.showCalibrationSheet) {
            CurveEditorCanvas(mode: .calibration)
                .environmentObject(appState)
        }
        .sheet(isPresented: $appState.showExportSheet) {
            ExportSheetView()
                .environmentObject(appState)
        }
        .sheet(item: $projectPendingEdit) { proj in
            BookMetaEditSheet(project: proj) { newTitle, newWriting, newBinding in
                Task {
                    await appState.updateProjectMeta(
                        projectId: proj.project_id,
                        title: newTitle,
                        writingMode: newWriting,
                        bindingDirection: newBinding
                    )
                }
            }
        }
        .sheet(isPresented: $appState.showHelpGuide) {
            HelpGuideSheet()
        }
        .alert("全ページを再処理しますか？", isPresented: $showRerunConfirm) {
            Button("再処理を実行") {
                Task { await appState.rerunSelectedProject() }
            }
            Button("キャンセル", role: .cancel) {}
        } message: {
            Text("「\(appState.currentTitle)」の全 \(appState.pages.count) ページに対して、ゆがみ補正と背景の白抜きをやり直します。ページ数が多い場合は数分かかることがあります。")
        }
        .alert("一時ファイルを整理しますか？", isPresented: $showSlimConfirm) {
            Button("整理を実行") {
                Task { await appState.slimCurrentProject() }
            }
            Button("キャンセル", role: .cancel) {}
        } message: {
            Text("処理中に作成された中間画像キャッシュを削除してMacの空き容量を増やします。元の写真ファイルや書き出し済みPDFは削除されません。")
        }
        .alert(
            "書籍を削除しますか？",
            isPresented: Binding(
                get: { projectPendingDelete != nil },
                set: { if !$0 { projectPendingDelete = nil } }
            )
        ) {
            Button("削除", role: .destructive) {
                if let proj = projectPendingDelete {
                    projectPendingDelete = nil
                    Task { await appState.deleteProject(projectId: proj.project_id) }
                }
            }
            Button("キャンセル", role: .cancel) { projectPendingDelete = nil }
        } message: {
            if let proj = projectPendingDelete {
                Text("「\(proj.title)」をScan It!の書庫から削除します。元の写真ファイルは削除されません。")
            }
        }
        .alert(
            "このページを削除しますか？",
            isPresented: Binding(
                get: { pagePendingDelete != nil },
                set: { if !$0 { pagePendingDelete = nil } }
            )
        ) {
            Button("ページを削除", role: .destructive) {
                if let pg = pagePendingDelete {
                    pagePendingDelete = nil
                    Task { await appState.deletePage(pageId: pg.id) }
                }
            }
            Button("キャンセル", role: .cancel) { pagePendingDelete = nil }
        } message: {
            if let pg = pagePendingDelete {
                Text("ページ \(String(format: "%03d", pg.page_index + 1)) をこの書籍から削除します。元の写真ファイルは削除されません。")
            }
        }
        .alert("エラー", isPresented: Binding(
            get: { appState.errorMessage != nil },
            set: { if !$0 { appState.errorMessage = nil } }
        )) {
            Button("OK") { appState.errorMessage = nil }
        } message: {
            Text(appState.errorMessage ?? "")
        }
        .background(p.canvasBg)
        // Subtle invisible key handlers for Swiss keyboard-first workflow
        .background {
            Group {
                Button("") { appState.selectAdjacentPage(delta: -1) }
                    .keyboardShortcut(.leftArrow, modifiers: [])
                Button("") { appState.selectAdjacentPage(delta: 1) }
                    .keyboardShortcut(.rightArrow, modifiers: [])
                Button("") { triggerRotateSelected() }
                    .keyboardShortcut("r", modifiers: [])
                Button("") { appState.openSelectedPageEditor() }
                    .keyboardShortcut(.return, modifiers: [])
            }
            .opacity(0)
            .allowsHitTesting(false)
            .frame(width: 0, height: 0)
        }
    }

    // MARK: - Sidebar (INDEX / 書庫 + SPEC / 仕様)

    private func sidebar(p: SwissPalette) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                SwissSectionLabel(code: "INDEX", title: "書庫")
                Text(String(format: "%02d", appState.projects.count))
                    .font(SwissType.monoDigits(9.5, weight: .semibold))
                    .foregroundStyle(p.inkTertiary)
                    .contentTransition(.numericText())
                Spacer()
                Button {
                    appState.openPhotoPicker()
                } label: {
                    HStack(spacing: 3) {
                        Image(systemName: "plus")
                            .font(.system(size: 9.5, weight: .semibold))
                        Text("新規")
                            .font(SwissType.ui(10.5, weight: .semibold))
                    }
                }
                .buttonStyle(SwissButtonStyle(variant: .secondary, compact: true))
                .disabled(appState.isBusy)
                .help("写真またはフォルダから新しい書籍を作成 (⌘I)")
            }
            .padding(.horizontal, 14)
            .padding(.top, 12)
            .padding(.bottom, 8)

            Rectangle().fill(p.ruleLine).frame(height: 1)

            ScrollView {
                LazyVStack(spacing: 0) {
                    if appState.projects.isEmpty {
                        VStack(alignment: .leading, spacing: 4) {
                            Text("書籍なし")
                                .font(SwissType.ui(12, weight: .medium))
                                .foregroundStyle(p.inkSecondary)
                            Text("写真フォルダを右エリアへドロップ")
                                .font(SwissType.ui(10.5))
                                .foregroundStyle(p.inkTertiary)
                        }
                        .padding(14)
                    } else {
                        ForEach(appState.projects) { proj in
                            let isSelected = (appState.selectedProjectId == proj.project_id)
                            SwissSidebarProjectRow(
                                project: proj,
                                isSelected: isSelected,
                                namespace: sidebarNS,
                                p: p,
                                onSelect: {
                                    withAnimation(SwissMotion.resolve(SwissMotion.detent, reduceMotion: reduceMotion)) {
                                        hasRevealedGrid = false
                                    }
                                    Task {
                                        await appState.selectProject(proj.project_id)
                                        withAnimation(SwissMotion.resolve(SwissMotion.instrument, reduceMotion: reduceMotion)) {
                                            hasRevealedGrid = true
                                        }
                                    }
                                },
                                onEditMeta: {
                                    projectPendingEdit = proj
                                },
                                onRevealInFinder: {
                                    NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: proj.project_dir)
                                },
                                onDelete: {
                                    projectPendingDelete = proj
                                }
                            )
                            Rectangle().fill(p.ruleSubtle).frame(height: 1)
                        }
                    }
                }
            }

            Rectangle().fill(p.ruleLine).frame(height: 1)

            // Concise user-facing book summary footer (memory gauge only if approaching limit)
            VStack(alignment: .leading, spacing: 8) {
                if appState.selectedProjectId != nil {
                    SwissSectionLabel(code: "BOOK", title: "選択中の書籍")

                    HStack {
                        Text("組方向")
                            .font(SwissType.ui(10.5))
                            .foregroundStyle(p.inkTertiary)
                        Spacer()
                        Text(appState.currentWritingMode == "vertical" ? "縦書き・右綴じ" : "横書き・左綴じ")
                            .font(SwissType.ui(10.5, weight: .medium))
                            .foregroundStyle(p.inkPrimary)
                    }

                    HStack {
                        Text("状態")
                            .font(SwissType.ui(10.5))
                            .foregroundStyle(p.inkTertiary)
                        Spacer()
                        HStack(spacing: 5) {
                            SwissStatusLED(
                                state: appState.isBusy ? .busy : (appState.needsReviewCount > 0 ? .warning : .ready),
                                size: 5
                            )
                            Text(
                                appState.isBusy
                                    ? "処理中"
                                    : (appState.pages.isEmpty
                                        ? "写真待ち"
                                        : (appState.needsReviewCount > 0 ? "要確認 \(appState.needsReviewCount) 件" : "書き出し可能"))
                            )
                            .font(SwissType.ui(10.5, weight: .semibold))
                            .foregroundStyle(appState.needsReviewCount > 0 ? p.signalOrange : p.inkPrimary)
                        }
                    }
                } else {
                    HStack(spacing: 6) {
                        SwissStatusLED(state: appState.isBusy ? .busy : .ready, size: 5)
                        Text(appState.isBusy ? "処理中…" : "準備完了")
                            .font(SwissType.ui(10.5, weight: .medium))
                            .foregroundStyle(p.inkSecondary)
                        Spacer()
                    }
                }

                if appState.memoryFootprintMB > 2400 {
                    SwissMicroMeter(
                        label: "メモリ使用量（高負荷）",
                        valueText: String(format: "%.0f MB", appState.memoryFootprintMB),
                        fraction: appState.memoryFootprintMB / 3072.0,
                        accent: p.signalOrange
                    )
                }
            }
            .padding(14)
            .background(p.chromeBg.opacity(0.65))
        }
        .background(p.chromeBg)
        .navigationSplitViewColumnWidth(min: 208, ideal: 236, max: 270)
    }

    // MARK: - Detail Area (Telemetry Strip + Swiss 1px Proof Grid)

    private func detailArea(p: SwissPalette) -> some View {
        VStack(spacing: 0) {
            // Precision instrument header bar
            HStack(spacing: 14) {
                if !appState.pages.isEmpty {
                    SwissSegmentedControl(
                        selection: $appState.onlyNeedsReview,
                        options: [
                            SwissSegmentedOption(false, title: "すべて", count: appState.pages.count),
                            SwissSegmentedOption(true, title: "要確認", count: appState.needsReviewCount),
                        ],
                        compact: true
                    )
                    .frame(width: 244)
                } else {
                    SwissSectionLabel(code: "SHEET", title: "校正グリッド")
                }

                Spacer()

                HStack(spacing: 7) {
                    SwissStatusLED(
                        state: appState.isBusy ? .busy : (appState.needsReviewCount > 0 ? .warning : .ready),
                        size: 5.5
                    )
                    Text(appState.statusMessage)
                        .font(SwissType.monoLabel(10.5))
                        .foregroundStyle(p.inkSecondary)
                        .lineLimit(1)
                        .contentTransition(.opacity)
                }

                if appState.isBusy && appState.batchTotal > 0 {
                    Text(String(format: "%02d/%02d", appState.batchDone, appState.batchTotal))
                        .font(SwissType.monoDigits(10.5, weight: .semibold))
                        .foregroundStyle(p.signalOrange)
                        .contentTransition(.numericText())
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 9)
            .background(p.chromeBg.opacity(0.55))

            // Razor-thin rule (becomes live optical progress bar while busy)
            if appState.isBusy {
                let ratio = appState.batchTotal > 0
                    ? Double(appState.batchDone) / Double(appState.batchTotal)
                    : nil
                SwissTelemetryBar(progress: ratio, isBusy: true)
                    .transition(.opacity)
            } else {
                Rectangle().fill(p.ruleLine).frame(height: 1)
            }

            if appState.pages.isEmpty {
                swissDropZone(p: p)
            } else if appState.visiblePages.isEmpty {
                VStack(spacing: 10) {
                    Image(systemName: "checkmark.square")
                        .font(.system(size: 32, weight: .light))
                        .foregroundStyle(p.statusGreen)
                    Text("要確認ページはありません")
                        .font(SwissType.ui(13.5, weight: .medium))
                        .foregroundStyle(p.inkPrimary)
                    Text("すべてのページが基準値をクリアしています。")
                        .font(SwissType.ui(11.5))
                        .foregroundStyle(p.inkSecondary)
                    Button("全ページを表示") {
                        withAnimation(SwissMotion.resolve(SwissMotion.detent, reduceMotion: reduceMotion)) {
                            appState.onlyNeedsReview = false
                        }
                    }
                    .buttonStyle(SwissButtonStyle(variant: .secondary, compact: true))
                    .padding(.top, 4)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(p.canvasBg)
                .transition(.opacity)
            } else {
                ScrollView {
                    LazyVGrid(columns: gridColumns, spacing: 0) {
                        ForEach(appState.visiblePages) { page in
                            SwissPageCell(
                                page: page,
                                isSelected: appState.selectedPage?.id == page.id,
                                isRecentlyUpdated: appState.lastUpdatedPageId == page.id,
                                cacheVersion: appState.cacheVersion(for: page.id),
                                revealIndex: page.page_index,
                                revealed: hasRevealedGrid,
                                p: p,
                                onSelect: {
                                    withAnimation(SwissMotion.resolve(SwissMotion.tactile, reduceMotion: reduceMotion)) {
                                        appState.selectPage(page.id)
                                    }
                                    gridFocused = true
                                },
                                onOpenEditor: {
                                    appState.selectPage(page.id)
                                    appState.selectedPageForEdit = page
                                },
                                onRotate: {
                                    let nextRot = (page.effectiveRotationDeg + 90) % 360
                                    Task {
                                        await appState.replayPage(
                                            pageId: page.id,
                                            sixPointsNorm: nil,
                                            toneMode: nil,
                                            rotationDeg: nextRot
                                        )
                                    }
                                },
                                onMarkReviewed: {
                                    Task { await appState.markPageReviewed(pageId: page.id) }
                                },
                                onDelete: {
                                    pagePendingDelete = page
                                }
                            )
                            .equatable()
                        }
                    }
                    .background(p.canvasBg)
                }
                .background(p.canvasBg)
                .focusable()
                .focused($gridFocused)
                .onAppear {
                    if !hasRevealedGrid {
                        withAnimation(SwissMotion.resolve(SwissMotion.instrument, reduceMotion: reduceMotion)) {
                            hasRevealedGrid = true
                        }
                    }
                }
                .onChange(of: appState.onlyNeedsReview) { _, _ in
                    hasRevealedGrid = false
                    withAnimation(SwissMotion.resolve(SwissMotion.instrument, reduceMotion: reduceMotion)) {
                        hasRevealedGrid = true
                    }
                }
            }
        }
        .background(p.canvasBg)
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            handleDrop(providers)
        }
    }

    // MARK: - Magnetic Optical Drop Zone (Empty State)

    private func swissDropZone(p: SwissPalette) -> some View {
        let inset: CGFloat = isDropTargeted ? 26 : 0
        let bracketColor = isDropTargeted ? p.signalOrange : p.ruleLine

        return ZStack {
            // Subtle architectural drafting reticle
            GeometryReader { geo in
                let w = max(240, min(520, geo.size.width * 0.62))
                let h = max(210, min(320, geo.size.height * 0.56))
                let cx = geo.size.width * 0.5
                let cy = geo.size.height * 0.5
                let rect = CGRect(
                    x: cx - w * 0.5 + inset,
                    y: cy - h * 0.5 + inset,
                    width: max(120, w - inset * 2),
                    height: max(120, h - inset * 2)
                )

                Path { path in
                    let len: CGFloat = 22
                    // Top-left
                    path.move(to: CGPoint(x: rect.minX, y: rect.minY + len))
                    path.addLine(to: CGPoint(x: rect.minX, y: rect.minY))
                    path.addLine(to: CGPoint(x: rect.minX + len, y: rect.minY))
                    // Top-right
                    path.move(to: CGPoint(x: rect.maxX - len, y: rect.minY))
                    path.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))
                    path.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + len))
                    // Bottom-left
                    path.move(to: CGPoint(x: rect.minX, y: rect.maxY - len))
                    path.addLine(to: CGPoint(x: rect.minX, y: rect.maxY))
                    path.addLine(to: CGPoint(x: rect.minX + len, y: rect.maxY))
                    // Bottom-right
                    path.move(to: CGPoint(x: rect.maxX - len, y: rect.maxY))
                    path.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
                    path.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY - len))
                }
                .stroke(bracketColor, lineWidth: isDropTargeted ? 2 : 1.25)
                .animation(SwissMotion.resolve(SwissMotion.tactile, reduceMotion: reduceMotion), value: isDropTargeted)
            }

            VStack(spacing: 14) {
                HStack(spacing: 6) {
                    Text("SCAN IT!")
                        .font(SwissType.monoLabel(10, weight: .bold))
                        .tracking(2.0)
                        .foregroundStyle(isDropTargeted ? p.signalOrange : p.inkSecondary)
                    Circle()
                        .fill(isDropTargeted ? p.signalOrange : p.inkTertiary)
                        .frame(width: 4, height: 4)
                    Text("DROP ZONE")
                        .font(SwissType.monoLabel(10, weight: .medium))
                        .tracking(1.6)
                        .foregroundStyle(p.inkTertiary)
                }

                Image(systemName: "doc.viewfinder")
                    .font(.system(size: 40, weight: .ultraLight))
                    .foregroundStyle(isDropTargeted ? p.signalOrange : p.inkPrimary)
                    .scaleEffect(isDropTargeted && !reduceMotion ? 1.08 : 1.0)
                    .animation(SwissMotion.resolve(SwissMotion.tactile, reduceMotion: reduceMotion), value: isDropTargeted)

                Text(isDropTargeted ? "ドロップして写真を取り込む" : "本の写真またはフォルダをここへドロップ")
                    .font(SwissType.ui(15, weight: .semibold))
                    .foregroundStyle(p.inkPrimary)

                Text("HEIC · JPEG · PNG 対応 — ゆがみ補正・背景の白抜き・文字認識を自動で行います")
                    .font(SwissType.ui(11.5))
                    .foregroundStyle(p.inkSecondary)

                HStack(spacing: 14) {
                    Label("1ページ撮り・見開き撮り対応", systemImage: "book.pages")
                    Label("ファイル名・撮影順に自動整列", systemImage: "arrow.up.arrow.down")
                    Label("元写真は複製せず参照", systemImage: "link")
                }
                .font(SwissType.ui(10.5))
                .foregroundStyle(p.inkTertiary)
                .padding(.top, 2)

                Button {
                    appState.openPhotoPicker()
                } label: {
                    HStack(spacing: 7) {
                        Text("Finderから写真を選ぶ...")
                        SwissKeycap(text: "⌘I", onDarkSurface: true)
                    }
                }
                .buttonStyle(SwissButtonStyle(variant: .primary))
                .padding(.top, 6)
            }
            .padding(28)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(isDropTargeted ? p.signalOrangeSoft.opacity(0.45) : p.canvasBg)
        .animation(SwissMotion.resolve(.easeOut(duration: 0.16), reduceMotion: reduceMotion), value: isDropTargeted)
    }

    // MARK: - Native Right Inspector (.inspector)

    @ViewBuilder
    private func inspectorPanel(p: SwissPalette) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                SwissSectionLabel(code: "INSPECT", title: "ページ検品")
                Spacer()
                if let sel = appState.selectedPage {
                    Text(String(format: "%03d / %03d", sel.page_index + 1, appState.pages.count))
                        .font(SwissType.monoDigits(10, weight: .semibold))
                        .foregroundStyle(p.inkPrimary)
                        .contentTransition(.numericText())
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 12)

            Rectangle().fill(p.ruleLine).frame(height: 1)

            if let page = appState.selectedPage {
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        // Crisp specimen preview frame
                        ZStack {
                            p.cardBg
                            AsyncThumbnailView(
                                path: page.thumb_path ?? page.rendered_path,
                                maxPixelSize: 560,
                                cacheVersion: appState.cacheVersion(for: page.id)
                            )
                            .padding(10)
                        }
                        .frame(maxWidth: .infinity)
                        .frame(height: 224)
                        .overlay(
                            Rectangle()
                                .stroke(page.needs_review ? p.signalOrange : p.ruleLine, lineWidth: page.needs_review ? 1.5 : 1)
                        )
                        .contentShape(Rectangle())
                        .onTapGesture {
                            appState.selectedPageForEdit = page
                        }

                        // Status & review reasons
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 6) {
                                SwissStatusLED(state: page.needs_review ? .warning : .ready, size: 6)
                                Text(page.needs_review ? "要確認" : "基準クリア")
                                    .font(SwissType.ui(11.5, weight: .semibold))
                                    .foregroundStyle(page.needs_review ? p.signalOrange : p.statusGreen)
                                Spacer()
                                Text(page.is_color ? "カラー" : "グレー")
                                    .font(SwissType.ui(10, weight: .semibold))
                                    .foregroundStyle(p.inkSecondary)
                            }
                            if !page.review_reasons.isEmpty {
                                ForEach(page.review_reasons, id: \.self) { reason in
                                    Text("· \(reason)")
                                        .font(SwissType.ui(10.5))
                                        .foregroundStyle(p.signalOrange)
                                }
                            }
                            if page.needs_review {
                                Button {
                                    Task { await appState.markPageReviewed(pageId: page.id) }
                                } label: {
                                    HStack(spacing: 5) {
                                        Image(systemName: "checkmark.circle")
                                        Text("問題なし（確認済みにする）")
                                    }
                                    .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(SwissButtonStyle(variant: .secondary, compact: true))
                                .disabled(appState.isBusy)
                                .padding(.top, 4)
                            }
                        }

                        Rectangle().fill(p.ruleSubtle).frame(height: 1)

                        // Human-readable quality gauges
                        VStack(spacing: 12) {
                            let curv = page.curvature_score ?? 0.0
                            let curvStatus = curv > 0.04 ? "やや強い" : "良好"
                            SwissMicroMeter(
                                label: "ページの湾曲",
                                valueText: "\(curvStatus) (\(String(format: "%.3f", curv)))",
                                fraction: curv / 0.08,
                                accent: curv > 0.04 ? p.signalOrange : p.statusGreen
                            )
                            let sharp = page.sharpness_score ?? 0.0
                            let sharpLow = sharp < 350
                            let sharpStatus = sharpLow ? "ピンボケ傾向" : "良好"
                            SwissMicroMeter(
                                label: "文字の鮮明さ",
                                valueText: sharpStatus,
                                fraction: min(1.0, sharp / 600.0),
                                accent: sharpLow ? p.signalOrange : p.statusGreen
                            )
                            .help(String(format: "鮮明度スコア: %.0f", sharp))
                        }

                        Rectangle().fill(p.ruleSubtle).frame(height: 1)

                        // Quick metadata rows (human-readable Japanese labels)
                        let effRF = page.overrides?.remove_fingers ?? appState.currentRemoveFingers
                        let fingerLabel: String = {
                            if page.isFingerRemoved { return "自動除去済み" }
                            if page.overrides?.remove_fingers == false || (!appState.currentRemoveFingers && page.overrides?.remove_fingers == nil) { return "オフ" }
                            return "検出なし"
                        }()
                        let fingerAccent: Color? = {
                            if page.isFingerRemoved { return p.statusGreen }
                            if !effRF { return p.inkSecondary }
                            return nil
                        }()
                        let dewarpLabel: String = {
                            if page.dewarp_mode == "manual_6pt" || page.dewarp_mode == "manual_10pt" { return "手動補正" }
                            if page.dewarp_mode == "spread_10pt" { return "見開き10点補正" }
                            return "自動補正"
                        }()
                        VStack(spacing: 7) {
                            specRow("回転", "\(page.effectiveRotationDeg)°", p: p)
                            specRow("ゆがみ補正", dewarpLabel, p: p)
                            specRow("指消し", fingerLabel, p: p, accent: fingerAccent)
                            specRow("文字認識", page.has_ocr ? "認識済み" : "書き出し時に実行", p: p, accent: page.has_ocr ? p.statusGreen : p.inkSecondary)
                        }

                        Rectangle().fill(p.ruleSubtle).frame(height: 1)

                        // Tactile action buttons
                        VStack(spacing: 8) {
                            Button {
                                appState.selectedPageForEdit = page
                            } label: {
                                HStack {
                                    Image(systemName: "viewfinder")
                                    Text("ゆがみ・色味を手動補正")
                                    Spacer()
                                    SwissKeycap(text: "↩", onDarkSurface: true)
                                }
                            }
                            .buttonStyle(SwissButtonStyle(variant: .primary))

                            HStack(spacing: 8) {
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
                                        Text("90°")
                                        SwissKeycap(text: "R")
                                    }
                                    .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(SwissButtonStyle(variant: .secondary, compact: true))
                                .disabled(appState.isBusy)

                                Button {
                                    pickReplacementPhoto(for: page.id)
                                } label: {
                                    HStack(spacing: 5) {
                                        Image(systemName: "photo.on.rectangle")
                                        Text("差替")
                                    }
                                    .frame(maxWidth: .infinity)
                                }
                                .buttonStyle(SwissButtonStyle(variant: .secondary, compact: true))
                                .disabled(appState.isBusy)
                            }

                            // Quick color/gray tone override
                            VStack(alignment: .leading, spacing: 6) {
                                Text("色味切替")
                                    .font(SwissType.ui(10, weight: .semibold))
                                    .foregroundStyle(p.inkTertiary)
                                HStack(spacing: 4) {
                                    ForEach([("auto", "自動"), ("color", "カラー"), ("gray", "グレー"), ("bw", "白黒")], id: \.0) { code, label in
                                        Button(label) {
                                            Task {
                                                await appState.replayPage(
                                                    pageId: page.id,
                                                    sixPointsNorm: nil,
                                                    toneMode: code
                                                )
                                            }
                                        }
                                        .buttonStyle(SwissButtonStyle(variant: .secondary, compact: true))
                                        .disabled(appState.isBusy)
                                    }
                                }
                            }
                            .padding(.top, 4)

                            // Per-page automatic finger removal toggle
                            VStack(alignment: .leading, spacing: 6) {
                                Text("自動指消し")
                                    .font(SwissType.ui(10, weight: .semibold))
                                    .foregroundStyle(p.inkTertiary)
                                HStack(spacing: 4) {
                                    ForEach([(true, "ON"), (false, "OFF")], id: \.0) { val, label in
                                        let active = (effRF == val)
                                        Button(label) {
                                            Task {
                                                await appState.replayPage(
                                                    pageId: page.id,
                                                    sixPointsNorm: nil,
                                                    toneMode: nil,
                                                    removeFingers: val
                                                )
                                            }
                                        }
                                        .buttonStyle(SwissButtonStyle(variant: active ? .primary : .secondary, compact: true))
                                        .disabled(appState.isBusy)
                                    }
                                }
                            }
                            .padding(.top, 2)

                            Rectangle().fill(p.ruleSubtle).frame(height: 1)
                                .padding(.vertical, 4)

                            Button {
                                pagePendingDelete = page
                            } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: "trash")
                                    Text("このページを削除…")
                                }
                                .foregroundStyle(p.inkSecondary)
                                .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                            .disabled(appState.isBusy)
                        }
                    }
                    .padding(14)
                }
                .id(page.id)
                .transition(.opacity)
            } else {
                VStack(spacing: 8) {
                    Text("ページを選択すると詳細を表示")
                        .font(SwissType.ui(11.5))
                        .foregroundStyle(p.inkTertiary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .background(p.chromeBg.opacity(0.65))
    }

    private func specRow(_ key: String, _ value: String, p: SwissPalette, accent: Color? = nil) -> some View {
        HStack {
            Text(key)
                .font(SwissType.ui(10.5))
                .foregroundStyle(p.inkTertiary)
            Spacer()
            Text(value)
                .font(SwissType.ui(10.5, weight: .medium))
                .foregroundStyle(accent ?? p.inkPrimary)
                .lineLimit(1)
        }
    }

    // MARK: - Actions

    private func triggerRotateSelected() {
        guard let page = appState.selectedPage, !appState.isBusy else { return }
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
    }

    private func pickReplacementPhoto(for pageId: String) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.image]
        if panel.runModal() == .OK, let url = panel.url {
            Task { await appState.replacePage(pageId: pageId, newSourceURL: url) }
        }
    }

    private func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        var urls: [URL] = []
        let group = DispatchGroup()
        for provider in providers {
            if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                group.enter()
                provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                    defer { group.leave() }
                    if let data = item as? Data, let url = URL(dataRepresentation: data, relativeTo: nil) {
                        urls.append(url)
                    } else if let url = item as? URL {
                        urls.append(url)
                    }
                }
            }
        }
        group.notify(queue: .main) {
            if !urls.isEmpty {
                Task { await appState.probeDroppedURLs(urls) }
            }
        }
        return true
    }
}

// MARK: - Isolated Sidebar Row (Minimal Re-renders + Sliding Orange Bar)

private struct SwissSidebarProjectRow: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let project: ProjectSummary
    let isSelected: Bool
    let namespace: Namespace.ID
    let p: SwissPalette
    let onSelect: () -> Void
    let onEditMeta: () -> Void
    let onRevealInFinder: () -> Void
    let onDelete: () -> Void

    @State private var isHovered = false

    private static let dateFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "M/d"
        return f
    }()

    private var createdDateText: String {
        guard project.created_at > 0 else { return "" }
        return Self.dateFormatter.string(from: Date(timeIntervalSince1970: project.created_at))
    }

    var body: some View {
        HStack(spacing: 0) {
            Button(action: onSelect) {
                HStack(spacing: 10) {
                    // Sliding Braun signal-orange index bar
                    ZStack {
                        Color.clear.frame(width: 3, height: 26)
                        if isSelected {
                            Rectangle()
                                .fill(p.signalOrange)
                                .frame(width: 3, height: 26)
                                .matchedGeometryEffect(id: "active-book-bar", in: namespace)
                        }
                    }

                    VStack(alignment: .leading, spacing: 2.5) {
                        Text(project.title)
                            .font(SwissType.ui(12.5, weight: isSelected ? .semibold : .medium))
                            .foregroundStyle(p.inkPrimary)
                            .lineLimit(1)
                        HStack(spacing: 5) {
                            Text(project.writing_mode == "vertical" ? "縦書き" : "横書き")
                                .font(SwissType.ui(10))
                                .foregroundStyle(p.inkSecondary)
                            if !createdDateText.isEmpty {
                                Text("· \(createdDateText)")
                                    .font(SwissType.monoDigits(9.5))
                                    .foregroundStyle(p.inkTertiary)
                            }
                            if project.needs_review_count > 0 {
                                HStack(spacing: 3) {
                                    Rectangle()
                                        .fill(p.signalOrange)
                                        .frame(width: 4.5, height: 4.5)
                                    Text("\(project.needs_review_count)")
                                        .font(SwissType.monoDigits(9.5, weight: .semibold))
                                        .foregroundStyle(p.signalOrange)
                                }
                            }
                        }
                    }

                    Spacer(minLength: 4)

                    Text(String(format: "%03d", project.page_count))
                        .font(SwissType.monoDigits(10.5, weight: isSelected ? .semibold : .regular))
                        .foregroundStyle(isSelected ? p.inkPrimary : p.inkTertiary)
                }
                .padding(.vertical, 9)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            Menu {
                Button {
                    onEditMeta()
                } label: {
                    Label("名前・綴じ方向を変更…", systemImage: "pencil")
                }
                Button {
                    onRevealInFinder()
                } label: {
                    Label("Finderでフォルダを開く", systemImage: "folder")
                }
                Divider()
                Button(role: .destructive) {
                    onDelete()
                } label: {
                    Label("書庫から削除…", systemImage: "trash")
                }
            } label: {
                Image(systemName: "ellipsis")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(p.inkSecondary)
                    .frame(width: 24, height: 24)
                    .contentShape(Rectangle())
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .frame(width: 24)
            .opacity(isHovered || isSelected ? 1 : 0.001)
            .padding(.trailing, 6)
            .help("書籍の操作（名前変更・削除など）")
        }
        .background(
            isSelected ? p.cardBg : (isHovered ? p.cardBg.opacity(0.45) : Color.clear)
        )
        .contextMenu {
            Button("名前・綴じ方向を変更…", action: onEditMeta)
            Button("Finderでフォルダを開く", action: onRevealInFinder)
            Divider()
            Button("書庫から削除…", role: .destructive, action: onDelete)
        }
        .onHover { hovering in
            withAnimation(SwissMotion.resolve(.easeOut(duration: 0.12), reduceMotion: reduceMotion)) {
                isHovered = hovering
            }
        }
    }
}

// MARK: - Isolated Proof-Sheet Cell (120fps Hover & Staggered Reveal)

private struct SwissPageCell: View, Equatable {
    static func == (lhs: SwissPageCell, rhs: SwissPageCell) -> Bool {
        lhs.page == rhs.page
            && lhs.isSelected == rhs.isSelected
            && lhs.isRecentlyUpdated == rhs.isRecentlyUpdated
            && lhs.cacheVersion == rhs.cacheVersion
            && lhs.revealIndex == rhs.revealIndex
            && lhs.revealed == rhs.revealed
    }

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let page: PageItem
    let isSelected: Bool
    let isRecentlyUpdated: Bool
    let cacheVersion: Int
    let revealIndex: Int
    let revealed: Bool
    let p: SwissPalette
    let onSelect: () -> Void
    let onOpenEditor: () -> Void
    let onRotate: () -> Void
    let onMarkReviewed: () -> Void
    let onDelete: () -> Void

    @State private var isHovered = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // Top monospace index rail
            HStack(spacing: 5) {
                Text(String(format: "%03d", page.page_index + 1))
                    .font(SwissType.monoDigits(10, weight: isSelected ? .bold : .medium))
                    .foregroundStyle(isSelected ? p.inkPrimary : p.inkSecondary)

                if page.effectiveRotationDeg != 0 {
                    Text("\(page.effectiveRotationDeg)°")
                        .font(SwissType.monoDigits(8.5, weight: .semibold))
                        .foregroundStyle(p.inkSecondary)
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(p.ruleSubtle)
                        .clipShape(RoundedRectangle(cornerRadius: 2))
                }

                Spacer()

                if page.needs_review {
                    HStack(spacing: 3.5) {
                        Rectangle()
                            .fill(p.signalOrange)
                            .frame(width: 5, height: 5)
                        Text("要確認")
                            .font(SwissType.ui(9.5, weight: .bold))
                            .foregroundStyle(p.signalOrange)
                    }
                } else {
                    Text(page.is_color ? "カラー" : "グレー")
                        .font(SwissType.ui(9.5, weight: .medium))
                        .foregroundStyle(p.inkTertiary)
                }
            }

            // Crisp pure-white mounted specimen sheet
            ZStack {
                Color.white
                AsyncThumbnailView(
                    path: page.thumb_path,
                    maxPixelSize: 400,
                    cacheVersion: cacheVersion
                )
                .padding(2)

                // Selection precision corner marks (Braun orange/ink)
                if isSelected {
                    GeometryReader { geo in
                        let w = geo.size.width
                        let h = geo.size.height
                        let len: CGFloat = 10
                        Path { path in
                            path.move(to: CGPoint(x: 0, y: len)); path.addLine(to: .zero); path.addLine(to: CGPoint(x: len, y: 0))
                            path.move(to: CGPoint(x: w - len, y: 0)); path.addLine(to: CGPoint(x: w, y: 0)); path.addLine(to: CGPoint(x: w, y: len))
                            path.move(to: CGPoint(x: 0, y: h - len)); path.addLine(to: CGPoint(x: 0, y: h)); path.addLine(to: CGPoint(x: len, y: h))
                            path.move(to: CGPoint(x: w - len, y: h)); path.addLine(to: CGPoint(x: w, y: h)); path.addLine(to: CGPoint(x: w, y: h - len))
                        }
                        .stroke(p.signalOrange, lineWidth: 1.75)
                    }
                    .transition(.scale(scale: 1.06).combined(with: .opacity))
                }

                // Subtle flash ring when a page finishes replay/rotation
                if isRecentlyUpdated {
                    Rectangle()
                        .stroke(p.statusGreen, lineWidth: 2)
                        .transition(.opacity)
                }

                // Hover quick action strip (quiet, never covers body text)
                if isHovered {
                    VStack {
                        Spacer()
                        HStack(spacing: 4) {
                            Button(action: onRotate) {
                                Image(systemName: "rotate.right")
                                    .font(.system(size: 10.5, weight: .medium))
                                    .foregroundStyle(.white)
                                    .frame(width: 24, height: 22)
                                    .background(Color.black.opacity(0.72))
                                    .clipShape(RoundedRectangle(cornerRadius: 3))
                            }
                            .buttonStyle(.plain)
                            .help("90°回転")

                            Button(action: onOpenEditor) {
                                HStack(spacing: 3) {
                                    Image(systemName: "viewfinder")
                                        .font(.system(size: 10, weight: .medium))
                                    Text("調整")
                                        .font(SwissType.ui(10, weight: .medium))
                                }
                                .foregroundStyle(.white)
                                .padding(.horizontal, 7)
                                .frame(height: 22)
                                .background(p.signalOrange.opacity(0.94))
                                .clipShape(RoundedRectangle(cornerRadius: 3))
                            }
                            .buttonStyle(.plain)
                            .help("ゆがみ・色味を手動補正")
                        }
                        .padding(6)
                    }
                    .transition(.move(edge: .bottom).combined(with: .opacity))
                }
            }
            .frame(maxWidth: .infinity)
            .frame(height: 212)
            .overlay(
                Rectangle()
                    .stroke(page.needs_review ? p.signalOrange.opacity(0.65) : p.ruleLine, lineWidth: page.needs_review ? 1.2 : 0.75)
            )
            .shadow(
                color: isHovered ? p.shadowColor.opacity(1.4) : Color.clear,
                radius: isHovered ? 7 : 0,
                y: isHovered ? 4 : 0
            )
            .offset(y: isHovered && !reduceMotion ? -3 : 0)

            // Bottom subtle reason line (never collides with rotation badge)
            HStack {
                if let reason = page.review_reasons.first {
                    Text(reason)
                        .font(SwissType.ui(9.5, weight: .medium))
                        .foregroundStyle(p.signalOrange)
                        .lineLimit(1)
                        .help(reason)
                } else {
                    Text(page.has_ocr ? "文字認識済み" : (page.dewarp_mode == "manual_6pt" ? "手動補正" : "自動補正"))
                        .font(SwissType.ui(9.5))
                        .foregroundStyle(page.has_ocr ? p.statusGreen : p.inkTertiary)
                }
                Spacer(minLength: 0)
            }
        }
        .padding(14)
        .background(isSelected ? p.cardBg : p.canvasBg)
        .overlay(alignment: .trailing) {
            Rectangle().fill(p.ruleLine).frame(width: 1)
        }
        .overlay(alignment: .bottom) {
            Rectangle().fill(p.ruleLine).frame(height: 1)
        }
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
        .accessibilityLabel(
            "ページ \(page.page_index + 1), \(page.needs_review ? "要確認" : "基準クリア")"
                + (page.review_reasons.first.map { ", \($0)" } ?? "")
        )
        .accessibilityAddTraits(.isButton)
        .accessibilityAction {
            onSelect()
        }
        .contextMenu {
            Button("ゆがみ・色味を手動補正", action: onOpenEditor)
            Button("90°回転", action: onRotate)
            if page.needs_review {
                Button("問題なし（確認済みにする）", action: onMarkReviewed)
            }
            Divider()
            Button("このページを削除…", role: .destructive, action: onDelete)
        }
        .opacity(revealed ? 1 : 0)
        .offset(y: revealed || reduceMotion ? 0 : 10)
        .animation(
            reduceMotion
                ? .easeOut(duration: 0.12)
                : SwissMotion.instrument.delay(SwissMotion.staggerDelay(for: revealIndex)),
            value: revealed
        )
        .animation(SwissMotion.resolve(SwissMotion.tactile, reduceMotion: reduceMotion), value: isHovered)
        .animation(SwissMotion.resolve(SwissMotion.tactile, reduceMotion: reduceMotion), value: isSelected)
        .animation(SwissMotion.resolve(.easeOut(duration: 0.25), reduceMotion: reduceMotion), value: isRecentlyUpdated)
        .onHover { hovering in
            isHovered = hovering
        }
        .onTapGesture(count: 2) {
            onOpenEditor()
        }
        .onTapGesture(count: 1) {
            onSelect()
        }
    }
}

// MARK: - Book Metadata Edit Sheet

private struct BookMetaEditSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme
    let project: ProjectSummary
    let onSave: (String, String, String) -> Void

    @State private var title: String
    @State private var writingMode: String
    @State private var bindingDirection: String

    init(project: ProjectSummary, onSave: @escaping (String, String, String) -> Void) {
        self.project = project
        self.onSave = onSave
        _title = State(initialValue: project.title)
        _writingMode = State(initialValue: project.writing_mode)
        _bindingDirection = State(initialValue: project.binding_direction)
    }

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 4) {
                SwissSectionLabel(code: "BOOK", title: "書籍設定")
                Text("名前・綴じ方向の変更")
                    .font(SwissType.ui(15, weight: .semibold))
                    .foregroundStyle(p.inkPrimary)
            }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(p.chromeBg.opacity(0.65))

            Rectangle().fill(p.ruleLine).frame(height: 1)

            VStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 5) {
                    Text("書籍タイトル")
                        .font(SwissType.ui(10.5, weight: .semibold))
                        .foregroundStyle(p.inkSecondary)
                    TextField("書籍タイトル", text: $title)
                        .textFieldStyle(.plain)
                        .font(SwissType.ui(13, weight: .medium))
                        .foregroundStyle(p.inkPrimary)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(p.cardBg)
                        .overlay(Rectangle().stroke(p.ruleLine, lineWidth: 1))
                }

                VStack(alignment: .leading, spacing: 5) {
                    Text("組方向")
                        .font(SwissType.ui(10.5, weight: .semibold))
                        .foregroundStyle(p.inkSecondary)
                    SwissSegmentedControl(
                        selection: $writingMode,
                        options: [
                            SwissSegmentedOption("horizontal", title: "横書き"),
                            SwissSegmentedOption("vertical", title: "縦書き"),
                        ],
                        compact: true
                    )
                    .onChange(of: writingMode) { _, newVal in
                        bindingDirection = (newVal == "vertical") ? "r2l" : "l2r"
                    }
                }

                VStack(alignment: .leading, spacing: 5) {
                    Text("綴じ方向")
                        .font(SwissType.ui(10.5, weight: .semibold))
                        .foregroundStyle(p.inkSecondary)
                    SwissSegmentedControl(
                        selection: $bindingDirection,
                        options: [
                            SwissSegmentedOption("l2r", title: "左綴じ"),
                            SwissSegmentedOption("r2l", title: "右綴じ"),
                        ],
                        compact: true
                    )
                }
            }
            .padding(18)
            .background(p.canvasBg)

            Rectangle().fill(p.ruleLine).frame(height: 1)

            HStack {
                Button("キャンセル") {
                    dismiss()
                }
                .buttonStyle(SwissButtonStyle(variant: .secondary))
                .keyboardShortcut(.cancelAction)

                Spacer()

                Button("保存") {
                    let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !trimmed.isEmpty {
                        onSave(trimmed, writingMode, bindingDirection)
                        dismiss()
                    }
                }
                .buttonStyle(SwissButtonStyle(variant: .primary))
                .keyboardShortcut(.defaultAction)
                .disabled(title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
            .background(p.chromeBg.opacity(0.65))
        }
        .frame(width: 400)
        .background(p.canvasBg)
    }
}

// MARK: - First-Time Help Guide Sheet

private struct HelpGuideSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 4) {
                SwissSectionLabel(code: "GUIDE", title: "使い方")
                Text("Scan It! の基本ステップ")
                    .font(SwissType.ui(15, weight: .semibold))
                    .foregroundStyle(p.inkPrimary)
            }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(p.chromeBg.opacity(0.65))

            Rectangle().fill(p.ruleLine).frame(height: 1)

            VStack(alignment: .leading, spacing: 14) {
                stepRow("01", "本の写真を取り込む", "写真やフォルダを画面へドロップするか、「取り込む (⌘I)」から選びます。1ページ撮り・見開き撮りの両方に対応しています。", p: p)
                stepRow("02", "「要確認」ページだけチェックする", "ゆがみ補正・背景の白抜き・指消しは自動で行われます。オレンジ枠の「要確認」タブを開き、気になるページだけ手動補正や差し替えを行ってください。", p: p)
                stepRow("03", "PDF / テキストを書き出す", "右上の「書き出し (⌘E)」を押すと、文字検索できるPDFとMarkdownテキストを作成し、完了後にFinderで保存先を開きます。", p: p)
            }
            .padding(18)
            .background(p.canvasBg)

            Rectangle().fill(p.ruleLine).frame(height: 1)

            HStack {
                Spacer()
                Button("閉じる") {
                    dismiss()
                }
                .buttonStyle(SwissButtonStyle(variant: .primary))
                .keyboardShortcut(.defaultAction)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
            .background(p.chromeBg.opacity(0.65))
        }
        .frame(width: 460)
        .background(p.canvasBg)
    }

    private func stepRow(_ num: String, _ title: String, _ desc: String, p: SwissPalette) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Text(num)
                .font(SwissType.monoDigits(12, weight: .bold))
                .foregroundStyle(p.signalOrange)
                .frame(width: 24, alignment: .leading)
            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(SwissType.ui(12.5, weight: .semibold))
                    .foregroundStyle(p.inkPrimary)
                Text(desc)
                    .font(SwissType.ui(11.5))
                    .foregroundStyle(p.inkSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}
