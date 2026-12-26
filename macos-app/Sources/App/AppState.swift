import Foundation
import SwiftUI
import AppKit

@MainActor
final class AppState: ObservableObject {
    let client = EngineClient()

    @Published var projects: [ProjectSummary] = []
    @Published var selectedProjectId: String?
    @Published var currentTitle: String = ""
    @Published var currentWritingMode: String = "horizontal"
    @Published var currentBindingDirection: String = "l2r"
    @Published var currentRemoveFingers: Bool = true
    @Published var pages: [PageItem] = []

    @Published var onlyNeedsReview: Bool = false {
        didSet {
            if oldValue != onlyNeedsReview {
                syncSelectedPage()
            }
        }
    }
    @Published var selectedPageId: String?
    @Published var selectedPageForEdit: PageItem?
    @Published var isInspectorPresented: Bool = true
    @Published var isBootReady: Bool = false
    @Published var lastUpdatedPageId: String?
    @Published var lastUpdatedToken: Int = 0
    @Published var showHelpGuide: Bool = false

    // Import confirmation card
    @Published var pendingProbe: ProbeResult?
    @Published var pendingImportPaths: [String] = []
    @Published var showImportSheet: Bool = false

    // Initial 1st-spread calibration sheet
    @Published var showCalibrationSheet: Bool = false
    @Published var calibrationSourcePath: String? = nil
    @Published var calibrationPreviewPaths: [String] = []
    @Published var calibrationTenPoints: [[Double]] = []
    @Published var calibrationSixPoints: [[Double]] = []
    @Published var calibrationPrior: [String: Any] = [:]
    @Published var calibrationDraft: CalibrationDraft? = nil
    @Published var calibrationCacheVersion: Int = 0

    // Progress & status
    @Published var isBusy: Bool = false
    @Published var statusMessage: String = "写真フォルダをドロップして開始"
    @Published var batchDone: Int = 0
    @Published var batchTotal: Int = 0
    @Published var memoryFootprintMB: Double = 0.0
    @Published var errorMessage: String?

    // Export sheet
    @Published var showExportSheet: Bool = false
    @Published var lastExportResult: ExportResult?

    // Thumbnail cache invalidation counters (global + per-page for zero-churn live updates)
    @Published var imageCacheVersion: Int = 0
    @Published var pageCacheVersions: [String: Int] = [:]

    func cacheVersion(for pageId: String) -> Int {
        imageCacheVersion &+ (pageCacheVersions[pageId] ?? 0)
    }

    var visiblePages: [PageItem] {
        onlyNeedsReview ? pages.filter { $0.needs_review } : pages
    }

    var needsReviewCount: Int {
        pages.filter { $0.needs_review }.count
    }

    var selectedPage: PageItem? {
        let list = visiblePages
        if let id = selectedPageId, let hit = list.first(where: { $0.id == id }) {
            return hit
        }
        return list.first
    }

    var currentProject: ProjectSummary? {
        guard let pid = selectedProjectId else { return nil }
        return projects.first(where: { $0.project_id == pid })
    }

    var defaultExportDisplayPath: String {
        guard let dir = currentProject?.project_dir else {
            return "書類フォルダ / exports"
        }
        let full = (dir as NSString).appendingPathComponent("exports")
        return (full as NSString).abbreviatingWithTildeInPath
    }

    func openPhotoPicker() {
        guard !isBusy else { return }
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowedContentTypes = [.image, .folder]
        panel.message = "取り込む本の写真またはフォルダを選択してください（新しい書籍として作成されます）"
        if panel.runModal() == .OK, !panel.urls.isEmpty {
            Task { await self.probeDroppedURLs(panel.urls) }
        }
    }

    func selectPage(_ pageId: String) {
        selectedPageId = pageId
    }

    func selectAdjacentPage(delta: Int) {
        let list = visiblePages
        guard !list.isEmpty else { return }
        if let cur = selectedPageId, let idx = list.firstIndex(where: { $0.id == cur }) {
            let next = max(0, min(list.count - 1, idx + delta))
            selectedPageId = list[next].id
        } else {
            selectedPageId = list.first?.id
        }
    }

    func openSelectedPageEditor() {
        if let p = selectedPage {
            selectedPageForEdit = p
        }
    }

    func pairedPage(for page: PageItem) -> PageItem? {
        if let pairedId = page.paired_page_id,
           let hit = pages.first(where: { $0.id == pairedId }) {
            return hit
        }
        guard page.split_side != "single" else { return nil }
        return pages.first(where: { $0.id != page.id && $0.staged_path == page.staged_path })
    }

    func adjacentEditablePage(from page: PageItem, delta: Int) -> PageItem? {
        let list = visiblePages
        guard !list.isEmpty, delta != 0 else { return nil }
        guard let curIdx = list.firstIndex(where: { $0.id == page.id }) else {
            return list.first
        }
        let step = delta > 0 ? 1 : -1
        var idx = curIdx + step
        while idx >= 0 && idx < list.count {
            let candidate = list[idx]
            if page.isSpreadEditable && candidate.id == page.paired_page_id {
                idx += step
                continue
            }
            return candidate
        }
        return nil
    }

    func syncSelectedPage() {
        let list = visiblePages
        if list.isEmpty {
            selectedPageId = nil
            return
        }
        if let id = selectedPageId, list.contains(where: { $0.id == id }) {
            return
        }
        selectedPageId = list.first?.id
    }

    private func flashUpdatedPage(_ pageId: String) {
        lastUpdatedPageId = pageId
        lastUpdatedToken &+= 1
        let capturedToken = lastUpdatedToken
        Task { @MainActor in
            try? await Task.sleep(nanoseconds: 950_000_000)
            if self.lastUpdatedToken == capturedToken {
                self.lastUpdatedPageId = nil
            }
        }
    }

    private struct PrefetchedBootData {
        let memoryMB: Double?
        let projects: [ProjectSummary]
        let selectedProjectId: String?
        let title: String
        let writingMode: String
        let bindingDirection: String
        let removeFingers: Bool
        let pages: [PageItem]
    }
    private var prefetchedBoot: PrefetchedBootData?

    func prefetchBoot() async {
        do {
            let health = try await client.call(method: "health")
            let memMB = health["phys_footprint_mb"] as? Double

            let listRes = try await client.call(method: "list_projects")
            let listData = try JSONSerialization.data(withJSONObject: listRes["projects"] ?? [])
            let loadedProjects = try JSONDecoder().decode([ProjectSummary].self, from: listData)

            var selId: String? = nil
            var title = ""
            var wMode = "horizontal"
            var bDir = "l2r"
            var rFingers = true
            var loadedPages: [PageItem] = []

            if let first = loadedProjects.first {
                selId = first.project_id
                let projRes = try await client.call(method: "get_project", params: ["project_id": first.project_id])
                if let meta = projRes["meta"] as? [String: Any] {
                    title = (meta["title"] as? String) ?? first.project_id
                    wMode = (meta["writing_mode"] as? String) ?? "horizontal"
                    bDir = (meta["binding_direction"] as? String) ?? "l2r"
                    rFingers = (meta["remove_fingers"] as? Bool) ?? true
                }
                let pData = try JSONSerialization.data(withJSONObject: projRes["pages"] ?? [])
                loadedPages = try JSONDecoder().decode([PageItem].self, from: pData)
            }

            // Store without mutating any @Published property while launch animation runs
            prefetchedBoot = PrefetchedBootData(
                memoryMB: memMB,
                projects: loadedProjects,
                selectedProjectId: selId,
                title: title,
                writingMode: wMode,
                bindingDirection: bDir,
                removeFingers: rFingers,
                pages: loadedPages
            )
        } catch {
            // Silently defer error presentation until boot() fallback runs
        }
    }

    func commitPrefetchedBoot() async {
        if let pre = prefetchedBoot {
            prefetchedBoot = nil
            if let mb = pre.memoryMB {
                memoryFootprintMB = mb
            }
            projects = pre.projects
            selectedProjectId = pre.selectedProjectId
            currentTitle = pre.title
            currentWritingMode = pre.writingMode
            currentBindingDirection = pre.bindingDirection
            currentRemoveFingers = pre.removeFingers
            pages = pre.pages
            syncSelectedPage()
            if !pre.projects.isEmpty {
                statusMessage = "\(currentTitle): \(pages.count) ページ（要注意 \(needsReviewCount) 件）"
            }
            return
        }
        await boot()
    }

    func boot() async {
        defer { isBootReady = true }
        do {
            let health = try await client.call(method: "health")
            if let mb = health["phys_footprint_mb"] as? Double {
                memoryFootprintMB = mb
            }
            await refreshProjects()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func shutdown() {
        client.stop()
    }

    func refreshProjects() async {
        do {
            let res = try await client.call(method: "list_projects")
            let data = try JSONSerialization.data(withJSONObject: res["projects"] ?? [])
            projects = try JSONDecoder().decode([ProjectSummary].self, from: data)
            if selectedProjectId == nil, let first = projects.first {
                await selectProject(first.project_id)
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func selectProject(_ projectId: String) async {
        let isSwitching = (selectedProjectId != projectId)
        selectedProjectId = projectId
        if isSwitching {
            selectedPageForEdit = nil
            onlyNeedsReview = false
        }
        do {
            let res = try await client.call(method: "get_project", params: ["project_id": projectId])
            // Discard stale response if user switched projects while RPC was in flight
            guard selectedProjectId == projectId else { return }
            if let meta = res["meta"] as? [String: Any] {
                currentTitle = (meta["title"] as? String) ?? projectId
                currentWritingMode = (meta["writing_mode"] as? String) ?? "horizontal"
                currentBindingDirection = (meta["binding_direction"] as? String) ?? "l2r"
                currentRemoveFingers = (meta["remove_fingers"] as? Bool) ?? true
            }
            let pData = try JSONSerialization.data(withJSONObject: res["pages"] ?? [])
            pages = try JSONDecoder().decode([PageItem].self, from: pData)
            syncSelectedPage()
            statusMessage = "\(currentTitle): \(pages.count) ページ（要注意 \(needsReviewCount) 件）"
        } catch {
            guard selectedProjectId == projectId else { return }
            errorMessage = error.localizedDescription
        }
    }

    func probeDroppedURLs(_ urls: [URL]) async {
        let paths = urls.map { $0.path }
        guard !paths.isEmpty else { return }
        isBusy = true
        statusMessage = "先頭数枚から書籍タイプを自動推定中..."
        defer { isBusy = false }

        do {
            let res = try await client.call(method: "probe_photos", params: ["paths": paths])
            let data = try JSONSerialization.data(withJSONObject: res)
            pendingProbe = try JSONDecoder().decode(ProbeResult.self, from: data)
            pendingImportPaths = paths
            showImportSheet = true
            statusMessage = "推定完了：設定を確認して開始してください"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func startCalibration(draft: CalibrationDraft) async {
        guard !pendingImportPaths.isEmpty, !isBusy else { return }
        showImportSheet = false
        isBusy = true
        statusMessage = "サンプル写真からゆがみ・ノド位置を解析中..."
        defer { isBusy = false }

        var params: [String: Any] = [
            "paths": pendingImportPaths,
            "layout": draft.layout,
            "writing_mode": draft.writingMode,
            "binding_direction": draft.bindingDirection,
            "page_size_preset": draft.pageSizePreset,
            "book_profile": draft.bookProfile,
            "remove_fingers": draft.removeFingers,
            "tone_mode": draft.toneMode,
        ]
        if draft.sampleIndex >= 0 {
            params["sample_index"] = draft.sampleIndex
        }

        do {
            let res = try await client.call(method: "calibrate_preview", params: params)
            let data = try JSONSerialization.data(withJSONObject: res)
            let decoded = try JSONDecoder().decode(CalibrationPreviewResult.self, from: data)
            var updatedDraft = draft
            updatedDraft.layout = decoded.layout
            if let idx = decoded.sample_index {
                updatedDraft.sampleIndex = idx
            } else if updatedDraft.sampleIndex < 0 {
                updatedDraft.sampleIndex = 0
            }
            if let cnt = decoded.photo_count {
                updatedDraft.photoCount = cnt
            }
            calibrationDraft = updatedDraft
            calibrationSourcePath = decoded.source_image_path
            calibrationPreviewPaths = decoded.preview_paths
            calibrationTenPoints = decoded.ten_points_norm
            calibrationSixPoints = decoded.six_points_norm
            calibrationPrior = (res["calibration_prior"] as? [String: Any]) ?? [:]
            ThumbnailCache.shared.invalidateAll()
            calibrationCacheVersion += 1
            showCalibrationSheet = true
            statusMessage = "初期キャリブレーション：ガイドを確認して全ページ処理を開始できます"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func updateCalibrationPreview(
        tenPoints: [[Double]]?,
        sixPoints: [[Double]]?,
        toneMode: String,
        removeFingers: Bool,
        sampleIndex: Int? = nil
    ) async {
        guard var draft = calibrationDraft, !pendingImportPaths.isEmpty, !isBusy else { return }
        isBusy = true
        let switchingSample = (sampleIndex != nil && sampleIndex != draft.sampleIndex)
        statusMessage = switchingSample ? "別のサンプル写真を読み込み中..." : "キャリブレーション・プレビューを更新中..."
        defer { isBusy = false }

        draft.toneMode = toneMode
        draft.removeFingers = removeFingers
        if let idx = sampleIndex {
            draft.sampleIndex = max(0, min(max(0, draft.photoCount - 1), idx))
        }

        var params: [String: Any] = [
            "paths": pendingImportPaths,
            "layout": draft.layout,
            "writing_mode": draft.writingMode,
            "binding_direction": draft.bindingDirection,
            "page_size_preset": draft.pageSizePreset,
            "book_profile": draft.bookProfile,
            "remove_fingers": draft.removeFingers,
            "tone_mode": draft.toneMode,
            "sample_index": draft.sampleIndex,
        ]
        if !switchingSample {
            if let ten = tenPoints, ten.count == 10 {
                params["ten_points_norm"] = ten
            }
            if let six = sixPoints, six.count == 6 {
                params["six_points_norm"] = six
            }
        }

        do {
            let res = try await client.call(method: "calibrate_preview", params: params)
            let data = try JSONSerialization.data(withJSONObject: res)
            let decoded = try JSONDecoder().decode(CalibrationPreviewResult.self, from: data)
            if let idx = decoded.sample_index {
                draft.sampleIndex = idx
            }
            if let cnt = decoded.photo_count {
                draft.photoCount = cnt
            }
            calibrationDraft = draft
            calibrationSourcePath = decoded.source_image_path
            calibrationPreviewPaths = decoded.preview_paths
            calibrationTenPoints = decoded.ten_points_norm
            calibrationSixPoints = decoded.six_points_norm
            calibrationPrior = (res["calibration_prior"] as? [String: Any]) ?? [:]
            ThumbnailCache.shared.invalidateAll()
            calibrationCacheVersion += 1
            statusMessage = switchingSample ? "サンプル写真を切り替えました" : "プレビューを更新しました"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func commitCalibrationAndRun(
        tenPoints: [[Double]]? = nil,
        sixPoints: [[Double]]? = nil,
        toneMode: String? = nil,
        removeFingers: Bool? = nil
    ) async {
        guard var draft = calibrationDraft, !isBusy else { return }
        if let t = toneMode { draft.toneMode = t }
        if let rf = removeFingers { draft.removeFingers = rf }
        if let ten = tenPoints, ten.count == 10 {
            calibrationTenPoints = ten
        }
        if let six = sixPoints, six.count == 6 {
            calibrationSixPoints = six
        }

        var calibrationPayload = calibrationPrior
        calibrationPayload["tone_mode"] = draft.toneMode
        calibrationPayload["remove_fingers"] = draft.removeFingers
        if draft.layout == "spread", calibrationTenPoints.count == 10 {
            calibrationPayload["ten_points_norm"] = calibrationTenPoints
        } else if calibrationSixPoints.count == 6 {
            calibrationPayload["six_points_norm"] = calibrationSixPoints
        }

        showCalibrationSheet = false
        isBusy = true
        statusMessage = "キャリブレーション設定を適用してプロジェクト作成中..."
        do {
            let createRes = try await client.call(
                method: "create_project",
                params: [
                    "paths": pendingImportPaths,
                    "title": draft.title,
                    "writing_mode": draft.writingMode,
                    "binding_direction": draft.bindingDirection,
                    "layout": draft.layout,
                    "page_size_preset": draft.pageSizePreset,
                    "focal_length_norm": pendingProbe?.focal_length_norm ?? 1.3,
                    "remove_fingers": draft.removeFingers,
                    "book_profile": draft.bookProfile,
                    "tone_mode": draft.toneMode,
                    "calibration": calibrationPayload,
                ]
            )
            guard let pid = createRes["project_id"] as? String else {
                throw EngineError.invalidResponse
            }
            calibrationDraft = nil
            await refreshProjects()
            await selectProject(pid)
            isBusy = false
            await runBatch(projectId: pid)
        } catch {
            errorMessage = error.localizedDescription
            isBusy = false
        }
    }

    func createAndRunProject(
        title: String,
        writingMode: String,
        bindingDirection: String,
        layout: String,
        pageSizePreset: String,
        removeFingers: Bool = true,
        bookProfile: String = "reference",
        toneMode: String = "auto"
    ) async {
        showImportSheet = false
        isBusy = true
        statusMessage = "プロジェクト作成中（原本ゼロコピー参照）..."
        do {
            let createRes = try await client.call(
                method: "create_project",
                params: [
                    "paths": pendingImportPaths,
                    "title": title,
                    "writing_mode": writingMode,
                    "binding_direction": bindingDirection,
                    "layout": layout,
                    "page_size_preset": pageSizePreset,
                    "focal_length_norm": pendingProbe?.focal_length_norm ?? 1.3,
                    "remove_fingers": removeFingers,
                    "book_profile": bookProfile,
                    "tone_mode": toneMode,
                ]
            )
            guard let pid = createRes["project_id"] as? String else {
                throw EngineError.invalidResponse
            }
            await refreshProjects()
            await selectProject(pid)
            isBusy = false
            await runBatch(projectId: pid)
        } catch {
            errorMessage = error.localizedDescription
            isBusy = false
        }
    }

    func runBatch(projectId: String, force: Bool = false) async {
        guard !isBusy else { return }
        isBusy = true
        batchDone = 0
        batchTotal = pages.count
        statusMessage = force
            ? "全ページのゆがみ補正・白抜きを再実行中..."
            : "ゆがみ補正・背景の白抜きを実行中..."
        defer {
            isBusy = false
            batchDone = 0
            batchTotal = 0
        }

        do {
            let res = try await client.call(
                method: "run_batch",
                params: ["project_id": projectId, "run_ocr": false, "force": force],
                onEvent: { [weak self] event in
                    guard let self else { return }
                    if (event["event"] as? String) == "page_done" {
                        let done = (event["done"] as? Int) ?? 0
                        let total = (event["total"] as? Int) ?? 0
                        let pageObj = event["page"]
                        Task { @MainActor in
                            self.batchDone = done
                            self.batchTotal = total
                            self.statusMessage = "処理中: \(done) / \(total) ページ"
                            if let pageObj,
                               let d = try? JSONSerialization.data(withJSONObject: pageObj),
                               let updated = try? JSONDecoder().decode(PageItem.self, from: d),
                               let idx = self.pages.firstIndex(where: { $0.id == updated.id }) {
                                self.pages[idx] = updated
                                self.pageCacheVersions[updated.id, default: 0] += 1
                            }
                        }
                    }
                }
            )
            if let mb = res["phys_footprint_mb"] as? Double {
                memoryFootprintMB = mb
            }
            ThumbnailCache.shared.invalidateAll()
            imageCacheVersion += 1
            await selectProject(projectId)
            await refreshProjects()
            let errCount = (res["error_count"] as? Int) ?? 0
            if errCount > 0 {
                statusMessage = "完了（読み込みエラー \(errCount) 件・要注意 \(needsReviewCount) 件）"
            } else {
                statusMessage = "完了！要注意 \(needsReviewCount) 件を確認してください。"
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func rerunSelectedProject() async {
        guard let pid = selectedProjectId else { return }
        await runBatch(projectId: pid, force: true)
    }

    func replayPage(
        pageId: String,
        sixPointsNorm: [[Double]]?,
        toneMode: String?,
        rotationDeg: Int? = nil,
        removeFingers: Bool? = nil
    ) async {
        guard let pid = selectedProjectId, !isBusy else { return }
        isBusy = true
        statusMessage = rotationDeg != nil ? "90°回転して再処理中..." : "補正を反映中..."
        defer { isBusy = false }

        var overrides: [String: Any] = [:]
        if let existing = pages.first(where: { $0.id == pageId })?.overrides {
            if let existingTone = existing.tone_mode {
                overrides["tone_mode"] = existingTone
            }
            if let existingRF = existing.remove_fingers {
                overrides["remove_fingers"] = existingRF
            }
            if rotationDeg == nil, let existingPts = existing.six_points_norm, existingPts.count == 6 {
                overrides["six_points_norm"] = existingPts
            }
        }
        if let pts = sixPointsNorm {
            overrides["six_points_norm"] = pts
        }
        if let tone = toneMode {
            overrides["tone_mode"] = tone
        }
        if let rf = removeFingers {
            overrides["remove_fingers"] = rf
        }

        var params: [String: Any] = [
            "project_id": pid,
            "page_id": pageId,
            "overrides": overrides,
            "re_ocr": false,
        ]
        if let rot = rotationDeg {
            params["rotation_deg"] = rot
        }

        do {
            let res = try await client.call(
                method: "replay_page",
                params: params
            )
            if let pageObj = res["page"] {
                let d = try JSONSerialization.data(withJSONObject: pageObj)
                let updated = try JSONDecoder().decode(PageItem.self, from: d)
                if let idx = pages.firstIndex(where: { $0.id == updated.id }) {
                    pages[idx] = updated
                }
                if selectedPageForEdit?.id == updated.id {
                    selectedPageForEdit = updated
                }
                selectedPageId = updated.id
                flashUpdatedPage(updated.id)
            }
            pageCacheVersions[pageId, default: 0] += 1
            statusMessage = rotationDeg != nil ? "90°回転しました" : "補正を反映しました"
            await refreshProjects()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func replaySpread(
        pageId: String,
        tenPointsNorm: [[Double]],
        toneMode: String?,
        removeFingers: Bool? = nil
    ) async {
        guard let pid = selectedProjectId, !isBusy else { return }
        isBusy = true
        statusMessage = "見開き左右ページを10点補正で再処理中..."
        defer { isBusy = false }

        var params: [String: Any] = [
            "project_id": pid,
            "page_id": pageId,
            "ten_points_norm": tenPointsNorm,
            "re_ocr": false,
        ]
        if let tone = toneMode {
            params["tone_mode"] = tone
        }
        if let rf = removeFingers {
            params["remove_fingers"] = rf
        }

        do {
            let res = try await client.call(method: "replay_spread", params: params)
            if let pagesObj = res["pages"] {
                let d = try JSONSerialization.data(withJSONObject: pagesObj)
                let updatedPages = try JSONDecoder().decode([PageItem].self, from: d)
                ThumbnailCache.shared.invalidateAll()
                for updated in updatedPages {
                    if let idx = pages.firstIndex(where: { $0.id == updated.id }) {
                        pages[idx] = updated
                    }
                    pageCacheVersions[updated.id, default: 0] += 1
                    if selectedPageForEdit?.id == updated.id {
                        selectedPageForEdit = updated
                    }
                }
                if let primary = updatedPages.first(where: { $0.id == pageId }) ?? updatedPages.first {
                    selectedPageId = primary.id
                    flashUpdatedPage(primary.id)
                }
            }
            statusMessage = "見開き左右ページの補正を反映しました"
            await refreshProjects()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func replacePage(pageId: String, newSourceURL: URL) async {
        guard let pid = selectedProjectId, !isBusy else { return }
        isBusy = true
        statusMessage = "撮り直し写真を差し替え中..."
        defer { isBusy = false }

        do {
            let res = try await client.call(
                method: "replace_page",
                params: [
                    "project_id": pid,
                    "page_id": pageId,
                    "new_source_path": newSourceURL.path,
                ]
            )
            if let pageObj = res["page"] {
                let d = try JSONSerialization.data(withJSONObject: pageObj)
                let updated = try JSONDecoder().decode(PageItem.self, from: d)
                if let idx = pages.firstIndex(where: { $0.id == updated.id }) {
                    pages[idx] = updated
                }
                selectedPageForEdit = updated
                selectedPageId = updated.id
                flashUpdatedPage(updated.id)
            }
            pageCacheVersions[pageId, default: 0] += 1
            statusMessage = "差し替え＆再処理が完了しました"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func exportCurrentBook(
        exportMarkdown: Bool,
        autoSlim: Bool,
        includeOutlines: Bool = true,
        ocrEngine: String = "best",
        normalizeVariants: Bool = false,
        forceReOcr: Bool = false,
        outputDir: URL?
    ) async {
        guard let pid = selectedProjectId, !isBusy else { return }
        isBusy = true
        batchDone = 0
        batchTotal = pages.count
        let engineLabel: String
        switch ocrEngine {
        case "ndlocr": engineLabel = "NDLOCR v2"
        case "vision": engineLabel = "Apple Vision"
        default: engineLabel = "ハイブリッド最高精度"
        }
        statusMessage = "日本語 Searchable PDF / Markdown を書き出し中（\(engineLabel)）..."
        defer {
            isBusy = false
            batchDone = 0
            batchTotal = 0
        }

        var params: [String: Any] = [
            "project_id": pid,
            "title": currentTitle,
            "export_markdown": exportMarkdown,
            "auto_slim": autoSlim,
            "include_outlines": includeOutlines,
            "ocr_engine": ocrEngine,
            "normalize_variants": normalizeVariants,
            "force_re_ocr": forceReOcr,
        ]
        if let dir = outputDir {
            params["output_dir"] = dir.path
        }

        do {
            let res = try await client.call(
                method: "export_book",
                params: params,
                onEvent: { [weak self] event in
                    guard let self else { return }
                    if (event["event"] as? String) == "ocr_progress" {
                        let done = (event["done"] as? Int) ?? 0
                        let total = (event["total"] as? Int) ?? 0
                        Task { @MainActor in
                            self.batchDone = done
                            self.batchTotal = total
                            self.statusMessage = "OCR実行中（\(engineLabel)）: \(done) / \(total) ページ"
                        }
                    }
                }
            )
            let data = try JSONSerialization.data(withJSONObject: res)
            let exp = try JSONDecoder().decode(ExportResult.self, from: data)
            lastExportResult = exp
            showExportSheet = false
            await refreshProjects()
            statusMessage = "書き出し完了: \(URL(fileURLWithPath: exp.pdf.output_path).lastPathComponent)"
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: exp.pdf.output_path)])
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func slimCurrentProject() async {
        guard let pid = selectedProjectId, !isBusy else { return }
        isBusy = true
        defer { isBusy = false }
        do {
            let res = try await client.call(method: "slim_project", params: ["project_id": pid])
            let mb = (res["freed_mb"] as? Double) ?? 0
            await refreshProjects()
            statusMessage = String(format: "一時ファイルを整理しました（%.1f MB 解放）", mb)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func updateProjectMeta(
        projectId: String,
        title: String,
        writingMode: String,
        bindingDirection: String
    ) async {
        guard !isBusy else { return }
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        do {
            _ = try await client.call(
                method: "update_project_meta",
                params: [
                    "project_id": projectId,
                    "title": trimmed,
                    "writing_mode": writingMode,
                    "binding_direction": bindingDirection,
                ]
            )
            if selectedProjectId == projectId {
                currentTitle = trimmed
                currentWritingMode = writingMode
                currentBindingDirection = bindingDirection
                statusMessage = "\(currentTitle): \(pages.count) ページ（要注意 \(needsReviewCount) 件）"
            }
            await refreshProjects()
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func deleteProject(projectId: String) async {
        guard !isBusy else { return }
        do {
            _ = try await client.call(method: "delete_project", params: ["project_id": projectId])
            let wasSelected = (selectedProjectId == projectId)
            if wasSelected {
                selectedProjectId = nil
                selectedPageId = nil
                selectedPageForEdit = nil
                pages = []
                currentTitle = ""
                onlyNeedsReview = false
            }
            await refreshProjects()
            if wasSelected && selectedProjectId == nil {
                statusMessage = "写真フォルダをドロップして開始"
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func markPageReviewed(pageId: String) async {
        guard let pid = selectedProjectId, !isBusy else { return }
        do {
            let res = try await client.call(
                method: "mark_page_reviewed",
                params: ["project_id": pid, "page_id": pageId]
            )
            if let pageObj = res["page"] {
                let d = try JSONSerialization.data(withJSONObject: pageObj)
                let updated = try JSONDecoder().decode(PageItem.self, from: d)
                if let idx = pages.firstIndex(where: { $0.id == updated.id }) {
                    pages[idx] = updated
                }
                if selectedPageForEdit?.id == updated.id {
                    selectedPageForEdit = updated
                }
                flashUpdatedPage(updated.id)
            }
            syncSelectedPage()
            await refreshProjects()
            statusMessage = "\(currentTitle): \(pages.count) ページ（要注意 \(needsReviewCount) 件）"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func deletePage(pageId: String) async {
        guard let pid = selectedProjectId, !isBusy else { return }
        do {
            let res = try await client.call(
                method: "delete_page",
                params: ["project_id": pid, "page_id": pageId]
            )
            let pData = try JSONSerialization.data(withJSONObject: res["pages"] ?? [])
            pages = try JSONDecoder().decode([PageItem].self, from: pData)
            if selectedPageForEdit?.id == pageId {
                selectedPageForEdit = nil
            }
            syncSelectedPage()
            await refreshProjects()
            statusMessage = "\(currentTitle): \(pages.count) ページ（要注意 \(needsReviewCount) 件）"
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
