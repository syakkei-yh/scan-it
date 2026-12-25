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
    @Published var pages: [PageItem] = []

    @Published var onlyNeedsReview: Bool = false
    @Published var selectedPageId: String?
    @Published var selectedPageForEdit: PageItem?
    @Published var isInspectorPresented: Bool = true
    @Published var isBootReady: Bool = false
    @Published var lastUpdatedPageId: String?
    @Published var lastUpdatedToken: Int = 0

    // Import confirmation card
    @Published var pendingProbe: ProbeResult?
    @Published var pendingImportPaths: [String] = []
    @Published var showImportSheet: Bool = false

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
        if let id = selectedPageId, let hit = pages.first(where: { $0.id == id }) {
            return hit
        }
        return visiblePages.first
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

    private func syncSelectedPage() {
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
            var loadedPages: [PageItem] = []

            if let first = loadedProjects.first {
                selId = first.project_id
                let projRes = try await client.call(method: "get_project", params: ["project_id": first.project_id])
                if let meta = projRes["meta"] as? [String: Any] {
                    title = (meta["title"] as? String) ?? first.project_id
                    wMode = (meta["writing_mode"] as? String) ?? "horizontal"
                    bDir = (meta["binding_direction"] as? String) ?? "l2r"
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

    func createAndRunProject(
        title: String,
        writingMode: String,
        bindingDirection: String,
        layout: String,
        pageSizePreset: String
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
            ? "UVDoc 3D湾曲補正・ScanSnap純白化を再実行中..."
            : "UVDoc 3D湾曲補正・ScanSnap純白化を実行中..."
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
            statusMessage = "完了！要注意 \(needsReviewCount) 件を確認してください。"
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
        rotationDeg: Int? = nil
    ) async {
        guard let pid = selectedProjectId, !isBusy else { return }
        isBusy = true
        statusMessage = rotationDeg != nil ? "90°回転＆再処理中..." : "単一ページ高速リプレイ中..."
        defer { isBusy = false }

        var overrides: [String: Any] = [:]
        if let pts = sixPointsNorm {
            overrides["six_points_norm"] = pts
        }
        if let tone = toneMode {
            overrides["tone_mode"] = tone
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
            statusMessage = rotationDeg != nil ? "90°回転＆再処理完了" : "リプレイ完了"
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
            statusMessage = String(format: "スリム化完了（%.1f MB 解放）", mb)
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
