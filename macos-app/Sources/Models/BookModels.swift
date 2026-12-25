import Foundation

struct ProbeResult: Codable {
    let photo_count: Int
    let estimated_pages: Int
    let layout: String
    let writing_mode: String
    let binding_direction: String
    let page_size_preset: String
    let focal_length_norm: Double
    let vertical_score: Double
    let sorted_paths: [String]
}

struct ProjectSummary: Codable, Identifiable, Hashable {
    var id: String { project_id }
    let project_id: String
    let project_dir: String
    let title: String
    let writing_mode: String
    let binding_direction: String
    let layout: String
    let page_size_preset: String
    let page_count: Int
    let needs_review_count: Int
    let slimmed: Bool
    let created_at: Double
}

struct PageItem: Codable, Identifiable, Hashable {
    let id: String
    let page_index: Int
    let source_path: String
    let staged_path: String
    let split_side: String
    let binding_side: String
    let status: String
    let rendered_path: String?
    let thumb_path: String?
    let is_color: Bool
    let dewarp_mode: String?
    let curvature_score: Double?
    let sharpness_score: Double?
    let needs_review: Bool
    let review_reasons: [String]
    let six_points_norm: [[Double]]
    let has_ocr: Bool
    let rotation_deg: Int?
    let oriented_source_path: String?

    var effectiveRotationDeg: Int {
        rotation_deg ?? 0
    }

    var editorSourcePath: String {
        if let path = oriented_source_path, !path.isEmpty {
            return path
        }
        return staged_path
    }
}

struct ExportPdfInfo: Codable {
    let output_path: String
    let pages: Int
    let ocr_pages: Int
    let outlines: Int
    let size_bytes: Int
}

struct ExportMarkdownInfo: Codable {
    let output_path: String
    let pages: Int
    let chars: Int
}

struct SlimResult: Codable {
    let freed_bytes: Int
    let freed_mb: Double
}

struct ExportResult: Codable {
    let pdf: ExportPdfInfo
    let markdown: ExportMarkdownInfo?
    let slim: SlimResult?
}
