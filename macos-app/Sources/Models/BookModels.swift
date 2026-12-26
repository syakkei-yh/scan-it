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
    let skipped_count: Int?
    let skipped_files: [String]?
}

enum BookProfilePreset: String, CaseIterable, Identifiable, Codable {
    case reference
    case novel
    case magazine
    case single_sheet

    var id: String { rawValue }

    var title: String {
        switch self {
        case .reference: return "参考書・単語帳"
        case .novel: return "小説・法律書"
        case .magazine: return "問題集・図鑑"
        case .single_sheet: return "プリント・単ページ"
        }
    }

    var subtitle: String {
        switch self {
        case .reference: return "技術書・横書き見開き"
        case .novel: return "新書・文庫・縦書き右綴じ"
        case .magazine: return "雑誌・図版・カラー重視"
        case .single_sheet: return "1枚=1頁・フラット補正"
        }
    }

    var iconName: String {
        switch self {
        case .reference: return "text.book.closed"
        case .novel: return "book.closed"
        case .magazine: return "photo.on.rectangle.angled"
        case .single_sheet: return "doc.text"
        }
    }

    var defaultWritingMode: String {
        switch self {
        case .novel: return "vertical"
        default: return "horizontal"
        }
    }

    var defaultBindingDirection: String {
        switch self {
        case .novel: return "r2l"
        default: return "l2r"
        }
    }

    var defaultLayout: String {
        switch self {
        case .single_sheet: return "single"
        default: return "spread"
        }
    }

    var defaultToneMode: String {
        switch self {
        case .magazine: return "color"
        case .novel: return "gray"
        default: return "auto"
        }
    }
}

struct CalibrationDraft: Equatable {
    var title: String
    var writingMode: String
    var bindingDirection: String
    var layout: String
    var pageSizePreset: String
    var bookProfile: String
    var toneMode: String
    var removeFingers: Bool
    var sampleIndex: Int
    var photoCount: Int
}

struct CalibrationPreviewResult: Codable {
    let source_image_path: String
    let layout: String
    let ten_points_norm: [[Double]]
    let six_points_norm: [[Double]]
    let preview_paths: [String]
    let photo_count: Int?
    let sample_index: Int?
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
    let remove_fingers: Bool?
    let page_count: Int
    let needs_review_count: Int
    let slimmed: Bool
    let created_at: Double
}

struct PageOverrides: Codable, Hashable {
    let tone_mode: String?
    let remove_fingers: Bool?
    let six_points_norm: [[Double]]?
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
    let ten_points_norm: [[Double]]?
    let paired_page_id: String?
    let spread_source_path: String?
    let has_ocr: Bool
    let rotation_deg: Int?
    let oriented_source_path: String?
    let finger_removed: Bool?
    let overrides: PageOverrides?

    var isFingerRemoved: Bool {
        finger_removed ?? false
    }

    var effectiveRotationDeg: Int {
        rotation_deg ?? 0
    }

    var isSpreadEditable: Bool {
        split_side != "single" && !(spread_source_path?.isEmpty ?? true)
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
