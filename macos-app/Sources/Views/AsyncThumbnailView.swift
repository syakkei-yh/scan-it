import SwiftUI
import AppKit
import ImageIO

final class ThumbnailCache: @unchecked Sendable {
    static let shared = ThumbnailCache()

    private let cache: NSCache<NSString, NSImage>

    private init() {
        let c = NSCache<NSString, NSImage>()
        c.countLimit = 120
        c.totalCostLimit = 48 * 1024 * 1024 // 48 MB budget for M1 8GB RAM
        self.cache = c
    }

    func image(forKey key: String) -> NSImage? {
        cache.object(forKey: key as NSString)
    }

    func setImage(_ image: NSImage, forKey key: String, cost: Int) {
        cache.setObject(image, forKey: key as NSString, cost: cost)
    }

    func invalidateAll() {
        cache.removeAllObjects()
    }

    static func downsampleCGImage(atPath path: String, maxPixelSize: Int) -> (CGImage, Int)? {
        let url = URL(fileURLWithPath: path) as CFURL
        let sourceOptions: [CFString: Any] = [
            kCGImageSourceShouldCache: false
        ]
        guard let source = CGImageSourceCreateWithURL(url, sourceOptions as CFDictionary) else {
            return nil
        }
        let thumbOptions: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize
        ]
        guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbOptions as CFDictionary) else {
            return nil
        }
        let cost = cgImage.bytesPerRow * cgImage.height
        return (cgImage, cost)
    }
}

struct AsyncThumbnailView<Placeholder: View, Overlay: View>: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    let path: String?
    let maxPixelSize: Int
    let cacheVersion: Int
    @ViewBuilder let placeholder: () -> Placeholder
    @ViewBuilder let imageOverlay: () -> Overlay

    @State private var loadedImage: NSImage?
    @State private var loadedKey: String = ""
    @State private var appeared: Bool = false

    init(
        path: String?,
        maxPixelSize: Int = 400,
        cacheVersion: Int = 0,
        @ViewBuilder placeholder: @escaping () -> Placeholder,
        @ViewBuilder imageOverlay: @escaping () -> Overlay
    ) {
        self.path = path
        self.maxPixelSize = maxPixelSize
        self.cacheVersion = cacheVersion
        self.placeholder = placeholder
        self.imageOverlay = imageOverlay
    }

    private var cacheKey: String {
        "\(path ?? "")#\(maxPixelSize)#\(cacheVersion)"
    }

    var body: some View {
        let key = cacheKey
        let memoryCached: NSImage? = {
            if loadedKey == key, let loadedImage {
                return loadedImage
            }
            guard let path, !path.isEmpty else { return nil }
            return ThumbnailCache.shared.image(forKey: key)
        }()

        Group {
            if let img = memoryCached {
                Image(nsImage: img)
                    .resizable()
                    .scaledToFit()
                    .opacity(appeared || loadedKey != key || reduceMotion ? 1.0 : 0.0)
                    .overlay {
                        imageOverlay()
                    }
            } else {
                placeholder()
            }
        }
        .task(id: key) {
            guard let path, !path.isEmpty else {
                loadedImage = nil
                loadedKey = ""
                appeared = false
                return
            }
            // Instant zero-flash hit when already resident in NSCache
            if let cached = ThumbnailCache.shared.image(forKey: key) {
                loadedImage = cached
                loadedKey = key
                appeared = true
                return
            }
            loadedImage = nil
            loadedKey = ""
            appeared = false
            let targetSize = maxPixelSize
            let decoded = await Task.detached(priority: .userInitiated) { () -> (CGImage, Int)? in
                if Task.isCancelled { return nil }
                return ThumbnailCache.downsampleCGImage(atPath: path, maxPixelSize: targetSize)
            }.value
            if Task.isCancelled { return }
            if let (cgImage, cost) = decoded {
                let nsImg = NSImage(cgImage: cgImage, size: NSSize(width: cgImage.width, height: cgImage.height))
                ThumbnailCache.shared.setImage(nsImg, forKey: key, cost: cost)
                loadedImage = nsImg
                loadedKey = key
                if reduceMotion {
                    appeared = true
                } else {
                    withAnimation(.easeOut(duration: 0.16)) {
                        appeared = true
                    }
                }
            }
        }
    }
}

extension AsyncThumbnailView where Overlay == EmptyView {
    init(
        path: String?,
        maxPixelSize: Int = 400,
        cacheVersion: Int = 0,
        @ViewBuilder placeholder: @escaping () -> Placeholder
    ) {
        self.init(
            path: path,
            maxPixelSize: maxPixelSize,
            cacheVersion: cacheVersion,
            placeholder: placeholder,
            imageOverlay: { EmptyView() }
        )
    }
}

extension AsyncThumbnailView where Placeholder == SwissCrosshairPlaceholder, Overlay == EmptyView {
    init(
        path: String?,
        maxPixelSize: Int = 400,
        cacheVersion: Int = 0
    ) {
        self.init(
            path: path,
            maxPixelSize: maxPixelSize,
            cacheVersion: cacheVersion,
            placeholder: { SwissCrosshairPlaceholder() },
            imageOverlay: { EmptyView() }
        )
    }
}

struct SwissCrosshairPlaceholder: View {
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        ZStack {
            Rectangle().fill(p.chromeBg.opacity(0.65))
            Canvas { ctx, size in
                let cx = size.width * 0.5
                let cy = size.height * 0.5
                var h = Path()
                h.move(to: CGPoint(x: cx - 10, y: cy))
                h.addLine(to: CGPoint(x: cx + 10, y: cy))
                var v = Path()
                v.move(to: CGPoint(x: cx, y: cy - 10))
                v.addLine(to: CGPoint(x: cx, y: cy + 10))
                ctx.stroke(h, with: .color(p.inkTertiary.opacity(0.45)), lineWidth: 1)
                ctx.stroke(v, with: .color(p.inkTertiary.opacity(0.45)), lineWidth: 1)
            }
        }
    }
}
