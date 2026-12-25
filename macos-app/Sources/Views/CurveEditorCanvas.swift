import SwiftUI
import AppKit

struct CurveEditorCanvas: View {
    @EnvironmentObject var appState: AppState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let page: PageItem

    // 6 normalized control points: [TL, TM, TR, BL, BM, BR] in [0..1]
    @State private var points: [CGPoint] = [
        CGPoint(x: 0.02, y: 0.02),
        CGPoint(x: 0.50, y: 0.02),
        CGPoint(x: 0.98, y: 0.02),
        CGPoint(x: 0.02, y: 0.98),
        CGPoint(x: 0.50, y: 0.98),
        CGPoint(x: 0.98, y: 0.98),
    ]
    @State private var toneMode: String = "auto"
    @State private var activeHandle: Int? = nil
    @State private var resetSpinAngle: Double = 0
    @State private var rotateSpinAngle: Double = 0
    @State private var scanlineProgress: CGFloat = 0.0

    private let labels = ["TL", "TOP ARC", "TR", "BL", "BOT ARC", "BR"]
    private let jpLabels = ["左上", "上カーブ頂点", "右上", "左下", "下カーブ頂点", "右下"]

    private var liveCurvature: Double {
        guard points.count == 6 else { return 0 }
        let topMidY = 0.5 * (points[0].y + points[2].y)
        let botMidY = 0.5 * (points[3].y + points[5].y)
        return Double(0.5 * (abs(points[1].y - topMidY) + abs(points[4].y - botMidY)))
    }

    var body: some View {
        VStack(spacing: 0) {
            // Optical top calibration bar
            HStack(spacing: 12) {
                HStack(spacing: 8) {
                    SwissStatusLED(state: appState.isBusy ? .busy : (page.needs_review ? .warning : .ready), size: 6)
                    Text(String(format: "P.%03d", page.page_index + 1))
                        .font(SwissType.monoDigits(13, weight: .bold))
                        .foregroundStyle(SwissPalette.Darkroom.ink)
                    Text("— 曲面＆トーン校正スタジオ")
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

                Spacer()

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

                Button {
                    pickReplacementPhoto()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "photo.on.rectangle")
                        Text("差替...")
                    }
                    .foregroundStyle(SwissPalette.Darkroom.ink)
                }
                .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                .disabled(appState.isBusy)

                Button {
                    appState.selectedPageForEdit = nil
                } label: {
                    HStack(spacing: 5) {
                        Text("閉じる")
                        SwissKeycap(text: "ESC", onDarkSurface: true)
                    }
                    .foregroundStyle(SwissPalette.Darkroom.ink)
                }
                .buttonStyle(SwissButtonStyle(variant: .ghost, compact: true))
                .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
            .background(SwissPalette.Darkroom.dock)

            Rectangle().fill(SwissPalette.Darkroom.rule).frame(height: 1)

            // Side-by-side optical comparison bench
            HStack(spacing: 18) {
                // Left: Original photo with Leica-style precision optical reticle
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        SwissSectionLabel(code: "ORIGINAL", title: "原本写真（6点ハンドルをドラッグ）", darkSurface: true)
                        Spacer()
                        if let idx = activeHandle {
                            Text(String(format: "%@  X %.3f  Y %.3f", labels[idx], points[idx].x, points[idx].y))
                                .font(SwissType.monoDigits(9.5, weight: .semibold))
                                .foregroundStyle(SwissPalette.Darkroom.orange)
                                .transition(.opacity)
                        } else {
                            Text("6PT BEZIER")
                                .font(SwissType.monoLabel(9.5))
                                .foregroundStyle(SwissPalette.Darkroom.muted)
                        }
                    }

                    GeometryReader { geo in
                        ZStack {
                            Color.black.opacity(0.32)
                            AsyncThumbnailView(
                                path: page.editorSourcePath,
                                maxPixelSize: 1200,
                                cacheVersion: appState.cacheVersion(for: page.id),
                                placeholder: {
                                    SwissCrosshairPlaceholder()
                                        .frame(width: geo.size.width, height: geo.size.height)
                                },
                                imageOverlay: {
                                    GeometryReader { imgGeo in
                                        opticalMeshOverlay(in: imgGeo.size)
                                    }
                                }
                            )
                            .frame(width: geo.size.width, height: geo.size.height)
                        }
                    }
                    .frame(minHeight: 440)
                    .overlay(Rectangle().stroke(SwissPalette.Darkroom.rule, lineWidth: 1))
                }

                // Right: Pure white ScanSnap output preview + live scanline sweep on replay
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        SwissSectionLabel(code: "OUTPUT", title: "仕上げプレビュー", darkSurface: true)
                        Spacer()
                        Text(page.is_color ? "COLOR RGB" : "8BIT GRAY")
                            .font(SwissType.monoLabel(9.5, weight: .medium))
                            .foregroundStyle(SwissPalette.Darkroom.muted)
                    }

                    GeometryReader { geo in
                        ZStack {
                            Color.white
                            if let rpath = page.rendered_path {
                                AsyncThumbnailView(
                                    path: rpath,
                                    maxPixelSize: 1200,
                                    cacheVersion: appState.cacheVersion(for: page.id)
                                )
                                .padding(6)
                            } else {
                                Text("未処理")
                                    .font(SwissType.monoLabel(11))
                                    .foregroundStyle(.gray)
                            }

                            // Crisp 1px optical scanline sweep while replaying
                            if appState.isBusy && !reduceMotion {
                                VStack(spacing: 0) {
                                    LinearGradient(
                                        colors: [SwissPalette.Darkroom.orange.opacity(0.0), SwissPalette.Darkroom.orange.opacity(0.18)],
                                        startPoint: .top,
                                        endPoint: .bottom
                                    )
                                    .frame(height: 28)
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
                    .frame(minHeight: 440)
                    .overlay(Rectangle().stroke(SwissPalette.Darkroom.rule, lineWidth: 1))
                }
            }
            .padding(18)
            .background(SwissPalette.Darkroom.canvas)

            Rectangle().fill(SwissPalette.Darkroom.rule).frame(height: 1)

            // Tactile bottom hardware instrument dock
            HStack(spacing: 16) {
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
                .frame(width: 280)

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
                    Text("CURVATURE")
                        .font(SwissType.monoLabel(9.5))
                        .foregroundStyle(SwissPalette.Darkroom.muted)
                    Text(String(format: "%.3f", liveCurvature))
                        .font(SwissType.monoDigits(11, weight: .semibold))
                        .foregroundStyle(liveCurvature > 0.04 ? SwissPalette.Darkroom.orange : SwissPalette.Darkroom.ink)
                        .contentTransition(.numericText())
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(SwissPalette.Darkroom.surface)
                .overlay(Rectangle().stroke(SwissPalette.Darkroom.rule, lineWidth: 1))

                Button {
                    let payload = points.map { [Double($0.x), Double($0.y)] }
                    Task {
                        await appState.replayPage(pageId: page.id, sixPointsNorm: payload, toneMode: toneMode)
                    }
                } label: {
                    HStack(spacing: 7) {
                        Text(appState.isBusy ? "処理中..." : "適用して反映")
                        SwissKeycap(text: "⌘↩", onDarkSurface: true)
                    }
                }
                .buttonStyle(SwissButtonStyle(variant: .primary))
                .keyboardShortcut(.return, modifiers: [.command])
                .disabled(appState.isBusy)
            }
            .padding(.horizontal, 18)
            .padding(.vertical, 12)
            .background(SwissPalette.Darkroom.dock)
        }
        .frame(minWidth: 960, minHeight: 590)
        .background(SwissPalette.Darkroom.canvas)
        .onAppear {
            loadInitialPoints()
        }
        .onChange(of: page.six_points_norm) { _, _ in
            loadInitialPoints()
        }
        .onChange(of: page.rotation_deg) { _, _ in
            loadInitialPoints()
        }
    }

    private func loadInitialPoints() {
        if page.six_points_norm.count == 6 {
            points = page.six_points_norm.map {
                CGPoint(x: max(0.0, min(1.0, $0[0])), y: max(0.0, min(1.0, $0[1])))
            }
        } else {
            points = [
                CGPoint(x: 0.02, y: 0.02),
                CGPoint(x: 0.50, y: 0.02),
                CGPoint(x: 0.98, y: 0.02),
                CGPoint(x: 0.02, y: 0.98),
                CGPoint(x: 0.50, y: 0.98),
                CGPoint(x: 0.98, y: 0.98),
            ]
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

    @ViewBuilder
    private func opticalMeshOverlay(in size: CGSize) -> some View {
        let pxPts = points.map { CGPoint(x: $0.x * size.width, y: $0.y * size.height) }
        ZStack {
            Canvas { ctx, _ in
                let tl = pxPts[0], tm = pxPts[1], tr = pxPts[2]
                let bl = pxPts[3], bm = pxPts[4], br = pxPts[5]

                let sampleCount = 41
                let topCurve = evalAsymCurveArcLen(p0: tl, p1: tm, p2: tr, count: sampleCount)
                let botCurve = evalAsymCurveArcLen(p0: bl, p1: bm, p2: br, count: sampleCount)

                // Dark hair outline underneath for instant legibility over bright paper margins
                var outline = Path()
                outline.move(to: topCurve[0])
                for pt in topCurve.dropFirst() { outline.addLine(to: pt) }
                for pt in botCurve.reversed() { outline.addLine(to: pt) }
                outline.closeSubpath()

                ctx.stroke(outline, with: .color(Color.black.opacity(0.45)), lineWidth: 2.5)
                ctx.stroke(outline, with: .color(Color.white.opacity(0.95)), lineWidth: 1.2)

                let guideStyle = StrokeStyle(lineWidth: 0.75, dash: [3, 4])

                // 3 interior horizontal guide curves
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

            ForEach(0..<6, id: \.self) { idx in
                let isArchPeak = (idx == 1 || idx == 4)
                let isActive = (activeHandle == idx)
                let dimmed = (activeHandle != nil && !isActive)

                ZStack {
                    // Expanding concentric focus ring while dragging
                    if isActive {
                        Circle()
                            .stroke(
                                isArchPeak ? SwissPalette.Darkroom.orange.opacity(0.75) : Color.white.opacity(0.75),
                                lineWidth: 1.25
                            )
                            .frame(width: 30, height: 30)
                            .transition(.scale(scale: 0.65).combined(with: .opacity))
                    }

                    if isArchPeak {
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
                .opacity(dimmed ? 0.55 : 1.0)
                .scaleEffect(isActive && !reduceMotion ? 1.12 : 1.0)
                .animation(SwissMotion.resolve(SwissMotion.snappy, reduceMotion: reduceMotion), value: isActive)
                .position(pxPts[idx])
                .help(jpLabels[idx])
                .gesture(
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

                // Floating coordinate HUD tracking active handle
                if isActive {
                    let hx = min(max(58, pxPts[idx].x + 28), size.width - 58)
                    let hy = min(max(18, pxPts[idx].y - 24), size.height - 18)
                    Text(String(format: "%.3f, %.3f", points[idx].x, points[idx].y))
                        .font(SwissType.monoDigits(9, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 2)
                        .background(Color.black.opacity(0.82))
                        .overlay(Rectangle().stroke(isArchPeak ? SwissPalette.Darkroom.orange : Color.white.opacity(0.4), lineWidth: 0.75))
                        .position(x: hx, y: hy)
                        .allowsHitTesting(false)
                }
            }
        }
    }

    private func pickReplacementPhoto() {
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
