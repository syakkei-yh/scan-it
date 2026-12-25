import AppKit
import CoreVideo
import QuartzCore
import SwiftUI

/// Pure AppKit `CALayer` + `CAAnimation` Swiss optical shutter launch animation (1.38s original timing).
/// All motion executes strictly inside macOS WindowServer on the GPU:
///   - Zero offscreen giant textures (solid CALayer blades + 4 thin edge sublayers)
///   - Zero per-frame CoreText layout ("SCAN" and "IT!" are rasterized once into CGImages)
///   - Zero SwiftUI view-graph updates during the 1.38s animation window
struct LaunchSplashView: NSViewRepresentable {
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    let onMotionSettled: () -> Void
    let onFinished: () -> Void

    func makeNSView(context: Context) -> SwissShutterNSView {
        let view = SwissShutterNSView(
            isDark: scheme == .dark,
            reduceMotion: reduceMotion,
            onMotionSettled: onMotionSettled,
            onFinished: onFinished
        )
        return view
    }

    func updateNSView(_ nsView: SwissShutterNSView, context: Context) {
        // Intentionally empty: avoid disturbing in-flight WindowServer CAAnimations
    }
}

final class SwissShutterNSView: NSView {
    private let isDark: Bool
    private let reduceMotion: Bool
    private let onMotionSettled: () -> Void
    private let onFinished: () -> Void

    private let bgLayer = CALayer()
    private let wordContainer = CALayer()
    private let scanLayer = CALayer()
    private let itLayer = CALayer()
    private let shutterContainer = CALayer()
    private let topBlade = CALayer()
    private let bottomBlade = CALayer()
    private let leftBlade = CALayer()
    private let rightBlade = CALayer()
    private let edgeLayers: [CALayer] = [CALayer(), CALayer(), CALayer(), CALayer()]

    private var hasStarted = false
    private var settledCalled = false
    private var finishedCalled = false
    private var profileSamples: [(Double, Double)] = []
    private var profileStart: CFTimeInterval = 0
    private var lastFrameTS: CFTimeInterval = 0
    private var displayLink: CVDisplayLink?

    override var isFlipped: Bool { true }

    init(
        isDark: Bool,
        reduceMotion: Bool,
        onMotionSettled: @escaping () -> Void,
        onFinished: @escaping () -> Void
    ) {
        self.isDark = isDark
        self.reduceMotion = reduceMotion
        self.onMotionSettled = onMotionSettled
        self.onFinished = onFinished
        super.init(frame: .zero)
        wantsLayer = true
        layerContentsRedrawPolicy = .onSetNeedsDisplay
        setupLayers()
    }

    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    deinit {
        stopProfiler()
    }

    private func setupLayers() {
        guard let root = layer else { return }
        root.masksToBounds = true
        root.backgroundColor = NSColor.clear.cgColor

        let bgColor = isDark
            ? NSColor(srgbRed: 0.078, green: 0.082, blue: 0.086, alpha: 1).cgColor
            : NSColor(srgbRed: 0.961, green: 0.965, blue: 0.957, alpha: 1).cgColor
        let bladeColor = isDark
            ? NSColor(srgbRed: 0.122, green: 0.129, blue: 0.141, alpha: 1).cgColor
            : NSColor(srgbRed: 0.078, green: 0.082, blue: 0.078, alpha: 1).cgColor
        let bladeBorder = isDark
            ? NSColor(srgbRed: 0.212, green: 0.227, blue: 0.247, alpha: 1).cgColor
            : NSColor(srgbRed: 0.204, green: 0.212, blue: 0.204, alpha: 1).cgColor
        let orangeColor = isDark
            ? NSColor(srgbRed: 0.941, green: 0.416, blue: 0.220, alpha: 1).cgColor
            : NSColor(srgbRed: 0.910, green: 0.365, blue: 0.165, alpha: 1).cgColor

        bgLayer.backgroundColor = bgColor
        root.addSublayer(bgLayer)

        wordContainer.addSublayer(scanLayer)
        wordContainer.addSublayer(itLayer)
        root.addSublayer(wordContainer)

        scanLayer.contentsGravity = .resizeAspect
        scanLayer.minificationFilter = .trilinear
        scanLayer.magnificationFilter = .trilinear
        scanLayer.opacity = 0

        itLayer.contentsGravity = .resizeAspect
        itLayer.minificationFilter = .trilinear
        itLayer.magnificationFilter = .trilinear
        itLayer.opacity = 0

        // Pure solid CALayers for blades -> virtually zero VRAM & zero rasterization cost
        let blades = [topBlade, bottomBlade, leftBlade, rightBlade]
        for (i, blade) in blades.enumerated() {
            blade.backgroundColor = bladeColor
            blade.borderColor = bladeBorder
            blade.borderWidth = 1.0
            blade.allowsEdgeAntialiasing = true
            let edge = edgeLayers[i]
            edge.backgroundColor = orangeColor
            blade.addSublayer(edge)
            shutterContainer.addSublayer(blade)
        }
        shutterContainer.allowsGroupOpacity = false
        root.addSublayer(shutterContainer)
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard window != nil, !hasStarted else { return }
        hasStarted = true
        // Wait 120ms for macOS initial window presentation jitter to settle while showing closed shutter
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) { [weak self] in
            self?.beginGPUAnimation()
        }
    }

    override func layout() {
        super.layout()
        guard !finishedCalled, let root = layer else { return }
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        bgLayer.frame = root.bounds
        wordContainer.frame = root.bounds
        shutterContainer.frame = root.bounds
        if !hasStarted || shutterContainer.animationKeys() == nil {
            positionClosedShutters(in: root.bounds.size)
        }
        CATransaction.commit()
    }

    override func mouseDown(with event: NSEvent) {
        notifySettled()
        triggerExitFade(duration: 0.14)
    }

    private func positionClosedShutters(in size: CGSize) {
        let w = max(1, size.width)
        let h = max(1, size.height)
        let cx = w * 0.5
        let cy = h * 0.5
        // Blade only needs to cover half screen plus rotation corner overhang (~0.92 * max)
        let big = max(w, h) * 0.92
        let halfBig = big * 0.5

        topBlade.bounds = CGRect(x: 0, y: 0, width: big, height: big)
        topBlade.position = CGPoint(x: cx, y: cy - halfBig)
        edgeLayers[0].frame = CGRect(x: 0, y: big - 1.5, width: big, height: 1.5)

        bottomBlade.bounds = CGRect(x: 0, y: 0, width: big, height: big)
        bottomBlade.position = CGPoint(x: cx, y: cy + halfBig)
        edgeLayers[1].frame = CGRect(x: 0, y: 0, width: big, height: 1.5)

        leftBlade.bounds = CGRect(x: 0, y: 0, width: big, height: big)
        leftBlade.position = CGPoint(x: cx - halfBig, y: cy)
        edgeLayers[2].frame = CGRect(x: big - 1.5, y: 0, width: 1.5, height: big)

        rightBlade.bounds = CGRect(x: 0, y: 0, width: big, height: big)
        rightBlade.position = CGPoint(x: cx + halfBig, y: cy)
        edgeLayers[3].frame = CGRect(x: 0, y: 0, width: 1.5, height: big)
    }

    private func rasterizeText(_ string: String, fontSize: CGFloat, color: NSColor, scale: CGFloat) -> (CGImage, CGSize)? {
        let font = NSFont.systemFont(ofSize: fontSize, weight: .black)
        let attrs: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: color,
        ]
        let attrStr = NSAttributedString(string: string, attributes: attrs)
        let measured = attrStr.size()
        let pad: CGFloat = 4
        let ptW = ceil(measured.width) + pad * 2
        let ptH = ceil(measured.height) + pad * 2
        let pxW = max(1, Int(ceil(ptW * scale)))
        let pxH = max(1, Int(ceil(ptH * scale)))

        guard let cs = CGColorSpace(name: CGColorSpace.sRGB),
              let ctx = CGContext(
                  data: nil,
                  width: pxW,
                  height: pxH,
                  bitsPerComponent: 8,
                  bytesPerRow: 0,
                  space: cs,
                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
              ) else {
            return nil
        }
        ctx.scaleBy(x: scale, y: scale)
        ctx.setShouldAntialias(true)
        ctx.setShouldSmoothFonts(true)

        let nsCtx = NSGraphicsContext(cgContext: ctx, flipped: false)
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = nsCtx
        attrStr.draw(at: NSPoint(x: pad, y: pad))
        NSGraphicsContext.restoreGraphicsState()

        guard let cg = ctx.makeImage() else { return nil }
        return (cg, CGSize(width: ptW, height: ptH))
    }

    private func beginGPUAnimation() {
        guard !finishedCalled, let root = layer, let win = window else { return }
        let size = root.bounds.size
        guard size.width > 10, size.height > 10 else {
            notifySettled()
            finishImmediately()
            return
        }

        let scale = win.backingScaleFactor > 0 ? win.backingScaleFactor : 2.0
        let w = size.width
        let h = size.height
        let cx = w * 0.5
        let cy = h * 0.5
        let fs = min(max(w * 0.125, 68), 144)

        let inkColor = isDark
            ? NSColor(srgbRed: 0.941, green: 0.945, blue: 0.933, alpha: 1)
            : NSColor(srgbRed: 0.078, green: 0.082, blue: 0.078, alpha: 1)
        let orangeNS = isDark
            ? NSColor(srgbRed: 0.941, green: 0.416, blue: 0.220, alpha: 1)
            : NSColor(srgbRed: 0.910, green: 0.365, blue: 0.165, alpha: 1)

        if reduceMotion {
            if let (scanImg, scanSz) = rasterizeText("SCAN", fontSize: min(fs, 72), color: inkColor, scale: scale),
               let (itImg, itSz) = rasterizeText("IT!", fontSize: min(fs, 72), color: orangeNS, scale: scale) {
                let gap = min(fs, 72) * 0.18
                let totalW = scanSz.width + gap + itSz.width
                let sx = cx - totalW * 0.5 + scanSz.width * 0.5
                let ix = cx - totalW * 0.5 + scanSz.width + gap + itSz.width * 0.5
                CATransaction.begin()
                CATransaction.setDisableActions(true)
                shutterContainer.isHidden = true
                scanLayer.contents = scanImg
                scanLayer.contentsScale = scale
                scanLayer.bounds = CGRect(origin: .zero, size: scanSz)
                scanLayer.position = CGPoint(x: sx, y: cy)
                scanLayer.opacity = 1
                itLayer.contents = itImg
                itLayer.contentsScale = scale
                itLayer.bounds = CGRect(origin: .zero, size: itSz)
                itLayer.position = CGPoint(x: ix, y: cy)
                itLayer.opacity = 1
                CATransaction.commit()
            }
            notifySettled()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.22) { [weak self] in
                self?.triggerExitFade(duration: 0.16)
            }
            return
        }

        // Pre-rasterize crisp Retina text textures ONCE before animation begins
        guard let (scanImg, scanSz) = rasterizeText("SCAN", fontSize: fs, color: inkColor, scale: scale),
              let (itImg, itSz) = rasterizeText("IT!", fontSize: fs, color: orangeNS, scale: scale) else {
            notifySettled()
            finishImmediately()
            return
        }

        let spaceW = fs * 0.14
        let totalW = scanSz.width + spaceW + itSz.width
        let scanFinalX = cx - totalW * 0.5 + scanSz.width * 0.5
        let itFinalX = cx - totalW * 0.5 + scanSz.width + spaceW + itSz.width * 0.5
        let maxGap = max(w, h) * 0.66
        let big = max(w, h) * 0.92
        let halfBig = big * 0.5

        if ProcessInfo.processInfo.environment["SCANIT_PROFILE_LAUNCH"] == "1" {
            startProfiler()
        }

        // Start a single atomic CoreAnimation transaction submitted directly to WindowServer GPU
        let t0 = CACurrentMediaTime() + 0.016

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        // Setup static text images & exact final model values
        bgLayer.frame = root.bounds
        wordContainer.frame = root.bounds
        shutterContainer.frame = root.bounds
        positionClosedShutters(in: size)

        scanLayer.contents = scanImg
        scanLayer.contentsScale = scale
        scanLayer.bounds = CGRect(origin: .zero, size: scanSz)
        scanLayer.position = CGPoint(x: scanFinalX, y: cy)
        scanLayer.opacity = 1.0

        itLayer.contents = itImg
        itLayer.contentsScale = scale
        itLayer.bounds = CGRect(origin: .zero, size: itSz)
        itLayer.position = CGPoint(x: itFinalX, y: cy)
        itLayer.opacity = 1.0

        // Final model state for shutter rotation & blade open positions
        let openTopPos = CGPoint(x: cx, y: cy - halfBig - maxGap * 0.55)
        let openBotPos = CGPoint(x: cx, y: cy + halfBig + maxGap * 0.55)
        let openLeftPos = CGPoint(x: cx - halfBig - maxGap * 0.85, y: cy)
        let openRightPos = CGPoint(x: cx + halfBig + maxGap * 0.85, y: cy)

        let shutterCurve = CAMediaTimingFunction(controlPoints: 0.76, 0.0, 0.24, 1.0)
        let zoomCurve = CAMediaTimingFunction(controlPoints: 0.16, 1.0, 0.30, 1.0)
        let shiftCurve = CAMediaTimingFunction(controlPoints: 0.33, 1.0, 0.68, 1.0)

        // 1. Shutter rotation (0 -> 0.28 rad, 0.56s)
        let rotAnim = CABasicAnimation(keyPath: "transform.rotation.z")
        rotAnim.fromValue = 0.0
        rotAnim.toValue = 0.28
        rotAnim.beginTime = t0
        rotAnim.duration = 0.56
        rotAnim.timingFunction = shutterCurve
        rotAnim.fillMode = .backwards
        shutterContainer.setAffineTransform(CGAffineTransform(rotationAngle: 0.28))
        shutterContainer.add(rotAnim, forKey: "shutterRot")

        // 2. Four solid shutter blades parting cleanly
        let bladeMoves: [(CALayer, CGPoint)] = [
            (topBlade, openTopPos),
            (bottomBlade, openBotPos),
            (leftBlade, openLeftPos),
            (rightBlade, openRightPos),
        ]
        for (i, (blade, toPos)) in bladeMoves.enumerated() {
            let fromPos = blade.position
            blade.position = toPos
            let moveAnim = CABasicAnimation(keyPath: "position")
            moveAnim.fromValue = NSValue(point: fromPos)
            moveAnim.toValue = NSValue(point: toPos)
            moveAnim.beginTime = t0
            moveAnim.duration = 0.56
            moveAnim.timingFunction = shutterCurve
            moveAnim.fillMode = .backwards
            blade.add(moveAnim, forKey: "bladeMove")

            let edge = edgeLayers[i]
            edge.opacity = 0.0
            let edgeFade = CABasicAnimation(keyPath: "opacity")
            edgeFade.fromValue = 1.0
            edgeFade.toValue = 0.0
            edgeFade.beginTime = t0
            edgeFade.duration = 0.52
            edgeFade.timingFunction = shutterCurve
            edgeFade.fillMode = .backwards
            edge.add(edgeFade, forKey: "edgeFade")
        }

        // 3. Giant "SCAN" zoom-slam (2.5× -> 1.0×, t=0.08s..0.68s)
        let scaleAnim = CABasicAnimation(keyPath: "transform.scale")
        scaleAnim.fromValue = 2.5
        scaleAnim.toValue = 1.0
        scaleAnim.beginTime = t0 + 0.08
        scaleAnim.duration = 0.60
        scaleAnim.timingFunction = zoomCurve
        scaleAnim.fillMode = .backwards
        scanLayer.add(scaleAnim, forKey: "scanScale")

        let scanFade = CABasicAnimation(keyPath: "opacity")
        scanFade.fromValue = 0.0
        scanFade.toValue = 1.0
        scanFade.beginTime = t0 + 0.08
        scanFade.duration = 0.16
        scanFade.fillMode = .backwards
        scanLayer.add(scanFade, forKey: "scanFade")

        // 4. "SCAN" glides smoothly left from dead center to lockup slot (t=0.48s..0.78s)
        let shiftAnim = CABasicAnimation(keyPath: "position.x")
        shiftAnim.fromValue = cx
        shiftAnim.toValue = scanFinalX
        shiftAnim.beginTime = t0 + 0.48
        shiftAnim.duration = 0.30
        shiftAnim.timingFunction = shiftCurve
        shiftAnim.fillMode = .backwards
        scanLayer.add(shiftAnim, forKey: "scanShift")

        // 5. Braun signal-orange "IT!" springs upward from bottom (t=0.54s)
        let itSpring = CASpringAnimation(keyPath: "position.y")
        itSpring.fromValue = h * 0.88
        itSpring.toValue = cy
        itSpring.mass = 1.0
        itSpring.stiffness = 240.0
        itSpring.damping = 15.5
        itSpring.initialVelocity = 3.0
        itSpring.beginTime = t0 + 0.54
        itSpring.duration = max(0.50, itSpring.settlingDuration)
        itSpring.fillMode = .backwards
        itLayer.add(itSpring, forKey: "itSpring")

        let itFade = CABasicAnimation(keyPath: "opacity")
        itFade.fromValue = 0.0
        itFade.toValue = 1.0
        itFade.beginTime = t0 + 0.54
        itFade.duration = 0.11
        itFade.fillMode = .backwards
        itLayer.add(itFade, forKey: "itFade")

        CATransaction.commit()

        // t=1.06s: All motion has completely settled -> mount live workspace underneath solid overlay
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.06) { [weak self] in
            self?.notifySettled()
        }

        // t=1.12s: Smooth GPU fade-out revealing the already-settled Swiss workspace
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.12) { [weak self] in
            self?.triggerExitFade(duration: 0.30)
        }
    }

    private func notifySettled() {
        guard !settledCalled else { return }
        settledCalled = true
        onMotionSettled()
    }

    private func triggerExitFade(duration: Double) {
        guard !finishedCalled, let root = layer else { return }
        finishedCalled = true
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        root.opacity = 0.0
        let fade = CABasicAnimation(keyPath: "opacity")
        fade.fromValue = 1.0
        fade.toValue = 0.0
        fade.duration = duration
        fade.timingFunction = CAMediaTimingFunction(name: .easeOut)
        root.add(fade, forKey: "rootFade")
        CATransaction.commit()

        DispatchQueue.main.asyncAfter(deadline: .now() + duration + 0.03) { [weak self] in
            self?.stopProfiler(writeReport: true)
            self?.onFinished()
        }
    }

    private func finishImmediately() {
        guard !finishedCalled else { return }
        finishedCalled = true
        stopProfiler(writeReport: true)
        onFinished()
    }

    // MARK: - Optional CVDisplayLink Profiler (enabled only when SCANIT_PROFILE_LAUNCH=1)

    private func startProfiler() {
        profileStart = CACurrentMediaTime()
        lastFrameTS = profileStart
        profileSamples.removeAll()
        profileSamples.reserveCapacity(120)

        var dl: CVDisplayLink?
        CVDisplayLinkCreateWithActiveCGDisplays(&dl)
        guard let link = dl else { return }
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        CVDisplayLinkSetOutputCallback(link, { _, _, _, _, _, userInfo -> CVReturn in
            guard let ptr = userInfo else { return kCVReturnSuccess }
            let view = Unmanaged<SwissShutterNSView>.fromOpaque(ptr).takeUnretainedValue()
            let now = CACurrentMediaTime()
            let dtMs = (now - view.lastFrameTS) * 1000.0
            view.lastFrameTS = now
            view.profileSamples.append((now - view.profileStart, dtMs))
            return kCVReturnSuccess
        }, selfPtr)
        CVDisplayLinkStart(link)
        self.displayLink = link
    }

    private func stopProfiler(writeReport: Bool = false) {
        if let link = displayLink {
            CVDisplayLinkStop(link)
            displayLink = nil
        }
        if writeReport && !profileSamples.isEmpty {
            let totalFrames = profileSamples.count
            let dts = profileSamples.dropFirst().map { $0.1 }
            let avgDt = dts.isEmpty ? 0 : dts.reduce(0, +) / Double(dts.count)
            let maxDt = dts.max() ?? 0
            let drops = dts.filter { $0 > 25.0 }.count
            let fps = avgDt > 0 ? 1000.0 / avgDt : 0
            var lines = [
                String(format: "frames=%d avg_dt=%.2fms fps=%.1f max_dt=%.2fms drops_gt_25ms=%d", totalFrames, avgDt, fps, maxDt, drops),
            ]
            for (t, dt) in profileSamples where dt > 20.0 {
                lines.append(String(format: "  spike t=%.3fs dt=%.2fms", t, dt))
            }
            try? lines.joined(separator: "\n").write(
                toFile: "/tmp/scanit_launch_profile.txt",
                atomically: true,
                encoding: .utf8
            )
        }
    }
}
