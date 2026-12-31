import SwiftUI

// MARK: - Swiss Precision Palette (Adaptive Light / Dark + Optical Darkroom)

struct SwissPalette: Sendable {
    let canvasBg: Color
    let chromeBg: Color
    let cardBg: Color
    let cardElevatedBg: Color
    let ruleLine: Color
    let ruleSubtle: Color
    let inkPrimary: Color
    let inkSecondary: Color
    let inkTertiary: Color
    let signalOrange: Color
    let signalOrangeSoft: Color
    let statusGreen: Color
    let keycapBg: Color
    let keycapBorder: Color
    let shadowColor: Color

    static func forScheme(_ scheme: ColorScheme) -> SwissPalette {
        scheme == .dark ? .dark : .light
    }

    static let light = SwissPalette(
        canvasBg: Color(red: 0.961, green: 0.965, blue: 0.957),        // #F5F6F4
        chromeBg: Color(red: 0.918, green: 0.925, blue: 0.914),        // #EAECE9
        cardBg: Color(red: 1.000, green: 1.000, blue: 1.000),          // #FFFFFF
        cardElevatedBg: Color(red: 0.985, green: 0.987, blue: 0.982),
        ruleLine: Color(red: 0.827, green: 0.839, blue: 0.824),        // #D3D6D2
        ruleSubtle: Color(red: 0.890, green: 0.902, blue: 0.886),      // #E3E6E2
        inkPrimary: Color(red: 0.078, green: 0.082, blue: 0.078),      // #141514
        inkSecondary: Color(red: 0.384, green: 0.400, blue: 0.384),    // #626662
        inkTertiary: Color(red: 0.553, green: 0.569, blue: 0.553),     // #8D918D
        signalOrange: Color(red: 0.910, green: 0.365, blue: 0.165),    // #E85D2A (Braun Signal)
        signalOrangeSoft: Color(red: 0.910, green: 0.365, blue: 0.165).opacity(0.11),
        statusGreen: Color(red: 0.184, green: 0.490, blue: 0.341),     // #2F7D57
        keycapBg: Color(red: 0.969, green: 0.973, blue: 0.965),
        keycapBorder: Color(red: 0.788, green: 0.800, blue: 0.784),
        shadowColor: Color.black.opacity(0.08)
    )

    static let dark = SwissPalette(
        canvasBg: Color(red: 0.078, green: 0.082, blue: 0.086),        // #141516
        chromeBg: Color(red: 0.110, green: 0.114, blue: 0.122),        // #1C1D1F
        cardBg: Color(red: 0.125, green: 0.133, blue: 0.145),          // #202225
        cardElevatedBg: Color(red: 0.153, green: 0.161, blue: 0.176),
        ruleLine: Color(red: 0.176, green: 0.188, blue: 0.200),        // #2D3033
        ruleSubtle: Color(red: 0.141, green: 0.149, blue: 0.161),      // #242629
        inkPrimary: Color(red: 0.941, green: 0.945, blue: 0.933),      // #F0F1EE
        inkSecondary: Color(red: 0.584, green: 0.600, blue: 0.584),    // #959995
        inkTertiary: Color(red: 0.404, green: 0.420, blue: 0.404),     // #676B67
        signalOrange: Color(red: 0.941, green: 0.416, blue: 0.220),    // #F06A38
        signalOrangeSoft: Color(red: 0.941, green: 0.416, blue: 0.220).opacity(0.16),
        statusGreen: Color(red: 0.286, green: 0.651, blue: 0.471),     // #49A678
        keycapBg: Color(red: 0.165, green: 0.173, blue: 0.184),
        keycapBorder: Color(red: 0.255, green: 0.267, blue: 0.282),
        shadowColor: Color.black.opacity(0.45)
    )

    /// Fixed optical darkroom constants for the 6-point dewarp calibration studio
    enum Darkroom {
        static let canvas = Color(red: 0.078, green: 0.082, blue: 0.086)     // #141516
        static let dock = Color(red: 0.110, green: 0.114, blue: 0.122)       // #1C1D1F
        static let surface = Color(red: 0.145, green: 0.153, blue: 0.165)    // #25272A
        static let rule = Color(red: 0.169, green: 0.180, blue: 0.196)       // #2B2E32
        static let ink = Color(red: 0.933, green: 0.937, blue: 0.925)        // #EEEFEB
        static let muted = Color(red: 0.541, green: 0.557, blue: 0.545)      // #8A8E8B
        static let orange = Color(red: 0.910, green: 0.365, blue: 0.165)     // #E85D2A
    }
}

// MARK: - Mechanical & Optical Motion Curves

enum SwissMotion {
    static let tactile: Animation = .spring(duration: 0.22, bounce: 0.12)
    static let detent: Animation = .spring(duration: 0.28, bounce: 0.06)
    static let instrument: Animation = .spring(duration: 0.36, bounce: 0.03)
    static let snappy: Animation = .spring(duration: 0.16, bounce: 0.08)

    static func resolve(_ animation: Animation, reduceMotion: Bool) -> Animation {
        reduceMotion ? .easeInOut(duration: 0.12) : animation
    }

    static func staggerDelay(for index: Int) -> Double {
        Double(min(max(0, index), 14)) * 0.020
    }
}

// MARK: - Typography Helpers

enum SwissType {
    static func monoLabel(_ size: CGFloat = 10, weight: Font.Weight = .medium) -> Font {
        .system(size: size, weight: weight, design: .monospaced)
    }

    static func monoDigits(_ size: CGFloat = 11, weight: Font.Weight = .medium) -> Font {
        .system(size: size, weight: weight, design: .monospaced).monospacedDigit()
    }

    static func ui(_ size: CGFloat = 12.5, weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight)
    }
}

// MARK: - Keycap Badge

struct SwissKeycap: View {
    @Environment(\.colorScheme) private var scheme
    let text: String
    var onDarkSurface: Bool = false

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        Text(text)
            .font(SwissType.monoLabel(9.5, weight: .semibold))
            .foregroundStyle(onDarkSurface ? Color.white.opacity(0.78) : p.inkSecondary)
            .padding(.horizontal, 4.5)
            .padding(.vertical, 1.5)
            .background(
                RoundedRectangle(cornerRadius: 3)
                    .fill(onDarkSurface ? Color.white.opacity(0.14) : p.keycapBg)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 3)
                    .stroke(onDarkSurface ? Color.white.opacity(0.24) : p.keycapBorder, lineWidth: 0.75)
            )
    }
}

// MARK: - Tactile Swiss Button Style

enum SwissButtonVariant {
    case primary
    case secondary
    case ghost
}

struct SwissButtonStyle: ButtonStyle {
    var variant: SwissButtonVariant = .secondary
    var compact: Bool = false
    @Environment(\.colorScheme) private var scheme
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var isHovered = false

    func makeBody(configuration: Configuration) -> some View {
        let p = SwissPalette.forScheme(scheme)
        let bg: Color = {
            switch variant {
            case .primary:
                if !isEnabled { return p.signalOrange.opacity(0.38) }
                if configuration.isPressed { return p.signalOrange.opacity(0.84) }
                return isHovered ? p.signalOrange.opacity(0.92) : p.signalOrange
            case .secondary:
                if configuration.isPressed { return p.ruleLine.opacity(0.75) }
                return isHovered ? p.cardElevatedBg : p.cardBg
            case .ghost:
                if configuration.isPressed { return p.ruleLine.opacity(0.55) }
                return isHovered ? p.ruleSubtle.opacity(0.85) : Color.clear
            }
        }()

        let fg: Color = {
            switch variant {
            case .primary: return .white
            case .secondary: return isEnabled ? p.inkPrimary : p.inkTertiary
            case .ghost: return isEnabled ? p.inkSecondary : p.inkTertiary
            }
        }()

        let border: Color = {
            switch variant {
            case .primary: return Color.black.opacity(0.12)
            case .secondary: return isHovered && isEnabled ? p.inkTertiary.opacity(0.55) : p.ruleLine
            case .ghost: return Color.clear
            }
        }()

        configuration.label
            .font(SwissType.ui(compact ? 11.5 : 12, weight: variant == .primary ? .semibold : .medium))
            .foregroundStyle(fg)
            .padding(.horizontal, compact ? 8 : 11)
            .padding(.vertical, compact ? 4.5 : 6)
            .background(
                RoundedRectangle(cornerRadius: 3.5)
                    .fill(bg)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 3.5)
                    .stroke(border, lineWidth: variant == .ghost ? 0 : 1)
            )
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.968 : 1.0)
            .opacity(isEnabled ? 1.0 : 0.65)
            .animation(SwissMotion.resolve(SwissMotion.snappy, reduceMotion: reduceMotion), value: configuration.isPressed)
            .animation(SwissMotion.resolve(.easeOut(duration: 0.12), reduceMotion: reduceMotion), value: isHovered)
            .onHover { hovering in
                isHovered = hovering
            }
    }
}

// MARK: - Hardware-Inspired Sliding Segmented Control

struct SwissSegmentedOption<T: Hashable>: Identifiable {
    let value: T
    let title: String
    let count: Int?

    var id: T { value }

    init(_ value: T, title: String, count: Int? = nil) {
        self.value = value
        self.title = title
        self.count = count
    }
}

struct SwissSegmentedControl<T: Hashable>: View {
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var thumbNS

    @Binding var selection: T
    let options: [SwissSegmentedOption<T>]
    var darkSurface: Bool = false
    var compact: Bool = false

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        let trackBg = darkSurface ? Color(red: 0.095, green: 0.098, blue: 0.106) : p.chromeBg
        let border = darkSurface ? SwissPalette.Darkroom.rule : p.ruleLine
        let activeFill = darkSurface ? Color(red: 0.215, green: 0.224, blue: 0.239) : p.cardBg
        let activeText = darkSurface ? SwissPalette.Darkroom.ink : p.inkPrimary
        let inactiveText = darkSurface ? SwissPalette.Darkroom.muted : p.inkSecondary

        HStack(spacing: 2) {
            ForEach(options) { opt in
                let isSelected = (selection == opt.value)
                Button {
                    guard selection != opt.value else { return }
                    withAnimation(SwissMotion.resolve(SwissMotion.detent, reduceMotion: reduceMotion)) {
                        selection = opt.value
                    }
                } label: {
                    HStack(spacing: 5) {
                        Text(opt.title)
                            .font(SwissType.ui(compact ? 11 : 11.5, weight: isSelected ? .semibold : .medium))
                        if let count = opt.count {
                            Text("\(count)")
                                .font(SwissType.monoDigits(compact ? 9.5 : 10, weight: .semibold))
                                .contentTransition(.numericText())
                                .foregroundStyle(isSelected ? p.signalOrange : inactiveText)
                        }
                    }
                    .foregroundStyle(isSelected ? activeText : inactiveText)
                    .padding(.horizontal, compact ? 8 : 11)
                    .padding(.vertical, compact ? 4 : 5)
                    .frame(maxWidth: .infinity)
                    .background {
                        if isSelected {
                            RoundedRectangle(cornerRadius: 3)
                                .fill(activeFill)
                                .overlay(
                                    RoundedRectangle(cornerRadius: 3)
                                        .stroke(border.opacity(darkSurface ? 0.9 : 0.75), lineWidth: 0.75)
                                )
                                .shadow(color: Color.black.opacity(darkSurface ? 0.30 : 0.06), radius: 1.5, y: 1)
                                .matchedGeometryEffect(id: "swiss-seg-thumb", in: thumbNS)
                        }
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2)
        .background(
            RoundedRectangle(cornerRadius: 4)
                .fill(trackBg)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 4)
                .stroke(border, lineWidth: 1)
        )
    }
}

// MARK: - Precision Status LED (Zero-CPU when idle)

enum SwissLEDState: Equatable {
    case idle
    case ready
    case busy
    case warning
}

struct SwissStatusLED: View {
    @Environment(\.colorScheme) private var scheme
    let state: SwissLEDState
    var size: CGFloat = 6

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        if state == .busy {
            SwissBusyLED(color: p.signalOrange, size: size)
        } else {
            let color: Color = {
                switch state {
                case .idle: return p.inkTertiary.opacity(0.6)
                case .ready: return p.statusGreen
                case .warning, .busy: return p.signalOrange
                }
            }()
            Circle()
                .fill(color)
                .frame(width: size, height: size)
        }
    }
}

private struct SwissBusyLED: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let color: Color
    let size: CGFloat
    @State private var pulse = false

    var body: some View {
        Circle()
            .fill(color)
            .frame(width: size, height: size)
            .opacity(pulse && !reduceMotion ? 0.35 : 1.0)
            .scaleEffect(pulse && !reduceMotion ? 0.85 : 1.0)
            .onAppear {
                guard !reduceMotion else { return }
                withAnimation(.easeInOut(duration: 0.72).repeatForever(autoreverses: true)) {
                    pulse = true
                }
            }
            .onDisappear {
                pulse = false
            }
    }
}

// MARK: - Precision Telemetry Progress Bar (Active only while busy)

struct SwissTelemetryBar: View {
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let progress: Double?
    let isBusy: Bool

    @State private var sweepOffset: CGFloat = -0.35

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        GeometryReader { geo in
            let w = max(1, geo.size.width)
            ZStack(alignment: .leading) {
                Rectangle()
                    .fill(p.ruleSubtle)
                    .frame(height: 2)

                if let progress, progress >= 0 {
                    Rectangle()
                        .fill(p.signalOrange)
                        .frame(width: w * min(1.0, max(0.02, progress)), height: 2)
                        .animation(SwissMotion.resolve(SwissMotion.instrument, reduceMotion: reduceMotion), value: progress)
                } else if isBusy {
                    Rectangle()
                        .fill(p.signalOrange)
                        .frame(width: w * 0.28, height: 2)
                        .offset(x: sweepOffset * w)
                        .onAppear {
                            guard !reduceMotion else { return }
                            sweepOffset = -0.28
                            withAnimation(.easeInOut(duration: 1.05).repeatForever(autoreverses: false)) {
                                sweepOffset = 1.0
                            }
                        }
                }
            }
        }
        .frame(height: 2)
        .clipped()
    }
}

// MARK: - Section Header Label (Swiss Index Style)

struct SwissSectionLabel: View {
    @Environment(\.colorScheme) private var scheme
    let code: String
    let title: String
    var darkSurface: Bool = false

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        HStack(spacing: 6) {
            Text(code)
                .font(SwissType.monoLabel(9.5, weight: .semibold))
                .tracking(0.8)
                .foregroundStyle(darkSurface ? SwissPalette.Darkroom.muted : p.inkTertiary)
            Text("/")
                .font(SwissType.monoLabel(9.5, weight: .regular))
                .foregroundStyle((darkSurface ? SwissPalette.Darkroom.muted : p.inkTertiary).opacity(0.6))
            Text(title)
                .font(SwissType.ui(10.5, weight: .semibold))
                .foregroundStyle(darkSurface ? SwissPalette.Darkroom.ink.opacity(0.85) : p.inkSecondary)
        }
    }
}

// MARK: - Horizontal 1px Precision Gauge

struct SwissMicroMeter: View {
    @Environment(\.colorScheme) private var scheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let label: String
    let valueText: String
    let fraction: Double
    var accent: Color? = nil

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        let clamped = min(1.0, max(0.0, fraction))
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(label)
                    .font(SwissType.monoLabel(9.5, weight: .medium))
                    .foregroundStyle(p.inkSecondary)
                Spacer()
                Text(valueText)
                    .font(SwissType.monoDigits(10, weight: .semibold))
                    .foregroundStyle(accent ?? p.inkPrimary)
                    .contentTransition(.numericText())
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Rectangle()
                        .fill(p.ruleLine.opacity(0.75))
                        .frame(height: 2)
                    Rectangle()
                        .fill(accent ?? p.inkPrimary)
                        .frame(width: max(2, geo.size.width * clamped), height: 2)
                        .animation(SwissMotion.resolve(SwissMotion.instrument, reduceMotion: reduceMotion), value: clamped)
                }
            }
            .frame(height: 2)
        }
    }
}

// MARK: - Toggle Row (Swiss Hairline Spec Sheet)

struct SwissToggleRow: View {
    @Environment(\.colorScheme) private var scheme
    let title: String
    let subtitle: String?
    @Binding var isOn: Bool

    init(_ title: String, subtitle: String? = nil, isOn: Binding<Bool>) {
        self.title = title
        self.subtitle = subtitle
        self._isOn = isOn
    }

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(SwissType.ui(12, weight: .medium))
                    .foregroundStyle(p.inkPrimary)
                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(SwissType.ui(10.5))
                        .foregroundStyle(p.inkSecondary)
                }
            }
            Spacer()
            Toggle("", isOn: $isOn)
                .labelsHidden()
                .toggleStyle(.switch)
                .controlSize(.small)
                .tint(p.signalOrange)
        }
        .padding(.vertical, 8)
        .padding(.horizontal, 12)
        .contentShape(Rectangle())
        .onTapGesture {
            isOn.toggle()
        }
    }
}

// MARK: - Horizontal Scan It! Brand Wordmark Logo (Horizon Fade Toolbar Lockup)

struct ScanItToolbarLogo: View {
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        let p = SwissPalette.forScheme(scheme)
        let isDark = (scheme == .dark)
        let ink = p.inkPrimary
        let muted = p.inkSecondary
        let orange = p.signalOrange

        Canvas { context, size in
            // Design coordinate space: 350 × 40 (low-profile, ultra-wide lowercase "scan it")
            let s = size.width / 350.0
            let ox: CGFloat = 0
            let oy = size.height / 2.0 - 20.0 * s

            @inline(__always)
            func pt(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
                CGPoint(x: ox + x * s, y: oy + y * s)
            }

            let bodyStrokeWidth = max(1.15, 1.85 * s)
            let tailStrokeWidth = max(1.0, 1.65 * s)
            let strokeStyle = StrokeStyle(lineWidth: bodyStrokeWidth, lineCap: .round, lineJoin: .round)
            let tailStyle = StrokeStyle(lineWidth: tailStrokeWidth, lineCap: .round, lineJoin: .round)

            // 1. Asymmetric lower-left tail extending from 's' baseline
            var leftTail = Path()
            leftTail.move(to: pt(10, 26.5))
            leftTail.addLine(to: pt(86, 26.5))
            let leftGradient = Gradient(stops: [
                .init(color: muted.opacity(0.0), location: 0.0),
                .init(color: muted.opacity(isDark ? 0.52 : 0.48), location: 0.65),
                .init(color: ink.opacity(isDark ? 0.80 : 0.74), location: 1.0)
            ])
            context.stroke(
                leftTail,
                with: .linearGradient(leftGradient, startPoint: pt(10, 26.5), endPoint: pt(90, 26.5)),
                style: tailStyle
            )

            // 2. Low-profile ultra-wide geometric lowercase glyphs: s c a n   i t
            var glyphs = Path()

            // s
            glyphs.move(to: pt(101, 16.5))
            glyphs.addLine(to: pt(88, 16.5))
            glyphs.addCurve(to: pt(82, 19.2), control1: pt(83.5, 16.5), control2: pt(82, 17.8))
            glyphs.addCurve(to: pt(92, 21.4), control1: pt(82, 20.8), control2: pt(85, 21.2))
            glyphs.addCurve(to: pt(102, 24.0), control1: pt(99, 21.6), control2: pt(102, 22.3))
            glyphs.addCurve(to: pt(93, 26.5), control1: pt(102, 25.8), control2: pt(99, 26.5))
            glyphs.addLine(to: pt(82, 26.5))

            // c
            glyphs.move(to: pt(136, 17.4))
            glyphs.addCurve(to: pt(125, 16.5), control1: pt(133, 16.7), control2: pt(129.5, 16.5))
            glyphs.addCurve(to: pt(114, 21.5), control1: pt(117.5, 16.5), control2: pt(114, 18.8))
            glyphs.addCurve(to: pt(125, 26.5), control1: pt(114, 24.2), control2: pt(117.5, 26.5))
            glyphs.addCurve(to: pt(136, 25.6), control1: pt(129.5, 26.5), control2: pt(133, 26.3))

            // a
            glyphs.move(to: pt(149, 17.3))
            glyphs.addCurve(to: pt(161, 16.5), control1: pt(152.5, 16.6), control2: pt(156, 16.5))
            glyphs.addCurve(to: pt(170, 20.5), control1: pt(167, 16.5), control2: pt(170, 18.0))
            glyphs.addLine(to: pt(170, 26.5))

            glyphs.move(to: pt(170, 21.3))
            glyphs.addLine(to: pt(156, 21.3))
            glyphs.addCurve(to: pt(147.5, 23.9), control1: pt(150.5, 21.3), control2: pt(147.5, 22.4))
            glyphs.addCurve(to: pt(156.5, 26.5), control1: pt(147.5, 25.4), control2: pt(150.5, 26.5))
            glyphs.addCurve(to: pt(170, 24.2), control1: pt(162.5, 26.5), control2: pt(167, 25.6))

            // n
            glyphs.move(to: pt(184, 16.5))
            glyphs.addLine(to: pt(184, 26.5))
            glyphs.move(to: pt(184, 19.8))
            glyphs.addCurve(to: pt(196.5, 16.5), control1: pt(187, 17.4), control2: pt(191, 16.5))
            glyphs.addCurve(to: pt(206.5, 21.2), control1: pt(203, 16.5), control2: pt(206.5, 18.3))
            glyphs.addLine(to: pt(206.5, 26.5))

            // i stem
            glyphs.move(to: pt(227, 16.8))
            glyphs.addLine(to: pt(227, 26.5))

            // t
            glyphs.move(to: pt(246, 12.0))
            glyphs.addLine(to: pt(246, 23.6))
            glyphs.addCurve(to: pt(254, 26.5), control1: pt(246, 25.7), control2: pt(248.5, 26.5))
            glyphs.addLine(to: pt(261, 26.5))
            glyphs.move(to: pt(239, 16.5))
            glyphs.addLine(to: pt(254, 16.5))

            let bodyGradient = Gradient(stops: [
                .init(color: ink.opacity(isDark ? 0.68 : 0.64), location: 0.0),
                .init(color: ink.opacity(isDark ? 0.86 : 0.80), location: 0.25),
                .init(color: ink.opacity(isDark ? 0.86 : 0.80), location: 0.75),
                .init(color: ink.opacity(isDark ? 0.68 : 0.64), location: 1.0)
            ])
            context.stroke(
                glyphs,
                with: .linearGradient(bodyGradient, startPoint: pt(74, 20), endPoint: pt(274, 20)),
                style: strokeStyle
            )

            // i dot
            let dotRadius = max(0.85, 1.15 * s)
            let dotCenter = pt(227, 12.5)
            let dotRect = CGRect(
                x: dotCenter.x - dotRadius,
                y: dotCenter.y - dotRadius,
                width: dotRadius * 2,
                height: dotRadius * 2
            )
            context.fill(
                Path(ellipseIn: dotRect),
                with: .color(ink.opacity(isDark ? 0.74 : 0.68))
            )

            // 3. Asymmetric upper-right tail extending from 't' crossbar
            var rightTail = Path()
            rightTail.move(to: pt(253, 16.5))
            rightTail.addLine(to: pt(340, 16.5))
            let rightGradient = Gradient(stops: [
                .init(color: ink.opacity(isDark ? 0.80 : 0.74), location: 0.0),
                .init(color: orange.opacity(isDark ? 0.62 : 0.55), location: 0.45),
                .init(color: orange.opacity(0.0), location: 1.0)
            ])
            context.stroke(
                rightTail,
                with: .linearGradient(rightGradient, startPoint: pt(252, 16.5), endPoint: pt(342, 16.5)),
                style: tailStyle
            )
        }
        .frame(width: 224, height: 26)
        .allowsHitTesting(false)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Scan It!")
    }
}
