import SwiftUI

/// Organic microphone-driven waveform that shows a symmetric resting acoustic wave when idle
/// and flows smoothly with multi-harmonic motion while recording.
struct Waveform: View {
    var level: Double            // 0...1
    var active: Bool
    var bars: Int = 20
    var tint: Color = FlowTheme.live
    var height: CGFloat = 24

    @State private var smoothedLevel: Double = 0
    @State private var phase: Double = 0

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: !active)) { context in
            Canvas { ctx, size in
                let count = max(5, bars)
                let slot = size.width / CGFloat(count)
                let barWidth = max(2.0, min(3.4, slot * 0.54))
                let shaped = pow(max(0, min(1, smoothedLevel)), 0.58)

                for i in 0..<count {
                    let t = count > 1 ? Double(i) / Double(count - 1) : 0.5
                    let envelope = pow(sin(Double.pi * t), 0.72)

                    let normalized: Double
                    let alpha: Double
                    if active {
                        let primary = (sin(phase * 1.15 + t * 5.2) + 1) * 0.5
                        let harmonic = (sin(phase * 1.95 - t * 8.4) + 1) * 0.5
                        let wave = primary * 0.62 + harmonic * 0.38
                        let amplitude = 0.22 + 0.78 * max(shaped, 0.14)
                        normalized = min(1.0, max(0.14, (0.14 + 0.86 * wave * amplitude) * (0.30 + 0.70 * envelope)))
                        alpha = 0.42 + 0.58 * envelope
                    } else {
                        let ripple = 0.85 + 0.15 * sin(t * Double.pi * 3.0)
                        normalized = max(0.14, (0.14 + 0.52 * envelope * ripple))
                        alpha = 0.26 + 0.34 * envelope
                    }

                    let barHeight = max(barWidth, CGFloat(normalized) * size.height)
                    let x = CGFloat(i) * slot + (slot - barWidth) / 2
                    let rect = CGRect(x: x, y: (size.height - barHeight) / 2, width: barWidth, height: barHeight)
                    ctx.fill(Path(roundedRect: rect, cornerRadius: barWidth / 2), with: .color(tint.opacity(alpha)))
                }
            }
            .onChange(of: context.date) { _, _ in advanceWave() }
        }
        .frame(height: height)
        .onChange(of: active) { _, isActive in
            if !isActive {
                smoothedLevel = 0
                phase = 0
            }
        }
    }

    private func advanceWave() {
        let clamped = max(0, min(1, level))
        smoothedLevel = smoothedLevel * 0.52 + clamped * 0.48
        phase += 0.28 + smoothedLevel * 0.26
    }
}

/// Resting menu bar mark: four crisp vertical bars.
struct IdleWave: View {
    var tint: Color = .primary
    var height: CGFloat = 13
    var barWidth: CGFloat = 2.1
    var spacing: CGFloat = 2.1
    var heights: [CGFloat] = [0.42, 0.78, 1.0, 0.58]

    var body: some View {
        HStack(alignment: .center, spacing: spacing) {
            ForEach(Array(heights.enumerated()), id: \.offset) { _, h in
                Capsule()
                    .fill(tint)
                    .frame(width: barWidth, height: max(barWidth, height * h))
            }
        }
        .frame(height: height)
    }
}

/// Pulsing halo around the active icon while Flow is processing.
struct BusyHalo: View {
    var tint: Color
    @State private var animate = false

    var body: some View {
        Circle()
            .strokeBorder(tint.opacity(0.85), lineWidth: 1.4)
            .scaleEffect(animate ? 1.35 : 0.85)
            .opacity(animate ? 0 : 0.9)
            .animation(.easeOut(duration: 1.2).repeatForever(autoreverses: false), value: animate)
            .onAppear { animate = true }
    }
}
