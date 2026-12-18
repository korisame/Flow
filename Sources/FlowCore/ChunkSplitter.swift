import Foundation

/// Silence-aligned splitter for incremental transcription of long recordings (>25s).
public enum ChunkSplitter {
    public static let sampleRate = FlowAudio.sampleRate
    public static let minChunkSeconds: Double = 22.0
    public static let targetChunkSeconds: Double = 25.0
    public static let maxChunkSeconds: Double = 28.0
    public static let minPauseSeconds: Double = 0.35

    /// Find a split sample index inside `[startSample + minChunkSeconds, startSample + maxChunkSeconds]`,
    /// or nil when the buffered tail is shorter than `targetChunkSeconds`
    /// or still actively speaking before `maxChunkSeconds`.
    public static func findSplitSample(
        in samples: [Float],
        from startSample: Int,
        minChunkSeconds: Double = ChunkSplitter.minChunkSeconds,
        targetChunkSeconds: Double = ChunkSplitter.targetChunkSeconds,
        maxChunkSeconds: Double = ChunkSplitter.maxChunkSeconds,
        minPauseSeconds: Double = ChunkSplitter.minPauseSeconds
    ) -> Int? {
        let base = max(0, startSample)
        let available = samples.count - base
        let targetSamples = Int(targetChunkSeconds * Double(sampleRate))
        guard available >= targetSamples else { return nil }

        let minOffset = Int(minChunkSeconds * Double(sampleRate))
        let maxOffset = Int(maxChunkSeconds * Double(sampleRate))
        let scanStart = base + minOffset
        let scanEnd = min(samples.count, base + maxOffset)
        guard scanStart < scanEnd else { return nil }

        let window = max(1, Int(Double(sampleRate) * Double(FlowAudio.vadWindowMs) / 1000.0))
        let minPauseWindows = max(1, Int((minPauseSeconds * 1000.0 / Double(FlowAudio.vadWindowMs)).rounded()))

        var chunkWindowRMS: [Float] = []
        chunkWindowRMS.reserveCapacity((scanEnd - base + window - 1) / window)
        var rmsPos = base
        while rmsPos < scanEnd {
            let end = min(rmsPos + window, scanEnd)
            var sum: Float = 0
            for i in rmsPos..<end {
                let s = samples[i]
                sum += s * s
            }
            chunkWindowRMS.append(sqrt(sum / Float(max(1, end - rmsPos))))
            rmsPos = end
        }
        let pauseThreshold = FlowAudio.adaptiveSpeechThreshold(windowRMS: chunkWindowRMS)

        var bestRunStart = -1
        var bestRunWindows = 0
        var curRunStart = -1
        var curRunWindows = 0

        var lowestRMS: Float = .greatestFiniteMagnitude
        var lowestWindowMid = (scanStart + scanEnd) / 2

        var pos = scanStart
        while pos < scanEnd {
            let end = min(pos + window, scanEnd)
            var sum: Float = 0
            for i in pos..<end {
                let s = samples[i]
                sum += s * s
            }
            let rms = sqrt(sum / Float(max(1, end - pos)))
            if rms < lowestRMS {
                lowestRMS = rms
                lowestWindowMid = (pos + end) / 2
            }

            if rms < pauseThreshold {
                if curRunWindows == 0 { curRunStart = pos }
                curRunWindows += 1
                if curRunWindows > bestRunWindows {
                    bestRunWindows = curRunWindows
                    bestRunStart = curRunStart
                }
            } else {
                curRunStart = -1
                curRunWindows = 0
            }
            pos = end
        }

        if bestRunWindows >= minPauseWindows, bestRunStart >= 0 {
            let runSamples = bestRunWindows * window
            return min(scanEnd, bestRunStart + runSamples / 2)
        }

        if available >= maxOffset {
            return lowestWindowMid
        }
        return nil
    }

    public static func stitchTranscripts(_ parts: [String]) -> String {
        let cleaned = parts
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard !cleaned.isEmpty else { return "" }
        let joined = cleaned.joined(separator: " ")
        return joined.split(whereSeparator: { $0 == " " || $0 == "\t" })
            .joined(separator: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
