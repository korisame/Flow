import AVFoundation
import Foundation
@preconcurrency import FluidAudio

/// Options for offline audio file and meeting transcription.
public struct AudioFileTranscriptionOptions: Sendable {
    public var diarize: Bool
    public var summarize: Bool
    public var smartITN: Bool
    public var removeFillers: Bool
    public var userDictionary: [String]
    public var userAliases: [String: String]

    public init(
        diarize: Bool = false,
        summarize: Bool = true,
        smartITN: Bool = true,
        removeFillers: Bool = true,
        userDictionary: [String] = [],
        userAliases: [String: String] = [:]
    ) {
        self.diarize = diarize
        self.summarize = summarize
        self.smartITN = smartITN
        self.removeFillers = removeFillers
        self.userDictionary = userDictionary
        self.userAliases = userAliases
    }
}

/// Complete offline transcription result for an imported voice note or recorded meeting.
public struct AudioFileTranscriptionResult: Sendable, Equatable {
    public let title: String
    public let durationS: Double
    public let transcript: String
    public let detectedLanguage: String?
    public let segments: [HistoryDB.MeetingSegment]
    public let summaryMarkdown: String?
    public let modelLabel: String

    public init(
        title: String,
        durationS: Double,
        transcript: String,
        detectedLanguage: String? = nil,
        segments: [HistoryDB.MeetingSegment],
        summaryMarkdown: String?,
        modelLabel: String
    ) {
        self.title = title
        self.durationS = durationS
        self.transcript = transcript
        self.detectedLanguage = detectedLanguage
        self.segments = segments
        self.summaryMarkdown = summaryMarkdown
        self.modelLabel = modelLabel
    }
}

/// Decodes arbitrary macOS audio/video recordings into 16 kHz mono Float32 and
/// runs offline chunked transcription, optional speaker diarization, and optional
/// Apple FoundationModels meeting recap.
public enum AudioFileTranscriber: Sendable {
    public static let supportedExtensions: Set<String> = [
        "wav", "m4a", "mp3", "aac", "caf", "aiff", "aif", "flac", "ogg", "mp4", "mov",
    ]

    public static func isSupportedAudioFile(_ url: URL) -> Bool {
        guard url.isFileURL else { return false }
        return supportedExtensions.contains(url.pathExtension.lowercased())
    }

    public static func decodeTo16kMono(_ url: URL) throws -> [Float] {
        do {
            let converter = AudioConverter(sampleRate: Double(FlowAudio.sampleRate))
            let samples = try converter.resampleAudioFile(url)
            if !samples.isEmpty { return samples }
        } catch {
            // Fall through to WavIO PCM/float32 parser if AVAudioConverter hits exotic WAV headers.
            if url.pathExtension.lowercased() == "wav" {
                return try WavIO.loadAsFlowSamples(url)
            }
            throw error
        }
        if url.pathExtension.lowercased() == "wav" {
            return try WavIO.loadAsFlowSamples(url)
        }
        throw NSError(
            domain: "FlowAudioFileTranscriber",
            code: 1,
            userInfo: [NSLocalizedDescriptionKey: "No audio samples decoded from \(url.lastPathComponent)"]
        )
    }

    public static func transcribeFile(
        url: URL,
        transcriber: Transcriber,
        appleAI: FlowAppleIntelligence? = nil,
        options: AudioFileTranscriptionOptions = AudioFileTranscriptionOptions(),
        onProgress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> AudioFileTranscriptionResult {
        onProgress?(0.05, "decoding")
        let samples = try decodeTo16kMono(url)
        let durationS = Double(samples.count) / Double(FlowAudio.sampleRate)
        let defaultTitle = url.deletingPathExtension().lastPathComponent
        guard !samples.isEmpty else {
            return AudioFileTranscriptionResult(
                title: defaultTitle,
                durationS: 0,
                transcript: "",
                segments: [],
                summaryMarkdown: nil,
                modelLabel: transcriber.modelLabel
            )
        }

        var segments: [HistoryDB.MeetingSegment] = []
        var chunkTexts: [String] = []
        var detectedLang: String? = nil

        if options.diarize {
            onProgress?(0.15, "diarizing")
            do {
                let diarizer = OfflineDiarizerManager()
                try await diarizer.prepareModels()
                let diarization = try await diarizer.process(audio: samples)
                let mergedTurns = mergeSpeakerTurns(diarization.segments)
                let totalTurns = max(1, mergedTurns.count)
                for (index, turn) in mergedTurns.enumerated() {
                    let startIdx = max(0, min(samples.count, Int(turn.startS * Double(FlowAudio.sampleRate))))
                    let endIdx = max(startIdx, min(samples.count, Int(turn.endS * Double(FlowAudio.sampleRate))))
                    guard endIdx - startIdx >= Int(0.35 * Double(FlowAudio.sampleRate)) else { continue }
                    let slice = Array(samples[startIdx..<endIdx])
                    let res = try await transcriber.transcribe(slice, language: detectedLang)
                    if detectedLang == nil {
                        detectedLang = res.detectedLanguage ?? FlowLanguage.detect(res.text)
                    }
                    let formatted = formatChunkText(res.text, language: detectedLang, options: options)
                    guard !formatted.isEmpty else { continue }
                    segments.append(
                        HistoryDB.MeetingSegment(
                            speaker: turn.speakerLabel,
                            startS: turn.startS,
                            endS: turn.endS,
                            text: formatted
                        )
                    )
                    chunkTexts.append("\(turn.speakerLabel): \(formatted)")
                    let frac = 0.25 + 0.55 * (Double(index + 1) / Double(totalTurns))
                    onProgress?(frac, "transcribing")
                }
            } catch {
                flowLog("[audio-file] speaker diarization failed (\(error.localizedDescription)); falling back to single-speaker transcription")
                segments.removeAll()
                chunkTexts.removeAll()
            }
        }

        if chunkTexts.isEmpty {
            let ranges = splitLongAudioRanges(samples)
            let totalChunks = max(1, ranges.count)
            for (index, range) in ranges.enumerated() {
                let slice = (range.lowerBound == 0 && range.upperBound == samples.count)
                    ? samples
                    : Array(samples[range])
                if !voiceActivity(in: slice).hasVoice && ranges.count > 1 {
                    continue
                }
                let res = try await transcriber.transcribe(slice, language: detectedLang)
                if detectedLang == nil {
                    detectedLang = res.detectedLanguage ?? FlowLanguage.detect(res.text)
                }
                let formatted = formatChunkText(res.text, language: detectedLang, options: options)
                if !formatted.isEmpty {
                    chunkTexts.append(formatted)
                    segments.append(
                        HistoryDB.MeetingSegment(
                            speaker: "",
                            startS: Double(range.lowerBound) / Double(FlowAudio.sampleRate),
                            endS: Double(range.upperBound) / Double(FlowAudio.sampleRate),
                            text: formatted
                        )
                    )
                }
                let frac = 0.20 + 0.65 * (Double(index + 1) / Double(totalChunks))
                onProgress?(frac, "transcribing")
            }
        }

        let transcript: String
        if options.diarize && segments.contains(where: { !$0.speaker.isEmpty }) {
            transcript = segments.map { "\($0.speaker): \($0.text)" }.joined(separator: "\n")
        } else {
            transcript = ChunkSplitter.stitchTranscripts(chunkTexts)
        }

        var summaryTitle = defaultTitle
        var summaryMarkdown: String? = nil
        if options.summarize, !transcript.isEmpty, let appleAI, FlowAppleIntelligence.isAvailable {
            onProgress?(0.88, "summarizing")
            if let summary = await appleAI.summarizeMeeting(transcript, languageHint: detectedLang) {
                summaryTitle = summary.title.isEmpty ? defaultTitle : summary.title
                summaryMarkdown = summary.markdown
            }
        }

        onProgress?(1.0, "done")
        return AudioFileTranscriptionResult(
            title: summaryTitle,
            durationS: durationS,
            transcript: transcript,
            detectedLanguage: detectedLang,
            segments: segments,
            summaryMarkdown: summaryMarkdown,
            modelLabel: transcriber.modelLabel
        )
    }

    private struct MergedTurn {
        var speakerLabel: String
        var startS: Double
        var endS: Double
    }

    private static func mergeSpeakerTurns(_ rawSegments: [TimedSpeakerSegment]) -> [MergedTurn] {
        let sorted = rawSegments.sorted { $0.startTimeSeconds < $1.startTimeSeconds }
        var speakerMap: [String: String] = [:]
        var nextIndex = 1
        var out: [MergedTurn] = []

        for seg in sorted {
            let start = Double(seg.startTimeSeconds)
            let end = Double(seg.endTimeSeconds)
            guard end - start >= 0.25 else { continue }
            let label: String
            if let existing = speakerMap[seg.speakerId] {
                label = existing
            } else {
                let assigned = "Speaker \(nextIndex)"
                speakerMap[seg.speakerId] = assigned
                nextIndex += 1
                label = assigned
            }

            if var last = out.last,
               last.speakerLabel == label,
               start - last.endS <= 1.2,
               end - last.startS <= 30.0 {
                last.endS = max(last.endS, end)
                out[out.count - 1] = last
            } else {
                out.append(MergedTurn(speakerLabel: label, startS: start, endS: end))
            }
        }
        return out
    }

    private static func splitLongAudioRanges(_ samples: [Float]) -> [Range<Int>] {
        let maxDirect = 45 * FlowAudio.sampleRate
        if samples.count <= maxDirect {
            return [0..<samples.count]
        }
        var ranges: [Range<Int>] = []
        var offset = 0
        while offset < samples.count {
            if samples.count - offset <= Int(ChunkSplitter.maxChunkSeconds * Double(FlowAudio.sampleRate)) {
                ranges.append(offset..<samples.count)
                break
            }
            if let splitAt = ChunkSplitter.findSplitSample(in: samples, from: offset), splitAt > offset {
                ranges.append(offset..<splitAt)
                offset = splitAt
            } else {
                let fallbackEnd = min(samples.count, offset + Int(ChunkSplitter.targetChunkSeconds * Double(FlowAudio.sampleRate)))
                ranges.append(offset..<fallbackEnd)
                offset = fallbackEnd
            }
        }
        return ranges
    }

    private static func formatChunkText(
        _ raw: String,
        language: String?,
        options: AudioFileTranscriptionOptions
    ) -> String {
        var text = processText(raw, verbalCommands: false, removeFillers: options.removeFillers)
        text = correctDictionaryTerms(text, terms: options.userDictionary, aliases: options.userAliases)
        text = applySmartITN(text, language: language, enabled: options.smartITN)
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
