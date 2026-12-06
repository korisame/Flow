import Foundation
import FlowCore

private func usage() {
    print("""
    Flow CLI v3.0.1
    Usage:
      FlowCLI status
      FlowCLI last [--json]
      FlowCLI dictate <start|stop|cancel> [--paste]
      FlowCLI transcribe <audio-file> [--plain] [--diarize] [--summarize] [--json]
      FlowCLI transcribe-profile <profile.json> <audio-file>
      FlowCLI inspect-audio <audio-file>
      FlowCLI process <text>
      FlowCLI cleanup <text>
      FlowCLI version
    """)
}

private func printJSON(_ object: [String: Any]) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
}

let arguments = CommandLine.arguments
guard arguments.count >= 2 else {
    usage()
    exit(0)
}

let cmd = arguments[1]
switch cmd {
case "-h", "--help", "help":
    usage()

case "version":
    print("3.0.1")

case "status":
    do {
        let resp = try FlowIPCClient.send(method: .health)
        var dict: [String: Any] = [:]
        if let result = resp.result {
            for (k, v) in result {
                switch v {
                case .string(let s): dict[k] = s
                case .bool(let b): dict[k] = b
                case .int(let i): dict[k] = i
                case .double(let d): dict[k] = d
                default: break
                }
            }
        }
        try printJSON(dict)
    } catch {
        fputs("error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }

case "last":
    let wantJSON = arguments.contains("--json")
    var stamp: String? = nil
    var text: String? = nil
    if let resp = try? FlowIPCClient.send(method: .last) {
        text = resp.result?["text"]?.stringValue
        stamp = resp.result?["createdAt"]?.stringValue
    }
    if text == nil, let latest = HistoryDB()?.recent(limit: 1).first {
        stamp = latest.0
        text = latest.1
    }
    guard let text else {
        fputs("No saved dictations found.\n", stderr)
        exit(1)
    }
    if wantJSON {
        try printJSON(["created_at": stamp ?? "", "text": text])
    } else {
        print(text)
    }

case "dictate":
    guard arguments.count >= 3 else { usage(); exit(2) }
    let sub = arguments[2].lowercased()
    let method: FlowIPCMethod
    var params: [String: FlowIPCValue] = [:]
    switch sub {
    case "start":
        method = .start
        params["paste"] = .bool(arguments.contains("--paste"))
    case "stop":
        method = .stop
    case "cancel":
        method = .cancel
    default:
        usage()
        exit(2)
    }
    do {
        let resp = try FlowIPCClient.send(method: method, params: params)
        print(resp.result?["state"]?.stringValue ?? "ok")
    } catch {
        fputs("error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }

case "cleanup":
    guard arguments.count >= 3 else { usage(); exit(2) }
    let model = LocalCleanupModel()
    model.timeoutSeconds = 30
    let start = Date()
    guard let result = model.generate(messages: [("user", arguments[2])], maxTokens: 0) else { exit(2) }
    try printJSON(["text": result, "seconds": -start.timeIntervalSinceNow])
    model.unload()

case "transcribe":
    guard arguments.count >= 3 else { usage(); exit(2) }
    let fileURL = URL(fileURLWithPath: arguments[2])
    let flags = Set(arguments.dropFirst(3))
    let cfg = FlowConfig()
    let tCfg = TranscriberConfiguration.configured(preferredEngine: cfg.preferredAsrEngine)
    let transcriber = Transcriber(configuration: tCfg, dictionary: { cfg.userDictionary })

    if flags.contains("--plain") {
        let result = try await transcriber.transcribe(WavIO.loadAsFlowSamples(fileURL))
        try printJSON([
            "text": result.text,
            "model": transcriber.modelLabel,
            "load_s": result.loadS,
            "asr_s": result.transcribeS,
        ])
        await transcriber.unload()
    } else {
        let apple = flags.contains("--summarize") ? FlowAppleIntelligence() : nil
        let res = try await AudioFileTranscriber.transcribeFile(
            url: fileURL,
            transcriber: transcriber,
            appleAI: apple,
            options: AudioFileTranscriptionOptions(
                diarize: flags.contains("--diarize"),
                summarize: flags.contains("--summarize"),
                smartITN: cfg.smartITN,
                removeFillers: cfg.removeFillers,
                userDictionary: cfg.userDictionary,
                userAliases: cfg.userAliases
            )
        )
        await transcriber.unload()
        if flags.contains("--json") {
            let segArray: [[String: Any]] = res.segments.map { seg in
                [
                    "speaker": seg.speaker,
                    "start_s": seg.startS,
                    "end_s": seg.endS,
                    "text": seg.text,
                ]
            }
            try printJSON([
                "title": res.title,
                "duration_s": res.durationS,
                "model": res.modelLabel,
                "text": res.transcript,
                "summary_md": res.summaryMarkdown ?? "",
                "segments": segArray,
            ])
        } else {
            if let summary = res.summaryMarkdown, !summary.isEmpty {
                print("# \(res.title)\n\n\(summary)\n\n---\n")
            }
            print(res.transcript)
        }
    }

case "transcribe-profile":
    guard arguments.count >= 4 else { usage(); exit(2) }
    let profile = try ASRWorkerConfiguration(url: URL(fileURLWithPath: arguments[2]))
    let transcriber = Transcriber(configuration: .worker(profile))
    do {
        let result = try await transcriber.transcribe(WavIO.loadAsFlowSamples(URL(fileURLWithPath: arguments[3])))
        let pid = transcriber.workerPID
        await transcriber.unload()
        try printJSON([
            "text": result.text, "model": transcriber.modelLabel,
            "load_s": result.loadS, "asr_s": result.transcribeS,
            "worker_pid": pid as Any? ?? NSNull(),
            "loaded_after_unload": transcriber.isLoaded,
            "worker_after_unload": transcriber.workerPID as Any? ?? NSNull(),
        ])
    } catch {
        await transcriber.unload()
        throw error
    }

case "inspect-audio":
    guard arguments.count >= 3 else { usage(); exit(2) }
    let samples = try WavIO.loadAsFlowSamples(URL(fileURLWithPath: arguments[2]))
    let trimmed = trimTrailingSilence(samples)
    let activity = voiceActivity(in: trimmed)
    try printJSON([
        "has_voice": activity.hasVoice, "peak_rms": activity.peakRMS,
        "voiced_windows": activity.voicedWindows, "longest_voiced_run": activity.longestVoicedRun,
        "samples": samples.count, "trimmed_samples": trimmed.count,
    ])

case "process":
    guard arguments.count >= 3 else { usage(); exit(2) }
    print(processText(arguments[2], verbalCommands: true, removeFillers: true))

default:
    usage()
    exit(2)
}
