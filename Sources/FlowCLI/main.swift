import Foundation
import FlowCore

let arguments = CommandLine.arguments
if arguments.count >= 3 && arguments[1] == "cleanup" {
    let model = LocalCleanupModel()
    model.timeoutSeconds = 30
    let start = Date()
    guard let result = model.generate(messages: [("user", arguments[2])], maxTokens: 0) else { exit(2) }
    let data = try JSONSerialization.data(withJSONObject: ["text": result, "seconds": -start.timeIntervalSinceNow], options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
    model.unload()
} else if arguments.count >= 3 && arguments[1] == "transcribe" {
    let transcriber = Transcriber()
    let result = try await transcriber.transcribe(WavIO.loadAsFlowSamples(URL(fileURLWithPath: arguments[2])))
    let data = try JSONSerialization.data(withJSONObject: [
        "text": result.text,
        "model": transcriber.modelLabel,
        "load_s": result.loadS,
        "asr_s": result.transcribeS,
    ], options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
    await transcriber.unload()
} else if arguments.count >= 4 && arguments[1] == "transcribe-profile" {
    let profile = try ASRWorkerConfiguration(url: URL(fileURLWithPath: arguments[2]))
    let transcriber = Transcriber(configuration: .worker(profile))
    do {
        let result = try await transcriber.transcribe(WavIO.loadAsFlowSamples(URL(fileURLWithPath: arguments[3])))
        let pid = transcriber.workerPID
        await transcriber.unload()
        let data = try JSONSerialization.data(withJSONObject: [
            "text": result.text, "model": transcriber.modelLabel,
            "load_s": result.loadS, "asr_s": result.transcribeS,
            "worker_pid": pid as Any? ?? NSNull(),
            "loaded_after_unload": transcriber.isLoaded,
            "worker_after_unload": transcriber.workerPID as Any? ?? NSNull(),
        ], options: [.sortedKeys])
        print(String(decoding: data, as: UTF8.self))
    } catch { await transcriber.unload(); throw error }
} else if arguments.count >= 3 && arguments[1] == "inspect-audio" {
    let samples = try WavIO.loadAsFlowSamples(URL(fileURLWithPath: arguments[2]))
    let trimmed = trimTrailingSilence(samples)
    let activity = voiceActivity(in: trimmed)
    let data = try JSONSerialization.data(withJSONObject: [
        "has_voice": activity.hasVoice, "peak_rms": activity.peakRMS,
        "voiced_windows": activity.voicedWindows, "longest_voiced_run": activity.longestVoicedRun,
        "samples": samples.count, "trimmed_samples": trimmed.count,
    ], options: [.sortedKeys])
    print(String(decoding: data, as: UTF8.self))
} else if arguments.count >= 3 && arguments[1] == "process" {
    print(processText(arguments[2], verbalCommands: true, removeFillers: true))
} else {
    print("Flow: process <text> | cleanup <text> | transcribe <audio-file> | transcribe-profile <profile.json> <audio-file> | inspect-audio <audio-file>")
}
