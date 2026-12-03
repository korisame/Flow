import AudioToolbox
import CoreAudio
import Foundation
import os

/// Metadata for an available CoreAudio input device.
public struct FlowAudioInputDevice: Equatable, Sendable, Identifiable {
    public let id: String
    public let name: String
    public let deviceID: UInt32
    public let isDefault: Bool

    public init(id: String, name: String, deviceID: UInt32, isDefault: Bool) {
        self.id = id
        self.name = name
        self.deviceID = deviceID
        self.isDefault = isDefault
    }
}

/// Enumerates macOS CoreAudio input devices and resolves UIDs to device IDs.
public enum FlowAudioDevices: Sendable {
    public static let systemDefaultUID = "default"

    public static func listInputDevices() -> [FlowAudioInputDevice] {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            0,
            nil,
            &size
        ) == noErr, size > 0 else {
            return []
        }

        let count = Int(size) / MemoryLayout<AudioDeviceID>.size
        var deviceIDs = [AudioDeviceID](repeating: 0, count: count)
        guard AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            0,
            nil,
            &size,
            &deviceIDs
        ) == noErr else {
            return []
        }

        let defaultID = defaultDeviceID(selector: kAudioHardwarePropertyDefaultInputDevice)
        var devices: [FlowAudioInputDevice] = []
        for devID in deviceIDs where inputChannelCount(for: devID) > 0 {
            guard let uid = copyCFStringProperty(devID, selector: kAudioDevicePropertyDeviceUID),
                  !uid.isEmpty else {
                continue
            }
            let name = copyCFStringProperty(devID, selector: kAudioDevicePropertyDeviceNameCFString) ?? uid
            devices.append(FlowAudioInputDevice(
                id: uid,
                name: name,
                deviceID: devID,
                isDefault: devID == defaultID
            ))
        }

        return devices.sorted { lhs, rhs in
            if lhs.isDefault != rhs.isDefault { return lhs.isDefault }
            return lhs.name.localizedCaseInsensitiveCompare(rhs.name) == .orderedAscending
        }
    }

    public static func deviceID(forUID uid: String) -> AudioDeviceID? {
        let clean = uid.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !clean.isEmpty, clean != systemDefaultUID else { return nil }
        return listInputDevices().first(where: { $0.id == clean })?.deviceID
    }

    private static func defaultDeviceID(selector: AudioObjectPropertySelector) -> AudioDeviceID? {
        var addr = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var devID: AudioDeviceID = 0
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            0,
            nil,
            &size,
            &devID
        ) == noErr, devID != 0 else {
            return nil
        }
        return devID
    }

    private static func inputChannelCount(for devID: AudioDeviceID) -> Int {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: kAudioDevicePropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain
        )
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(devID, &addr, 0, nil, &size) == noErr,
              Int(size) >= MemoryLayout<AudioBufferList>.size else {
            return 0
        }
        let rawPtr = UnsafeMutableRawPointer.allocate(
            byteCount: Int(size),
            alignment: MemoryLayout<AudioBufferList>.alignment
        )
        defer { rawPtr.deallocate() }
        guard AudioObjectGetPropertyData(devID, &addr, 0, nil, &size, rawPtr) == noErr else {
            return 0
        }
        let ablPtr = rawPtr.bindMemory(to: AudioBufferList.self, capacity: 1)
        let list = UnsafeMutableAudioBufferListPointer(ablPtr)
        return list.reduce(0) { $0 + Int($1.mNumberChannels) }
    }

    private static func copyCFStringProperty(
        _ devID: AudioDeviceID,
        selector: AudioObjectPropertySelector
    ) -> String? {
        var addr = AudioObjectPropertyAddress(
            mSelector: selector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var value: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(devID, &addr, 0, nil, &size, &value) == noErr,
              let retained = value?.takeRetainedValue() else {
            return nil
        }
        return retained as String
    }
}

/// Lowers or mutes the system default output while dictation is recording
/// and reliably restores the exact previous level when finished.
public final class FlowAudioDucker: @unchecked Sendable {
    private struct DuckState: Sendable {
        let deviceID: AudioDeviceID
        let originalVolume: Float32?
        let originalMuted: UInt32?
    }

    private let lock = OSAllocatedUnfairLock<DuckState?>(initialState: nil)

    public init() {}

    public func duckIfNeeded(enabled: Bool) {
        guard enabled else { return }
        if lock.withLock({ $0 != nil }) { return }
        guard let outID = defaultOutputDeviceID() else { return }

        var volAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
            mScope: kAudioObjectPropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var volSettable: DarwinBoolean = false
        if AudioObjectHasProperty(outID, &volAddr),
           AudioObjectIsPropertySettable(outID, &volAddr, &volSettable) == noErr,
           volSettable.boolValue {
            var currentVol: Float32 = 0
            var size = UInt32(MemoryLayout<Float32>.size)
            if AudioObjectGetPropertyData(outID, &volAddr, 0, nil, &size, &currentVol) == noErr,
               currentVol > 0.12 {
                let savedVol = currentVol
                var ducked = max(Float32(0.05), savedVol * Float32(0.18))
                if AudioObjectSetPropertyData(outID, &volAddr, 0, nil, size, &ducked) == noErr {
                    lock.withLock { $0 = DuckState(deviceID: outID, originalVolume: savedVol, originalMuted: nil) }
                    return
                }
            }
        }

        var muteAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyMute,
            mScope: kAudioObjectPropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var muteSettable: DarwinBoolean = false
        if AudioObjectHasProperty(outID, &muteAddr),
           AudioObjectIsPropertySettable(outID, &muteAddr, &muteSettable) == noErr,
           muteSettable.boolValue {
            var muted: UInt32 = 0
            var size = UInt32(MemoryLayout<UInt32>.size)
            if AudioObjectGetPropertyData(outID, &muteAddr, 0, nil, &size, &muted) == noErr,
               muted == 0 {
                var one: UInt32 = 1
                if AudioObjectSetPropertyData(outID, &muteAddr, 0, nil, size, &one) == noErr {
                    lock.withLock { $0 = DuckState(deviceID: outID, originalVolume: nil, originalMuted: 0) }
                }
            }
        }
    }

    public func restore() {
        guard let prev = lock.withLock({ state -> DuckState? in
            let old = state
            state = nil
            return old
        }) else {
            return
        }

        if let origVol = prev.originalVolume {
            var addr = AudioObjectPropertyAddress(
                mSelector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
                mScope: kAudioObjectPropertyScopeOutput,
                mElement: kAudioObjectPropertyElementMain
            )
            var v = origVol
            _ = AudioObjectSetPropertyData(
                prev.deviceID,
                &addr,
                0,
                nil,
                UInt32(MemoryLayout<Float32>.size),
                &v
            )
        } else if let origMute = prev.originalMuted {
            var addr = AudioObjectPropertyAddress(
                mSelector: kAudioDevicePropertyMute,
                mScope: kAudioObjectPropertyScopeOutput,
                mElement: kAudioObjectPropertyElementMain
            )
            var m = origMute
            _ = AudioObjectSetPropertyData(
                prev.deviceID,
                &addr,
                0,
                nil,
                UInt32(MemoryLayout<UInt32>.size),
                &m
            )
        }
    }

    private func defaultOutputDeviceID() -> AudioDeviceID? {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var devID: AudioDeviceID = 0
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        guard AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &addr,
            0,
            nil,
            &size,
            &devID
        ) == noErr, devID != 0 else {
            return nil
        }
        return devID
    }
}
