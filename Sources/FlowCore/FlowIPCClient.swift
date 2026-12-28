import Foundation
import Darwin

/// Lightweight synchronous Unix-domain JSONL client for `FlowCLI` and shortcuts.
public enum FlowIPCClient: Sendable {
    public enum ClientError: LocalizedError, Equatable {
        case unavailable
        case socketPathTooLong
        case malformedResponse
        case serverError(String)

        public var errorDescription: String? {
            switch self {
            case .unavailable: return "Flow app is not running."
            case .socketPathTooLong: return "IPC socket path exceeds maximum length."
            case .malformedResponse: return "Malformed response from Flow app."
            case .serverError(let msg): return msg
            }
        }
    }

    public static func send(
        method: FlowIPCMethod,
        params: [String: FlowIPCValue] = [:],
        socketURL: URL = FlowIPCProtocol.socketURL,
        timeoutSeconds: Double = 4.0
    ) throws -> FlowIPCResponse {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw ClientError.unavailable }
        defer { Darwin.close(fd) }

        var tv = timeval(
            tv_sec: Int(timeoutSeconds),
            tv_usec: __darwin_suseconds_t((timeoutSeconds - floor(timeoutSeconds)) * 1_000_000)
        )
        _ = withUnsafePointer(to: &tv) { ptr in
            setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, ptr, socklen_t(MemoryLayout<timeval>.size))
            return setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, ptr, socklen_t(MemoryLayout<timeval>.size))
        }

        let pathBytes = socketURL.path.utf8CString
        var address = sockaddr_un()
        guard pathBytes.count <= MemoryLayout.size(ofValue: address.sun_path) else {
            throw ClientError.socketPathTooLong
        }
        address.sun_family = sa_family_t(AF_UNIX)
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.initializeMemory(as: UInt8.self, repeating: 0)
            for idx in pathBytes.indices {
                raw[idx] = UInt8(bitPattern: pathBytes[idx])
            }
        }
        let len = MemoryLayout.offset(of: \sockaddr_un.sun_path)! + pathBytes.count
        address.sun_len = UInt8(len)
        let connected = withUnsafePointer(to: &address) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(len)) == 0
            }
        }
        guard connected else { throw ClientError.unavailable }

        let req = FlowIPCRequest(id: UUID().uuidString, method: method, params: params)
        let payload = try FlowIPCCodec.encode(req)
        let wrote = payload.withUnsafeBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            var offset = 0
            while offset < raw.count {
                let n = Darwin.send(fd, base.advanced(by: offset), raw.count - offset, 0)
                if n > 0 { offset += n }
                else if n < 0 && errno == EINTR { continue }
                else { return false }
            }
            return true
        }
        guard wrote else { throw ClientError.unavailable }

        var buf = Data()
        var chunk = [UInt8](repeating: 0, count: 4096)
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        let maxSkippedEvents = 64
        var skippedEvents = 0
        let decoder = JSONDecoder()

        while skippedEvents <= maxSkippedEvents {
            while !buf.contains(0x0A) {
                if Date() >= deadline { throw ClientError.malformedResponse }
                let n = Darwin.read(fd, &chunk, chunk.count)
                if n > 0 {
                    buf.append(contentsOf: chunk.prefix(n))
                    if buf.count > FlowIPCProtocol.maximumLineBytes { throw ClientError.malformedResponse }
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    break
                }
            }
            guard let newline = buf.firstIndex(of: 0x0A) else { throw ClientError.malformedResponse }
            let line = Data(buf[..<newline])
            buf.removeSubrange(...newline)
            if line.isEmpty { continue }
            if let resp = try? decoder.decode(FlowIPCResponse.self, from: line),
               resp.id == req.id || resp.id.isEmpty {
                if let err = resp.error { throw ClientError.serverError(err) }
                return resp
            }
            if (try? decoder.decode(FlowIPCEventEnvelope.self, from: line)) != nil {
                skippedEvents += 1
                continue
            }
            throw ClientError.malformedResponse
        }
        throw ClientError.malformedResponse
    }
}
