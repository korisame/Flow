import XCTest
import Darwin
@testable import FlowCore

final class FlowIPCServerTests: XCTestCase {
    private func connect(_ path: String) throws -> Int32 {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw FlowIPCServerError.systemCall("socket", errno) }
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let bytes = path.utf8CString
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.initializeMemory(as: UInt8.self, repeating: 0)
            for index in bytes.indices { raw[index] = UInt8(bitPattern: bytes[index]) }
        }
        let length = MemoryLayout.offset(of: \sockaddr_un.sun_path)! + bytes.count
        address.sun_len = UInt8(length)
        let result = withUnsafePointer(to: &address) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, socklen_t(length))
            }
        }
        guard result == 0 else { let code = errno; Darwin.close(fd); throw FlowIPCServerError.systemCall("connect", code) }
        return fd
    }

    private func send(_ data: Data, to fd: Int32) {
        let count = data.withUnsafeBytes { Darwin.send(fd, $0.baseAddress, $0.count, 0) }
        XCTAssertEqual(count, data.count)
    }

    private func response(from fd: Int32, timeoutMS: Int32 = 1500) -> Data? {
        var descriptor = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
        guard Darwin.poll(&descriptor, 1, timeoutMS) > 0 else { return nil }
        var bytes = [UInt8](repeating: 0, count: 16384)
        let count = Darwin.read(fd, &bytes, bytes.count)
        return count > 0 ? Data(bytes.prefix(count)) : nil
    }

    func testSlowReaderDoesNotBlockOtherClients() throws {
        let directory = URL(fileURLWithPath: "/tmp/flow-ipc-" + UUID().uuidString.prefix(8))
        let server = FlowIPCServer(socketURL: directory.appendingPathComponent("socket")) { request in
            .success(id: request.id, ["value": .string(request.id.hasPrefix("slow") ? String(repeating: "x", count: 200_000) : "ready")])
        }
        try server.start()
        let slow = try connect(server.socketURL.path)
        let fast = try connect(server.socketURL.path)
        defer {
            Darwin.close(slow); Darwin.close(fast)
            server.stop()
            try? FileManager.default.removeItem(at: directory)
        }
        var size: Int32 = 4096
        _ = withUnsafePointer(to: &size) { setsockopt(slow, SOL_SOCKET, SO_RCVBUF, $0, socklen_t(MemoryLayout<Int32>.size)) }
        var requests = Data()
        for index in 0..<20 {
            requests.append(try FlowIPCCodec.encode(FlowIPCRequest(id: "slow-\(index)", method: .health)))
        }
        send(requests, to: slow)
        // Readiness proves the large response started, without draining it.
        var descriptor = pollfd(fd: slow, events: Int16(POLLIN), revents: 0)
        XCTAssertGreaterThan(Darwin.poll(&descriptor, 1, 1500), 0)
        send(try FlowIPCCodec.encode(FlowIPCRequest(id: "fast", method: .health)), to: fast)
        let data = try XCTUnwrap(response(from: fast), "An unread response must not stall the IPC queue")
        let reply = try JSONDecoder().decode(FlowIPCResponse.self, from: data)
        XCTAssertEqual(reply.id, "fast")
        XCTAssertEqual(reply.result?["value"], .string("ready"))
        var received = Data()
        var lines = 0
        while lines < 20, let chunk = response(from: slow) {
            received.append(chunk)
            while let newline = received.firstIndex(of: 10) {
                received.removeSubrange(...newline)
                lines += 1
            }
        }
        XCTAssertEqual(lines, 20, "Temporary backpressure must not silently lose queued replies")
    }

    func testFragmentedRequestsAndInvalidVersionDoNotBreakConnection() throws {
        let directory = URL(fileURLWithPath: "/tmp/flow-ipc-" + UUID().uuidString.prefix(8))
        let server = FlowIPCServer(socketURL: directory.appendingPathComponent("socket")) { .success(id: $0.id) }
        try server.start()
        let fd = try connect(server.socketURL.path)
        defer { Darwin.close(fd); server.stop(); try? FileManager.default.removeItem(at: directory) }
        let data = try FlowIPCCodec.encode(FlowIPCRequest(id: "fragmented", method: .health))
        send(data.prefix(10), to: fd)
        send(data.dropFirst(10), to: fd)
        let reply = try JSONDecoder().decode(FlowIPCResponse.self, from: XCTUnwrap(response(from: fd)))
        XCTAssertEqual(reply.id, "fragmented")
        send(try FlowIPCCodec.encode(FlowIPCRequest(version: 99, id: "bad", method: .health)), to: fd)
        let failure = try JSONDecoder().decode(FlowIPCResponse.self, from: XCTUnwrap(response(from: fd)))
        XCTAssertEqual(failure.error, "unsupported_protocol_version")
        send(try FlowIPCCodec.encode(FlowIPCRequest(id: "still-alive", method: .health)), to: fd)
        let valid = try JSONDecoder().decode(FlowIPCResponse.self, from: XCTUnwrap(response(from: fd)))
        XCTAssertEqual(valid.id, "still-alive")
    }

    func testSecondServerCannotRemoveLiveSocket() throws {
        let directory = URL(fileURLWithPath: "/tmp/flow-ipc-" + UUID().uuidString.prefix(8))
        let url = directory.appendingPathComponent("socket")
        let first = FlowIPCServer(socketURL: url) { .success(id: $0.id) }
        let second = FlowIPCServer(socketURL: url) { .success(id: $0.id) }
        try first.start()
        defer { first.stop(); try? FileManager.default.removeItem(at: directory) }
        XCTAssertThrowsError(try second.start()) { XCTAssertEqual($0 as? FlowIPCServerError, .alreadyRunning) }
        second.stop()
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))
        let fd = try connect(url.path)
        defer { Darwin.close(fd) }
        send(try FlowIPCCodec.encode(FlowIPCRequest(id: "first", method: .health)), to: fd)
        XCTAssertNotNil(response(from: fd))
    }

    func testEmitInsideHandlerOrdersResponseBeforeEventAndClientSucceeds() throws {
        final class ServerBox: @unchecked Sendable {
            var server: FlowIPCServer?
        }
        let directory = URL(fileURLWithPath: "/tmp/flow-ipc-" + UUID().uuidString.prefix(8))
        let url = directory.appendingPathComponent("socket")
        let box = ServerBox()
        let server = FlowIPCServer(socketURL: url) { request in
            box.server?.emit(.init(type: .status, correlationId: request.id, state: "recording"))
            return .success(id: request.id, ["state": .string("recording")])
        }
        box.server = server
        try server.start()
        defer { server.stop(); try? FileManager.default.removeItem(at: directory) }

        let clientReply = try FlowIPCClient.send(method: .start, socketURL: url)
        XCTAssertEqual(clientReply.result?["state"], .string("recording"))

        let fd = try connect(url.path)
        defer { Darwin.close(fd) }
        send(try FlowIPCCodec.encode(FlowIPCRequest(id: "order-check", method: .start)), to: fd)
        var received = Data()
        var lines: [Data] = []
        while lines.count < 2, let chunk = response(from: fd) {
            received.append(chunk)
            while let newline = received.firstIndex(of: 0x0A) {
                lines.append(Data(received[..<newline]))
                received.removeSubrange(...newline)
            }
        }
        XCTAssertEqual(lines.count, 2)
        let firstLine = try JSONDecoder().decode(FlowIPCResponse.self, from: lines[0])
        XCTAssertEqual(firstLine.id, "order-check")
        XCTAssertEqual(firstLine.result?["state"], .string("recording"))
        let secondLine = try JSONDecoder().decode(FlowIPCEventEnvelope.self, from: lines[1])
        XCTAssertEqual(secondLine.event.correlationId, "order-check")
        XCTAssertEqual(secondLine.event.state, "recording")
    }

    func testClientSkipsInterleavedEventBeforeMatchingResponse() throws {
        let directory = URL(fileURLWithPath: "/tmp/flow-ipc-" + UUID().uuidString.prefix(8))
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("mock.sock")
        let listenFD = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        XCTAssertGreaterThanOrEqual(listenFD, 0)
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = url.path.utf8CString
        withUnsafeMutableBytes(of: &address.sun_path) { raw in
            raw.initializeMemory(as: UInt8.self, repeating: 0)
            for idx in pathBytes.indices { raw[idx] = UInt8(bitPattern: pathBytes[idx]) }
        }
        let len = MemoryLayout.offset(of: \sockaddr_un.sun_path)! + pathBytes.count
        address.sun_len = UInt8(len)
        let bound = withUnsafePointer(to: &address) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(listenFD, $0, socklen_t(len))
            }
        }
        XCTAssertEqual(bound, 0)
        XCTAssertEqual(Darwin.listen(listenFD, 1), 0)
        defer {
            Darwin.close(listenFD)
            try? FileManager.default.removeItem(at: directory)
        }

        let done = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            defer { done.signal() }
            let conn = Darwin.accept(listenFD, nil, nil)
            guard conn >= 0 else { return }
            defer { Darwin.close(conn) }
            var reqBuf = [UInt8](repeating: 0, count: 4096)
            let n = Darwin.read(conn, &reqBuf, reqBuf.count)
            guard n > 0, let req = try? FlowIPCCodec.decodeRequest(Data(reqBuf.prefix(n))) else { return }
            let ev = FlowIPCEventEnvelope(event: .init(type: .status, correlationId: req.id, state: "recording"))
            let resp = FlowIPCResponse.success(id: req.id, ["state": .string("recording")])
            if let evData = try? FlowIPCCodec.encode(ev), let respData = try? FlowIPCCodec.encode(resp) {
                evData.withUnsafeBytes { _ = Darwin.send(conn, $0.baseAddress, $0.count, 0) }
                respData.withUnsafeBytes { _ = Darwin.send(conn, $0.baseAddress, $0.count, 0) }
            }
        }

        let reply = try FlowIPCClient.send(method: .start, socketURL: url)
        XCTAssertEqual(reply.result?["state"], .string("recording"))
        XCTAssertEqual(done.wait(timeout: .now() + 2), .success)
    }
}
