import Foundation
import Darwin

enum EngineError: LocalizedError {
    case notRunning
    case socketFailed(String)
    case rpcFailed(String)
    case invalidResponse

    var errorDescription: String? {
        switch self {
        case .notRunning: return "Python エンジンが起動していません。"
        case .socketFailed(let msg): return "IPC接続エラー: \(msg)"
        case .rpcFailed(let msg): return msg
        case .invalidResponse: return "エンジンからの応答を解析できませんでした。"
        }
    }
}

final class EngineClient: @unchecked Sendable {
    private let stateLock = NSLock()
    private var process: Process?
    private var outputPipe: Pipe?
    private var recentStderr = Data()
    private var startupTask: Task<Void, Error>?
    let socketPath: String
    private let engineRoot: String
    private let engineExecutable: String
    private let engineArgsPrefix: [String]

    init(
        engineRoot: String = EngineClient.resolveEngineRoot(),
        pythonPath: String? = nil
    ) {
        self.engineRoot = engineRoot
        self.socketPath = "/tmp/book_pdf_studio_\(getpid()).sock"

        if let explicitPython = pythonPath, FileManager.default.isExecutableFile(atPath: explicitPython) {
            self.engineExecutable = explicitPython
            self.engineArgsPrefix = ["-m", "engine.ipc_server"]
        } else if let bundledBin = EngineClient.resolveBundledEngineBinary() {
            self.engineExecutable = bundledBin
            self.engineArgsPrefix = []
        } else {
            let resolved = EngineClient.resolveDevPythonPath(engineRoot: engineRoot)
            self.engineExecutable = resolved.executable
            self.engineArgsPrefix = resolved.argsPrefix
        }
    }

    static func resolveBundledEngineBinary() -> String? {
        let fm = FileManager.default
        if let envBin = ProcessInfo.processInfo.environment["SCAN_IT_ENGINE_BIN"],
           !envBin.isEmpty,
           fm.isExecutableFile(atPath: envBin) {
            return envBin
        }
        if let res = Bundle.main.resourcePath {
            let candidate = (res as NSString).appendingPathComponent("engine-bin/scan-it-engine")
            if fm.isExecutableFile(atPath: candidate) {
                return candidate
            }
        }
        return nil
    }

    static func resolveDevPythonPath(engineRoot: String) -> (executable: String, argsPrefix: [String]) {
        let fm = FileManager.default
        let env = ProcessInfo.processInfo.environment
        if let envPy = env["SCAN_IT_PYTHON"], !envPy.isEmpty, fm.isExecutableFile(atPath: envPy) {
            return (envPy, ["-m", "engine.ipc_server"])
        }
        let localVenv = (engineRoot as NSString).appendingPathComponent(".venv/bin/python")
        if fm.isExecutableFile(atPath: localVenv) {
            return (localVenv, ["-m", "engine.ipc_server"])
        }
        let parentVenv = ((engineRoot as NSString).deletingLastPathComponent as NSString).appendingPathComponent(".venv/bin/python")
        if fm.isExecutableFile(atPath: parentVenv) {
            return (parentVenv, ["-m", "engine.ipc_server"])
        }
        return ("/usr/bin/env", ["python3", "-m", "engine.ipc_server"])
    }

    static func resolveEngineRoot() -> String {
        let fm = FileManager.default
        if let envRoot = ProcessInfo.processInfo.environment["BOOK_PDF_STUDIO_ROOT"], !envRoot.isEmpty {
            return envRoot
        }
        // Check inside .app bundle Resources
        if let res = Bundle.main.resourcePath {
            let bundledBin = (res as NSString).appendingPathComponent("engine-bin")
            if fm.fileExists(atPath: bundledBin) {
                return bundledBin
            }
            let bundled = (res as NSString).appendingPathComponent("engine")
            if fm.fileExists(atPath: bundled) {
                return res
            }
        }
        return fm.currentDirectoryPath
    }

    func startIfNeeded() async throws {
        let taskToAwait: Task<Void, Error>? = stateLock.withLock {
            if let proc = process, proc.isRunning, FileManager.default.fileExists(atPath: socketPath) {
                return nil
            }
            if let existing = startupTask {
                return existing
            }
            let task = Task { [weak self] in
                guard let self else { throw EngineError.notRunning }
                try await self.launchProcess()
            }
            startupTask = task
            return task
        }

        if let taskToAwait {
            defer {
                stateLock.withLock {
                    startupTask = nil
                }
            }
            try await taskToAwait.value
        }
    }

    private func launchProcess() async throws {
        stop()

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: engineExecutable)
        proc.arguments = engineArgsPrefix + ["--socket", socketPath]
        proc.currentDirectoryURL = URL(fileURLWithPath: engineRoot)
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        env["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
        proc.environment = env

        let pipe = Pipe()
        proc.standardError = pipe
        proc.standardOutput = pipe

        // Continuously drain stdout/stderr so the 64KB OS pipe buffer can never deadlock the Python worker.
        let maxStderrBytes = 8192
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            guard !chunk.isEmpty, let self else { return }
            self.stateLock.withLock {
                self.recentStderr.append(chunk)
                if self.recentStderr.count > maxStderrBytes {
                    self.recentStderr.removeFirst(self.recentStderr.count - maxStderrBytes)
                }
            }
        }

        try proc.run()
        stateLock.withLock {
            self.process = proc
            self.outputPipe = pipe
            self.recentStderr.removeAll(keepingCapacity: false)
        }

        // Wait up to 20 seconds for the Unix domain socket to become ready (handles first-run frozen startup)
        for _ in 0..<200 {
            if FileManager.default.fileExists(atPath: socketPath) {
                return
            }
            if !proc.isRunning {
                let errStr: String = stateLock.withLock {
                    String(data: recentStderr, encoding: .utf8) ?? "unknown error"
                }
                throw EngineError.socketFailed("ワーカー起動失敗: \(errStr)")
            }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        throw EngineError.socketFailed("ワーカーの起動がタイムアウトしました。")
    }

    func stop() {
        let (proc, pipe): (Process?, Pipe?) = stateLock.withLock {
            let p = process
            let o = outputPipe
            process = nil
            outputPipe = nil
            return (p, o)
        }
        pipe?.fileHandleForReading.readabilityHandler = nil
        if let proc, proc.isRunning {
            proc.terminate()
            let deadline = Date().addingTimeInterval(0.3)
            while proc.isRunning && Date() < deadline {
                Thread.sleep(forTimeInterval: 0.02)
            }
        }
        try? FileManager.default.removeItem(atPath: socketPath)
    }

    deinit {
        stop()
    }

    /// Execute an NDJSON RPC request over the Unix domain socket, forwarding streaming events via `onEvent`.
    func call(
        method: String,
        params: [String: Any] = [:],
        onEvent: (@Sendable ([String: Any]) -> Void)? = nil
    ) async throws -> [String: Any] {
        try await startIfNeeded()

        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let result = try self.callSync(method: method, params: params, onEvent: onEvent)
                    continuation.resume(returning: result)
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private func callSync(
        method: String,
        params: [String: Any],
        onEvent: (@Sendable ([String: Any]) -> Void)?
    ) throws -> [String: Any] {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else {
            throw EngineError.socketFailed("socket() failed")
        }
        defer { Darwin.close(fd) }

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let pathBytes = Array(socketPath.utf8)
        let maxLen = MemoryLayout.size(ofValue: addr.sun_path)
        guard pathBytes.count < maxLen else {
            throw EngineError.socketFailed("socket path too long")
        }
        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: UInt8.self, capacity: maxLen) { dst in
                for (i, b) in pathBytes.enumerated() {
                    dst[i] = b
                }
                dst[pathBytes.count] = 0
            }
        }

        let addrLen = socklen_t(MemoryLayout<sockaddr_un>.size)
        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.connect(fd, $0, addrLen)
            }
        }
        guard rc == 0 else {
            throw EngineError.socketFailed("connect() errno=\(errno)")
        }

        let reqId = UUID().uuidString
        let payload: [String: Any] = ["id": reqId, "method": method, "params": params]
        var reqData = try JSONSerialization.data(withJSONObject: payload, options: [])
        reqData.append(0x0A) // newline

        try reqData.withUnsafeBytes { rawBuf in
            var sent = 0
            while sent < rawBuf.count {
                let n = Darwin.write(fd, rawBuf.baseAddress!.advanced(by: sent), rawBuf.count - sent)
                if n <= 0 {
                    throw EngineError.socketFailed("write() failed")
                }
                sent += n
            }
        }

        // Read newline-delimited JSON messages until we receive our matching response `id`
        var buffer = Data()
        var chunk = [UInt8](repeating: 0, count: 65536)
        while true {
            let n = Darwin.read(fd, &chunk, chunk.count)
            if n < 0 {
                throw EngineError.socketFailed("read() errno=\(errno)")
            }
            if n == 0 {
                throw EngineError.invalidResponse
            }
            buffer.append(contentsOf: chunk[0..<n])

            while let nlIndex = buffer.firstIndex(of: 0x0A) {
                let lineData = buffer.subdata(in: 0..<nlIndex)
                buffer.removeSubrange(0...nlIndex)
                if lineData.isEmpty { continue }
                guard let obj = try JSONSerialization.jsonObject(with: lineData) as? [String: Any] else {
                    continue
                }
                if obj["event"] != nil {
                    onEvent?(obj)
                    continue
                }
                if let respId = obj["id"] as? String, respId == reqId {
                    if let ok = obj["ok"] as? Bool, ok {
                        return (obj["result"] as? [String: Any]) ?? [:]
                    }
                    let errMsg = (obj["error"] as? String) ?? "不明なエラー"
                    throw EngineError.rpcFailed(errMsg)
                }
            }
        }
    }
}
