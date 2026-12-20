// skydive-lite native macOS bridge (single file, zero third-party packages).
// NDJSON over a Unix domain socket: capture + AX snapshot + action executor + Esc-Esc halt.
import AppKit
import ApplicationServices
import CoreGraphics
import CoreMedia
import CoreVideo
import Darwin
import Foundation
import ImageIO
import ScreenCaptureKit

let MAX_W = 1280, MAX_H = 800
let INTERACTIVE: Set<String> = [
    "AXButton", "AXCheckBox", "AXRadioButton", "AXTextField", "AXSecureTextField",
    "AXSearchField", "AXTextArea", "AXPopUpButton", "AXComboBox", "AXMenuButton",
    "AXSlider", "AXTab", "AXLink", "AXMenuItem", "AXDisclosureTriangle", "AXIncrementor",
    "AXColorWell",
]
let LABEL_ROLES: Set<String> = ["AXStaticText", "AXHeading", "AXImage"]

func nowNs() -> UInt64 { clock_gettime_nsec_np(CLOCK_REALTIME) }

func safeInt(_ v: CGFloat, min lo: Int, max hi: Int) -> Int {
    guard v.isFinite else { return lo }
    let clamped = Swift.max(CGFloat(lo), Swift.min(CGFloat(hi), v))
    return Int(clamped)
}

func logStderr(_ msg: String) {
    let data = Data(msg.utf8)
    data.withUnsafeBytes { raw in
        guard let base = raw.baseAddress else { return }
        var off = 0
        while off < raw.count {
            let n = Darwin.write(STDERR_FILENO, base.advanced(by: off), raw.count - off)
            if n > 0 { off += n; continue }
            if n < 0 && errno == EINTR { continue }
            break
        }
    }
}

struct DisplayInfo {
    let origin: CGPoint; let widthPts: CGFloat; let heightPts: CGFloat
    let widthPx: Int; let heightPx: Int; let scale: Double
}

func mainDisplayInfo() -> DisplayInfo {
    let id = CGMainDisplayID()
    let b = CGDisplayBounds(id), pxW = CGDisplayPixelsWide(id), pxH = CGDisplayPixelsHigh(id)
    let rawScale = b.width > 0 ? Double(pxW) / Double(b.width) : 1.0
    return DisplayInfo(origin: b.origin, widthPts: max(b.width, 1), heightPts: max(b.height, 1),
                       widthPx: pxW, heightPx: pxH,
                       scale: rawScale.isFinite && rawScale > 0 ? rawScale : 1.0)
}

func targetSize(_ di: DisplayInfo) -> (Int, Int) {
    let k = min(1.0, min(Double(MAX_W) / Double(max(di.widthPx, 1)),
                         Double(MAX_H) / Double(max(di.heightPx, 1))))
    return (max(1, Int((Double(di.widthPx) * k).rounded())),
            max(1, Int((Double(di.heightPx) * k).rounded())))
}

struct AXTarget {
    let el: AXUIElement
    let rect: CGRect
    let role: String
    let title: String
    let capturedNs: UInt64
}

final class State: @unchecked Sendable {
    let lock = NSLock()
    let writeLock = NSLock()
    var clientFd: Int32?; var halted = false; var lastEscNs: UInt64 = 0; var seq = 0
    var prevPixels: [UInt8]?; var prevW = 0, prevH = 0, prevBpr = 0
    var axMap: [Int: AXTarget] = [:]
    var hudDefault = false; var hudUsed = false
    var lastClickPt: CGPoint? = nil; var lastClickNs: UInt64 = 0
    var escTap: CFMachPort? = nil
}
let state = State()

func sendJSON(_ obj: [String: Any]) {
    guard JSONSerialization.isValidJSONObject(obj),
          let data = try? JSONSerialization.data(withJSONObject: obj)
    else { return }
    var line = data; line.append(0x0A)
    let fd: Int32? = state.lock.withLock { state.clientFd }
    guard let fd = fd else { return }
    state.writeLock.withLock {
        line.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var off = 0
            var retries = 0
            while off < raw.count {
                let n = Darwin.write(fd, base.advanced(by: off), raw.count - off)
                if n > 0 {
                    off += n
                    retries = 0
                    continue
                }
                if n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                    retries += 1
                    if retries > 500 { break }
                    usleep(1_000)
                    continue
                }
                break
            }
        }
    }
}
func sendError(_ code: String, _ detail: String) {
    sendJSON(["type": "error", "code": code, "detail": detail, "ts_ns": nowNs()])
}

// MARK: - AX snapshot

func asAXElement(_ ref: CFTypeRef?) -> AXUIElement? {
    guard let r = ref, CFGetTypeID(r) == AXUIElementGetTypeID() else { return nil }
    return (r as! AXUIElement)
}

func axString(_ el: AXUIElement, _ attr: String) -> String? {
    var v: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, attr as CFString, &v) == .success, let val = v
    else { return nil }
    if let s = val as? String { return s }
    if let n = val as? NSNumber { return n.stringValue }
    return nil
}

func axNonEmpty(_ el: AXUIElement, _ attr: String) -> String? {
    guard let s = axString(el, attr) else { return nil }
    let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
    return trimmed.isEmpty ? nil : trimmed
}

func axFrame(_ el: AXUIElement) -> CGRect? {
    var pv: CFTypeRef?; var sv: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, kAXPositionAttribute as CFString, &pv) == .success,
          AXUIElementCopyAttributeValue(el, kAXSizeAttribute as CFString, &sv) == .success,
          let p = pv, let s = sv,
          CFGetTypeID(p) == AXValueGetTypeID(), CFGetTypeID(s) == AXValueGetTypeID()
    else { return nil }
    var pt = CGPoint.zero; var sz = CGSize.zero
    guard AXValueGetValue(p as! AXValue, .cgPoint, &pt),
          AXValueGetValue(s as! AXValue, .cgSize, &sz),
          pt.x.isFinite, pt.y.isFinite, sz.width.isFinite, sz.height.isFinite,
          sz.width >= 0, sz.height >= 0,
          abs(pt.x) < 1e7, abs(pt.y) < 1e7, sz.width < 1e7, sz.height < 1e7
    else { return nil }
    return CGRect(origin: pt, size: sz)
}

func axChildren(_ el: AXUIElement) -> [AXUIElement]? {
    var v: CFTypeRef?
    guard AXUIElementCopyAttributeValue(el, kAXChildrenAttribute as CFString, &v) == .success,
          let arr = v as? [AnyObject]
    else { return nil }
    var out: [AXUIElement] = []
    out.reserveCapacity(arr.count)
    for item in arr {
        if let child = asAXElement(item) { out.append(child) }
    }
    return out
}

struct AXSnapshot {
    var elements: [[String: Any]] = []; var secureRects: [CGRect] = []
    var modal = false; var app = ""; var bundle = ""
    var map: [Int: AXTarget] = [:]
}

func axSnapshot() -> AXSnapshot {
    var snap = AXSnapshot()
    let di = mainDisplayInfo()
    let front = NSWorkspace.shared.frontmostApplication
    snap.app = front?.localizedName ?? ""
    snap.bundle = front?.bundleIdentifier ?? ""
    guard let pid = front?.processIdentifier else { return snap }
    let appEl = AXUIElementCreateApplication(pid)
    _ = AXUIElementSetMessagingTimeout(appEl, 0.5)
    var ref: CFTypeRef?; var window: AXUIElement?
    if AXUIElementCopyAttributeValue(appEl, kAXFocusedWindowAttribute as CFString, &ref) == .success {
        window = asAXElement(ref)
    }
    if window == nil {
        var refs: CFTypeRef?
        if AXUIElementCopyAttributeValue(appEl, kAXWindowsAttribute as CFString, &refs) == .success,
           let arr = refs as? [AnyObject] {
            for item in arr {
                if let w = asAXElement(item) { window = w; break }
            }
        }
    }
    if let win = window {
        var mref: CFTypeRef?
        if AXUIElementCopyAttributeValue(win, "AXModal" as CFString, &mref) == .success,
           let b = mref as? Bool, b { snap.modal = true }
    }
    let root = window ?? appEl
    var nextId = 1; var visited = 0
    var seenKeys: Set<String> = []
    let maxDepth = 16; let maxVisited = 1800
    func norm(_ x: CGFloat, _ base: CGFloat, _ span: CGFloat) -> Int {
        guard span.isFinite, span > 0 else { return 0 }
        return safeInt(((x - base) / span * 1000).rounded(), min: 0, max: 1000)
    }
    func visit(_ el: AXUIElement, _ depth: Int) {
        if depth > maxDepth || visited > maxVisited { return }
        visited += 1
        let rawRole = axString(el, kAXRoleAttribute as String) ?? ""
        let subrole = axString(el, kAXSubroleAttribute as String) ?? ""
        let isSecure = rawRole == "AXSecureTextField" || subrole == "AXSecureTextField"
        let role = isSecure ? "AXSecureTextField" : rawRole
        if role == "AXSheet" || role == "AXDialog" { snap.modal = true }
        let wantElement = isSecure || INTERACTIVE.contains(role) || LABEL_ROLES.contains(role)
        let shouldRecord = isSecure || (wantElement && snap.elements.count < 120)
        let frame = shouldRecord ? axFrame(el) : nil
        if isSecure, let f = frame { snap.secureRects.append(f) }
        let kids = depth < maxDepth ? axChildren(el) : nil
        if shouldRecord {
            var title = ""
            if isSecure {
                // Never read or transmit the secure field's value.
                title = axNonEmpty(el, kAXPlaceholderValueAttribute as String)
                    ?? axNonEmpty(el, kAXTitleAttribute as String)
                    ?? axNonEmpty(el, kAXDescriptionAttribute as String)
                    ?? "Secure Field"
            } else if role == "AXMenuItem" {
                title = axNonEmpty(el, kAXTitleAttribute as String)
                    ?? axNonEmpty(el, kAXValueAttribute as String)
                    ?? axNonEmpty(el, kAXDescriptionAttribute as String) ?? ""
            } else if LABEL_ROLES.contains(role) {
                title = axNonEmpty(el, kAXValueAttribute as String)
                    ?? axNonEmpty(el, kAXTitleAttribute as String)
                    ?? axNonEmpty(el, kAXDescriptionAttribute as String) ?? ""
            } else {
                let primary = axNonEmpty(el, kAXTitleAttribute as String)
                    ?? axNonEmpty(el, kAXDescriptionAttribute as String)
                    ?? axNonEmpty(el, kAXPlaceholderValueAttribute as String) ?? ""
                if role == "AXPopUpButton", let val = axNonEmpty(el, kAXValueAttribute as String),
                   !primary.lowercased().contains(val.lowercased()) {
                    title = primary.isEmpty ? val : "\(primary): \(val)"
                } else {
                    title = primary
                }
            }
            if !(LABEL_ROLES.contains(role) && title.isEmpty) {
                var box: [Int]? = nil
                if let f = frame {
                    box = [
                        norm(f.minX, di.origin.x, di.widthPts), norm(f.minY, di.origin.y, di.heightPts),
                        norm(f.maxX, di.origin.x, di.widthPts), norm(f.maxY, di.origin.y, di.heightPts),
                    ]
                }
                let dedupeKey = "\(role)|\(title)|\(box?.description ?? "")"
                if seenKeys.insert(dedupeKey).inserted {
                    let id = nextId; nextId += 1
                    var entry: [String: Any] = ["id": id, "role": role, "title": title]
                    if role == "AXPopUpButton" {
                        var expRef: CFTypeRef?
                        var isExpanded = false
                        if AXUIElementCopyAttributeValue(el, "AXExpanded" as CFString, &expRef) == .success,
                           let b = expRef as? Bool, b {
                            isExpanded = true
                        } else if let c = kids,
                                  c.contains(where: { axString($0, kAXRoleAttribute as String) == "AXMenu" }) {
                            isExpanded = true
                        }
                        if isExpanded { entry["expanded"] = true }
                    }
                    if let f = frame, let b = box {
                        entry["box"] = b
                        snap.map[id] = AXTarget(
                            el: el, rect: f, role: role, title: title, capturedNs: nowNs())
                    }
                    snap.elements.append(entry)
                }
            }
        }
        if let kids = kids {
            for k in kids {
                if visited > maxVisited { break }
                visit(k, depth + 1)
            }
        }
    }
    if !CFEqual(root, appEl), let appKids = axChildren(appEl) {
        for k in appKids where axString(k, kAXRoleAttribute as String) == "AXMenu" {
            if visited > maxVisited { break }
            visit(k, 1)
        }
    }
    visit(root, 0)
    return snap
}

// MARK: - Capture + frame encoding

func encodeJPEG(_ image: CGImage) -> Data? {
    let data = NSMutableData()
    guard let dest = CGImageDestinationCreateWithData(
        data, "public.jpeg" as CFString, 1, nil) else { return nil }
    CGImageDestinationAddImage(
        dest, image, [kCGImageDestinationLossyCompressionQuality: 0.7] as CFDictionary)
    guard CGImageDestinationFinalize(dest) else { return nil }
    return data as Data
}

func frameChanged(_ cur: UnsafePointer<UInt8>, _ w: Int, _ h: Int, _ bpr: Int) -> Bool {
    guard w > 0, h > 0, bpr >= w * 4 else { return false }
    let (prev, pw, ph, pbpr): ([UInt8]?, Int, Int, Int) = state.lock.withLock {
        (state.prevPixels, state.prevW, state.prevH, state.prevBpr)
    }
    guard let prev = prev, pw == w, ph == h, pbpr == bpr, prev.count >= bpr * h else {
        let copy = Array(UnsafeBufferPointer(start: cur, count: bpr * h))
        state.lock.withLock {
            state.prevPixels = copy; state.prevW = w; state.prevH = h; state.prevBpr = bpr
        }
        return true
    }
    var changedTiles = 0, totalTiles = 0
    prev.withUnsafeBufferPointer { p in
        let tilesX = (w + 15) / 16, tilesY = (h + 15) / 16
        for ty in 0..<tilesY {
            for tx in 0..<tilesX {
                totalTiles += 1
                var sum = 0, count = 0, y = ty * 16
                while y < min((ty + 1) * 16, h) {
                    var x = tx * 16; let row = y * bpr
                    while x < min((tx + 1) * 16, w) {
                        let o = row + x * 4
                        sum += abs(Int(cur[o]) - Int(p[o])) + abs(Int(cur[o + 1]) - Int(p[o + 1]))
                            + abs(Int(cur[o + 2]) - Int(p[o + 2]))
                        count += 3; x += 2
                    }
                    y += 2
                }
                if Double(sum) / Double(max(count, 1) * 255) > 0.015 { changedTiles += 1 }
            }
        }
    }
    let changed = Double(changedTiles) / Double(max(totalTiles, 1)) > 0.015
    if changed {
        let copy = Array(UnsafeBufferPointer(start: cur, count: bpr * h))
        state.lock.withLock { state.prevPixels = copy }
    }
    return changed
}

func emitFrame(_ bytes: UnsafeMutablePointer<UInt8>, _ w: Int, _ h: Int, _ bpr: Int,
               _ ptsNs: UInt64, updateAxMap: Bool = true, cmdId: String? = nil) {
    guard w > 0, h > 0, bpr >= w * 4 else { return }
    let snap = axSnapshot(), di = mainDisplayInfo()
    var redacted = 0
    for r in snap.secureRects {
        guard r.minX.isFinite, r.minY.isFinite, r.maxX.isFinite, r.maxY.isFinite,
              di.widthPts > 0, di.heightPts > 0
        else { continue }
        let x1 = safeInt(((r.minX - di.origin.x) * CGFloat(w) / di.widthPts).rounded(.down),
                         min: 0, max: w)
        let y1 = safeInt(((r.minY - di.origin.y) * CGFloat(h) / di.heightPts).rounded(.down),
                         min: 0, max: h)
        let x2 = safeInt(((r.maxX - di.origin.x) * CGFloat(w) / di.widthPts).rounded(.up),
                         min: 0, max: w)
        let y2 = safeInt(((r.maxY - di.origin.y) * CGFloat(h) / di.heightPts).rounded(.up),
                         min: 0, max: h)
        guard x2 > x1, y2 > y1 else { continue }
        redacted += 1
        for y in y1..<y2 {
            let row = y * bpr
            for x in x1..<x2 {
                let o = row + x * 4
                bytes[o] = 0; bytes[o + 1] = 0; bytes[o + 2] = 0; bytes[o + 3] = 255
            }
        }
    }
    guard let ctx = CGContext(
        data: UnsafeMutableRawPointer(bytes), width: w, height: h, bitsPerComponent: 8,
        bytesPerRow: bpr, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
            | CGBitmapInfo.byteOrder32Little.rawValue),
        let image = ctx.makeImage(), let jpeg = encodeJPEG(image)
    else { sendError("encode_failed", "could not encode frame"); return }
    let seq: Int = state.lock.withLock {
        state.seq += 1
        if updateAxMap {
            state.axMap = snap.map
        }
        return state.seq
    }
    var payload: [String: Any] = [
        "type": "frame", "seq": seq, "pts_ns": ptsNs, "width": w, "height": h,
        "scale": di.scale, "app": snap.app, "bundle_id": snap.bundle,
        "modal_open": snap.modal, "redacted_count": redacted,
        "jpeg_b64": jpeg.base64EncodedString(), "ax": snap.elements,
    ]
    if let cid = cmdId, !cid.isEmpty {
        payload["cmd_id"] = cid
    }
    if !updateAxMap {
        payload["background"] = true
    }
    sendJSON(payload)
}

func runAsync<T>(_ body: @escaping () async throws -> T) -> Result<T, Error> {
    let sem = DispatchSemaphore(value: 0)
    var result: Result<T, Error>!
    Task {
        do { result = .success(try await body()) } catch { result = .failure(error) }
        sem.signal()
    }
    sem.wait()
    return result
}

final class Capture: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
    let lock = NSLock()
    var stream: SCStream?; var filter: SCContentFilter?; var config: SCStreamConfiguration?
    let queue = DispatchQueue(label: "skydive.capture")

    private func makeSelfExcludingFilter() async throws -> SCContentFilter? {
        let content = try await SCShareableContent.excludingDesktopWindows(
            false, onScreenWindowsOnly: false)
        guard let display = content.displays.first(where: {
            $0.displayID == CGMainDisplayID()
        }) ?? content.displays.first else {
            return nil
        }
        let excluded = content.windows.filter { $0.owningApplication?.processID == getpid() }
        return SCContentFilter(display: display, excludingWindows: excluded)
    }

    func start() {
        let di = mainDisplayInfo(), (tw, th) = targetSize(di)
        switch runAsync({ try await self.makeSelfExcludingFilter() }) {
        case .failure(let e): sendError("capture_init_failed", "\(e)"); return
        case .success(let maybeFilter):
            guard let f = maybeFilter else {
                sendError("capture_init_failed", "no display available"); return
            }
            let cfg = SCStreamConfiguration()
            cfg.width = tw; cfg.height = th
            cfg.minimumFrameInterval = CMTime(value: 1, timescale: 5)
            cfg.pixelFormat = kCVPixelFormatType_32BGRA
            cfg.showsCursor = true
            lock.lock(); filter = f; config = cfg; lock.unlock()
            let s = SCStream(filter: f, configuration: cfg, delegate: self)
            do {
                try s.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
                _ = try runAsync { try await s.startCapture() }.get()
                lock.lock(); stream = s; lock.unlock()
            } catch { sendError("capture_start_failed", "\(error)") }
        }
    }

    func refreshFilterAsync() async {
        guard CGPreflightScreenCaptureAccess() else { return }
        guard let f = try? await makeSelfExcludingFilter() else { return }
        let currentStream: SCStream? = lock.withLock {
            filter = f
            return stream
        }
        if let s = currentStream {
            do { try await s.updateContentFilter(f) } catch {}
        }
    }

    func refreshFilter() {
        Task { await self.refreshFilterAsync() }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
                of type: SCStreamOutputType) {
        guard type == .screen, sampleBuffer.isValid,
              let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        let bpr = CVPixelBufferGetBytesPerRow(pb)
        let bytes = base.assumingMemoryBound(to: UInt8.self)
        guard frameChanged(bytes, w, h, bpr) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let ptsSec = pts.isValid ? CMTimeGetSeconds(pts) : -1.0
        let ptsNs = (ptsSec.isFinite && ptsSec >= 0 && ptsSec < 1e9)
            ? UInt64(ptsSec * 1e9) : nowNs()
        emitFrame(bytes, w, h, bpr, ptsNs, updateAxMap: false)
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        sendError("capture_stopped", "\(error)")
    }
}
var captureRef: Capture?

// MARK: - Translucent Click-Through HUD Overlay

func hudAccentColor(_ style: String) -> NSColor {
    switch style.lowercased() {
    case "live":
        return NSColor(srgbRed: 16.0 / 255.0, green: 185.0 / 255.0, blue: 129.0 / 255.0, alpha: 1.0)
    case "system1":
        return NSColor(srgbRed: 168.0 / 255.0, green: 85.0 / 255.0, blue: 247.0 / 255.0, alpha: 1.0)
    case "dry_run":
        return NSColor(srgbRed: 6.0 / 255.0, green: 182.0 / 255.0, blue: 212.0 / 255.0, alpha: 1.0)
    case "block", "halt":
        return NSColor(srgbRed: 239.0 / 255.0, green: 68.0 / 255.0, blue: 68.0 / 255.0, alpha: 1.0)
    case "vlm":
        return NSColor(srgbRed: 245.0 / 255.0, green: 158.0 / 255.0, blue: 11.0 / 255.0, alpha: 1.0)
    default: // "info", "fanout", etc.
        return NSColor(srgbRed: 59.0 / 255.0, green: 130.0 / 255.0, blue: 246.0 / 255.0, alpha: 1.0)
    }
}

final class HudView: NSView {
    var actionRect: CGRect?
    var actionCrosshair = false
    var actionLabel: String?
    var actionStyle = "dry_run"
    var bannerText: String?
    var bannerStyle = "info"

    override var isOpaque: Bool { false }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.clear.setFill()
        dirtyRect.fill(using: .copy)

        if let r = actionRect {
            let accent = hudAccentColor(actionStyle)
            let rad = min(10.0, min(r.width, r.height) * 0.25)
            let halo = NSBezierPath(
                roundedRect: r.insetBy(dx: -2.0, dy: -2.0), xRadius: rad + 2.0, yRadius: rad + 2.0)
            accent.withAlphaComponent(0.22).setStroke()
            halo.lineWidth = 6.0
            halo.stroke()

            let box = NSBezierPath(roundedRect: r, xRadius: rad, yRadius: rad)
            accent.withAlphaComponent(0.14).setFill()
            box.fill()
            accent.withAlphaComponent(0.95).setStroke()
            box.lineWidth = 3.0
            box.stroke()

            if actionCrosshair {
                let dot = NSBezierPath(
                    ovalIn: CGRect(x: r.midX - 3.0, y: r.midY - 3.0, width: 6.0, height: 6.0))
                accent.withAlphaComponent(0.95).setFill()
                dot.fill()
            }
            if let label = actionLabel, !label.isEmpty {
                drawPill(label, accent: accent, fontSize: 12.0, anchorRect: r, topBanner: false)
            }
        } else if let label = actionLabel, !label.isEmpty {
            let accent = hudAccentColor(actionStyle)
            drawPill(label, accent: accent, fontSize: 12.0, anchorRect: nil, topBanner: false)
        }

        if let banner = bannerText, !banner.isEmpty {
            let accent = hudAccentColor(bannerStyle)
            drawPill(banner, accent: accent, fontSize: 13.0, anchorRect: nil, topBanner: true)
        }
    }

    private func drawPill(_ rawText: String, accent: NSColor, fontSize: CGFloat,
                          anchorRect: CGRect?, topBanner: Bool) {
        let text = rawText.count > 72 ? String(rawText.prefix(71)) + "…" : rawText
        let font = NSFont.monospacedSystemFont(ofSize: fontSize, weight: .semibold)
        let fg = NSColor(srgbRed: 248.0 / 255.0, green: 250.0 / 255.0, blue: 252.0 / 255.0, alpha: 1.0)
        let attr = NSAttributedString(string: text, attributes: [.font: font, .foregroundColor: fg])
        let sz = attr.size()
        let padX: CGFloat = 12.0, padY: CGFloat = 6.0, dotD: CGFloat = 8.0, gap: CGFloat = 8.0
        let w = min(max(40.0, bounds.width - 24.0), sz.width + padX * 2.0 + dotD + gap)
        let h = sz.height + padY * 2.0
        let x: CGFloat
        let y: CGFloat
        if topBanner {
            x = (bounds.width - w) * 0.5
            y = max(12.0, bounds.height - 52.0 - h)
        } else if let r = anchorRect {
            x = max(12.0, min(r.midX - w * 0.5, bounds.width - w - 12.0))
            let above = r.maxY + 8.0
            let below = r.minY - h - 8.0
            if above + h <= bounds.height - 60.0 {
                y = above
            } else if below >= 12.0 {
                y = below
            } else {
                y = max(12.0, min(above, bounds.height - h - 12.0))
            }
        } else {
            x = (bounds.width - w) * 0.5
            y = min(84.0, max(12.0, bounds.height - h - 12.0))
        }
        let pillRect = CGRect(x: x, y: y, width: w, height: h)
        let pill = NSBezierPath(roundedRect: pillRect, xRadius: h * 0.5, yRadius: h * 0.5)
        let bg = NSColor(srgbRed: 15.0 / 255.0, green: 23.0 / 255.0, blue: 42.0 / 255.0, alpha: 0.90)
        bg.setFill()
        pill.fill()
        accent.withAlphaComponent(0.95).setStroke()
        pill.lineWidth = 1.5
        pill.stroke()
        let dotRect = CGRect(
            x: pillRect.minX + padX, y: pillRect.midY - dotD * 0.5, width: dotD, height: dotD)
        accent.setFill()
        NSBezierPath(ovalIn: dotRect).fill()
        let textX = dotRect.maxX + gap
        let textY = pillRect.midY - sz.height * 0.5
        attr.draw(at: NSPoint(x: textX, y: textY))
    }
}

@MainActor
final class HudOverlay {
    private var window: NSWindow?
    private var view: HudView?
    private var actionHideWork: DispatchWorkItem?
    private var bannerHideWork: DispatchWorkItem?
    private var filterSynced = false
    private var lastDirtyRect: CGRect? = nil

    nonisolated init() {}

    @discardableResult
    func prepare() -> Bool {
        if let win = window {
            syncWindowFrame(win)
            return false
        }
        let di = mainDisplayInfo()
        let frame = NSRect(x: 0, y: 0, width: di.widthPts, height: di.heightPts)
        let win = NSWindow(
            contentRect: frame, styleMask: [.borderless], backing: .buffered, defer: false)
        win.level = .statusBar
        win.ignoresMouseEvents = true
        win.isOpaque = false
        win.backgroundColor = .clear
        win.hasShadow = false
        win.isReleasedWhenClosed = false
        win.collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle]
        // Keep default sharingType so QuickTime/Screen Studio captures the HUD;
        // our own Capture excludes getpid() windows via SCContentFilter.
        let v = HudView(frame: NSRect(origin: .zero, size: frame.size))
        v.autoresizingMask = [.width, .height]
        win.contentView = v
        win.orderFrontRegardless()
        self.window = win
        self.view = v
        return true
    }

    func markFilterSynced() {
        filterSynced = true
    }

    func ensureOnScreen() {
        if let win = window {
            syncWindowFrame(win)
            win.orderFrontRegardless()
        }
    }

    private func syncWindowFrame(_ win: NSWindow) {
        let di = mainDisplayInfo()
        let target = NSRect(x: 0, y: 0, width: di.widthPts, height: di.heightPts)
        if win.frame != target {
            win.setFrame(target, display: false)
        }
    }

    private func toAppKitRect(_ rect: CGRect) -> CGRect? {
        guard rect.minX.isFinite, rect.minY.isFinite, rect.maxX.isFinite, rect.maxY.isFinite
        else { return nil }
        let di = mainDisplayInfo()
        let pad: CGFloat = 4.0
        let rawX = rect.minX - di.origin.x
        let rawY = di.heightPts - (rect.maxY - di.origin.y)
        let rawMaxX = rect.maxX - di.origin.x
        let rawMaxY = di.heightPts - (rect.minY - di.origin.y)
        let x1 = max(pad, min(rawX, max(pad, di.widthPts - pad - 16.0)))
        let y1 = max(pad, min(rawY, max(pad, di.heightPts - pad - 16.0)))
        let x2 = max(x1 + 16.0, min(rawMaxX, di.widthPts - pad))
        let y2 = max(y1 + 16.0, min(rawMaxY, di.heightPts - pad))
        return CGRect(x: x1, y: y1, width: x2 - x1, height: y2 - y1)
    }

    private func triggerRedraw(created: Bool) {
        if created && !filterSynced, let cap = captureRef {
            filterSynced = true
            Task {
                await cap.refreshFilterAsync()
                self.flushView()
            }
            return
        }
        flushView()
    }

    private func currentOverlayBounds(_ v: HudView) -> CGRect? {
        var acc: CGRect? = nil
        if let r = v.actionRect {
            acc = r.insetBy(dx: -260.0, dy: -64.0).intersection(v.bounds)
        } else if v.actionLabel != nil {
            acc = CGRect(x: 0, y: 0, width: v.bounds.width, height: min(160.0, v.bounds.height))
        }
        if v.bannerText != nil {
            let bannerBand = CGRect(
                x: 0, y: max(0, v.bounds.height - 140.0), width: v.bounds.width, height: 140.0)
            acc = acc.map { $0.union(bannerBand) } ?? bannerBand
        }
        return acc
    }

    private func flushView() {
        guard let win = window, let v = view else { return }
        syncWindowFrame(win)
        win.orderFrontRegardless()
        let cur = currentOverlayBounds(v)
        let dirty: CGRect
        switch (lastDirtyRect, cur) {
        case let (prev?, now?): dirty = prev.union(now).intersection(v.bounds)
        case let (prev?, nil): dirty = prev.intersection(v.bounds)
        case let (nil, now?): dirty = now.intersection(v.bounds)
        case (nil, nil): dirty = v.bounds
        }
        lastDirtyRect = cur
        if dirty.width > 0 && dirty.height > 0 {
            v.setNeedsDisplay(dirty)
        } else {
            v.needsDisplay = true
        }
        v.displayIfNeeded()
    }

    private func presentAction(rect: CGRect?, crosshair: Bool, label: String,
                               style: String, durationMs: Int) {
        let created = prepare()
        guard let v = view else { return }
        v.actionRect = rect.flatMap { toAppKitRect($0) }
        v.actionCrosshair = crosshair
        v.actionLabel = label
        v.actionStyle = style
        actionHideWork?.cancel()
        let ms = max(100, min(durationMs, 10_000))
        let work = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated {
                self?.clearAction()
            }
        }
        actionHideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(ms), execute: work)
        triggerRedraw(created: created)
    }

    private func clearAction() {
        guard let v = view else { return }
        v.actionRect = nil
        v.actionCrosshair = false
        v.actionLabel = nil
        flushView()
    }

    private func presentBanner(text: String, style: String, durationMs: Int) {
        let created = prepare()
        guard let v = view else { return }
        v.bannerText = text
        v.bannerStyle = style
        bannerHideWork?.cancel()
        let ms = max(100, min(durationMs, 10_000))
        let work = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated {
                self?.clearBanner()
            }
        }
        bannerHideWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + .milliseconds(ms), execute: work)
        triggerRedraw(created: created)
    }

    private func clearBanner() {
        guard let v = view else { return }
        v.bannerText = nil
        flushView()
    }

    nonisolated func showAction(rect: CGRect?, crosshair: Bool, label: String,
                                style: String, durationMs: Int = 700) {
        state.lock.lock(); state.hudUsed = true; state.lock.unlock()
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                self.presentAction(rect: rect, crosshair: crosshair, label: label,
                                   style: style, durationMs: durationMs)
            }
        }
    }

    nonisolated func showBanner(text: String, style: String, durationMs: Int = 1000) {
        state.lock.lock(); state.hudUsed = true; state.lock.unlock()
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                self.presentBanner(text: text, style: style, durationMs: durationMs)
            }
        }
    }
}
let hud = HudOverlay()

// MARK: - Commands

func doctorDict() -> [String: Any] {
    let di = mainDisplayInfo()
    return ["screen_recording_ok": CGPreflightScreenCaptureAccess(),
            "accessibility_ok": AXIsProcessTrusted(),
            "display_width": Int(di.widthPts), "display_height": Int(di.heightPts),
            "scale": di.scale]
}

func handleSnapshot(_ cmdId: String? = nil) {
    guard CGPreflightScreenCaptureAccess() else {
        sendError("screen_recording_denied", "Screen Recording permission not granted"); return
    }
    guard let cap = captureRef else {
        sendError("capture_not_ready", "capture stream not initialized"); return
    }
    cap.lock.lock()
    let filter = cap.filter, cfg = cap.config
    cap.lock.unlock()
    guard let filter = filter, let cfg = cfg else {
        sendError("capture_not_ready", "capture stream not initialized"); return
    }
    switch runAsync({ try await SCScreenshotManager.captureImage(
        contentFilter: filter, configuration: cfg) }) {
    case .failure(let e): sendError("snapshot_failed", "\(e)")
    case .success(let img):
        let w = cfg.width, h = cfg.height
        var buf = [UInt8](repeating: 0, count: w * h * 4)
        buf.withUnsafeMutableBufferPointer { bp in
            guard let base = bp.baseAddress else { return }
            if let ctx = CGContext(
                data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                    | CGBitmapInfo.byteOrder32Little.rawValue) {
                ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
            }
            emitFrame(base, w, h, w * 4, nowNs(), updateAxMap: true, cmdId: cmdId)
        }
    }
}

func handleAxSnapshot(_ cmdId: String? = nil) {
    let snap = axSnapshot()
    let di = mainDisplayInfo()
    let seq: Int = state.lock.withLock {
        state.seq += 1
        state.axMap = snap.map
        return state.seq
    }
    var payload: [String: Any] = [
        "type": "frame",
        "seq": seq,
        "pts_ns": nowNs(),
        "width": Int(di.widthPts),
        "height": Int(di.heightPts),
        "scale": di.scale,
        "app": snap.app,
        "bundle_id": snap.bundle,
        "modal_open": snap.modal,
        "redacted_count": snap.secureRects.count,
        "jpeg_b64": "",
        "ax": snap.elements,
        "ax_only": true,
    ]
    if let cid = cmdId, !cid.isEmpty {
        payload["cmd_id"] = cid
    }
    sendJSON(payload)
}

let keyCodes: [String: CGKeyCode] = [
    "return": 36, "tab": 48, "space": 49, "delete": 51, "backspace": 51, "escape": 53,
    "up": 126, "down": 125, "left": 123, "right": 124,
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9,
    "b": 11, "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19,
    "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28,
    "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "l": 37, "j": 38,
    "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47,
    "`": 50,
]

func screenPoint(_ nx: Double, _ ny: Double) -> CGPoint {
    let di = mainDisplayInfo()
    return CGPoint(x: di.origin.x + CGFloat(nx / 1000.0) * di.widthPts,
                   y: di.origin.y + CGFloat(ny / 1000.0) * di.heightPts)
}

func postClick(_ pt: CGPoint, clicks: Int) {
    guard pt.x.isFinite, pt.y.isFinite else { return }
    let count = max(clicks, 1)
    let now = nowNs()
    let needsSameSpotGuard: Bool = state.lock.withLock {
        guard let prev = state.lastClickPt, state.lastClickNs != 0, now >= state.lastClickNs else {
            return false
        }
        let manhattan = abs(pt.x - prev.x) + abs(pt.y - prev.y)
        return manhattan <= 12.0 && (now - state.lastClickNs) < 80_000_000
    }
    let src = CGEventSource(stateID: .hidSystemState)
    if let move = CGEvent(mouseEventSource: src, mouseType: .mouseMoved,
                          mouseCursorPosition: pt, mouseButton: .left) {
        move.post(tap: .cghidEventTap)
        usleep(1_000)
    }
    if needsSameSpotGuard {
        usleep(20_000)
    }
    for i in 1...count {
        if let down = CGEvent(mouseEventSource: src, mouseType: .leftMouseDown,
                              mouseCursorPosition: pt, mouseButton: .left) {
            down.setIntegerValueField(.mouseEventClickState, value: Int64(i))
            down.post(tap: .cghidEventTap)
        }
        usleep(6_000)
        if let up = CGEvent(mouseEventSource: src, mouseType: .leftMouseUp,
                            mouseCursorPosition: pt, mouseButton: .left) {
            up.setIntegerValueField(.mouseEventClickState, value: Int64(i))
            up.post(tap: .cghidEventTap)
        }
        if i < count {
            usleep(8_000)
        }
    }
    let doneNs = nowNs()
    state.lock.withLock {
        state.lastClickPt = pt
        state.lastClickNs = doneNs
    }
    usleep(4_000)
}

func postKey(_ key: String, flags: CGEventFlags) -> Bool {
    guard let code = keyCodes[key.lowercased()] else { return false }
    let src = CGEventSource(stateID: .hidSystemState)
    for down in [true, false] {
        if let ev = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: down) {
            ev.flags = flags; ev.post(tap: .cghidEventTap)
        }
        usleep(12_000)
    }
    usleep(15_000)
    return true
}

func postText(_ text: String) {
    let src = CGEventSource(stateID: .hidSystemState)
    for ch in text {
        let units = Array(String(ch).utf16)
        for down in [true, false] {
            if let ev = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: down) {
                ev.flags = []
                ev.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
                ev.post(tap: .cghidEventTap)
            }
            usleep(3_000)
        }
        usleep(4_000)
    }
}

func resolveClickRect(_ target: AXTarget) -> CGRect {
    let now = nowNs()
    if target.role != "AXMenuItem",
       target.rect.width >= 2, target.rect.height >= 2,
       now >= target.capturedNs, (now - target.capturedNs) < 150_000_000 {
        return target.rect
    }
    if let live = axFrame(target.el), live.width >= 2, live.height >= 2 {
        return live
    }
    if !target.title.isEmpty {
        let fresh = axSnapshot()
        for (_, cand) in fresh.map {
            if cand.role == target.role && cand.title == target.title,
               cand.rect.width >= 2, cand.rect.height >= 2 {
                return cand.rect
            }
        }
    }
    return target.rect
}

func matchingAllowedApp(_ text: String, allowApps: [String]) -> NSRunningApplication? {
    let wanted = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !wanted.isEmpty else { return nil }
    let allowSet = allowApps.map { $0.lowercased() }
    for app in NSWorkspace.shared.runningApplications {
        let name = app.localizedName ?? ""
        let bid = app.bundleIdentifier ?? ""
        let matchesTarget =
            name.caseInsensitiveCompare(wanted) == .orderedSame
            || bid.caseInsensitiveCompare(wanted) == .orderedSame
        guard matchesTarget else { continue }
        if allowSet.isEmpty
            || allowSet.contains(name.lowercased())
            || allowSet.contains(bid.lowercased()) {
            return app
        }
    }
    return nil
}

func executeAction(
    _ op: String,
    _ action: [String: Any],
    allowApps: [String] = [],
    preResolvedRect: CGRect? = nil
) -> String? {
    switch op {
    case "CLICK_AX", "DBLCLICK_AX":
        guard let id = action["id"] as? Int else { return "missing id" }
        let entry: AXTarget? = state.lock.withLock { state.axMap[id] }
        guard let target = entry else { return "unknown_ax_id:\(id)" }
        if target.role == "AXMenuItem" {
            _ = AXUIElementSetMessagingTimeout(target.el, 0.25)
            if AXUIElementPerformAction(target.el, kAXPressAction as CFString) == .success {
                usleep(25_000)
                return nil
            }
        }
        let liveRect = preResolvedRect ?? resolveClickRect(target)
        if target.role == "AXPopUpButton", liveRect.width < 2 || liveRect.height < 2 {
            _ = AXUIElementSetMessagingTimeout(target.el, 0.25)
            _ = AXUIElementPerformAction(target.el, kAXPressAction as CFString)
            usleep(35_000)
            return nil
        }
        postClick(CGPoint(x: liveRect.midX, y: liveRect.midY), clicks: op == "DBLCLICK_AX" ? 2 : 1)
        if target.role == "AXPopUpButton" {
            usleep(35_000)
        }
        return nil
    case "CLICK_XY":
        guard let x = action["x"] as? Int, let y = action["y"] as? Int else { return "missing x/y" }
        postClick(screenPoint(Double(x), Double(y)), clicks: 1)
        return nil
    case "TYPE":
        guard let text = action["text"] as? String else { return "missing text" }
        postText(text); return nil
    case "PRESS":
        guard let key = action["key"] as? String else { return "missing key" }
        return postKey(key, flags: []) ? nil : "unknown_key:\(key)"
    case "HOTKEY":
        guard let combo = action["key"] as? String else { return "missing key" }
        let parts = combo.lowercased().split(separator: "+").map(String.init)
        guard let last = parts.last, parts.count >= 2 else { return "invalid_hotkey" }
        var flags: CGEventFlags = []
        for m in parts.dropLast() {
            switch m {
            case "cmd": flags.insert(.maskCommand)
            case "ctrl": flags.insert(.maskControl)
            case "alt": flags.insert(.maskAlternate)
            case "shift": flags.insert(.maskShift)
            default: return "unknown_modifier:\(m)"
            }
        }
        return postKey(last, flags: flags) ? nil : "unknown_key:\(last)"
    case "SCROLL":
        guard let x = action["x"] as? Int, let y = action["y"] as? Int,
              let delta = action["delta"] as? Int else { return "missing scroll fields" }
        let src = CGEventSource(stateID: .hidSystemState)
        if let move = CGEvent(mouseEventSource: src, mouseType: .mouseMoved,
                              mouseCursorPosition: screenPoint(Double(x), Double(y)),
                              mouseButton: .left) { move.post(tap: .cghidEventTap) }
        if let ev = CGEvent(scrollWheelEvent2Source: src, units: .line, wheelCount: 1,
                            wheel1: Int32(delta), wheel2: 0, wheel3: 0) {
            ev.post(tap: .cghidEventTap)
        }
        return nil
    case "FOCUS":
        guard let text = action["text"] as? String else { return "missing text" }
        if let app = matchingAllowedApp(text, allowApps: allowApps) {
            let targetPid = app.processIdentifier
            app.activate(options: [])
            for _ in 0..<25 {
                if NSWorkspace.shared.frontmostApplication?.processIdentifier == targetPid {
                    break
                }
                usleep(10_000)
            }
            return nil
        }
        state.lock.lock(); let map = state.axMap; state.lock.unlock()
        for (_, target) in map {
            let title = axString(target.el, kAXTitleAttribute as String) ?? target.title
            if title.caseInsensitiveCompare(text) == .orderedSame
                || title.lowercased().contains(text.lowercased()) {
                AXUIElementSetAttributeValue(
                    target.el, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                return nil
            }
        }
        return "focus_target_not_found"
    case "WAIT":
        guard let ms = action["ms"] as? Int else { return "missing ms" }
        usleep(useconds_t(max(0, min(ms, 5000)) * 1000)); return nil
    case "ASK", "DONE":
        return nil
    default:
        return "unknown_op:\(op)"
    }
}

func focusedElementRect() -> (CGRect, Bool)? {
    let sys = AXUIElementCreateSystemWide()
    _ = AXUIElementSetMessagingTimeout(sys, 0.25)
    var ref: CFTypeRef?
    guard AXUIElementCopyAttributeValue(sys, kAXFocusedUIElementAttribute as CFString, &ref) == .success,
          let el = asAXElement(ref)
    else { return nil }
    let role = axString(el, kAXRoleAttribute as String)
    let subrole = axString(el, kAXSubroleAttribute as String)
    let isSecure = role == "AXSecureTextField" || subrole == "AXSecureTextField"
    guard let f = axFrame(el), f.width >= 8, f.height >= 8 else { return nil }
    let di = mainDisplayInfo()
    let displayRect = CGRect(
        x: di.origin.x, y: di.origin.y, width: di.widthPts, height: di.heightPts)
    guard displayRect.intersects(f) else { return nil }
    if f.width > di.widthPts * 0.85 && f.height > di.heightPts * 0.85 { return nil }
    return (f, isSecure)
}

@discardableResult
func showHudForAction(
    _ op: String,
    _ action: [String: Any],
    dryRun: Bool,
    customLabel: String?,
    customStyle: String? = nil,
    durationMs: Int? = nil
) -> CGRect? {
    let mode = dryRun ? "DRY-RUN" : "LIVE"
    let style = customStyle ?? (dryRun ? "dry_run" : "live")
    var rect: CGRect? = nil
    var resolvedClickRect: CGRect? = nil
    var crosshair = false
    var fallbackLabel = "\(mode) · \(op)"

    switch op {
    case "CLICK_AX", "DBLCLICK_AX":
        if let id = action["id"] as? Int {
            fallbackLabel = "\(mode) · \(op) #\(id)"
            state.lock.lock(); let entry = state.axMap[id]; state.lock.unlock()
            if let target = entry {
                let liveR = resolveClickRect(target)
                resolvedClickRect = liveR
                rect = liveR.insetBy(dx: -3, dy: -3)
                if !target.title.isEmpty {
                    let preview = target.title.count > 26
                        ? String(target.title.prefix(25)) + "…" : target.title
                    fallbackLabel = "\(mode) · CLICK \"\(preview)\""
                }
            }
        }
    case "CLICK_XY":
        if let x = action["x"] as? Int, let y = action["y"] as? Int {
            let pt = screenPoint(Double(x), Double(y))
            rect = CGRect(x: pt.x - 22, y: pt.y - 22, width: 44, height: 44)
            crosshair = true
            fallbackLabel = "\(mode) · CLICK_XY (\(x),\(y))"
        }
    case "SCROLL":
        if let x = action["x"] as? Int, let y = action["y"] as? Int {
            let pt = screenPoint(Double(x), Double(y))
            rect = CGRect(x: pt.x - 22, y: pt.y - 22, width: 44, height: 44)
            crosshair = true
            if let delta = action["delta"] as? Int {
                fallbackLabel = "\(mode) · SCROLL \(delta)"
            }
        }
    case "TYPE":
        let focused = focusedElementRect()
        if let (r, isSecure) = focused {
            rect = r.insetBy(dx: -3, dy: -3)
            if isSecure {
                fallbackLabel = "\(mode) · TYPE ••••"
            } else if let text = action["text"] as? String {
                let preview = text.count > 22 ? String(text.prefix(21)) + "…" : text
                fallbackLabel = "\(mode) · TYPE \"\(preview)\""
            }
        } else if let text = action["text"] as? String {
            let preview = text.count > 22 ? String(text.prefix(21)) + "…" : text
            fallbackLabel = "\(mode) · TYPE \"\(preview)\""
        }
    case "HOTKEY", "PRESS":
        if let key = action["key"] as? String {
            fallbackLabel = "\(mode) · \(op) \(key)"
        }
    case "FOCUS":
        if let text = action["text"] as? String {
            fallbackLabel = "\(mode) · FOCUS \(text)"
        }
    default:
        break
    }

    let label: String
    if let custom = customLabel,
       !custom.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        label = custom
    } else {
        label = fallbackLabel
    }
    let dur = durationMs ?? (dryRun ? 700 : 1100)
    hud.showAction(rect: rect, crosshair: crosshair, label: label, style: style, durationMs: dur)
    return resolvedClickRect
}

func handleExec(_ msg: [String: Any]) {
    let cmdId = msg["cmd_id"] as? String ?? ""
    let dryRun = (msg["dry_run"] as? Bool) ?? true
    let allowApps = msg["allow_apps"] as? [String] ?? []
    state.lock.lock(); let defaultHud = state.hudDefault; state.lock.unlock()
    let showHud = (msg["hud"] as? Bool) ?? defaultHud
    let hudLabel = msg["hud_label"] as? String
    let hudStyle = msg["hud_style"] as? String
    let hudDurationMs = msg["hud_duration_ms"] as? Int
    func ack(_ ok: Bool, _ detail: String) {
        sendJSON(["type": "ack", "cmd_id": cmdId, "dry_run": dryRun, "ok": ok,
                  "detail": detail, "ts_ns": nowNs()])
    }
    guard let action = msg["action"] as? [String: Any], let op = action["op"] as? String
    else { ack(false, "missing_action"); return }
    state.lock.lock(); let halted = state.halted; state.lock.unlock()
    if halted { ack(false, "halted"); return }
    if !dryRun && !allowApps.isEmpty {
        let app = NSWorkspace.shared.frontmostApplication
        let name = app?.localizedName ?? "", bid = app?.bundleIdentifier ?? ""
        let frontAllowed = allowApps.contains(name) || allowApps.contains(bid)
        let focusAllowedApp =
            op == "FOCUS"
            && (action["text"] as? String).flatMap {
                matchingAllowedApp($0, allowApps: allowApps)
            } != nil
        if !frontAllowed && !focusAllowedApp {
            if showHud {
                hud.showBanner(
                    text: "BLOCKED · \(name.isEmpty ? "APP" : name)",
                    style: "block", durationMs: 2400)
            }
            ack(false, "app_not_allowed:\(name)"); return
        }
    }
    if dryRun {
        // Dry-run invariant: NEVER post OS events. Log the synthetic event only.
        if showHud {
            showHudForAction(
                op, action, dryRun: true, customLabel: hudLabel,
                customStyle: hudStyle, durationMs: hudDurationMs)
        }
        logStderr("[dry-run] exec \(op) \(action)\n")
        ack(true, "dry_run"); return
    }
    let preResolved: CGRect? = showHud ? showHudForAction(
        op, action, dryRun: false, customLabel: hudLabel,
        customStyle: hudStyle, durationMs: hudDurationMs) : nil
    if let err = executeAction(op, action, allowApps: allowApps, preResolvedRect: preResolved) {
        ack(false, err)
    } else {
        ack(true, "ok")
    }
}

func handleHudBanner(_ msg: [String: Any]) {
    let text = (msg["text"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
    let style = msg["style"] as? String ?? "info"
    let durationMs = (msg["duration_ms"] as? Int)
        ?? (msg["duration_ms"] as? Double).map { Int($0) } ?? 1000
    if !text.isEmpty {
        hud.showBanner(text: text, style: style, durationMs: durationMs)
    }
    if let cmdId = msg["cmd_id"] as? String {
        sendJSON(["type": "ack", "cmd_id": cmdId, "dry_run": true, "ok": true,
                  "detail": "hud_banner", "ts_ns": nowNs()])
    }
}

func handleMessage(_ msg: [String: Any]) {
    switch msg["type"] as? String ?? "" {
    case "doctor":
        var d = doctorDict()
        d["type"] = "doctor"
        if let cid = msg["cmd_id"] { d["cmd_id"] = cid }
        d["dry_run"] = true; d["ts_ns"] = nowNs()
        sendJSON(d)
    case "snapshot": handleSnapshot(msg["cmd_id"] as? String)
    case "ax_snapshot": handleAxSnapshot(msg["cmd_id"] as? String)
    case "exec": handleExec(msg)
    case "hud_banner": handleHudBanner(msg)
    default: sendError("unknown_type", "\(msg["type"] ?? "")")
    }
}

// MARK: - Esc-Esc halt

func triggerHalt() {
    // Release every held modifier immediately.
    let src = CGEventSource(stateID: .hidSystemState)
    for code: CGKeyCode in [55, 54, 56, 60, 58, 61, 59, 62] {
        if let ev = CGEvent(keyboardEventSource: src, virtualKey: code, keyDown: false) {
            ev.post(tap: .cghidEventTap)
        }
    }
    state.lock.lock()
    let wasHalted = state.halted
    let hudActive = state.hudDefault || state.hudUsed
    state.halted = true; state.lastEscNs = 0
    state.lock.unlock()
    if !wasHalted { sendJSON(["type": "halt", "reason": "esc_esc", "ts_ns": nowNs()]) }
    if hudActive {
        hud.showBanner(text: "ESC-ESC HALTED <600ms", style: "halt", durationMs: 1500)
    }
}

func handleEscape() {
    let now = nowNs()
    state.lock.lock(); let prev = state.lastEscNs; state.lastEscNs = now; state.lock.unlock()
    if prev != 0 && now >= prev && now - prev <= 600_000_000 { triggerHalt() }
}

func startEscTap() {
    let mask = CGEventMask(1 << CGEventType.keyDown.rawValue)
    let callback: CGEventTapCallBack = { _, type, event, _ in
        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            let tap: CFMachPort? = state.lock.withLock { state.escTap }
            if let tap = tap { CGEvent.tapEnable(tap: tap, enable: true) }
            return Unmanaged.passUnretained(event)
        }
        if type == .keyDown,
           event.getIntegerValueField(.eventSourceUnixProcessID) != Int64(getpid()),
           event.getIntegerValueField(.keyboardEventKeycode) == 53 {
            handleEscape()
        }
        return Unmanaged.passUnretained(event)
    }
    guard let tap = CGEvent.tapCreate(
        tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly,
        eventsOfInterest: mask, callback: callback, userInfo: nil) else {
        logStderr("[bridge] esc-esc event tap unavailable (accessibility permission?)\n")
        return
    }
    state.lock.withLock { state.escTap = tap }
    guard let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0) else { return }
    Thread {
        CFRunLoopAddSource(CFRunLoopGetCurrent(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        CFRunLoopRun()
    }.start()
}

// MARK: - Socket server

func startServer(_ path: String) {
    unlink(path)
    let fd = socket(AF_UNIX, SOCK_STREAM, 0)
    guard fd >= 0 else { exit(3) }
    var addr = sockaddr_un()
    addr.sun_family = sa_family_t(AF_UNIX)
    let pathBytes = Array(path.utf8CString)
    withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
        ptr.withMemoryRebound(to: CChar.self, capacity: 104) { dst in
            for i in 0..<min(pathBytes.count, 104) { dst[i] = pathBytes[i] }
        }
    }
    let rc = withUnsafePointer(to: &addr) { p in
        p.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            bind(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
        }
    }
    guard rc == 0, listen(fd, 4) == 0 else { exit(4) }
    Thread {
        while true {
            let cfd = accept(fd, nil, nil)
            if cfd < 0 { continue }
            state.lock.withLock { state.clientFd = cfd }
            var buf = [UInt8](repeating: 0, count: 65536)
            var pending = Data()
            while true {
                let n = read(cfd, &buf, buf.count)
                if n < 0 && errno == EINTR { continue }
                if n <= 0 { break }
                pending.append(contentsOf: buf[0..<n])
                while let idx = pending.firstIndex(of: 0x0A) {
                    let lineData = pending.subdata(in: pending.startIndex..<idx)
                    pending.removeFirst(idx - pending.startIndex + 1)
                    if let obj = try? JSONSerialization.jsonObject(with: lineData)
                        as? [String: Any] { handleMessage(obj) }
                }
            }
            state.lock.withLock { if state.clientFd == cfd { state.clientFd = nil } }
            close(cfd)
        }
    }.start()
}

func printDoctorAndExit() {
    if let data = try? JSONSerialization.data(withJSONObject: doctorDict(),
                                              options: [.sortedKeys]),
       let s = String(data: data, encoding: .utf8) { print(s) }
    exit(0)
}

// MARK: - Main

signal(SIGPIPE, SIG_IGN)
let args = CommandLine.arguments
if args.contains("--doctor") { printDoctorAndExit() }
guard let socketIdx = args.firstIndex(of: "--socket"), socketIdx + 1 < args.count else {
    logStderr("usage: macos_bridge --doctor | --socket <path> [--hud]\n")
    exit(2)
}
let hudDefault = args.contains("--hud")
state.lock.withLock { state.hudDefault = hudDefault }

let app = NSApplication.shared
_ = app.setActivationPolicy(.accessory)
if hudDefault {
    MainActor.assumeIsolated {
        _ = hud.prepare()
    }
}
startServer(args[socketIdx + 1])
startEscTap()
if CGPreflightScreenCaptureAccess() {
    let cap = Capture(); captureRef = cap; cap.start()
    if hudDefault {
        MainActor.assumeIsolated {
            hud.markFilterSynced()
        }
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                hud.ensureOnScreen()
                captureRef?.refreshFilter()
            }
        }
    }
} else {
    logStderr("[bridge] screen recording permission not granted; capture disabled\n")
}
app.run()
