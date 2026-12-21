import AppKit
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

struct ResultInspector: View {
    var item: HistoryItem
    @State private var json: [String: Any] = [:]
    private var all: String {
        guard let data = try? JSONSerialization.data(withJSONObject: json, options: [.prettyPrinted, .sortedKeys]) else { return "No saved settings." }
        return String(data: data, encoding: .utf8) ?? ""
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Image Settings").font(.headline)
            ScrollView { Text(all).font(.system(.caption, design: .monospaced)).textSelection(.enabled).frame(maxWidth: .infinity, alignment: .leading) }
            HStack {
                Button("Copy Prompt") { copy(json["prompt"] as? String ?? "") }
                Button("Copy All") { copy(all) }
            }
        }.padding(16).frame(width: 440, height: 400)
        .task(id: item) {
            let url = item.url
            let settings = await Task.detached(priority: .utility) { AppModel.settingsJSON(at: url) ?? [:] }.value
            guard !Task.isCancelled else { return }
            json = settings
        }
    }
    private func copy(_ text: String) { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(text, forType: .string) }
}

struct ExportView: View {
    @State var items: [HistoryItem]  // as picked when the sheet opened
    @Environment(\.dismiss) var dismiss
    @State private var format = UTType.png.identifier
    @State private var removeMetadata = true
    @State private var isExporting = false
    @State private var error: String?
    private var formats: [(String, String)] {
        var values = [("PNG", UTType.png.identifier), ("JPEG", UTType.jpeg.identifier), ("HEIC", UTType.heic.identifier)]
        if items.count > 1 { values.insert(("Original files", ImageExports.original), at: 0) }
        else if let badge = items.first?.url.formatBadge { values.insert(("\(badge) (original file)", ImageExports.original), at: 0) }
        let supported = CGImageDestinationCopyTypeIdentifiers() as! [String]
        if supported.contains(UTType.webP.identifier) { values.append(("WebP", UTType.webP.identifier)) }
        return values
    }
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(items.count > 1 ? "Export \(items.count) Images" : "Export Image").font(.headline)
            Picker("Format", selection: $format) { ForEach(formats, id: \.1) { Text($0.0).tag($0.1) } }
            if format != ImageExports.original { Toggle("Remove metadata", isOn: $removeMetadata) }
            if items.contains(where: \.url.isGIF) && format != ImageExports.original {
                Text(items.count > 1 ? "Only the first frame of a GIF is exported in this format." : "Only the first frame is exported in this format.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if let error { Text(error).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
            HStack {
                if isExporting { ProgressView().controlSize(.small) }
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Export…") { items.count > 1 ? exportAll() : exportOne() }.disabled(isExporting || items.isEmpty).keyboardShortcut(.defaultAction)
            }
        }.padding(20).frame(width: 350)
        .onAppear { if items.count > 1 || items.first?.url.formatBadge != nil { format = ImageExports.original } }
    }
    private func exportOne() {
        guard let item = items.first else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [format == ImageExports.original ? (UTType(filenameExtension: item.url.pathExtension) ?? .data) : (UTType(format) ?? .png)]
        panel.nameFieldStringValue = item.url.deletingPathExtension().lastPathComponent
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard url.standardizedFileURL != item.url.standardizedFileURL else { error = "Choose a new filename to preserve the original."; return }
        let input = item.url
        run { [format, removeMetadata] in
            ImageExports.write(input: input, output: url, format: format, removeMetadata: removeMetadata)
        }
    }
    private func exportAll() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = "Export"
        panel.message = "Choose a folder for the \(items.count) images. Files already there are kept."
        guard panel.runModal() == .OK, let folder = panel.url else { return }
        let inputs = items.map(\.url)
        run { [format, removeMetadata] in
            let failures = ImageExports.writeAll(inputs: inputs, folder: folder, format: format, removeMetadata: removeMetadata)
            guard let first = failures.first else { return nil }
            return "\(failures.count) of \(inputs.count) images could not be exported. \(first)"
        }
    }
    private func run(_ work: @escaping () -> String?) {
        isExporting = true
        error = nil
        Task {
            defer { isExporting = false }
            let failure = await Task.detached(priority: .userInitiated) { work() }.value
            if let failure { error = failure } else { dismiss() }
        }
    }
}

struct FullResultView: View {
    @EnvironmentObject var model: AppModel
    @StateObject private var zoom = ZoomState()
    @Environment(\.dismiss) var dismiss
    var body: some View {
        VStack(spacing: 0) {
            if let pending = model.selectedPendingItem {
                PendingResultView(item: pending)
            } else if let item = model.selected {
                ZoomableImage(url: item.url, revision: item, zoom: zoom)
                    .overlay(alignment: .bottomTrailing) { ZoomControls(zoom: zoom).padding() }
            }
            if let error = model.errorMessage { Text(error).font(.caption).foregroundStyle(.red).padding(.horizontal) }
            HStack {
                Button { model.selectHistory(offset: -1) } label: { Image(systemName: "chevron.left") }.keyboardShortcut(.leftArrow, modifiers: [])
                Button { model.selectHistory(offset: 1) } label: { Image(systemName: "chevron.right") }.keyboardShortcut(.rightArrow, modifiers: [])
                if let item = model.selected { Button("Move to Trash") { model.delete(item) }.keyboardShortcut(.delete, modifiers: .command) }
                Spacer()
                Button("Close") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Close Full View") { dismiss() }.keyboardShortcut(.space, modifiers: []).hidden().frame(width: 0)
            }.padding(10)
        }.frame(minWidth: 800, minHeight: 600)
    }
}
