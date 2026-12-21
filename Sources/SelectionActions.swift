import AppKit

/// Actions on one image or on everything picked in History.
extension AppModel {
    /// Everything the current filter shows, including older images that aren't loaded into the strip yet.
    var shownHistory: [HistoryItem] {
        let filtering = favoritesOnly || !historySearch.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        guard !filtering else { return filteredHistory }
        let indexed = Set(historyIndex.map(\.url))
        return history.filter { !indexed.contains($0.url) } + historyIndex
    }

    var selectedItems: [HistoryItem] { shownHistory.filter { selection.contains($0.url) } }

    func startSelecting() {
        NSApp.keyWindow?.makeFirstResponder(nil)  // so ⌘A and ⌘C mean the images, not the prompt
        selection.start()
    }

    func selectAllShown() { selection.selectAll(shownHistory.map(\.url)) }

    func extendSelection(to item: HistoryItem) {
        selection.extend(to: item.url, in: shownHistory.map(\.url), from: selected?.url)
    }

    func compareSelected() {
        let items = selectedItems
        guard items.count >= 2 else { return }
        compareItems = items
        activeCompareGroup = nil
        selection.end()
    }

    /// One image goes on the clipboard as a file and as pixels, for apps that take either; several go as files.
    func copyImages(_ items: [HistoryItem]) {
        let urls = items.map(\.url).filter { FileManager.default.fileExists(atPath: $0.path) }
        guard let first = urls.first else { return }
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        guard urls.count == 1 else { pasteboard.writeObjects(urls.map { $0 as NSURL }); return }
        let entry = NSPasteboardItem()
        entry.setString(first.absoluteString, forType: .fileURL)
        if let pixels = NSImage(contentsOf: first)?.tiffRepresentation { entry.setData(pixels, forType: .tiff) }
        pasteboard.writeObjects([entry])
    }

    func toggleFavorites(_ items: [HistoryItem]) {
        let paths = Set(items.map(\.url.path))
        if paths.isSubset(of: favorites) { favorites.subtract(paths) } else { favorites.formUnion(paths) }
        saveFavorites()
    }

    // MARK: Trash

    /// Images used as a reference or by a queued, running or failed job stay.
    func splitByUse(_ items: [HistoryItem]) -> (free: [HistoryItem], inUse: [HistoryItem]) {
        let used = Set(pathsInUse)
        return (items.filter { !used.contains($0.url.path) }, items.filter { used.contains($0.url.path) })
    }

    func delete(_ item: HistoryItem) {
        guard !pathsInUse.contains(item.url.path) else { errorMessage = "This image is used by reference images or a queued/running job. Remove that input first."; return }
        finishTrashing(Self.trashFiles([item.url]))
    }

    func requestTrashSelected() {
        let (free, inUse) = splitByUse(selectedItems)
        if !free.isEmpty { confirmTrashSelection = true }
        else if !inUse.isEmpty { errorMessage = "The selected images are used by reference images or a job. Remove those inputs first." }
    }

    func trashSelected() {
        guard !isClearingHistory else { return }
        let (free, inUse) = splitByUse(selectedItems)
        selection.end()
        let urls = free.map(\.url)
        Task {
            let result = await Task.detached(priority: .userInitiated) { Self.trashFiles(urls) }.value
            finishTrashing(result)
            if !inUse.isEmpty {
                let kept = "\(inUse.count) image\(inUse.count == 1 ? " is" : "s are") used by reference images or a job, so \(inUse.count == 1 ? "it was" : "they were") kept."
                errorMessage = result.failures.isEmpty ? kept : (errorMessage ?? "") + "\n" + kept
            }
        }
    }

    /// Each image with its settings file. An image that couldn't be moved keeps its settings.
    nonisolated static func trashFiles(_ urls: [URL]) -> (removed: [URL], failures: [String]) {
        let fm = FileManager.default
        var removed: [URL] = [], failures: [String] = []
        for url in urls {
            do { try fm.trashItem(at: url, resultingItemURL: nil) }
            catch { failures.append("Could not trash \(url.lastPathComponent): " + error.localizedDescription); continue }
            removed.append(url)
            let sidecar = url.deletingPathExtension().appendingPathExtension("json")
            guard fm.fileExists(atPath: sidecar.path) else { continue }
            do { try fm.trashItem(at: sidecar, resultingItemURL: nil) }
            catch { failures.append("\(url.lastPathComponent) was trashed, but its settings could not be removed: " + error.localizedDescription) }
        }
        return (removed, failures)
    }

    private func finishTrashing(_ result: (removed: [URL], failures: [String])) {
        if !result.failures.isEmpty {
            let more = result.failures.count - 3
            errorMessage = result.failures.prefix(3).joined(separator: "\n") + (more > 0 ? "\nand \(more) more" : "")
        }
        guard !result.removed.isEmpty else { return }
        let removed = Set(result.removed)
        let next = neighbour(of: selected, without: removed)
        historyRevision += 1
        for url in removed {
            invalidateMetadata(at: url, removed: true)
            historyDescriptions[url.path] = nil
        }
        ImageThumbnails.purge()
        history.removeAll { removed.contains($0.url) }
        historyIndex.removeAll { removed.contains($0.url) }
        compareItems.removeAll { removed.contains($0.url) }
        selection.keep { !removed.contains($0) }
        if let selected, removed.contains(selected.url) { self.selected = next }
        forgetRemovedImages()
    }

    /// The image to show once the viewed one is gone: the next in line, so a series can be weeded out in order.
    private func neighbour(of item: HistoryItem?, without removed: Set<URL>) -> HistoryItem? {
        let items = filteredHistory
        guard let item, let index = items.firstIndex(where: { $0.url == item.url }) else {
            return history.first { !removed.contains($0.url) }
        }
        return items[index...].first { !removed.contains($0.url) } ?? items[..<index].last { !removed.contains($0.url) }
    }
}
