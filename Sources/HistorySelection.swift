import Foundation

/// The images picked in History for an action on several at once. While it's active, a click picks instead of opening.
struct HistorySelection: Equatable {
    private(set) var isActive = false
    private(set) var urls: Set<URL> = []
    private var anchor: URL?  // where a ⇧-click range starts

    var count: Int { urls.count }
    func contains(_ url: URL) -> Bool { isActive && urls.contains(url) }

    mutating func start() { isActive = true }
    mutating func end() { self = HistorySelection() }

    mutating func toggle(_ url: URL) {
        isActive = true
        anchor = url
        if urls.remove(url) == nil { urls.insert(url) }
    }

    /// ⇧-click: everything from the last picked image (else the one being viewed) to this one, in the order shown.
    mutating func extend(to url: URL, in order: [URL], from viewed: URL?) {
        guard let end = order.firstIndex(of: url) else { return }
        let start = [anchor, viewed].compactMap { $0 }.lazy.compactMap { order.firstIndex(of: $0) }.first ?? end
        isActive = true
        anchor = order[start]
        urls.formUnion(order[min(start, end)...max(start, end)])
    }

    mutating func selectAll(_ order: [URL]) {
        isActive = true
        urls = Set(order)
    }

    /// Images that were removed, or that a filter now hides: an action must never touch one that isn't shown.
    mutating func keep(where isShown: (URL) -> Bool) {
        urls = urls.filter(isShown)
        if let anchor, !isShown(anchor) { self.anchor = nil }
    }
}
