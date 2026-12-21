import Foundation

@main
struct HistorySelectionTests {
    static func main() {
        let order = (0..<6).map { URL(fileURLWithPath: "/tmp/\($0).png") }

        var s = HistorySelection()
        s.toggle(order[1])
        precondition(s.isActive && s.contains(order[1]))
        s.extend(to: order[3], in: order, from: order[5])
        precondition(s.urls == Set(order[1...3]), "The range starts at the last picked image, not the viewed one")
        s.extend(to: order[0], in: order, from: nil)
        precondition(s.urls == Set(order[0...3]), "Ranges work backwards and add up")
        s.toggle(order[2])
        precondition(s.count == 3 && !s.contains(order[2]))

        var viewed = HistorySelection()
        viewed.extend(to: order[4], in: order, from: order[2])
        precondition(viewed.urls == Set(order[2...4]), "Without a pick, the range starts at the viewed image")
        var alone = HistorySelection()
        alone.extend(to: order[4], in: order, from: URL(fileURLWithPath: "/tmp/hidden.png"))
        precondition(alone.urls == [order[4]])
        alone.extend(to: URL(fileURLWithPath: "/tmp/gone.png"), in: order, from: nil)
        precondition(alone.urls == [order[4]])

        s.selectAll(order)
        s.keep { $0 != order[0] && $0 != order[2] }
        precondition(s.urls == Set([order[1], order[3], order[4], order[5]]), "Hidden images leave the selection")
        s.extend(to: order[4], in: order, from: order[3])
        precondition(!s.contains(order[2]), "A range starts at the viewed image once its own start is hidden")
        s.end()
        precondition(!s.isActive && s.urls.isEmpty)

        typealias Action = QueuedMemoryAction
        for action in Action.allCases {
            precondition(action.decide(waited: false, fourBitHelps: true, earlierAnswer: nil) == .ask, "A click is always asked")
            precondition(action.decide(waited: true, fourBitHelps: true, earlierAnswer: .run) == .run, "An answer covers the rest")
        }
        precondition(Action.reduce.decide(waited: true, fourBitHelps: true, earlierAnswer: nil) == .useFourBit)
        precondition(Action.reduce.decide(waited: true, fourBitHelps: false, earlierAnswer: nil) == .skip)
        precondition(Action.run.decide(waited: true, fourBitHelps: true, earlierAnswer: nil) == .run)
        precondition(Action.ask.decide(waited: true, fourBitHelps: true, earlierAnswer: nil) == .ask)
        print("History selection and queued memory checks passed.")
    }
}
