import Foundation

/// What to do about a queued job that may run out of memory, when nobody may be there to answer a question.
enum QueuedMemoryAction: String, CaseIterable {
    case reduce  // use 4-bit if that fits, else skip the job
    case run
    case ask

    enum Decision: Equatable { case ask, run, useFourBit, skip }

    /// `waited`: the job didn't start straight from a click. An answer given for the same kind of job earlier in this
    /// queue applies again, so a sweep doesn't change precision halfway through.
    func decide(waited: Bool, fourBitHelps: Bool, earlierAnswer: Decision?) -> Decision {
        if let earlierAnswer { return earlierAnswer }
        guard waited else { return .ask }
        switch self {
        case .ask: return .ask
        case .run: return .run
        case .reduce: return fourBitHelps ? .useFourBit : .skip
        }
    }
}
