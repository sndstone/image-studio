import Foundation

enum ReferenceSizing: String, Codable { case off, shape, original }

struct ResolutionPreference: Codable {
    let width: Int
    let height: Int
    let target: ResolutionTarget?
    let googleSize: String?
    let referenceSizing: ReferenceSizing
}

struct ResolutionChoice: Encodable, Hashable {
    let width: Int
    let height: Int
    var google_size: String?
}

struct AspectPreset: Identifiable {
    let label: String
    let aspect: Double
    var id: String { label }

    init(_ x: Int, _ y: Int) {
        label = "\(x):\(y)"
        aspect = Double(x) / Double(y)
    }

    static let all = [
        AspectPreset(1, 1), AspectPreset(4, 3), AspectPreset(3, 4), AspectPreset(3, 2), AspectPreset(2, 3),
        AspectPreset(5, 4), AspectPreset(4, 5), AspectPreset(16, 9), AspectPreset(9, 16), AspectPreset(21, 9),
        AspectPreset(9, 21), AspectPreset(4, 1), AspectPreset(1, 4), AspectPreset(8, 1), AspectPreset(1, 8)
    ]
}

/// Remember the intended shape between selections so rounding to a model's grid doesn't accumulate.
struct ResolutionTarget: Codable, Equatable {
    let pixels: Int
    let aspect: Double
}

struct ResolutionOption: Identifiable {
    let target: ResolutionTarget
    let width: Int
    let height: Int
    var id: Int { target.pixels }

    var label: String {
        let mp = Double(width * height) / 1_000_000
        return String(format: "%.2f MP · %d × %d", mp, width, height)
    }
}

struct ResolutionLimits {
    let multiple: Int
    let maxPixels: Int
    let flux31: Bool
    let openAIStill: Bool

    private var minimum: Int { ((256 + multiple - 1) / multiple) * multiple }
    private var maximum: Int { flux31 ? 4096 : 2048 }
    private var minPixels: Int { openAIStill ? 655_360 : flux31 ? 250_000 : minimum * minimum }

    private var nearMaximum: Int { maxPixels * 95 / 100 }
    var defaultPixels: Int { 1024 * 1024 >= nearMaximum ? maxPixels : 1024 * 1024 }

    /// The same bounds apply to manual dimensions, presets and each model in a comparison.
    func normalized(width: Int, height: Int) -> (Int, Int) {
        let scale = min(1.0, Double(maximum) / Double(max(1, width, height)))
        var w = max(minimum, Int(Double(max(0, width)) * scale) / multiple * multiple)
        var h = max(minimum, Int(Double(max(0, height)) * scale) / multiple * multiple)
        if flux31 {
            w = max(w, (h + 7) / 8)
            h = max(h, (w + 7) / 8)
        } else if openAIStill {
            w = min(w, 3 * h)
            h = min(h, 3 * w)
        }
        if w * h < minPixels {
            let factor = sqrt(Double(minPixels) / Double(w * h))
            w = Int(ceil(Double(w) * factor / Double(multiple))) * multiple
            h = Int(ceil(Double(h) * factor / Double(multiple))) * multiple
        }
        if w * h > maxPixels {
            let ratio = sqrt(Double(maxPixels) / Double(w * h))
            w = max(minimum, Int(Double(w) * ratio) / multiple * multiple)
            h = max(minimum, Int(Double(h) * ratio) / multiple * multiple)
            while w * h > maxPixels && (w > minimum || h > minimum) {
                if w >= h && w > minimum { w -= multiple } else { h -= multiple }
            }
        }
        return (w, h)
    }

    /// Keep a typed side or an original image's area, subject to the same bounds as presets.
    func fitted(width: Double, height: Double) -> ResolutionOption {
        let aspect = min(openAIStill ? 3.0 : 8.0, max(openAIStill ? 1.0 / 3 : 1.0 / 8, width / height))
        let pixels = Int(min(Double(maxPixels), max(Double(minPixels), width * height)).rounded())
        return option(for: ResolutionTarget(pixels: pixels, aspect: aspect))
    }

    func locked(side: Int, isWidth: Bool, aspect: Double) -> ResolutionOption {
        let value = Double(max(1, side))
        return isWidth ? fitted(width: value, height: value / aspect) : fitted(width: value * aspect, height: value)
    }

    /// Fit a pixel budget to the requested shape before rounding. For panoramas the side limit
    /// can be reached well before the megapixel limit.
    func option(for target: ResolutionTarget) -> ResolutionOption {
        let ratio = min(openAIStill ? 3 : 8, max(target.aspect, 1 / target.aspect))
        let area = min(maxPixels, max(minPixels, target.pixels))
        let short = min(Double(maximum) / ratio, max(Double(minimum), sqrt(Double(area) / ratio)))
        let long = short * ratio
        func snap(_ value: Double, _ rounding: FloatingPointRoundingRule) -> Int {
            Int((value / Double(multiple)).rounded(rounding)) * multiple
        }
        var a = snap(long, .toNearestOrAwayFromZero)
        var b = snap(short, .toNearestOrAwayFromZero)
        if a * b > maxPixels {
            // Keep the short side rounded when only the long side needs to shrink.
            a = snap(long, .down)
            if a * b > maxPixels {
                b = snap(short, .down)
            }
        } else if a * b < minPixels {
            a = snap(long, .up)
            b = snap(short, .up)
        }
        let (w, h) = target.aspect >= 1 ? normalized(width: a, height: b) : normalized(width: b, height: a)
        return ResolutionOption(target: target, width: w, height: h)
    }

    func options(aspect: Double) -> [ResolutionOption] {
        let steps = [512 * 512, 768 * 768, 1024 * 1024, 1_500_000, 2_000_000, 3_000_000,
                     4_000_000, 6_000_000, 8_000_000, 12_000_000]
        // Avoid near-duplicates when a standard step is already at a model's limit.
        let budgets = [minPixels] + steps.filter { $0 > minPixels * 105 / 100 && $0 < nearMaximum } + [maxPixels]
        var result: [ResolutionOption] = []
        for pixels in budgets {
            let next = option(for: ResolutionTarget(pixels: pixels, aspect: aspect))
            if let last = result.last, last.width == next.width, last.height == next.height {
                if pixels == maxPixels { result[result.count - 1] = next }
            } else {
                result.append(next)
            }
        }
        return result
    }
}
