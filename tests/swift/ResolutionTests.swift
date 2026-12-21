import Foundation

@main
struct ResolutionTests {
    static func main() {
        let local = ResolutionLimits(multiple: 16, maxPixels: 2_000_000, flux31: false, openAIStill: false)
        let flux = ResolutionLimits(multiple: 1, maxPixels: 16_820_000, flux31: true, openAIStill: false)
        let gpt = ResolutionLimits(multiple: 16, maxPixels: 3_680_000, flux31: false, openAIStill: true)
        let others = [(16, 1_050_000), (16, 1_300_000), (16, 1_600_000), (32, 1_600_000),
                      (16, 4_000_000), (16, 3_680_000)].map {
            ResolutionLimits(multiple: $0.0, maxPixels: $0.1, flux31: false, openAIStill: false)
        }
        for limits in [local, flux, gpt] + others {
            for i in 1...1000 {
                let ratio = Double(i) / 100
                var previous = 0
                let options = limits.options(aspect: ratio)
                precondition(options.last?.id == limits.maxPixels)
                for option in options {
                    let w = option.width, h = option.height
                    let context = "\(limits) at \(ratio) produced \(option.label)"
                    precondition(w * h > previous && w * h <= limits.maxPixels, context)
                    precondition(min(w, h) >= 256 && max(w, h) <= (limits.flux31 ? 4096 : 2048), context)
                    precondition(w % limits.multiple == 0 && h % limits.multiple == 0, context)
                    precondition(limits.normalized(width: w, height: h) == (w, h), context)
                    if limits.flux31 {
                        precondition(w * h >= 250_000 && max(w, h) <= 8 * min(w, h), context)
                    }
                    if limits.openAIStill {
                        precondition(w * h >= 655_360 && max(w, h) <= 3 * min(w, h), context)
                    }
                    previous = w * h
                }
            }
        }
        let square = local.options(aspect: 1)
        precondition(square.map(\.width) == [256, 512, 768, 1024, 1232, 1408])
        precondition(square.allSatisfy { $0.width == $0.height })
        let wide = flux.options(aspect: 16.0 / 9).last!
        precondition(wide.width == 4096 && wide.height == 2304)
        let tall = flux.option(for: ResolutionTarget(pixels: wide.id, aspect: 9.0 / 16))
        precondition(tall.width == 2304 && tall.height == 4096)
        precondition(flux.options(aspect: 1).last?.width == 4096)
        precondition(gpt.options(aspect: 1).first?.width == 816)
        precondition(local.normalized(width: Int.max, height: 0) == (2048, 256))
        let wideAspect = 16.0 / 9
        let byWidth = flux.locked(side: 1920, isWidth: true, aspect: wideAspect)
        let byHeight = flux.locked(side: 1080, isWidth: false, aspect: wideAspect)
        for option in [byWidth, byHeight, flux.fitted(width: 1920, height: 1080)] {
            precondition((option.width, option.height) == (1920, 1080))
        }
        let huge = flux.locked(side: Int.max, isWidth: true, aspect: wideAspect)
        precondition((huge.width, huge.height) == (4096, 2304))
        let tiny = local.fitted(width: 120, height: 60)
        precondition((tiny.width, tiny.height) == (512, 256))
        let panorama = gpt.fitted(width: 8000, height: 1000)
        precondition(panorama.width <= 3 * panorama.height && panorama.width <= 2048)
        let fine = local.fitted(width: 1344, height: 832)
        precondition((fine.width, fine.height) == (1344, 832))
        let wideLabels = Set(AspectPreset.all.map(\.label))
        precondition(wideLabels.isSuperset(of: ["21:9", "4:5", "5:4", "4:1", "1:4", "8:1", "1:8"]))
        print("Resolution checks passed.")
    }
}
