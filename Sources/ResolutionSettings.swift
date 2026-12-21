import Foundation

extension AppModel {
    func resolutionLimits(for model: ModelInfo) -> ResolutionLimits {
        ResolutionLimits(multiple: max(1, model.size_multiple),
                         maxPixels: Int(((model.max_megapixels ?? 2) * 1_000_000).rounded()),
                         flux31: model.isFlux31,
                         openAIStill: model.cloud_provider == "openai" && effectiveOutputFormat(for: model) == "png")
    }

    func normalizedDimensions(for model: ModelInfo) -> (Int, Int) {
        resolutionLimits(for: model).normalized(width: width, height: height)
    }

    func setResolution(_ option: ResolutionOption) {
        resolutionTarget = option.target
        width = option.width
        height = option.height
    }

    func normalizeSize() {
        guard !restoringSettings else { return }
        guard let model = currentModel else { width = min(2048, max(256, width)); height = min(2048, max(256, height)); return }
        (width, height) = normalizedDimensions(for: model)
    }

    var sizeAspect: Double {
        if let size = matchedOriginal { return size.width / size.height }
        return resolutionTarget?.aspect ?? Double(max(width, 1)) / Double(max(height, 1))
    }

    var availableAspects: [AspectPreset] {
        if let ratios = currentModel?.google_aspects {
            return AspectPreset.all.filter { ratios.contains($0.label) }
        }
        let limit = currentModel.map { resolutionLimits(for: $0).openAIStill } == true ? 3.0 : 8.0
        return AspectPreset.all.filter { max($0.aspect, 1 / $0.aspect) <= limit }
    }

    /// Google maps even custom dimensions to its closest named shape.
    var selectedAspect: String? {
        let aspect = sizeAspect
        if currentModel?.cloud_provider == "google" {
            let actual = Double(max(1, width)) / Double(max(1, height))
            return availableAspects.min { abs(log($0.aspect / actual)) < abs(log($1.aspect / actual)) }?.label
        }
        return availableAspects.first { abs($0.aspect - aspect) < 0.00001 }?.label
    }

    func chooseShape(_ aspect: Double) {
        referenceSizing = .off
        applyShape(aspect)
    }

    private func applyShape(_ aspect: Double) {
        guard let model = currentModel else { return }
        let limits = resolutionLimits(for: model)
        let pixels = resolutionTarget?.pixels ?? limits.defaultPixels
        setResolution(limits.option(for: ResolutionTarget(pixels: pixels, aspect: aspect)))
    }

    func editDimension(_ value: Int, isWidth: Bool, locked: Bool) {
        referenceSizing = .off
        if locked, let model = currentModel {
            setResolution(resolutionLimits(for: model).locked(side: value, isWidth: isWidth, aspect: sizeAspect))
        } else {
            resolutionTarget = nil
            if isWidth { width = value } else { height = value }
        }
    }

    func swapDimensions() {
        referenceSizing = .off
        (width, height) = (height, width)
        if let target = resolutionTarget {
            resolutionTarget = ResolutionTarget(pixels: target.pixels, aspect: 1 / target.aspect)
        }
        normalizeSize()
    }

    func matchReferenceSize() {
        guard !restoringSettings else { return }
        if matchedOriginal != nil && (referenceSizing == .off || references.isEmpty) {
            resolutionTarget = nil
        }
        matchedOriginal = nil
        guard referenceSizing != .off, let model = currentModel, model.max_refs > 0,
              references.indices.contains(sizeReference),
              let size = Self.displaySize(of: references[sizeReference]) else { return }
        if referenceSizing == .original, model.cloud_provider != "google" {
            matchedOriginal = size
            // Leave the previous target intact so switching back to Shape restores its pixel budget.
            let fitted = resolutionLimits(for: model).fitted(width: size.width, height: size.height)
            width = fitted.width
            height = fitted.height
        } else {
            applyShape(size.width / size.height)
        }
    }

    // The active editor is saved in generation.session. Remember its size separately when leaving a model.
    func saveResolutionPreference() {
        guard let info = currentModel else { return }
        let (w, h) = normalizedDimensions(for: info)
        let preference = ResolutionPreference(width: w, height: h, target: resolutionTarget,
                                              googleSize: info.supportedGoogleSize(googleSize), referenceSizing: referenceSizing)
        if let data = try? JSONEncoder().encode(preference) {
            UserDefaults.standard.set(data, forKey: "resolution." + info.id)
        }
    }

    func restoreResolutionPreference() {
        guard let info = currentModel else { return }
        let data = UserDefaults.standard.data(forKey: "resolution." + info.id)
        let saved = data.flatMap { try? JSONDecoder().decode(ResolutionPreference.self, from: $0) }
        matchedOriginal = nil
        resolutionTarget = saved?.target
        googleSize = info.supportedGoogleSize(saved?.googleSize)
        if let saved {
            width = saved.width
            height = saved.height
        }
        let sizing = saved?.referenceSizing ?? referenceSizing
        let mode: ReferenceSizing = sizing == .original && info.cloud_provider == "google" ? .shape : sizing
        if referenceSizing == mode { matchReferenceSize() } else { referenceSizing = mode }
        normalizeSize()
    }
}
