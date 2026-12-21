import SwiftUI

struct SizeView: View {
    @EnvironmentObject var model: AppModel
    @AppStorage("lockSizeAspect") private var locked = false
    @State private var showResolutions = false

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            if let info = model.currentModel {
                let format = model.effectiveOutputFormat(for: info)
                if format == "svg" {
                    LabeledContent("Resolution", value: "Vector · Auto")
                } else if format == "gif", model.gifAutoSize {
                    LabeledContent("Resolution", value: "Auto")
                    Text("Turn off “Let OpenAI choose the frame size” in Generation to set a size.")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                } else {
                    shapeControls
                    resolutionPicker(info)
                    if info.max_refs > 0 { matchControls(info) }
                    if format == "gif" {
                        Text("All frames share a pixel budget. OpenAI may reject large sizes with many frames.")
                            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
        .onChange(of: model.modelID) { showResolutions = false }
        .onChange(of: model.outputFormat) {
            if let info = model.currentModel, model.effectiveOutputFormat(for: info) == "png" {
                model.normalizeSize()
            }
        }
    }

    @ViewBuilder private var shapeControls: some View {
        let selected = model.selectedAspect
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 5), count: 5), spacing: 5) {
            ForEach(model.availableAspects) { preset in
                Button { model.chooseShape(preset.aspect) } label: {
                    Text(preset.label).frame(maxWidth: .infinity)
                }
                .buttonStyle(StudioButtonStyle(emphasized: selected == preset.label))
                .accessibilityAddTraits(selected == preset.label ? .isSelected : [])
            }
        }
        HStack(spacing: 7) {
            DimensionField(isWidth: true, locked: locked)
            Text("×").foregroundStyle(.secondary)
            DimensionField(isWidth: false, locked: locked)
            Text("px").foregroundStyle(.secondary)
            Spacer(minLength: 0)
            Button { locked.toggle() } label: {
                Image(systemName: locked ? "lock.fill" : "lock.open").frame(width: 16)
            }
            .foregroundStyle(locked ? Color.accentColor : Color.primary)
            .help(locked ? "Unlock aspect ratio" : "Lock aspect ratio while editing dimensions")
            .accessibilityLabel("Lock aspect ratio")
            .accessibilityValue(locked ? "On" : "Off")
            Button { model.swapDimensions() } label: {
                Image(systemName: "arrow.left.arrow.right").frame(width: 16)
            }
            .accessibilityLabel("Swap width and height")
            .help("Swap width and height")
        }
        .controlSize(.regular)
    }

    @ViewBuilder private func resolutionPicker(_ info: ModelInfo) -> some View {
        if info.cloud_provider == "google", info.google_sizes?.isEmpty != false {
            LabeledContent("Resolution", value: "Auto")
                .help("Width and height set the shape. Google chooses the resolution.")
        } else {
            let options = model.resolutionLimits(for: info).options(aspect: model.sizeAspect)
            let current = options.first { $0.width == model.width && $0.height == model.height }
            let tier = info.supportedGoogleSize(model.googleSize)
            let auto = max(model.width, model.height) > 1400 ? "Auto (2K)" : "Auto (1K)"
            let google = info.cloud_provider == "google"
            let title = google ? (tier ?? auto) : current.map { ($0.id == options.last?.id ? "Max · " : "") + $0.label } ?? "Custom"
            LabeledContent("Resolution") {
                Button { showResolutions.toggle() } label: {
                    HStack(spacing: 4) {
                        Text(title).lineLimit(1).monospacedDigit()
                        Spacer(minLength: 0)
                        Image(systemName: "chevron.up.chevron.down").font(.caption2)
                    }
                }
                .controlSize(.small)
                .help(google ? "Choose an output tier. The highlighted ratio is the closest supported shape." :
                               "Compare dimensions and estimates, or enter a custom width and height above.")
                .popover(isPresented: $showResolutions, arrowEdge: .trailing) {
                    ResolutionMenu(info: info, options: options, auto: auto)
                        .environmentObject(model)
                }
            }
        }
    }

    @ViewBuilder private func matchControls(_ info: ModelInfo) -> some View {
        HStack(spacing: 6) {
            Text("Match")
            if model.references.count >= 2 {
                Picker("Reference image", selection: Binding(get: { model.sizeReference },
                       set: { model.sizeReferenceIsAuto = false; model.sizeReference = $0 })) {
                    ForEach(model.references.indices, id: \.self) { Text("\($0 + 1)").tag($0) }
                }
                .labelsHidden().frame(width: 52)
                .disabled(model.referenceSizing == .off)
                .help("Choose the reference image to match.")
            }
            Picker("Match reference", selection: $model.referenceSizing) {
                Text("Off").tag(ReferenceSizing.off)
                Text("Shape").tag(ReferenceSizing.shape)
                if info.cloud_provider != "google" {
                    Text("Original").tag(ReferenceSizing.original)
                }
            }
            .pickerStyle(.segmented).labelsHidden()
            .help(info.cloud_provider == "google" ? "Match the reference's closest supported shape." :
                  "Shape keeps your resolution target. Original matches the reference's pixels within this model's limits.")
        }
        .controlSize(.small)
        if let source = model.matchedOriginal, Int(source.width) != model.width || Int(source.height) != model.height {
            Text("Original \(Int(source.width), format: .number.grouping(.never)) × \(Int(source.height), format: .number.grouping(.never)) adjusted to fit this model.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Keep the typed digits visible until commit even when the paired field hits a size limit.
private struct DimensionField: View {
    @EnvironmentObject var model: AppModel
    let isWidth: Bool
    let locked: Bool
    @FocusState private var focused: Bool
    @State private var draft: Int?
    @State private var projected: Int?

    var body: some View {
        TextField(isWidth ? "Width" : "Height", value: Binding(
            get: {
                let current = isWidth ? model.width : model.height
                return focused && current == projected ? (draft ?? current) : current
            },
            set: { value in
                draft = value
                model.editDimension(value, isWidth: isWidth, locked: locked)
                projected = isWidth ? model.width : model.height
            }), format: .number.grouping(.never))
            .textFieldStyle(.roundedBorder).monospacedDigit().frame(width: 64)
            .focused($focused)
            .onSubmit { focused = false }
            .onChange(of: focused) { _, active in if !active { commit() } }
            .onChange(of: model.modelID) { draft = nil }
    }

    private func commit() {
        draft = nil
        model.normalizeSize()
    }
}

struct ResolutionMenu: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.dismiss) private var dismiss
    let info: ModelInfo
    let options: [ResolutionOption]
    let auto: String
    @State private var estimates: [Estimate] = []
    @State private var loading = true
    @State private var hovered: Int?

    private var google: Bool { info.cloud_provider == "google" }

    private var choices: [ResolutionChoice] {
        if google {
            let (w, h) = model.normalizedDimensions(for: info)
            return [ResolutionChoice(width: w, height: h)] + (info.google_sizes ?? []).map {
                ResolutionChoice(width: w, height: h, google_size: $0)
            }
        }
        return options.map { ResolutionChoice(width: $0.width, height: $0.height) }
    }

    var body: some View {
        let rows = choices
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Resolution").fontWeight(.semibold)
                Spacer()
                Text(info.isCloud ? "Cost per image" : "Time per image · Peak memory")
                    .font(.caption).foregroundStyle(.secondary)
            }.padding(.horizontal, 8).padding(.vertical, 4)
            Divider()
            ForEach(rows.indices, id: \.self) { index in
                let choice = rows[index]
                let selected = google ? choice.google_size == info.supportedGoogleSize(model.googleSize)
                    : choice.width == model.width && choice.height == model.height
                Button {
                    if google {
                        model.googleSize = choice.google_size
                    } else {
                        if model.referenceSizing == .original { model.referenceSizing = .shape }
                        model.setResolution(options[index])
                    }
                    dismiss()
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "checkmark").font(.caption.bold()).foregroundStyle(Color.accentColor)
                            .opacity(selected ? 1 : 0)
                        Text(google ? (choice.google_size ?? auto) : options[index].label)
                        if !google && index == rows.count - 1 {
                            Text("Max").font(.caption.bold()).foregroundStyle(Color.accentColor)
                        }
                        Spacer()
                        Text(estimateText(index)).font(.caption).foregroundStyle(.secondary)
                    }
                    .monospacedDigit().padding(.horizontal, 8).frame(height: 29)
                    .background(RoundedRectangle(cornerRadius: 6).fill(Color.accentColor.opacity(
                        hovered == index ? 0.16 : selected ? 0.09 : 0)))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
                .onHover { inside in hovered = inside ? index : (hovered == index ? nil : hovered) }
            }
            Divider()
            Text(footer).font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true).padding(.horizontal, 8).padding(.vertical, 4)
        }
        .padding(8).frame(width: google ? 290 : 370)
        .task(id: model.estimateKey) {
            estimates = []
            loading = true
            var request = model.makeRequest(for: info)
            request.count = 1
            let values = try? await model.backend.resolutionEstimates(request, choices: rows)
            guard !Task.isCancelled else { return }
            estimates = values ?? []
            loading = false
        }
    }

    private var footer: String {
        if !loading && estimates.isEmpty { return "Estimates unavailable. You can still select a resolution." }
        if google { return "List prices are estimates. Width and height set the shape." }
        if info.isCloud { return "Estimated from similar images in your library. A dash means no matching cost yet." }
        return "Approximate times exclude model loading. A dash means no timing yet. Memory uses measured peaks or model defaults."
    }

    private func estimateText(_ index: Int) -> String {
        guard estimates.indices.contains(index) else { return loading ? "…" : "—" }
        let estimate = estimates[index]
        if info.isCloud { return estimate.cost_usd.map { "≈ " + formatUSD($0) } ?? "—" }
        let time = estimate.seconds.map { "≈ " + formatDuration($0) } ?? "—"
        return time + (estimate.peak_gb.map { String(format: " · %.1f GB", $0) } ?? "")
    }
}
