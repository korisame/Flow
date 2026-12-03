import SwiftUI
import FlowCore

/// Interactive list of built-in CoreML models (plus optional local MLX profile)
/// with 1-click download progress, activation, and cache cleanup.
struct ModelSelectorView: View {
    @Bindable var model: FlowUIModel

    private var interactionDisabled: Bool {
        model.isSwitchingEngine || model.downloadingModelID != nil || model.state.isLive || model.state.isBusy
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            ForEach(model.models) { desc in
                row(for: desc)
            }

            if let err = model.downloadError, !err.isEmpty {
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .font(.system(size: 10))
                        .foregroundStyle(FlowTheme.warn)
                    Text(err)
                        .font(.system(size: 9.5))
                        .foregroundStyle(FlowTheme.warn)
                        .lineLimit(2)
                }
                .padding(.top, 2)
            }

            if model.totalModelCacheMB > 0 {
                HStack {
                    Text(L10n.t("Local model cache: \(model.totalModelCacheMB) MB",
                                it: "Cache modelli locale: \(model.totalModelCacheMB) MB"))
                        .font(.system(size: 9.5))
                        .foregroundStyle(.tertiary)
                    Spacer()
                }
                .padding(.top, 1)
            }
        }
    }

    @ViewBuilder
    private func row(for desc: FlowModelDescriptor) -> some View {
        let isActive = model.activeModelID == desc.id
        let isDownloaded = model.downloadedModels.contains(desc.id)
        let isDownloading = model.downloadingModelID == desc.id
        let isRecommended = model.recommendedModelID == desc.id

        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Circle()
                    .fill(isActive ? FlowTheme.ready : Color.primary.opacity(0.18))
                    .frame(width: 6, height: 6)

                VStack(alignment: .leading, spacing: 1) {
                    HStack(spacing: 5) {
                        Text(desc.name)
                            .font(.system(size: 11, weight: isActive ? .semibold : .medium))
                            .lineLimit(1)

                        if isRecommended {
                            Text(L10n.t("Recommended", it: "Consigliato"))
                                .font(.system(size: 8.5, weight: .semibold))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(Capsule().fill(FlowTheme.accent.opacity(0.18)))
                                .foregroundStyle(FlowTheme.accent)
                        }
                    }

                    Text(subtitle(for: desc, isDownloaded: isDownloaded))
                        .font(.system(size: 9.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 4)

                actionControl(
                    for: desc,
                    isActive: isActive,
                    isDownloaded: isDownloaded,
                    isDownloading: isDownloading
                )
            }

            if isDownloading {
                VStack(alignment: .leading, spacing: 2) {
                    ProgressView(value: min(max(model.downloadProgress, 0.02), 1.0))
                        .progressViewStyle(.linear)
                        .tint(FlowTheme.accent)
                    Text("\(L10n.formatDownloadPhase(model.downloadPhase)) · \(Int((model.downloadProgress * 100).rounded()))%")
                        .font(.system(size: 9))
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
                .padding(.leading, 12)
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background {
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(isActive ? FlowTheme.ready.opacity(0.10) : Color.primary.opacity(0.04))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .strokeBorder(isActive ? FlowTheme.ready.opacity(0.35) : .clear, lineWidth: 1)
                )
        }
    }

    @ViewBuilder
    private func actionControl(
        for desc: FlowModelDescriptor,
        isActive: Bool,
        isDownloaded: Bool,
        isDownloading: Bool
    ) -> some View {
        if isDownloading {
            ProgressView()
                .controlSize(.small)
        } else if isActive {
            HStack(spacing: 3) {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 10))
                Text(L10n.t("Active", it: "Attivo"))
                    .font(.system(size: 9.5, weight: .semibold))
            }
            .foregroundStyle(FlowTheme.ready)
        } else if isDownloaded {
            HStack(spacing: 4) {
                Button {
                    model.selectOrDownloadModel(desc.id)
                } label: {
                    Text(L10n.t("Use", it: "Usa"))
                        .font(.system(size: 9.5, weight: .semibold))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(Color.primary.opacity(0.09)))
                }
                .buttonStyle(.plain)
                .disabled(interactionDisabled)

                if !desc.isCustomProfile {
                    Button {
                        model.deleteModelCache(desc.id)
                    } label: {
                        Image(systemName: "trash")
                            .font(.system(size: 9.5))
                            .foregroundStyle(.tertiary)
                            .padding(4)
                    }
                    .buttonStyle(.plain)
                    .help(L10n.t("Delete downloaded model", it: "Elimina modello scaricato"))
                    .disabled(interactionDisabled)
                }
            }
        } else {
            Button {
                model.selectOrDownloadModel(desc.id)
            } label: {
                HStack(spacing: 3) {
                    Image(systemName: "arrow.down.circle")
                        .font(.system(size: 9.5))
                    Text(L10n.t("Download", it: "Scarica"))
                        .font(.system(size: 9.5, weight: .semibold))
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(Capsule().fill(FlowTheme.accent.opacity(0.18)))
                .foregroundStyle(FlowTheme.accent)
            }
            .buttonStyle(.plain)
            .disabled(interactionDisabled)
        }
    }

    private func subtitle(for desc: FlowModelDescriptor, isDownloaded: Bool) -> String {
        var parts: [String] = [
            L10n.localizedLanguages(for: desc.id, fallback: desc.languages),
        ]
        if isDownloaded, let mb = model.modelSizesMB[desc.id] {
            parts.append("\(mb) MB")
        } else if desc.approxDownloadMB > 0 {
            parts.append("~\(desc.approxDownloadMB) MB")
        }
        if desc.recommendedMinRAMGB >= 16 {
            parts.append("16 GB+ RAM")
        }
        return parts.joined(separator: " · ")
    }
}
