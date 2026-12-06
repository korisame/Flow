import SwiftUI
import FlowCore

/// Interactive list of built-in CoreML models (plus optional local MLX profile)
/// with intuitive capability badges, 1-click download progress, activation, and cache cleanup.
struct ModelSelectorView: View {
    @Environment(\.colorScheme) private var scheme
    @Bindable var model: FlowUIModel

    private var lang: FlowAppLanguage { model.activeLanguage }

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
                    Text(L10n.f(.localModelCache, "\(model.totalModelCacheMB)", lang: lang))
                        .font(.system(size: 9.5))
                        .foregroundStyle(.secondary)
                    Spacer()
                }
                .padding(.top, 2)
            }
        }
    }

    @ViewBuilder
    private func row(for desc: FlowModelDescriptor) -> some View {
        let isActive = model.activeModelID == desc.id
        let isDownloaded = model.downloadedModels.contains(desc.id)
        let isDownloading = model.downloadingModelID == desc.id
        let isRecommended = model.recommendedModelID == desc.id

        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Circle()
                    .fill(isActive ? FlowTheme.ready : (scheme == .dark ? Color.white.opacity(0.22) : Color.black.opacity(0.22)))
                    .frame(width: 6.5, height: 6.5)

                VStack(alignment: .leading, spacing: 2.5) {
                    HStack(spacing: 5) {
                        Text(L10n.localizedModelName(for: desc, lang: lang))
                            .font(.system(size: 11.5, weight: isActive ? .semibold : .medium))
                            .lineLimit(1)

                        Text(L10n.localizedBadge(for: desc.id, lang: lang))
                            .font(.system(size: 8.5, weight: .semibold))
                            .padding(.horizontal, 5.5)
                            .padding(.vertical, 1.5)
                            .background(
                                Capsule().fill(
                                    isActive
                                        ? FlowTheme.ready.opacity(scheme == .dark ? 0.20 : 0.14)
                                        : FlowTheme.controlFill(for: scheme)
                                )
                            )
                            .foregroundStyle(isActive ? FlowTheme.ready : .secondary)

                        if isRecommended {
                            Text(L10n.s(.recommended, lang: lang))
                                .font(.system(size: 8.5, weight: .semibold))
                                .padding(.horizontal, 5.5)
                                .padding(.vertical, 1.5)
                                .background(Capsule().fill(FlowTheme.accent.opacity(scheme == .dark ? 0.20 : 0.14)))
                                .foregroundStyle(FlowTheme.accent)
                        }
                    }

                    Text(subtitle(for: desc, isDownloaded: isDownloaded))
                        .font(.system(size: 9.5))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .minimumScaleFactor(0.88)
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
                    Text("\(L10n.formatDownloadPhase(model.downloadPhase, lang: lang)) · \(Int((model.downloadProgress * 100).rounded()))%")
                        .font(.system(size: 9))
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
                .padding(.leading, 14)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .background {
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .fill(isActive ? FlowTheme.ready.opacity(scheme == .dark ? 0.11 : 0.09) : FlowTheme.cardFill(for: scheme))
                .overlay(
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .strokeBorder(
                            isActive ? FlowTheme.ready.opacity(0.40) : FlowTheme.cardStroke(for: scheme),
                            lineWidth: 0.75
                        )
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
                Text(L10n.s(.active, lang: lang))
                    .font(.system(size: 9.5, weight: .semibold))
            }
            .foregroundStyle(FlowTheme.ready)
        } else if isDownloaded {
            HStack(spacing: 4) {
                Button {
                    model.selectOrDownloadModel(desc.id)
                } label: {
                    Text(L10n.s(.useButton, lang: lang))
                        .font(.system(size: 9.5, weight: .semibold))
                        .padding(.horizontal, 8.5)
                        .padding(.vertical, 3.5)
                        .background(Capsule().fill(FlowTheme.controlFill(for: scheme)))
                        .overlay(Capsule().strokeBorder(FlowTheme.controlStroke(for: scheme), lineWidth: 0.75))
                }
                .buttonStyle(.plain)
                .disabled(interactionDisabled)

                Button {
                    model.deleteModelCache(desc.id)
                } label: {
                    Image(systemName: "trash")
                        .font(.system(size: 9.5))
                        .foregroundStyle(.secondary)
                        .padding(4)
                }
                .buttonStyle(.plain)
                .help(L10n.s(desc.isCustomProfile ? .removeCustomProfile : .deleteDownloadedModel, lang: lang))
                .disabled(interactionDisabled)
            }
        } else {
            Button {
                model.selectOrDownloadModel(desc.id)
            } label: {
                HStack(spacing: 3) {
                    Image(systemName: "arrow.down.circle")
                        .font(.system(size: 9.5))
                    Text(L10n.s(.downloadButton, lang: lang))
                        .font(.system(size: 9.5, weight: .semibold))
                }
                .padding(.horizontal, 8.5)
                .padding(.vertical, 3.5)
                .background(Capsule().fill(FlowTheme.accent.opacity(scheme == .dark ? 0.20 : 0.14)))
                .foregroundStyle(FlowTheme.accent)
            }
            .buttonStyle(.plain)
            .disabled(interactionDisabled)
        }
    }

    private func subtitle(for desc: FlowModelDescriptor, isDownloaded: Bool) -> String {
        var parts: [String] = [
            L10n.localizedLanguages(for: desc.id, lang: lang),
        ]
        if isDownloaded, let mb = model.modelSizesMB[desc.id] {
            if mb >= 1024 {
                parts.append(String(format: "%.1f GB", Double(mb) / 1024.0))
            } else {
                parts.append("\(mb) MB")
            }
        } else if desc.approxDownloadMB > 0 {
            if desc.approxDownloadMB >= 1000 {
                parts.append(String(format: "~%.1f GB", Double(desc.approxDownloadMB) / 1000.0))
            } else {
                parts.append("~\(desc.approxDownloadMB) MB")
            }
        }
        if desc.recommendedMinRAMGB >= 16 {
            parts.append("16 GB+ RAM")
        }
        return parts.joined(separator: " · ")
    }
}
