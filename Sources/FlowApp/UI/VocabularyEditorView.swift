import AppKit
import FlowCore
import SwiftUI

/// Hosts the native SwiftUI Vocabulary Editor window (Dictionary, Aliases, Snippets, Suggestions).
@MainActor
final class VocabularyWindowController: NSObject, NSWindowDelegate {
    private var window: NSWindow?

    func show(model: FlowUIModel, tab: VocabularyTab) {
        model.selectedVocabularyTab = tab
        model.reloadVocabulary()
        if tab == .suggestions && model.suggestionResults.isEmpty && !model.isScanningSuggestions {
            model.scanSuggestions()
        }

        if let window {
            window.title = L10n.s(.vocabularyWindowTitle, lang: model.activeLanguage)
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        let hosting = NSHostingController(
            rootView: VocabularyEditorView(model: model) { [weak self] in
                self?.window?.close()
            }
        )
        let win = NSWindow(contentViewController: hosting)
        win.title = L10n.s(.vocabularyWindowTitle, lang: model.activeLanguage)
        win.titlebarAppearsTransparent = true
        win.styleMask = [.titled, .closable, .resizable, .miniaturizable, .fullSizeContentView]
        win.isMovableByWindowBackground = true
        win.setContentSize(NSSize(width: 560, height: 470))
        win.minSize = NSSize(width: 500, height: 400)
        win.center()
        win.isReleasedWhenClosed = false
        win.delegate = self
        self.window = win

        win.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func updateWindowTitle(language: FlowAppLanguage) {
        window?.title = L10n.s(.vocabularyWindowTitle, lang: language)
    }

    func windowWillClose(_ notification: Notification) {
        window = nil
    }
}

struct VocabularyEditorView: View {
    @Environment(\.colorScheme) private var scheme
    @Bindable var model: FlowUIModel
    var onClose: () -> Void

    @State private var newTerm = ""
    @State private var filterText = ""
    @State private var editingTerm: String?
    @State private var editingTermValue = ""

    @State private var newAliasSpoken = ""
    @State private var newAliasTarget = ""
    @State private var editingAliasKey: String?
    @State private var editingAliasSpoken = ""
    @State private var editingAliasTarget = ""

    @State private var newSnippetPhrase = ""
    @State private var newSnippetReplacement = ""
    @State private var editingSnippetPhrase: String?
    @State private var editingSnippetNewPhrase = ""
    @State private var editingSnippetNewReplacement = ""

    @State private var showSavedBadge = false
    @State private var savedBadgeTask: Task<Void, Never>?

    private var lang: FlowAppLanguage { model.activeLanguage }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            headerBar

            FlowSegmentedTabs(tabs: VocabularyTab.allCases, selection: $model.selectedVocabularyTab) { tab in
                tab.title(in: lang)
            }
            .onChange(of: model.selectedVocabularyTab) { _, nextTab in
                filterText = ""
                cancelInlineEdits()
                if nextTab == .suggestions && model.suggestionResults.isEmpty && !model.isScanningSuggestions {
                    model.scanSuggestions()
                }
            }

            Group {
                switch model.selectedVocabularyTab {
                case .dictionary: dictionaryTab
                case .aliases: aliasesTab
                case .snippets: snippetsTab
                case .suggestions: suggestionsTab
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        .padding(.top, 34)
        .padding(.horizontal, 20)
        .padding(.bottom, 18)
        .frame(minWidth: 500, minHeight: 400)
        .background(FlowBackdrop().ignoresSafeArea())
        .onAppear {
            model.reloadVocabulary()
        }
    }

    // MARK: - Header

    private var headerBar: some View {
        HStack(spacing: 10) {
            ZStack {
                Circle().fill(FlowTheme.accent.opacity(scheme == .dark ? 0.20 : 0.14))
                Image(systemName: "character.book.closed.fill")
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(FlowTheme.accent)
            }
            .frame(width: 30, height: 30)

            Text(L10n.s(.vocabularyWindowTitle, lang: lang))
                .font(.system(size: 15, weight: .bold))

            if showSavedBadge {
                HStack(spacing: 4) {
                    Image(systemName: "checkmark.circle.fill")
                    Text(L10n.s(.savedBadge, lang: lang))
                }
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(FlowTheme.ready)
                .padding(.horizontal, 7)
                .padding(.vertical, 2.5)
                .background(Capsule().fill(FlowTheme.ready.opacity(0.14)))
                .transition(.opacity)
            }

            Spacer()

            Button(L10n.s(.doneButton, lang: lang)) {
                onClose()
            }
            .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
        }
    }

    // MARK: - Dictionary Tab

    private var filteredDictionary: [String] {
        let q = filterText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return model.dictionaryTerms }
        return model.dictionaryTerms.filter { $0.localizedCaseInsensitiveContains(q) }
    }

    private var dictionaryTab: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L10n.s(.userDictionaryMessage, lang: lang))
                .font(.system(size: 11))
                .foregroundStyle(.secondary)

            HStack(spacing: 8) {
                TextField(L10n.s(.dictionaryPlaceholder, lang: lang), text: $newTerm)
                    .textFieldStyle(.plain)
                    .font(.system(size: 12))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(fieldBackground)
                    .onSubmit { addTerm() }

                Button { addTerm() } label: {
                    Label(L10n.s(.addButton, lang: lang), systemImage: "plus")
                        .font(.system(size: 11.5, weight: .semibold))
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
                .disabled(newTerm.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }

            if model.dictionaryTerms.count > 4 {
                searchField
            }

            if filteredDictionary.isEmpty {
                emptyCard(L10n.s(.emptyDictionaryHint, lang: lang), icon: "character.book.closed")
            } else {
                ScrollView {
                    VStack(spacing: 5) {
                        ForEach(filteredDictionary, id: \.self) { term in
                            if editingTerm == term {
                                HStack(spacing: 8) {
                                    TextField("", text: $editingTermValue)
                                        .textFieldStyle(.plain)
                                        .font(.system(size: 12))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 5)
                                        .background(fieldBackground)
                                        .onSubmit { commitEditTerm(term) }

                                    Button { commitEditTerm(term) } label: {
                                        Image(systemName: "checkmark")
                                            .font(.system(size: 11, weight: .semibold))
                                            .foregroundStyle(FlowTheme.ready)
                                    }
                                    .buttonStyle(.plain)

                                    Button { editingTerm = nil } label: {
                                        Image(systemName: "xmark")
                                            .font(.system(size: 10.5, weight: .semibold))
                                            .foregroundStyle(.secondary)
                                    }
                                    .buttonStyle(.plain)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 7)
                                .background(rowBackground)
                            } else {
                                HStack(spacing: 8) {
                                    Text(term)
                                        .font(.system(size: 12, weight: .medium))
                                    Spacer()
                                    rowActionButtons(
                                        onEdit: {
                                            cancelInlineEdits()
                                            editingTerm = term
                                            editingTermValue = term
                                        },
                                        onDelete: {
                                            model.removeDictionaryTerm(term)
                                            flashSaved()
                                        }
                                    )
                                }
                                .padding(.horizontal, 11)
                                .padding(.vertical, 8)
                                .background(rowBackground)
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Aliases Tab

    private var sortedAliases: [(key: String, value: String)] {
        let sorted = model.aliasesMap.map { (key: $0.key, value: $0.value) }
            .sorted { $0.key.localizedCaseInsensitiveCompare($1.key) == .orderedAscending }
        let q = filterText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return sorted }
        return sorted.filter {
            $0.key.localizedCaseInsensitiveContains(q) || $0.value.localizedCaseInsensitiveContains(q)
        }
    }

    private var aliasesTab: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L10n.s(.customAliasesMessage, lang: lang))
                .font(.system(size: 11))
                .foregroundStyle(.secondary)

            HStack(spacing: 7) {
                TextField(L10n.s(.aliasSpokenPlaceholder, lang: lang), text: $newAliasSpoken)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11.5))
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .background(fieldBackground)

                Image(systemName: "arrow.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)

                TextField(L10n.s(.aliasTargetPlaceholder, lang: lang), text: $newAliasTarget)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11.5))
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .background(fieldBackground)
                    .onSubmit { addAlias() }

                Button { addAlias() } label: {
                    Label(L10n.s(.addButton, lang: lang), systemImage: "plus")
                        .font(.system(size: 11.5, weight: .semibold))
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
                .disabled(
                    newAliasSpoken.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        || newAliasTarget.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                )
            }

            if model.aliasesMap.count > 4 {
                searchField
            }

            if sortedAliases.isEmpty {
                emptyCard(L10n.s(.emptyAliasesHint, lang: lang), icon: "arrow.left.arrow.right")
            } else {
                ScrollView {
                    VStack(spacing: 5) {
                        ForEach(sortedAliases, id: \.key) { pair in
                            if editingAliasKey == pair.key {
                                HStack(spacing: 7) {
                                    TextField("", text: $editingAliasSpoken)
                                        .textFieldStyle(.plain)
                                        .font(.system(size: 11.5))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 5)
                                        .background(fieldBackground)
                                    Image(systemName: "arrow.right")
                                        .font(.system(size: 9.5))
                                        .foregroundStyle(.secondary)
                                    TextField("", text: $editingAliasTarget)
                                        .textFieldStyle(.plain)
                                        .font(.system(size: 11.5))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 5)
                                        .background(fieldBackground)
                                        .onSubmit { commitEditAlias(pair.key) }

                                    Button { commitEditAlias(pair.key) } label: {
                                        Image(systemName: "checkmark")
                                            .font(.system(size: 11, weight: .semibold))
                                            .foregroundStyle(FlowTheme.ready)
                                    }
                                    .buttonStyle(.plain)
                                    Button { editingAliasKey = nil } label: {
                                        Image(systemName: "xmark")
                                            .font(.system(size: 10.5, weight: .semibold))
                                            .foregroundStyle(.secondary)
                                    }
                                    .buttonStyle(.plain)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 7)
                                .background(rowBackground)
                            } else {
                                HStack(spacing: 8) {
                                    Text(pair.key)
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(.secondary)
                                    Image(systemName: "arrow.right")
                                        .font(.system(size: 9.5, weight: .semibold))
                                        .foregroundStyle(FlowTheme.accent)
                                    Text(pair.value)
                                        .font(.system(size: 12, weight: .semibold))
                                    Spacer()
                                    rowActionButtons(
                                        onEdit: {
                                            cancelInlineEdits()
                                            editingAliasKey = pair.key
                                            editingAliasSpoken = pair.key
                                            editingAliasTarget = pair.value
                                        },
                                        onDelete: {
                                            model.removeAlias(pair.key)
                                            flashSaved()
                                        }
                                    )
                                }
                                .padding(.horizontal, 11)
                                .padding(.vertical, 8)
                                .background(rowBackground)
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Snippets Tab

    private var filteredSnippets: [HistoryDB.Snippet] {
        let sorted = model.snippetsList.sorted {
            $0.phrase.localizedCaseInsensitiveCompare($1.phrase) == .orderedAscending
        }
        let q = filterText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return sorted }
        return sorted.filter {
            $0.phrase.localizedCaseInsensitiveContains(q) || $0.replacement.localizedCaseInsensitiveContains(q)
        }
    }

    private var snippetsTab: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(L10n.s(.snippetsMessage, lang: lang))
                .font(.system(size: 11))
                .foregroundStyle(.secondary)

            HStack(spacing: 7) {
                TextField(L10n.s(.snippetTriggerPlaceholder, lang: lang), text: $newSnippetPhrase)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11.5))
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .frame(width: 150)
                    .background(fieldBackground)

                Image(systemName: "arrow.right")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)

                TextField(L10n.s(.snippetExpansionPlaceholder, lang: lang), text: $newSnippetReplacement)
                    .textFieldStyle(.plain)
                    .font(.system(size: 11.5))
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
                    .background(fieldBackground)
                    .onSubmit { addSnippet() }

                Button { addSnippet() } label: {
                    Label(L10n.s(.addButton, lang: lang), systemImage: "plus")
                        .font(.system(size: 11.5, weight: .semibold))
                }
                .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
                .disabled(
                    newSnippetPhrase.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        || newSnippetReplacement.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                )
            }

            if model.snippetsList.count > 4 {
                searchField
            }

            if filteredSnippets.isEmpty {
                emptyCard(L10n.s(.emptySnippetsHint, lang: lang), icon: "text.badge.plus")
            } else {
                ScrollView {
                    VStack(spacing: 5) {
                        ForEach(filteredSnippets, id: \.phrase) { snippet in
                            if editingSnippetPhrase == snippet.phrase {
                                HStack(spacing: 7) {
                                    TextField("", text: $editingSnippetNewPhrase)
                                        .textFieldStyle(.plain)
                                        .font(.system(size: 11.5))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 5)
                                        .frame(width: 140)
                                        .background(fieldBackground)
                                    Image(systemName: "arrow.right")
                                        .font(.system(size: 9.5))
                                        .foregroundStyle(.secondary)
                                    TextField("", text: $editingSnippetNewReplacement)
                                        .textFieldStyle(.plain)
                                        .font(.system(size: 11.5))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 5)
                                        .background(fieldBackground)
                                        .onSubmit { commitEditSnippet(snippet.phrase) }

                                    Button { commitEditSnippet(snippet.phrase) } label: {
                                        Image(systemName: "checkmark")
                                            .font(.system(size: 11, weight: .semibold))
                                            .foregroundStyle(FlowTheme.ready)
                                    }
                                    .buttonStyle(.plain)
                                    Button { editingSnippetPhrase = nil } label: {
                                        Image(systemName: "xmark")
                                            .font(.system(size: 10.5, weight: .semibold))
                                            .foregroundStyle(.secondary)
                                    }
                                    .buttonStyle(.plain)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 7)
                                .background(rowBackground)
                            } else {
                                HStack(alignment: .top, spacing: 8) {
                                    VStack(alignment: .leading, spacing: 3) {
                                        HStack(spacing: 6) {
                                            Text(snippet.phrase)
                                                .font(.system(size: 11.5, weight: .semibold))
                                                .padding(.horizontal, 7)
                                                .padding(.vertical, 2)
                                                .background(Capsule().fill(FlowTheme.accent.opacity(0.14)))
                                                .foregroundStyle(FlowTheme.accent)
                                            if snippet.useCount > 0 {
                                                Text("\(snippet.useCount)×")
                                                    .font(.system(size: 9.5, weight: .medium, design: .rounded))
                                                    .foregroundStyle(.secondary)
                                            }
                                        }
                                        Text(snippet.replacement)
                                            .font(.system(size: 11.5))
                                            .foregroundStyle(.primary.opacity(0.88))
                                            .fixedSize(horizontal: false, vertical: true)
                                    }
                                    Spacer()
                                    rowActionButtons(
                                        onEdit: {
                                            cancelInlineEdits()
                                            editingSnippetPhrase = snippet.phrase
                                            editingSnippetNewPhrase = snippet.phrase
                                            editingSnippetNewReplacement = snippet.replacement
                                        },
                                        onDelete: {
                                            model.removeSnippet(snippet.phrase)
                                            flashSaved()
                                        }
                                    )
                                }
                                .padding(.horizontal, 11)
                                .padding(.vertical, 8)
                                .background(rowBackground)
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Suggestions Tab

    private var suggestionsTab: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Button { model.scanSuggestions() } label: {
                    Label(L10n.s(.rescanButton, lang: lang), systemImage: "arrow.triangle.2.circlepath")
                        .font(.system(size: 11, weight: .medium))
                }
                .buttonStyle(SoftButtonStyle(tint: .secondary))
                .disabled(model.isScanningSuggestions)

                Spacer()

                if !model.suggestionResults.isEmpty {
                    Button {
                        model.approveAllSuggestions()
                        flashSaved()
                    } label: {
                        Label(L10n.s(.addAllButton, lang: lang), systemImage: "checkmark.circle")
                            .font(.system(size: 11, weight: .semibold))
                    }
                    .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent, prominent: true))
                }
            }

            if model.isScanningSuggestions {
                HStack(spacing: 10) {
                    ProgressView().controlSize(.small)
                    Text(L10n.s(.scanningSuggestions, lang: lang))
                        .font(.system(size: 12))
                        .foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if model.suggestionResults.isEmpty && model.pendingLearnedCorrections.isEmpty {
                emptyCard(L10n.s(.noSuggestedTermsBody, lang: lang), icon: "wand.and.stars")
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 6) {
                        if !model.pendingLearnedCorrections.isEmpty {
                            Text(L10n.s(.vocabLearnedSectionTitle, lang: lang))
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(FlowTheme.accent)
                                .padding(.top, 2)

                            ForEach(model.pendingLearnedCorrections) { learned in
                                HStack(spacing: 8) {
                                    Text(learned.wrong)
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(.secondary)
                                    Image(systemName: "arrow.right")
                                        .font(.system(size: 9.5, weight: .semibold))
                                        .foregroundStyle(FlowTheme.accent)
                                    Text(learned.right)
                                        .font(.system(size: 12, weight: .semibold))
                                    Text("\(learned.count)×")
                                        .font(.system(size: 9.5, weight: .semibold, design: .rounded))
                                        .padding(.horizontal, 5.5)
                                        .padding(.vertical, 1.5)
                                        .background(Capsule().fill(FlowTheme.controlFill(for: scheme)))
                                        .foregroundStyle(.secondary)

                                    Spacer()

                                    Button {
                                        model.promoteLearnedToAlias(learned)
                                        flashSaved()
                                    } label: {
                                        Text(L10n.s(.vocabPromoteAlias, lang: lang))
                                            .font(.system(size: 10, weight: .semibold))
                                    }
                                    .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))

                                    Button {
                                        model.addLearnedWordToDictionary(learned)
                                        flashSaved()
                                    } label: {
                                        Text(L10n.s(.vocabAddWord, lang: lang))
                                            .font(.system(size: 10, weight: .medium))
                                    }
                                    .buttonStyle(SoftButtonStyle(tint: .secondary))

                                    Button {
                                        model.dismissLearnedCorrection(learned)
                                    } label: {
                                        Image(systemName: "xmark")
                                            .font(.system(size: 9.5, weight: .semibold))
                                            .foregroundStyle(.secondary)
                                            .padding(4)
                                    }
                                    .buttonStyle(.plain)
                                }
                                .padding(.horizontal, 11)
                                .padding(.vertical, 8)
                                .background(rowBackground)
                            }
                        }

                        ForEach(model.suggestionResults, id: \.term) { item in
                            HStack(spacing: 8) {
                                Text(item.term)
                                    .font(.system(size: 12, weight: .semibold))
                                Text("\(item.count)×")
                                    .font(.system(size: 10, weight: .semibold, design: .rounded))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1.5)
                                    .background(Capsule().fill(FlowTheme.controlFill(for: scheme)))
                                    .foregroundStyle(.secondary)
                                Spacer()
                                Button {
                                    model.approveSuggestion(item.term)
                                    flashSaved()
                                } label: {
                                    Label(L10n.s(.addButton, lang: lang), systemImage: "plus")
                                        .font(.system(size: 10.5, weight: .semibold))
                                }
                                .buttonStyle(SoftButtonStyle(tint: FlowTheme.accent))
                            }
                            .padding(.horizontal, 11)
                            .padding(.vertical, 8)
                            .background(rowBackground)
                        }
                    }
                }
            }
        }
    }

    // MARK: - Helpers

    private var searchField: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 10.5))
                .foregroundStyle(.secondary)
            TextField(L10n.s(.filterPlaceholder, lang: lang), text: $filterText)
                .textFieldStyle(.plain)
                .font(.system(size: 11.5))
            if !filterText.isEmpty {
                Button { filterText = "" } label: {
                    Image(systemName: "xmark.circle.fill")
                        .font(.system(size: 10.5))
                        .foregroundStyle(.secondary)
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 5.5)
        .background(fieldBackground)
    }

    private func rowActionButtons(onEdit: @escaping () -> Void, onDelete: @escaping () -> Void) -> some View {
        HStack(spacing: 8) {
            Button(action: onEdit) {
                Image(systemName: "pencil")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                    .padding(4)
            }
            .buttonStyle(.plain)
            .help(L10n.s(.editButton, lang: lang))

            Button(action: onDelete) {
                Image(systemName: "trash")
                    .font(.system(size: 10.5))
                    .foregroundStyle(.secondary)
                    .padding(4)
            }
            .buttonStyle(.plain)
            .help(L10n.s(.deleteButton, lang: lang))
        }
    }

    private func emptyCard(_ text: String, icon: String) -> some View {
        VStack(spacing: 8) {
            Image(systemName: icon)
                .font(.system(size: 20))
                .foregroundStyle(.secondary)
            Text(text)
                .font(.system(size: 11.5))
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 340)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(24)
        .background(rowBackground)
    }

    private var fieldBackground: some View {
        RoundedRectangle(cornerRadius: 8.5, style: .continuous)
            .fill(FlowTheme.controlFill(for: scheme))
            .overlay(
                RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                    .strokeBorder(FlowTheme.controlStroke(for: scheme), lineWidth: 0.75)
            )
    }

    private var rowBackground: some View {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
            .fill(FlowTheme.cardFill(for: scheme))
            .overlay(
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .strokeBorder(FlowTheme.cardStroke(for: scheme), lineWidth: 0.75)
            )
    }

    private func addTerm() {
        model.addDictionaryTerm(newTerm)
        newTerm = ""
        flashSaved()
    }

    private func commitEditTerm(_ oldValue: String) {
        model.updateDictionaryTerm(oldValue, to: editingTermValue)
        editingTerm = nil
        flashSaved()
    }

    private func addAlias() {
        model.upsertAlias(spoken: newAliasSpoken, replacement: newAliasTarget)
        newAliasSpoken = ""
        newAliasTarget = ""
        flashSaved()
    }

    private func commitEditAlias(_ oldKey: String) {
        model.upsertAlias(spoken: editingAliasSpoken, replacement: editingAliasTarget, replacingOldKey: oldKey)
        editingAliasKey = nil
        flashSaved()
    }

    private func addSnippet() {
        model.upsertSnippet(phrase: newSnippetPhrase, replacement: newSnippetReplacement)
        newSnippetPhrase = ""
        newSnippetReplacement = ""
        flashSaved()
    }

    private func commitEditSnippet(_ oldPhrase: String) {
        model.upsertSnippet(phrase: editingSnippetNewPhrase, replacement: editingSnippetNewReplacement, replacingOldPhrase: oldPhrase)
        editingSnippetPhrase = nil
        flashSaved()
    }

    private func cancelInlineEdits() {
        editingTerm = nil
        editingAliasKey = nil
        editingSnippetPhrase = nil
    }

    private func flashSaved() {
        withAnimation(.snappy(duration: 0.2)) { showSavedBadge = true }
        savedBadgeTask?.cancel()
        savedBadgeTask = Task {
            try? await Task.sleep(nanoseconds: 1_400_000_000)
            guard !Task.isCancelled else { return }
            withAnimation(.snappy(duration: 0.2)) { showSavedBadge = false }
        }
    }
}
