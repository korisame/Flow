import Foundation

// Known ASR misspellings -> canonical spelling. Exact-match only (keys are
// non-words), so safe. Extend per-user via `user_aliases` in config.json.
public let DICT_ALIASES: [String: String] = [
    "parakit": "Parakeet",
    "parakeet": "Parakeet",
    "parachit": "Parakeet",
    "ermes": "Hermes",
    "razziella": "Graziella",
    "shoom": "showroom",
    "polce": "Porsche",
    "etoro": "eToro",
    "suetoro": "su eToro",
    "gbt": "GPT",
    "toielleria": "gioielleria",
]

private enum FlowTextRegex {
    static let tokenizer = try! NSRegularExpression(
        pattern: "[^\\W\\d_]+|[\\W\\d_]+",
        options: [.useUnicodeWordBoundaries]
    )
    static let midDashes = try! NSRegularExpression(pattern: "\\s+[\u{2014}\u{2013}\u{2212}\\-]+\\s+")
    static let leadingDash = try! NSRegularExpression(pattern: "^[\u{2014}\u{2013}\u{2212}\\-]+\\s+")
    static let trailingDash = try! NSRegularExpression(pattern: "\\s+[\u{2014}\u{2013}\u{2212}\\-]+$")

    static let deleteStandalone: NSRegularExpression? = {
        guard let deletePattern = VERBAL_CMDS.first?.0 else { return nil }
        return try? NSRegularExpression(pattern: "^(?:" + deletePattern + ")$", options: [.caseInsensitive])
    }()

    static let compiledVerbalCmds: [(NSRegularExpression, String)] = VERBAL_CMDS.compactMap { pattern, replacement in
        guard replacement != DELETE_SENTINEL,
              let re = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else {
            return nil
        }
        return (re, NSRegularExpression.escapedTemplate(for: replacement))
    }

    static let fillerOnly = try! NSRegularExpression(
        pattern: "^(?:uhm|umm|ehm|hmm|err|um|uh|like\\s+like)(?:[\\s,]+\\b(?:uhm|umm|ehm|hmm|err|um|uh|like\\s+like))*[.!?,\\s]*$",
        options: [.caseInsensitive]
    )
    static let sentenceStartFiller = try! NSRegularExpression(
        pattern: "(^|[.!?]\\s+)(?:uhm|umm|ehm|hmm|err|um|uh|like\\s+like)(?:[\\s,]+\\b(?:uhm|umm|ehm|hmm|err|um|uh|like\\s+like))*\\b[,\\s]*([a-záàâãéèêíïóôõöúçñüA-Z])",
        options: [.caseInsensitive]
    )
    static let commaFramedFiller = try! NSRegularExpression(
        pattern: ",\\s*\\b(?:uhm|umm|ehm|hmm|err|um|uh|like\\s+like)\\b\\s*,",
        options: [.caseInsensitive]
    )
    static let trailingClauseFiller = try! NSRegularExpression(
        pattern: ",?\\s*\\b(?:uhm|umm|ehm|hmm|err|um|uh|like\\s+like)\\b(?=\\s*(?:[.!?]|$))",
        options: [.caseInsensitive]
    )
    static let inlineFiller = try! NSRegularExpression(
        pattern: "\\b(?:uhm|umm|ehm|hmm|err|um|uh|like\\s+like)\\b\\s*,?",
        options: [.caseInsensitive]
    )
    static let spaceBeforePunct = try! NSRegularExpression(pattern: "\\s+([,.;:!?])")
    static let spaceAfterOpenParen = try! NSRegularExpression(pattern: "([(\\[])\\s+")
    static let spaceBeforeCloseParen = try! NSRegularExpression(pattern: "\\s+([)\\]])")
    static let capitalizeAfterSentence = try! NSRegularExpression(pattern: "(?<=[.!?]\\s)([a-záàâãéèêíïóôõöúçñü])")
}

private func editDistance(_ a: String, _ b: String, maxd: Int) -> Int {
    let ca = Array(a), cb = Array(b)
    let la = ca.count, lb = cb.count
    if abs(la - lb) > maxd { return maxd + 1 }
    var prev = Array(0...lb)
    for i in 1...max(la, 1) {
        if la == 0 { break }
        var cur = [Int](repeating: 0, count: lb + 1)
        cur[0] = i
        var rowBest = cur[0]
        let ai = ca[i - 1]
        for k in 1...max(lb, 1) {
            if lb == 0 { break }
            let cost = ai == cb[k - 1] ? 0 : 1
            cur[k] = min(prev[k] + 1, cur[k - 1] + 1, prev[k - 1] + cost)
            if cur[k] < rowBest { rowBest = cur[k] }
        }
        if rowBest > maxd { return maxd + 1 }
        prev = cur
    }
    return prev[lb]
}

private let FUZZY_BLOCKLIST: Set<String> = [
    "carrello", "carrelli", "gioielliere", "gioiellerie",
    "come", "cosa", "casa", "core", "cara", "caro", "capo", "colla", "colpa",
    "flusso", "flow", "firma", "gioco", "loro", "lavoro", "libro", "modo", "molto",
    "nota", "note", "parla", "parte", "porta", "posta", "primo", "prima",
    "quello", "quella", "sara", "sarà", "scelta", "senso", "serio", "sopra",
    "stato", "stessa", "swift", "tempo", "testo", "tutto", "vero", "vista",
    "python", "claude", "codex", "codes", "coded", "flora", "clara", "chiara", "grazie",
]

private let AMBIGUOUS_LOWERCASE: Set<String> = ["subito", "air", "photon", "carrelli"]

private func fuzzySingleWord(_ low: String, canon: [String: String],
                             canonNWords: [String: Int]) -> String? {
    guard low.count >= 5, !FUZZY_BLOCKLIST.contains(low) else { return nil }
    guard let first = low.first else { return nil }
    var bestKey: String? = nil
    var bestD = 99
    var ambiguous = false
    for (key, _) in canon {
        guard canonNWords[key] == 1, key.count >= 5, key.first == first else { continue }
        guard abs(key.count - low.count) <= 1 else { continue }
        let maxd = key.count >= 12 ? 2 : 1
        let d = editDistance(low, key, maxd: maxd)
        if d <= maxd && d < bestD { bestKey = key; bestD = d; ambiguous = false }
        else if d <= maxd && d == bestD { ambiguous = true }
    }
    guard let bk = bestKey, !ambiguous else { return nil }
    return canon[bk]
}

/// Fix ASR mis-transcriptions of known technical terms / proper nouns using
/// the user dictionary and custom aliases.
public func correctDictionaryTerms(_ text: String, terms: [String], aliases: [String: String] = [:]) -> String {
    if text.isEmpty { return text }
    var canon: [String: String] = [:]
    var canonNWords: [String: Int] = [:]
    var maxWords = 1
    for t0 in terms {
        let t = t0.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { continue }
        let key = t.lowercased().replacingOccurrences(of: " ", with: "")
        canon[key] = t
        canonNWords[key] = t.split(separator: " ").count
        maxWords = max(maxWords, t.split(separator: " ").count)
    }
    for (alias, canonical) in DICT_ALIASES {
        let k = alias.lowercased().replacingOccurrences(of: " ", with: "")
        if canon[k] == nil {
            canon[k] = canonical
            canonNWords[k] = alias.split(separator: " ").count
        }
        maxWords = max(maxWords, alias.split(separator: " ").count)
    }
    for (alias, canonical) in aliases {
        let cleanAlias = alias.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanCanonical = canonical.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanAlias.isEmpty, !cleanCanonical.isEmpty else { continue }
        let k = cleanAlias.lowercased().replacingOccurrences(of: " ", with: "")
        canon[k] = cleanCanonical
        canonNWords[k] = cleanAlias.split(separator: " ").count
        maxWords = max(maxWords, cleanAlias.split(separator: " ").count)
    }
    if canon.isEmpty { return text }
    let keys = Array(canon.keys)

    func lookup(_ s: String, fuzzy: Bool = true, nwords: Int = 1) -> String? {
        let low = s.lowercased()
        if let hit = canon[low] {
            if nwords == 1, AMBIGUOUS_LOWERCASE.contains(low),
               !(s.first?.isUppercase ?? false) {
                return nil
            }
            if hit.lowercased() == low, (s.first?.isUppercase ?? false),
               !(hit.first?.isUppercase ?? false) {
                return nil
            }
            return hit
        }
        if !fuzzy { return nil }
        if nwords >= 2 && low.count >= 6 {
            var bestKey: String? = nil
            var bestD = 99
            var ambiguous = false
            let lowFirst = low.first
            for key in keys {
                if canonNWords[key] != nwords || key.first != lowFirst { continue }
                let d = editDistance(low, key, maxd: 2)
                if d <= 2 && d < bestD { bestKey = key; bestD = d; ambiguous = false }
                else if d <= 2 && d == bestD { ambiguous = true }
            }
            if let bk = bestKey, !ambiguous { return canon[bk] }
        }
        if nwords == 1, let hit = fuzzySingleWord(low, canon: canon, canonNWords: canonNWords) {
            return hit
        }
        return nil
    }

    var parts: [String] = []
    let ns = text as NSString
    FlowTextRegex.tokenizer.enumerateMatches(in: text, range: NSRange(location: 0, length: ns.length)) { m, _, _ in
        if let m { parts.append(ns.substring(with: m.range)) }
    }

    let widx = parts.indices.filter { !parts[$0].isEmpty && parts[$0].first!.isLetter }

    func contiguousWords(_ indices: [Int]) -> Bool {
        guard indices.count > 1 else { return true }
        for pair in zip(indices, indices.dropFirst()) {
            let separator = parts[(pair.0 + 1)..<pair.1].joined()
            guard !separator.isEmpty,
                  separator.allSatisfy({ $0 == " " || $0 == "\t" }) else { return false }
        }
        return true
    }

    var spans: [(Int, Int, String)] = []
    var j = 0
    while j < widx.count {
        let i0 = widx[j]
        var run = [i0]
        var k = j + 1
        while parts[i0].count == 1 && k < widx.count && parts[widx[k]].count == 1,
              contiguousWords([run.last!, widx[k]]) {
            run.append(widx[k]); k += 1
        }
        if parts[i0].count == 1 && run.count >= 3 {
            var done = false
            var take = run.count
            while take > 2 {
                let joined = run[0..<take].map { parts[$0] }.joined()
                if let hit = lookup(joined) {
                    spans.append((run[0], run[take - 1], hit))
                    j = j + take
                    done = true
                    break
                }
                take -= 1
            }
            if done { continue }
            j += 1
            continue
        }
        var matched = false
        var n = min(maxWords, widx.count - j)
        while n > 0 {
            let window = Array(widx[j..<(j + n)])
            guard contiguousWords(window) else { n -= 1; continue }
            let joined = window.map { parts[$0] }.joined()
            if let hit = lookup(joined, nwords: n) {
                spans.append((window[0], window[window.count - 1], hit))
                j += n
                matched = true
                break
            }
            n -= 1
        }
        if !matched { j += 1 }
    }

    if spans.isEmpty { return text }
    var spanStart: [Int: (Int, Int, String)] = [:]
    for s in spans { spanStart[s.0] = s }
    var out: [String] = []
    var i = 0
    while i < parts.count {
        if let (_, end, repl) = spanStart[i] {
            out.append(repl)
            i = end + 1
        } else {
            out.append(parts[i])
            i += 1
        }
    }
    return out.joined()
}

// MARK: - Fillers and verbal commands

public let FILLER_WORDS = [
    "um", "uh", "hmm", "umm", "uhm", "ehm", "err", "like like",
]

public let DELETE_SENTINEL = "\u{0}DEL"

/// Verbal commands processed via regex substitution (checked in this order).
/// Common Italian expressions ("non cambiare una virgola", "ho due punti di vista",
/// "a capo del progetto") are guarded against false replacement.
public let VERBAL_CMDS: [(String, String)] = [
    ("\\b(delete that|scratch that|cancel that|cancella|annulla|supprime ça|annule ça|efface ça|удали|отмени|احذف ذلك|امسح)\\b", DELETE_SENTINEL),
    ("\\b(new paragraph|nuovo paragrafo|nouveau paragraphe|новый абзац|فقرة جديدة)\\b", "\n\n"),
    ("\\b(new line|nuova riga|nuova linea|à la ligne|nouvelle ligne|новая строка|سطر جديد)\\b", "\n"),
    ("(?<!\\b(?:da|essere|stare|mettersi|tornare|torniamo|torna|ricominciare|ricomincia|ripartire|riparte|è|era|sia|andare|va|andiamo)\\s)\\ba capo\\b(?!\\s+(?:di|del|della|dei|degli|delle|dello)\\b)", "\n"),
    ("\\b(exclamation mark|punto esclamativo|point d'exclamation|восклицательный знак|علامة تعجب)\\b", "!"),
    ("\\b(question mark|punto interrogativo|point d'interrogation|вопросительный знак|علامة استفهام)\\b", "?"),
    ("\\b(ellipsis|punti di sospensione|points de suspension|многоточие|نقاط الحذف)\\b", "\u{2026}"),
    ("\\b(em dash|trattino lungo|tiret cadratin|длинное тире|شرطة)\\b", "\u{2014}"),
    ("\\b(open parenthesis|apri parentesi|ouvrir parenthèse|открыть скобку|قوس مفتوح)\\b", "("),
    ("\\b(close parenthesis|chiudi parentesi|fermer parenthèse|закрыть скобку|قوس مغلق)\\b", ")"),
    ("\\b(open quote|virgolette aperte|guillemet ouvert|открыть кавычки|فتح اقتباس)\\b", "\u{201C}"),
    ("\\b(close quote|virgolette chiuse|guillemet fermé|закрыть кавычки|إغلاق اقتباس)\\b", "\u{201D}"),
    ("\\b(semicolon|punto e virgola|point-virgule|точка с запятой|فاصلة منقوطة)\\b", ";"),
    ("\\b(colon|deux points|двоеточие|نقطتان)\\b", ":"),
    ("(?<!\\b(?:ho|ha|hai|abbiamo|hanno|sono|erano|mancano|con|di|questi|quelli|altri|soli|ben|almeno|circa)\\s)\\bdue punti\\b(?!\\s+(?:di|per|in|su|che|a|da|tra|fra|percentuali|base)\\b)", ":"),
    ("\\b(punto fermo)\\b", "."),
    ("\\b(точка)\\b", "."),
    ("\\b(نقطة)\\b", "."),
    ("(?<!\\b(?:una|la|della|senza|di|alcuna|nessuna|quella|questa)\\s)\\bvirgola\\b", ","),
    ("\\b(запятая)\\b", ","),
    ("\\b(فاصلة)\\b", ","),
]

// MARK: - Regex helpers

func regexReplace(_ s: String, re: NSRegularExpression, with template: String) -> String {
    let ns = s as NSString
    return re.stringByReplacingMatches(in: s, range: NSRange(location: 0, length: ns.length),
                                       withTemplate: template)
}

func regexReplace(_ s: String, pattern: String, options: NSRegularExpression.Options = [],
                  with template: String) -> String {
    guard let re = try? NSRegularExpression(pattern: pattern, options: options) else { return s }
    return regexReplace(s, re: re, with: template)
}

func regexReplace(_ s: String, re: NSRegularExpression,
                  transform: (NSTextCheckingResult, NSString) -> String) -> String {
    let ns = s as NSString
    var result = ""
    var last = 0
    re.enumerateMatches(in: s, range: NSRange(location: 0, length: ns.length)) { m, _, _ in
        guard let m else { return }
        result += ns.substring(with: NSRange(location: last, length: m.range.location - last))
        result += transform(m, ns)
        last = m.range.location + m.range.length
    }
    result += ns.substring(from: last)
    return result
}

// MARK: - Main text pipeline

public func processText(_ input: String, verbalCommands: Bool, removeFillers: Bool) -> String {
    if input.isEmpty { return "" }
    var text = input

    // 0. Normalize typographic punctuation
    let typoMap: [(String, String)] = [
        ("\u{201C}", "\""), ("\u{201D}", "\""), ("\u{201E}", "\""),
        ("\u{00AB}", "\""), ("\u{00BB}", "\""),
        ("\u{2018}", "'"), ("\u{2019}", "'"),
        ("\u{2026}", "..."), ("\u{00A0}", " "),
    ]
    for (from, to) in typoMap { text = text.replacingOccurrences(of: from, with: to) }

    // 0b. Strip stand-alone dashes (pause artifacts), keep intra-word hyphens
    text = regexReplace(text, re: FlowTextRegex.midDashes, with: " ")
    text = regexReplace(text, re: FlowTextRegex.leadingDash, with: "")
    text = regexReplace(text, re: FlowTextRegex.trailingDash, with: "")

    // 1. Verbal commands
    if verbalCommands {
        let standalone = text.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: ".!?…"))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if let deleteRe = FlowTextRegex.deleteStandalone {
            let ns = standalone as NSString
            if deleteRe.firstMatch(in: standalone, range: NSRange(location: 0, length: ns.length)) != nil {
                return DELETE_SENTINEL
            }
        }
        for (re, escapedReplacement) in FlowTextRegex.compiledVerbalCmds {
            text = regexReplace(text, re: re, with: escapedReplacement)
        }
    }

    // 2. Hesitation filler words (English + Italian, case-insensitive)
    if removeFillers {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let nsTrimmed = trimmed as NSString
        if FlowTextRegex.fillerOnly.firstMatch(in: trimmed, range: NSRange(location: 0, length: nsTrimmed.length)) != nil {
            return ""
        }
        text = regexReplace(text, re: FlowTextRegex.sentenceStartFiller) { match, ns in
            let prefix = match.range(at: 1).location != NSNotFound ? ns.substring(with: match.range(at: 1)) : ""
            let nextChar = ns.substring(with: match.range(at: 2))
            return prefix + nextChar.uppercased()
        }
        text = regexReplace(text, re: FlowTextRegex.commaFramedFiller, with: " ")
        text = regexReplace(text, re: FlowTextRegex.trailingClauseFiller, with: "")
        text = regexReplace(text, re: FlowTextRegex.inlineFiller, with: " ")
    }

    // 3. Normalize whitespace (preserve intentional newlines)
    text = text.split(separator: "\n", omittingEmptySubsequences: false)
        .map { $0.split(separator: " ", omittingEmptySubsequences: true).joined(separator: " ") }
        .joined(separator: "\n")

    text = regexReplace(text, re: FlowTextRegex.spaceBeforePunct, with: "$1")
    text = regexReplace(text, re: FlowTextRegex.spaceAfterOpenParen, with: "$1")
    text = regexReplace(text, re: FlowTextRegex.spaceBeforeCloseParen, with: "$1")

    // 4. Capitalize after sentence-ending punctuation
    text = regexReplace(text, re: FlowTextRegex.capitalizeAfterSentence) { m, ns in
        ns.substring(with: m.range).uppercased()
    }

    return text.trimmingCharacters(in: .whitespacesAndNewlines)
}

// MARK: - Repeat-loop stripper

public func stripRepeatLoop(_ text: String) -> String {
    if text.isEmpty || text.count < 20 { return text }
    func norm(_ tok: Substring) -> String {
        tok.trimmingCharacters(in: CharacterSet(charactersIn: ".,!?;:'\"()[]\u{2026}\u{2014}\u{2013}-")).lowercased()
    }
    var s = text.trimmingCharacters(in: .whitespacesAndNewlines)
    for _ in 0..<8 {
        let words = s.split(separator: " ").map(String.init)
        if words.count < 6 { break }
        let normed = words.map { norm(Substring($0)) }
        var best: (Int, Int, Int)? = nil
        for n in 1...6 {
            let minRun = n == 1 ? 4 : 3
            var i = 0
            while i + minRun * n <= normed.count {
                if (i..<(i + n)).contains(where: { normed[$0].isEmpty }) { i += 1; continue }
                var run = 1
                var j = i + n
                while j + n <= normed.count && Array(normed[j..<(j + n)]) == Array(normed[i..<(i + n)]) {
                    run += 1
                    j += n
                }
                if run >= minRun {
                    if best == nil || run * n > best!.2 * best!.1 {
                        best = (i, n, run)
                    }
                    i = j
                } else {
                    i += 1
                }
            }
        }
        guard let (start, n, run) = best else { break }
        let end = start + n * run
        var newWords: [String]
        if end >= words.count - 2 {
            newWords = Array(words[0..<start])
        } else {
            newWords = Array(words[0..<(start + n)]) + Array(words[end...])
        }
        var newS = newWords.joined(separator: " ").trimmingCharacters(in: .whitespaces)
        if let lastCh = newS.last, !".!?\u{2026}".contains(lastCh) {
            newS += "."
        }
        if newS == s { break }
        flowLog("[transcribe] repeat-loop stripped: n=\(n) run=\(run) start=\(start)")
        s = newS
    }
    return s
}
