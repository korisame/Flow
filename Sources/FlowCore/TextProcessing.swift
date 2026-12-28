import Foundation
@preconcurrency import FluidAudio

// Known ASR misspellings -> canonical spelling. Exact-match only (keys are
// non-words), so safe. Extend per-user via `user_aliases` in config.json.
public let DICT_ALIASES: [String: String] = [
    "parakit": "Parakeet",
    "parakeet": "Parakeet",
    "parachit": "Parakeet",
    "gbt": "GPT",
    "addevito": "addebito",
    "z dl": "ZTL",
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

    static let fillerBoundary = "\\b(?:uhm|umm|ehm|hmm|err|um|uh|euh|ähm|äh|like\\s+like)\\b"
    static let lowerUnicode = "a-zàáâãäåæçèéêëìíîïñòóôõöøùúûüýÿ"

    static let fillerOnly = try! NSRegularExpression(
        pattern: "^\(fillerBoundary)(?:[\\s,]+\(fillerBoundary))*[.!?,\\s]*$",
        options: [.caseInsensitive]
    )
    static let sentenceStartFiller = try! NSRegularExpression(
        pattern: "(^|[.!?]\\s+)\(fillerBoundary)(?:[\\s,]+\(fillerBoundary))*[,\\s]*([\(lowerUnicode)A-Z])",
        options: [.caseInsensitive]
    )
    static let commaFramedFiller = try! NSRegularExpression(
        pattern: ",\\s*\(fillerBoundary)\\s*,",
        options: [.caseInsensitive]
    )
    static let trailingClauseFiller = try! NSRegularExpression(
        pattern: ",?\\s*\(fillerBoundary)(?=\\s*(?:[.!?]|$))",
        options: [.caseInsensitive]
    )
    static let inlineFiller = try! NSRegularExpression(
        pattern: "\(fillerBoundary)\\s*,?",
        options: [.caseInsensitive]
    )
    static let spaceBeforePunct = try! NSRegularExpression(pattern: "\\s+([,.;:!?])")
    static let spaceAfterOpenParen = try! NSRegularExpression(pattern: "([(\\[])\\s+")
    static let spaceBeforeCloseParen = try! NSRegularExpression(pattern: "\\s+([)\\]])")
    static let capitalizeAfterSentence = try! NSRegularExpression(pattern: "(?<!\\.\\.)([.!?]\\s+)([\(lowerUnicode)][^\\s]*)")
    static let abortedFalseStart = try! NSRegularExpression(
        pattern: "\\b([A-Za-zÀ-ÿ]+(?:\\s+[A-Za-zÀ-ÿ]+){1,2})\\s+([A-Za-zÀ-ÿ]{1,4})\\s+\\1\\b(?=\\s+[A-Za-zÀ-ÿ]{2,})",
        options: [.caseInsensitive]
    )
    static let functionWordStutter = try! NSRegularExpression(
        pattern: "\\b(in|di|a|da|il|la|le|lo|gli|un|una|che|e|per|con|avere|essere|fare|io|tu|noi|non|ma|se|su|tra|fra|the|a|an|to|of|on|is|and|you|we|i|it|that|this|for|with|do|be|have|can|will|de|el|en|les|une|der|die|das|und)\\s+\\1\\b",
        options: [.caseInsensitive]
    )
    static let twoWordStutter = try! NSRegularExpression(
        pattern: "\\b([A-Za-zÀ-ÿ][A-Za-zÀ-ÿ']*\\s+[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ']*)\\s+\\1\\b",
        options: [.caseInsensitive]
    )
    static let midSentenceStrayCap = try! NSRegularExpression(
        pattern: "\\b([\(lowerUnicode)][\(lowerUnicode)']*,?) ([A-Z][\(lowerUnicode)]{2,10})\\b(?![ \\t]+[A-Z])"
    )
    static let midSentenceStrayShortWord = try! NSRegularExpression(
        pattern: "\\b([\(lowerUnicode)][\(lowerUnicode)']*,?) (A|An|Un|Il|La|Le|Lo|Di|Da|In|To|Of|Or|Ma|Se)(?= [\(lowerUnicode)]{2,})"
    )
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
    "phonon",
]

private let AMBIGUOUS_LOWERCASE: Set<String> = ["subito", "photon", "carrelli"]
private let SAFARI_BROWSER_PREPOSITIONS: Set<String> = ["su", "apri", "browser", "via"]
private let AIR_ENGLISH_CONTEXT_WORDS: Set<String> = [
    "the", "a", "an", "in", "of", "by", "on", "fresh", "open", "clean",
    "cold", "hot", "warm", "thin", "mid", "night", "mountain", "sea",
    "compressed", "conditioned", "pure", "dry", "humid", "cool",
    "outdoor", "indoor", "ambient",
]
private let ABORTED_FRAGMENT_BLOCKLIST: Set<String> = [
    "and", "or", "but", "for", "nor", "yet", "so", "to", "by", "of", "in", "on", "at", "with", "from",
    "e", "o", "ma", "ed", "od", "di", "a", "da", "con", "su", "per", "tra", "fra", "che", "non",
    "y", "u", "ni", "de", "en", "por", "et", "ou", "mais", "à", "par", "pour", "sur",
    "und", "oder", "aber", "mit", "für", "von", "zu", "auf",
    "dopo", "più", "meno", "than", "more", "less",
    "is", "are", "was", "were", "be", "do", "did", "è", "ha", "ho", "hai", "sono",
]

private func fuzzySingleWord(
    _ low: String,
    original: String = "",
    canon: [String: String],
    canonNWords: [String: Int],
    knownWords: Set<String> = [],
    wordConfidences: [String: Float] = [:],
    lowConfidenceThreshold: Float = 0.80
) -> String? {
    guard low.count >= 5,
          !FUZZY_BLOCKLIST.contains(low),
          !FlowLexiconGuard.commonWordsITEN.contains(low) else { return nil }
    let isLowercase = !(original.first?.isUppercase ?? false)
    if isLowercase && knownWords.contains(low) && (wordConfidences[low] ?? 1.0) >= lowConfidenceThreshold {
        return nil
    }
    guard let first = low.first else { return nil }
    var bestKey: String? = nil
    var bestD = 99
    var ambiguous = false
    for (key, _) in canon {
        guard canonNWords[key] == 1, key.count >= 5, key.first == first else { continue }
        let allowExtended = key.count >= 8 && low.count >= 6 && low.prefix(2) == key.prefix(2)
        let allowLongProperNoun = key.count >= 9 && low.count >= 8 && key.first == low.first
        let maxLenDelta = (allowExtended || allowLongProperNoun) ? 2 : 1
        guard abs(key.count - low.count) <= maxLenDelta else { continue }
        let maxd = (key.count >= 12 || allowExtended || allowLongProperNoun) ? 2 : 1
        let d = editDistance(low, key, maxd: maxd)
        if d <= maxd && d < bestD { bestKey = key; bestD = d; ambiguous = false }
        else if d <= maxd && d == bestD { ambiguous = true }
    }
    guard let bk = bestKey, !ambiguous else { return nil }
    return canon[bk]
}

private func charSimilarity(_ a: String, _ b: String) -> Double {
    let maxLen = max(a.count, b.count)
    guard maxLen > 0 else { return 1.0 }
    let dist = editDistance(a, b, maxd: maxLen)
    return 1.0 - Double(dist) / Double(maxLen)
}

/// Bilingual IT+EN phonetic key normalizing h/c/k/q/ph/sh/sch/gli/gn and collapsed geminates.
public func phoneticKeyITEN(_ input: String) -> String {
    let folded = input.folding(options: [.diacriticInsensitive, .caseInsensitive],
                               locale: Locale(identifier: "en_US_POSIX"))
    var s = ""
    s.reserveCapacity(folded.count)
    for scalar in folded.unicodeScalars where scalar.value >= 97 && scalar.value <= 122 {
        s.unicodeScalars.append(scalar)
    }
    guard !s.isEmpty else { return "" }

    let digraphs: [(String, String)] = [
        ("sch", "sc"),
        ("sh", "s"),
        ("ch", "k"),
        ("gh", "g"),
        ("ph", "f"),
        ("qu", "k"),
        ("ck", "k"),
        ("gli", "li"),
        ("gn", "ni"),
        ("gia", "ga"),
        ("gio", "go"),
        ("giu", "gu"),
    ]
    for (from, to) in digraphs {
        s = s.replacingOccurrences(of: from, with: to)
    }

    var mapped = ""
    mapped.reserveCapacity(s.count)
    var prevChar: Character? = nil
    for ch in s {
        let out: String
        switch ch {
        case "h": continue
        case "k", "q": out = "c"
        case "w": out = "v"
        case "j": out = "g"
        case "y": out = "i"
        case "x": out = "cs"
        case "z": out = "s"
        default: out = String(ch)
        }
        for oc in out {
            if oc != prevChar {
                mapped.append(oc)
                prevChar = oc
            }
        }
    }
    return mapped
}

/// Fix ASR mis-transcriptions of known technical terms / proper nouns using
/// the user dictionary, custom aliases, lexicon guard, and bilingual IT+EN phonetic matching.
public func correctDictionaryTerms(
    _ text: String,
    terms: [String],
    aliases: [String: String] = [:],
    knownWords: Set<String> = [],
    knownPrimaryWords: Set<String> = [],
    wordConfidences: [String: Float] = [:],
    lowConfidenceThreshold: Float = 0.80,
    enablePhoneticEditDist1: Bool = true
) -> String {
    if text.isEmpty { return text }
    var canon: [String: String] = [:]
    var canonNWords: [String: Int] = [:]
    var canonWords: [String: [String]] = [:]
    var canonPhonetic: [String: String] = [:]
    var canonicalTermKeys: Set<String> = []
    var maxWords = 1
    var hasLongSingleTerm = false
    func splitTermComponents(_ s: String) -> [String] {
        s.split(whereSeparator: { $0.isWhitespace || $0 == "-" }).map(String.init)
    }

    for t0 in terms {
        let t = t0.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { continue }
        let words = splitTermComponents(t)
        let key = words.joined().lowercased()
        guard !key.isEmpty else { continue }
        canon[key] = t
        canonNWords[key] = words.count
        canonWords[key] = words
        canonPhonetic[key] = phoneticKeyITEN(key)
        canonicalTermKeys.insert(key)
        if words.count == 1 && key.count >= 6 { hasLongSingleTerm = true }
        maxWords = max(maxWords, words.count)
    }
    for (alias, canonical) in DICT_ALIASES {
        let words = splitTermComponents(alias)
        let k = words.joined().lowercased()
        if !k.isEmpty && canon[k] == nil {
            canon[k] = canonical
            canonNWords[k] = words.count
            canonWords[k] = words
            canonPhonetic[k] = phoneticKeyITEN(k)
        }
        maxWords = max(maxWords, words.count)
    }
    for (alias, canonical) in aliases {
        let cleanAlias = alias.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanCanonical = canonical.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanAlias.isEmpty, !cleanCanonical.isEmpty else { continue }
        let words = splitTermComponents(cleanAlias)
        let k = words.joined().lowercased()
        guard !k.isEmpty else { continue }
        canon[k] = cleanCanonical
        canonNWords[k] = words.count
        canonWords[k] = words
        canonPhonetic[k] = phoneticKeyITEN(k)
        maxWords = max(maxWords, words.count)
    }
    if canon.isEmpty { return text }
    if hasLongSingleTerm { maxWords = max(maxWords, 2) }
    let keys = Array(canon.keys)

    // Pre-index user-dictionary keys eligible for guarded phonetic matching (exclude short acronyms and DICT_ALIASES).
    let phoneticSingleKeys = canonicalTermKeys.filter { key in
        guard canonNWords[key] == 1, let term = canon[key], term.count >= 5 else { return false }
        return !canonPhonetic[key, default: ""].isEmpty
    }
    let phoneticMultiKeys = canonicalTermKeys.filter { (canonNWords[$0] ?? 1) >= 2 }

    func isProtectedCommonOrKnown(_ low: String) -> Bool {
        if FlowLexiconGuard.commonWordsITEN.contains(low) || FUZZY_BLOCKLIST.contains(low) {
            return true
        }
        if knownWords.contains(low) {
            let conf = wordConfidences[low] ?? 1.0
            if conf >= lowConfidenceThreshold || knownPrimaryWords.contains(low) {
                return true
            }
        }
        return false
    }

    func lookupPhoneticSingle(_ low: String) -> String? {
        guard low.count >= 4, !phoneticSingleKeys.isEmpty else { return nil }
        guard !isProtectedCommonOrKnown(low) else { return nil }
        let pkLow = phoneticKeyITEN(low)
        guard pkLow.count >= 4 else { return nil }

        let isOOV = !knownWords.contains(low)
        var bestKey: String? = nil
        var bestScore = -1.0
        var ambiguous = false

        for key in phoneticSingleKeys {
            guard let pkKey = canonPhonetic[key], !pkKey.isEmpty else { continue }
            let exactPK = (pkLow == pkKey)
            let pDist: Int
            if exactPK {
                pDist = 0
            } else if enablePhoneticEditDist1 && isOOV && key.count >= 6 && abs(pkLow.count - pkKey.count) <= 1 {
                let d = editDistance(pkLow, pkKey, maxd: 1)
                if d > 1 { continue }
                pDist = d
            } else {
                continue
            }

            let lenRatio = Double(min(low.count, key.count)) / Double(max(low.count, key.count))
            guard lenRatio >= 0.72 else { continue }
            let sim = charSimilarity(low, key)
            let minSim = pDist == 0 ? 0.55 : 0.62
            guard sim >= minSim else { continue }

            let score = (pDist == 0 ? 10.0 : 5.0) + sim
            if abs(score - bestScore) < 1e-6 {
                ambiguous = true
            } else if score > bestScore {
                bestScore = score
                bestKey = key
                ambiguous = false
            }
        }
        guard let bk = bestKey, !ambiguous else { return nil }
        return canon[bk]
    }

    func lookupSplitPhonetic(_ rawWords: [String]) -> String? {
        guard rawWords.count == 2 else { return nil }
        let w0 = rawWords[0].lowercased()
        let w1 = rawWords[1].lowercased()
        guard w0.count >= 2, w1.count >= 2 else { return nil }
        guard canon[w0] == nil, canon[w1] == nil else { return nil }
        guard !(FlowLexiconGuard.commonWordsITEN.contains(w0) && FlowLexiconGuard.commonWordsITEN.contains(w1)) else {
            return nil
        }

        let joined = w0 + w1
        guard joined.count >= 6, !knownWords.contains(joined) else { return nil }
        let pkJoined = phoneticKeyITEN(joined)
        guard pkJoined.count >= 5 else { return nil }

        let hasUncertainPart = (!FlowLexiconGuard.commonWordsITEN.contains(w0) &&
            (!knownWords.contains(w0) || (wordConfidences[w0] ?? 1.0) < lowConfidenceThreshold))
            || (!FlowLexiconGuard.commonWordsITEN.contains(w1) &&
                (!knownWords.contains(w1) || (wordConfidences[w1] ?? 1.0) < lowConfidenceThreshold))

        var bestKey: String? = nil
        var bestScore = -1.0
        var ambiguous = false

        for key in phoneticSingleKeys where key.count >= 6 {
            guard let pkKey = canonPhonetic[key] else { continue }
            let exactPK = (pkJoined == pkKey)
            let allowExactLong = exactPK && (key.count >= 8 || (key.count == 6 && charSimilarity(joined, key) >= 0.80))
            guard hasUncertainPart || allowExactLong else { continue }

            let pDist: Int
            if exactPK {
                pDist = 0
            } else if enablePhoneticEditDist1 && hasUncertainPart && key.count >= 9 && abs(pkJoined.count - pkKey.count) <= 1 {
                let d = editDistance(pkJoined, pkKey, maxd: 1)
                if d > 1 { continue }
                pDist = d
            } else {
                continue
            }

            let sim = charSimilarity(joined, key)
            let minSim = key.count == 6 ? 0.80 : (pDist == 0 ? 0.65 : 0.72)
            guard sim >= minSim else { continue }

            let score = (pDist == 0 ? 10.0 : 5.0) + sim
            if abs(score - bestScore) < 1e-6 {
                ambiguous = true
            } else if score > bestScore {
                bestScore = score
                bestKey = key
                ambiguous = false
            }
        }
        guard let bk = bestKey, !ambiguous else { return nil }
        return canon[bk]
    }

    func lookupAnchoredMultiWordPhonetic(_ rawWords: [String]) -> String? {
        let n = rawWords.count
        guard n >= 2, !phoneticMultiKeys.isEmpty else { return nil }
        var bestKey: String? = nil
        var bestScore = -1.0
        var ambiguous = false

        for key in phoneticMultiKeys {
            guard canonNWords[key] == n, let termWords = canonWords[key], termWords.count == n else { continue }
            var hasStrongAnchor = false
            var diffCount = 0
            var totalSim = 0.0
            var valid = true

            for (rawW, termW) in zip(rawWords, termWords) {
                let wl = rawW.lowercased()
                let tl = termW.lowercased()
                if wl == tl {
                    if tl.count >= 4 || (n == 2 && tl.count >= 3) {
                        hasStrongAnchor = true
                    }
                    totalSim += 1.0
                    continue
                }
                diffCount += 1
                guard !FlowLexiconGuard.commonWordsITEN.contains(wl), !FUZZY_BLOCKLIST.contains(wl) else {
                    valid = false; break
                }
                let protectedByPrimary = knownPrimaryWords.contains(wl)
                    && (wordConfidences[wl] ?? 1.0) >= lowConfidenceThreshold
                guard !protectedByPrimary else {
                    valid = false; break
                }
                let pkW = phoneticKeyITEN(wl)
                let pkT = phoneticKeyITEN(tl)
                guard abs(pkW.count - pkT.count) <= 1, editDistance(pkW, pkT, maxd: 1) <= 1 else {
                    valid = false; break
                }
                let sim = max(charSimilarity(wl, tl), charSimilarity(pkW, pkT))
                guard sim >= 0.65 else {
                    valid = false; break
                }
                totalSim += sim
            }

            guard valid, hasStrongAnchor, diffCount >= 1 else { continue }
            let avgSim = totalSim / Double(n)
            if abs(avgSim - bestScore) < 1e-6 {
                ambiguous = true
            } else if avgSim > bestScore {
                bestScore = avgSim
                bestKey = key
                ambiguous = false
            }
        }
        guard let bk = bestKey, !ambiguous else { return nil }
        return canon[bk]
    }

    func lookup(_ s: String, rawWords: [String] = [], fuzzy: Bool = true, nwords: Int = 1, previousWord: String? = nil) -> String? {
        let low = s.lowercased()
        if let hit = canon[low] {
            if nwords == 1, !(s.first?.isUppercase ?? false) {
                if AMBIGUOUS_LOWERCASE.contains(low) {
                    return nil
                }
                if low == "safari" {
                    guard let prev = previousWord, SAFARI_BROWSER_PREPOSITIONS.contains(prev) else {
                        return nil
                    }
                }
                if low == "air", let prev = previousWord, AIR_ENGLISH_CONTEXT_WORDS.contains(prev) {
                    return nil
                }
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
            if let anchored = lookupAnchoredMultiWordPhonetic(rawWords) { return anchored }
            if let splitHit = lookupSplitPhonetic(rawWords) { return splitHit }
        }
        if nwords == 1 {
            if let hit = fuzzySingleWord(
                low,
                original: s,
                canon: canon,
                canonNWords: canonNWords,
                knownWords: knownWords,
                wordConfidences: wordConfidences,
                lowConfidenceThreshold: lowConfidenceThreshold
            ) {
                return hit
            }
            if let pHit = lookupPhoneticSingle(low) {
                return pHit
            }
        }
        return nil
    }

    var parts: [String] = []
    let ns = text as NSString
    FlowTextRegex.tokenizer.enumerateMatches(in: text, range: NSRange(location: 0, length: ns.length)) { m, _, _ in
        if let m { parts.append(ns.substring(with: m.range)) }
    }

    let widx = parts.indices.filter { !parts[$0].isEmpty && parts[$0].first!.isLetter }

    enum WindowSeparatorKind {
        case whitespace
        case hyphen
        case commaMultiWord
    }

    func classifySeparators(_ indices: [Int]) -> WindowSeparatorKind? {
        guard indices.count > 1 else { return .whitespace }
        var hasHyphen = false
        var hasComma = false
        for pair in zip(indices, indices.dropFirst()) {
            let separator = parts[(pair.0 + 1)..<pair.1].joined()
            guard !separator.isEmpty else { return nil }
            var commaCount = 0
            for ch in separator {
                if ch == " " || ch == "\t" {
                    continue
                } else if ch == "-" {
                    hasHyphen = true
                } else if ch == "," {
                    commaCount += 1
                    hasComma = true
                } else {
                    return nil
                }
            }
            if commaCount > 1 { return nil }
        }
        if hasHyphen && hasComma { return nil }
        if hasComma { return .commaMultiWord }
        if hasHyphen { return .hyphen }
        return .whitespace
    }

    var spans: [(Int, Int, String)] = []
    var j = 0
    while j < widx.count {
        let i0 = widx[j]
        var run = [i0]
        var k = j + 1
        while parts[i0].count == 1 && k < widx.count && parts[widx[k]].count == 1,
              classifySeparators([run.last!, widx[k]]) == .whitespace {
            run.append(widx[k]); k += 1
        }
        if parts[i0].count == 1 && run.count >= 3 {
            var done = false
            var take = run.count
            while take > 2 {
                let rawRun = run[0..<take].map { parts[$0] }
                let joined = rawRun.joined()
                if let hit = lookup(joined, rawWords: rawRun) {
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
        let prevWord = j > 0 ? parts[widx[j - 1]].lowercased() : nil
        while n > 0 {
            let window = Array(widx[j..<(j + n)])
            guard let sepKind = classifySeparators(window) else { n -= 1; continue }
            let rawWindow = window.map { parts[$0] }
            let joined = rawWindow.joined()
            let joinedLow = joined.lowercased()
            let hit: String?
            switch sepKind {
            case .whitespace:
                hit = lookup(joined, rawWords: rawWindow, nwords: n, previousWord: prevWord)
            case .hyphen:
                hit = lookup(joined, rawWords: rawWindow, fuzzy: false, nwords: n, previousWord: prevWord)
            case .commaMultiWord:
                if n >= 2, canonicalTermKeys.contains(joinedLow), canonNWords[joinedLow] == n {
                    hit = lookup(joined, rawWords: rawWindow, fuzzy: false, nwords: n, previousWord: prevWord)
                } else {
                    hit = nil
                }
            }
            if let hit {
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

private enum SafeASRRescueRegex {
    static let itCues = try! NSRegularExpression(
        pattern: "\\b(?:il|lo|la|le|gli|un|una|uno|del|della|dei|delle|sul|sulla|che|non|abbiamo|ho|hai|sono|annullato|annulliamo|mandato|mandiamo|indirizzo|guarda|metti|leggi|apri|usa|perfezioni|realizzazione|ricordo|grazie|ponte)\\b",
        options: [.caseInsensitive]
    )
    static let itBankingCues = try! NSRegularExpression(
        pattern: "\\b(?:annull\\w*|revoc\\w*|addebit\\w*|contabilizz\\w*|scadenz\\w*|fineco|banca|bonific\\w*|pec|pack)\\b",
        options: [.caseInsensitive]
    )
    static let colabCues = try! NSRegularExpression(
        pattern: "\\b(?:google|gpu|render\\w*|notebook|mac)\\b",
        options: [.caseInsensitive]
    )
    static let itPecPack = try! NSRegularExpression(
        pattern: "\\b(la|una|della|alla|nella|questa|quella|mandare|mandato|mandiamo|inviare|inviato|indirizzo)\\s+(?:pack|pac)\\b",
        options: [.caseInsensitive]
    )
    static let itPecBack = try! NSRegularExpression(
        pattern: "\\b(mandare|mandato|mandiamo|inviare|inviato)\\s+back\\b",
        options: [.caseInsensitive]
    )
    static let itRidRead = try! NSRegularExpression(
        pattern: "\\b(il|un|lo|del|al|sul)\\s+read\\b",
        options: [.caseInsensitive]
    )
    static let suUpwork = try! NSRegularExpression(
        pattern: "\\bsuaporg\\b",
        options: [.caseInsensitive]
    )
    static let appWork = try! NSRegularExpression(
        pattern: "\\bapp\\s*work\\b",
        options: [.caseInsensitive]
    )
    static let sourceAfari = try! NSRegularExpression(
        pattern: "\\bsource\\s+afari\\b",
        options: [.caseInsensitive]
    )
    static let freeCadAll = try! NSRegularExpression(
        pattern: "\\bfree\\s+cad\\b",
        options: [.caseInsensitive]
    )
    static let freeCadGuardedEN = try! NSRegularExpression(
        pattern: "\\bfree\\s+cad\\b(?!(?:\\s+(?:software|program|tool|viewer|app|model)))",
        options: [.caseInsensitive]
    )
    static let kofi = try! NSRegularExpression(
        pattern: "\\bcofai\\b",
        options: [.caseInsensitive]
    )
    static let gpuInColab = try! NSRegularExpression(
        pattern: "\\bleggi\\s+più\\s+in\\s+icon\\s+lab\\b",
        options: [.caseInsensitive]
    )
    static let iconLab = try! NSRegularExpression(
        pattern: "\\bicon\\s+lab\\b",
        options: [.caseInsensitive]
    )
    static let threeJs = try! NSRegularExpression(
        pattern: "\\b3\\s*js\\b",
        options: [.caseInsensitive]
    )
    static let captcha = try! NSRegularExpression(
        pattern: "\\bcapcha\\b",
        options: [.caseInsensitive]
    )
    static let itConAI = try! NSRegularExpression(
        pattern: "\\b(con|dell['’]|nell['’]|all['’]|dall['’]|per\\s+l['’]|usando|tramite|via)\\s+(?:eye|ei)\\b",
        options: [.caseInsensitive]
    )
    static let itFlowDictationCues = try! NSRegularExpression(
        pattern: "\\b(?:modell[oi]|trascrizion\\w*|dettat\\w*|whisper|parakeet|cohere|velocizz\\w*|lento|error[ei]|app)\\b",
        options: [.caseInsensitive]
    )
    static let itFloorToFlow = try! NSRegularExpression(
        pattern: "\\b(con|su|di|in)\\s+floor\\b",
        options: [.caseInsensitive]
    )
    static let macDockCues = try! NSRegularExpression(
        pattern: "\\b(?:web\\s+app|mac\\s*os|icona|finestra|schermo|quittare|barra\\s+del\\s+mac)\\b",
        options: [.caseInsensitive]
    )
    static let itNelDoc = try! NSRegularExpression(
        pattern: "\\b(nel|sul|dal)\\s+doc\\b",
        options: [.caseInsensitive]
    )
    static let itSlashBarra = try! NSRegularExpression(
        pattern: "\\b([A-Za-zÀ-ÿ0-9]+)\\s+barra\\s+([A-Za-zÀ-ÿ0-9]+)\\b",
        options: [.caseInsensitive]
    )
}

/// User-defined regex rescue rule loaded from private `~/.flow/asr-rescues.json`.
public struct FlowCustomRescueRule: Codable, Sendable, Equatable {
    public let pattern: String
    public let replacement: String
    public let requiredTerms: [String]?
    public let requiredCuesPattern: String?
    public let language: String?

    public init(
        pattern: String,
        replacement: String,
        requiredTerms: [String]? = nil,
        requiredCuesPattern: String? = nil,
        language: String? = nil
    ) {
        self.pattern = pattern
        self.replacement = replacement
        self.requiredTerms = requiredTerms
        self.requiredCuesPattern = requiredCuesPattern
        self.language = language
    }
}

/// Applies private user-defined regex rescue rules loaded from local configuration.
public func applyCustomASRRescues(
    _ text: String,
    rules: [FlowCustomRescueRule],
    terms: [String],
    language: String? = nil
) -> String {
    guard !text.isEmpty, !rules.isEmpty else { return text }
    let termSet = Set(terms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }.filter { !$0.isEmpty })
    let resolvedLang = (language ?? FlowLanguage.detect(text))?
        .trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased()
    var out = text
    for rule in rules {
        if let requiredLang = rule.language?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !requiredLang.isEmpty,
           resolvedLang != requiredLang {
            continue
        }
        if let requiredTerms = rule.requiredTerms, !requiredTerms.isEmpty {
            let matchesAny = requiredTerms.contains {
                termSet.contains($0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased())
            }
            if !matchesAny { continue }
        }
        if let cuesPattern = rule.requiredCuesPattern, !cuesPattern.isEmpty {
            guard let cuesRe = try? NSRegularExpression(pattern: cuesPattern, options: [.caseInsensitive]) else {
                continue
            }
            let ns = out as NSString
            if cuesRe.firstMatch(in: out, range: NSRange(location: 0, length: ns.length)) == nil {
                continue
            }
        }
        guard let re = try? NSRegularExpression(pattern: rule.pattern, options: [.caseInsensitive]) else {
            continue
        }
        out = regexReplace(out, re: re, with: rule.replacement)
    }
    return out
}

/// Applies strictly guarded multi-word and domain ASR rescues gated by configured terms and language cues.
public func applySafeASRRescues(_ text: String, terms: [String], language: String? = nil) -> String {
    guard !text.isEmpty else { return text }
    let termSet = Set(terms.map { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() }.filter { !$0.isEmpty })
    func hasTerm(_ key: String) -> Bool { termSet.contains(key) }
    func hasMatch(_ re: NSRegularExpression, in s: String) -> Bool {
        let ns = s as NSString
        return re.firstMatch(in: s, range: NSRange(location: 0, length: ns.length)) != nil
    }

    let resolvedLang = (language ?? FlowLanguage.detect(text))?
        .trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased()
    let hasIT = hasMatch(SafeASRRescueRegex.itCues, in: text)
    let isItalian = (resolvedLang == "it") || hasIT
    let isEnglishPrimary = (resolvedLang == "en") && !hasIT

    var out = text

    if isItalian && !isEnglishPrimary && hasMatch(SafeASRRescueRegex.macDockCues, in: out) {
        out = regexReplace(out, re: SafeASRRescueRegex.itNelDoc, with: "$1 Dock")
    }
    guard !termSet.isEmpty else { return out }

    if hasTerm("pec") && !isEnglishPrimary && isItalian {
        out = regexReplace(out, re: SafeASRRescueRegex.itPecPack, with: "$1 PEC")
        out = regexReplace(out, re: SafeASRRescueRegex.itPecBack, with: "$1 PEC")
    }
    if hasTerm("rid") && isItalian && hasMatch(SafeASRRescueRegex.itBankingCues, in: out) {
        out = regexReplace(out, re: SafeASRRescueRegex.itRidRead, with: "$1 RID")
    }
    if hasTerm("upwork") {
        out = regexReplace(out, re: SafeASRRescueRegex.suUpwork, with: "su Upwork")
        out = regexReplace(out, re: SafeASRRescueRegex.appWork, with: "Upwork")
    }
    if hasTerm("safari") {
        out = regexReplace(out, re: SafeASRRescueRegex.sourceAfari, with: "su Safari")
    }
    if hasTerm("freecad") {
        let re = isEnglishPrimary ? SafeASRRescueRegex.freeCadGuardedEN : SafeASRRescueRegex.freeCadAll
        out = regexReplace(out, re: re, with: "FreeCAD")
    }
    if hasTerm("ko-fi") || hasTerm("kofi") {
        out = regexReplace(out, re: SafeASRRescueRegex.kofi, with: "Ko-fi")
    }
    if hasTerm("colab") {
        out = regexReplace(out, re: SafeASRRescueRegex.gpuInColab, with: "le GPU in Colab")
        if hasMatch(SafeASRRescueRegex.colabCues, in: out) {
            out = regexReplace(out, re: SafeASRRescueRegex.iconLab, with: "in Colab")
        }
    }
    if hasTerm("three.js") {
        out = regexReplace(out, re: SafeASRRescueRegex.threeJs, with: "Three.js")
    }
    if hasTerm("captcha") {
        out = regexReplace(out, re: SafeASRRescueRegex.captcha, with: "CAPTCHA")
    }
    if hasTerm("ai") && !isEnglishPrimary && isItalian {
        out = regexReplace(out, re: SafeASRRescueRegex.itConAI, with: "$1 AI")
    }
    if hasTerm("flow") && !isEnglishPrimary && isItalian && hasMatch(SafeASRRescueRegex.itFlowDictationCues, in: out) {
        out = regexReplace(out, re: SafeASRRescueRegex.itFloorToFlow, with: "$1 Flow")
    }

    return out
}

// MARK: - Fillers and verbal commands

public let FILLER_WORDS = [
    "um", "uh", "hmm", "umm", "uhm", "ehm", "err", "euh", "ähm", "äh", "like like",
]

public let DELETE_SENTINEL = "\u{0}DEL"

/// Verbal commands processed via regex substitution (checked in this order).
/// Common natural expressions in IT/ES/DE ("non cambiare una virgola", "ho due punti di vista",
/// "a capo del progetto", "dos puntos de vista", "ohne komma") are guarded against false replacement.
public let VERBAL_CMDS: [(String, String)] = [
    ("(?:\\b(?:delete that|scratch that|cancel that|cancella|annulla|borra eso|cancela eso|elimina eso|supprime ça|annule ça|efface ça|lösch das|lösche das|abbrechen|удали|отмени|احذف ذلك|امسح)\\b|删除刚才|取消刚才|撤销刚才)", DELETE_SENTINEL),
    ("(?:\\b(?:new paragraph|nuovo paragrafo|nuevo párrafo|nouveau paragraphe|neuer absatz|новый абзац|فقرة جديدة)\\b|新段落|换段)", "\n\n"),
    ("(?:\\b(?:new line|nuova riga|nuova linea|nueva línea|salto de línea|à la ligne|nouvelle ligne|neue zeile|zeilenumbruch|новая строка|سطر جديد)\\b|换行|新行)", "\n"),
    ("(?<!\\b(?:da|essere|stare|mettersi|tornare|torniamo|torna|ricominciare|ricomincia|ripartire|riparte|è|era|sia|andare|va|andiamo)\\s)\\ba capo\\b(?!\\s+(?:di|del|della|dei|degli|delle|dello)\\b)", "\n"),
    ("(?:\\b(?:exclamation mark|punto esclamativo|signo de exclamación|point d'exclamation|ausrufezeichen|восклицательный знак|علامة تعجب)\\b|感叹号)", "!"),
    ("(?:\\b(?:question mark|punto interrogativo|signo de interrogación|point d'interrogation|fragezeichen|вопросительный знак|علامة استفهام)\\b|问号)", "?"),
    ("(?:\\b(?:ellipsis|punti di sospensione|puntos suspensivos|points de suspension|auslassungspunkte|многоточие|نقاط الحذف)\\b|省略号)", "\u{2026}"),
    ("\\b(em dash|trattino lungo|raya larga|tiret cadratin|gedankenstrich|длинное тире|شرطة)\\b", "\u{2014}"),
    ("(?:\\b(?:open parenthesis|apri parentesi|abrir paréntesis|ouvrir parenthèse|klammer auf|открыть скобку|قوس مفتوح)\\b|左括号)", "("),
    ("(?:\\b(?:close parenthesis|chiudi parentesi|cerrar paréntesis|fermer parenthèse|klammer zu|закрыть скобку|قوس مغلق)\\b|右括号)", ")"),
    ("\\b(open quote|virgolette aperte|abrir comillas|guillemet ouvert|anführungszeichen auf|открыть кавычки|فتح اقتباس)\\b", "\u{201C}"),
    ("\\b(close quote|virgolette chiuse|cerrar comillas|guillemet fermé|anführungszeichen zu|закрыть кавычки|إغلاق اقتباس)\\b", "\u{201D}"),
    ("(?:\\b(?:semicolon|punto e virgola|punto y coma|point-virgule|semikolon|strichpunkt|точка с запятой|فاصلة منقوطة)\\b|分号)", ";"),
    ("(?:\\b(?:colon|deux points|doppelpunkt|двоеточие|نقطتان)\\b|冒号)", ":"),
    ("(?<!\\b(?:tengo|tiene|tienen|son|eran|faltan|con|de|a|estos|esos|otros|solo|al menos)\\s)\\bdos puntos\\b(?!\\s+(?:de|para|en|por|que|a)\\b)", ":"),
    ("(?<!\\b(?:ho|ha|hai|abbiamo|hanno|sono|erano|mancano|con|di|questi|quelli|altri|soli|ben|almeno|circa)\\s)\\bdue punti\\b(?!\\s+(?:di|per|in|su|che|a|da|tra|fra|percentuali|base)\\b)", ":"),
    ("(?:\\b(?:punto fermo|punto final|punto y seguido|satzende|точка|نقطة)\\b|句号)", "."),
    ("(?<!\\b(?:una|la|della|senza|di|alcuna|nessuna|quella|questa)\\s)\\bvirgola\\b", ","),
    ("(?<!\\b(?:kein|ohne|ein|das|mit|nach|vor)\\s)\\bkomma\\b", ","),
    ("(?:\\b(?:запятая|فاصلة)\\b|逗号)", ","),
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

private let STRAY_MID_CAPS: Set<String> = [
    "Per", "Che", "Con", "Del", "Della", "Degli", "Delle", "Nel", "Nella",
    "Sul", "Sulla", "Tra", "Fra", "Una", "Uno", "Gli", "Non",
    "The", "And", "For", "With", "From", "That", "This", "Into", "Because", "Where", "When",
]

private let LABEL_NOUNS_BEFORE_A: Set<String> = [
    "grade", "type", "plan", "option", "vitamin", "model", "size", "class",
    "part", "section", "letter", "series", "studio", "tier", "group", "team",
    "side", "list", "point", "version", "phase", "track", "mode", "level",
    "category", "format", "paper", "battery", "column", "row", "zone", "block",
    "node", "path", "test", "variant",
]

/// Lowercases unambiguous TitleCase IT/EN function words and pause-split short articles/prepositions
/// mis-capitalized mid-sentence immediately after an all-lowercase preceding word.
public func normalizeMidSentenceStrayCaps(_ input: String) -> String {
    guard !input.isEmpty else { return input }
    var out = input
    for _ in 0..<3 {
        var next = regexReplace(out, re: FlowTextRegex.midSentenceStrayCap) { match, ns in
            let prev = ns.substring(with: match.range(at: 1))
            let word = ns.substring(with: match.range(at: 2))
            guard STRAY_MID_CAPS.contains(word) else {
                return ns.substring(with: match.range)
            }
            return prev + " " + word.lowercased()
        }
        next = regexReplace(next, re: FlowTextRegex.midSentenceStrayShortWord) { match, ns in
            let prev = ns.substring(with: match.range(at: 1))
            let word = ns.substring(with: match.range(at: 2))
            if word == "A" {
                let prevBare = prev.trimmingCharacters(in: CharacterSet(charactersIn: ",")).lowercased()
                if LABEL_NOUNS_BEFORE_A.contains(prevBare) {
                    return ns.substring(with: match.range)
                }
            }
            return prev + " " + word.lowercased()
        }
        if next == out { break }
        out = next
    }
    return out
}

/// Collapse aborted false-start restarts (e.g. "fammi un pd fammi un html" -> "fammi un html"),
/// 2-word immediate phrase stutters (e.g. "to do to do" -> "to do"),
/// and immediate function-word stutters (e.g. "in in poco" -> "in poco").
public func stripSpeechStutters(_ input: String) -> String {
    guard !input.isEmpty else { return input }
    var out = input
    for _ in 0..<4 {
        let next = regexReplace(out, re: FlowTextRegex.abortedFalseStart) { match, ns in
            let repeated = ns.substring(with: match.range(at: 1))
            let middle = ns.substring(with: match.range(at: 2))
            if ABORTED_FRAGMENT_BLOCKLIST.contains(middle.lowercased()) {
                return ns.substring(with: match.range)
            }
            return repeated
        }
        if next == out { break }
        out = next
    }
    for _ in 0..<4 {
        let next = regexReplace(out, re: FlowTextRegex.twoWordStutter) { match, ns in
            let phrase = ns.substring(with: match.range(at: 1))
            let words = phrase.split(whereSeparator: { $0.isWhitespace })
            if words.count == 2, words[0].lowercased() == words[1].lowercased() {
                return ns.substring(with: match.range)
            }
            return phrase
        }
        if next == out { break }
        out = next
    }
    for _ in 0..<4 {
        let next = regexReplace(out, re: FlowTextRegex.functionWordStutter) { match, ns in
            ns.substring(with: match.range(at: 1))
        }
        if next == out { break }
        out = next
    }
    return out
}

private func shouldCapitalizeToken(_ word: String) -> Bool {
    guard let first = word.first, first.isLetter, first.isLowercase else { return false }
    if word.contains("://") || word.contains("@") || word.contains("/") {
        return false
    }
    let chars = Array(word)
    if chars.count >= 2 {
        for i in 1..<chars.count {
            if chars[i].isUppercase {
                return false
            }
            if chars[i] == "." && i + 1 < chars.count && chars[i + 1].isLetter {
                return false
            }
        }
    }
    return true
}

/// Safely capitalizes the leading sentence token (preserving leading whitespace and opening quotes)
/// without altering camelCase brands (`iOS`), domains (`example.com`), URLs, or handles.
public func capitalizeLeadingSentenceIfSafe(_ text: String) -> String {
    guard !text.isEmpty else { return text }
    var idx = text.startIndex
    while idx < text.endIndex {
        let ch = text[idx]
        if ch.isWhitespace || ch == "\"" || ch == "'" || ch == "(" || ch == "[" || ch == "\u{201C}" || ch == "\u{00AB}" {
            idx = text.index(after: idx)
        } else {
            break
        }
    }
    guard idx < text.endIndex else { return text }
    var endIdx = idx
    while endIdx < text.endIndex && !text[endIdx].isWhitespace {
        endIdx = text.index(after: endIdx)
    }
    let token = String(text[idx..<endIdx])
    guard shouldCapitalizeToken(token) else { return text }
    let nextIdx = text.index(after: idx)
    return String(text[..<idx]) + String(text[idx]).uppercased() + String(text[nextIdx...])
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
            .trimmingCharacters(in: CharacterSet(charactersIn: ".!?…。！？"))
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
        text = stripSpeechStutters(text)
    }

    // 3. Normalize whitespace (preserve intentional newlines)
    text = text.split(separator: "\n", omittingEmptySubsequences: false)
        .map { $0.split(separator: " ", omittingEmptySubsequences: true).joined(separator: " ") }
        .joined(separator: "\n")

    text = regexReplace(text, re: FlowTextRegex.spaceBeforePunct, with: "$1")
    text = regexReplace(text, re: FlowTextRegex.spaceAfterOpenParen, with: "$1")
    text = regexReplace(text, re: FlowTextRegex.spaceBeforeCloseParen, with: "$1")

    // 4. Capitalize after sentence-ending punctuation and fix stray mid-sentence caps
    text = regexReplace(text, re: FlowTextRegex.capitalizeAfterSentence) { m, ns in
        let sep = ns.substring(with: m.range(at: 1))
        let token = ns.substring(with: m.range(at: 2))
        guard shouldCapitalizeToken(token), let first = token.first else {
            return sep + token
        }
        return sep + String(first).uppercased() + token.dropFirst()
    }
    text = normalizeMidSentenceStrayCaps(text)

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

private let ITALIAN_SLASH_LEFT_BLOCKLIST: Set<String> = [
    "la", "una", "questa", "quella", "sulla", "nella", "alla", "della", "dalla",
    "con", "senza", "ogni", "altra", "nuova", "prima", "seconda",
    "di", "a", "da", "in", "su", "per", "tra", "fra", "e", "o",
    "il", "lo", "un", "uno",
]

private let ITALIAN_SLASH_RIGHT_BLOCKLIST: Set<String> = [
    "di", "del", "della", "dei", "degli", "delle", "dello",
    "in", "su", "a", "da", "per", "con", "che",
    "spaziatrice", "laterale", "superiore", "inferiore", "menu", "menù",
    "alta", "bassa", "lunga", "corta", "nera", "bianca", "rossa", "verde", "blu",
    "orizzontale", "verticale", "strumenti", "indirizzo", "ricerca", "titolo",
    "stato", "applicazioni",
]

/// Converts spoken Italian `X barra Y` to `X/Y` while guarding physical/UI "barra" phrases.
public func applyItalianSlashITN(_ text: String) -> String {
    guard !text.isEmpty else { return text }
    var out = text
    for _ in 0..<4 {
        let next = regexReplace(out, re: SafeASRRescueRegex.itSlashBarra) { match, ns in
            let left = ns.substring(with: match.range(at: 1))
            let right = ns.substring(with: match.range(at: 2))
            if ITALIAN_SLASH_LEFT_BLOCKLIST.contains(left.lowercased())
                || ITALIAN_SLASH_RIGHT_BLOCKLIST.contains(right.lowercased()) {
                return ns.substring(with: match.range)
            }
            return "\(left)/\(right)"
        }
        if next == out { break }
        out = next
    }
    return out
}

/// Applies Inverse Text Normalization for spoken numbers, ordinals, and currencies.
/// Bundled NeMo ITN does not support Italian, so NeMo ITN runs for English ("en")
/// while Italian ("it") uses guarded lightweight slash normalization (`barra -> /`).
public func applySmartITN(_ text: String, language: String?, enabled: Bool) -> String {
    guard enabled, !text.isEmpty else { return text }
    let resolved = (language ?? FlowLanguage.detect(text))?
        .trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased()
    if resolved == "it" {
        return applyItalianSlashITN(text)
    }
    guard resolved == "en", TextNormalizer.shared.isNativeAvailable else { return text }
    return TextNormalizer.shared.normalizeSentence(
        text,
        maxSpanTokens: 16,
        smallNumbersAsWords: true
    )
}
