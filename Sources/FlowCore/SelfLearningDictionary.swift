import Foundation

/// Single observed user edit pair between pasted dictation and settled text field contents.
public struct LearnedCorrectionCandidate: Equatable, Hashable, Sendable {
    public let wrong: String
    public let right: String

    public init(wrong: String, right: String) {
        self.wrong = wrong
        self.right = right
    }
}

/// Persisted self-learned correction entry stored in SQLite.
public struct LearnedCorrectionRecord: Equatable, Sendable, Identifiable {
    public let id: Int64
    public let wrong: String
    public let right: String
    public let count: Int
    public let lastSeen: String
    public let status: String

    public init(id: Int64, wrong: String, right: String, count: Int, lastSeen: String, status: String) {
        self.id = id
        self.wrong = wrong
        self.right = right
        self.count = count
        self.lastSeen = lastSeen
        self.status = status
    }
}

/// Pure word-level diff detector extracting high-confidence manual corrections made shortly
/// after pasting (e.g. `Fuligno -> Foligno`, `si stava -> sistema`, `z dl -> ZTL`).
public enum SelfLearningDiff: Sendable {
    private enum Op {
        case match
        case substitute(Int, Int)
        case delete(Int)
        case insert(Int)
    }

    public static func extractEdits(
        pasted: String,
        observed: String,
        maxEdits: Int = 3
    ) -> [LearnedCorrectionCandidate] {
        let pTokens = tokenize(pasted)
        let oTokens = tokenize(observed)
        guard !pTokens.isEmpty, !oTokens.isEmpty else { return [] }
        guard pTokens.count <= 160 else { return [] }

        guard let slice = locateBestWindow(pTokens: pTokens, oTokens: oTokens) else {
            return []
        }

        // Single-word paste can only be verified safely if surrounding field matched cleanly.
        if pTokens.count == 1 && slice.count > 2 { return [] }

        let edits = alignEdits(pasted: pTokens, observed: slice)
        guard !edits.isEmpty, edits.count <= maxEdits else { return [] }

        var results: [LearnedCorrectionCandidate] = []
        var seen: Set<String> = []
        for cand in edits {
            guard isPlausibleCorrection(wrong: cand.wrong, right: cand.right) else { continue }
            let key = "\(cand.wrong.lowercased())|\(cand.right)"
            if seen.insert(key).inserted {
                results.append(cand)
            }
        }
        return results
    }

    private static func tokenize(_ s: String) -> [String] {
        let punct = CharacterSet.punctuationCharacters.union(.symbols)
        return s.split(whereSeparator: { $0.isWhitespace || $0.isNewline })
            .map { String($0).trimmingCharacters(in: punct) }
            .filter { !$0.isEmpty }
    }

    private static func locateBestWindow(pTokens: [String], oTokens: [String]) -> [String]? {
        if oTokens.count <= pTokens.count + 4 {
            // Short field containing just the pasted text (plus up to small delta).
            if pTokens.count == 1 && oTokens.count <= 2 {
                return oTokens
            }
        }

        let lowP = pTokens.map { $0.lowercased() }
        let lowO = oTokens.map { $0.lowercased() }

        // Require at least one anchor token on left or right to align inside a larger document.
        var startIdx = 0
        if lowO.count > lowP.count {
            let firstAnchor = lowP[0]
            var bestStart: Int? = nil
            var bestScore = 0
            for i in 0..<(lowO.count) {
                let end = min(lowO.count, i + lowP.count + 3)
                let window = lowO[i..<end]
                var hits = 0
                for tok in Set(lowP) where window.contains(tok) { hits += 1 }
                if lowO[i] == firstAnchor { hits += 2 }
                if hits > bestScore {
                    bestScore = hits
                    bestStart = i
                }
            }
            let minAnchorHits = max(2, lowP.count / 2)
            guard let foundStart = bestStart, bestScore >= minAnchorHits else { return nil }
            startIdx = foundStart
        }

        let maxWindowLen = min(oTokens.count - startIdx, pTokens.count + 4)
        var slice = Array(oTokens[startIdx..<(startIdx + maxWindowLen)])

        // Trim trailing extra tokens from the field that follow the pasted last word.
        if let lastP = lowP.last, slice.count > pTokens.count {
            if let anchorEnd = slice.lastIndex(where: { $0.lowercased() == lastP }),
               anchorEnd + 1 >= max(1, pTokens.count - 2) {
                slice = Array(slice[0...anchorEnd])
            } else {
                slice = Array(slice.prefix(pTokens.count))
            }
        }
        return slice.isEmpty ? nil : slice
    }

    private static func alignEdits(pasted: [String], observed: [String]) -> [LearnedCorrectionCandidate] {
        let m = pasted.count
        let n = observed.count
        var dp = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)
        for i in 0...m { dp[i][0] = i }
        for j in 0...n { dp[0][j] = j }

        for i in 1...m {
            for j in 1...n {
                if pasted[i - 1] == observed[j - 1] {
                    dp[i][j] = dp[i - 1][j - 1]
                } else {
                    dp[i][j] = min(dp[i - 1][j - 1] + 1, min(dp[i - 1][j] + 1, dp[i][j - 1] + 1))
                }
            }
        }

        var ops: [Op] = []
        var i = m, j = n
        while i > 0 || j > 0 {
            if i > 0 && j > 0 && pasted[i - 1] == observed[j - 1] {
                ops.append(.match)
                i -= 1; j -= 1
            } else if i > 0 && j > 0 && dp[i][j] == dp[i - 1][j - 1] + 1 {
                ops.append(.substitute(i - 1, j - 1))
                i -= 1; j -= 1
            } else if i > 0 && (j == 0 || dp[i][j] == dp[i - 1][j] + 1) {
                ops.append(.delete(i - 1))
                i -= 1
            } else {
                ops.append(.insert(j - 1))
                j -= 1
            }
        }
        ops.reverse()

        // Group adjacent non-match operations into compact spans (supports 1->1, 2->1, 1->2).
        var candidates: [LearnedCorrectionCandidate] = []
        var idx = 0
        while idx < ops.count {
            if case .match = ops[idx] { idx += 1; continue }
            var wrongIdx: [Int] = []
            var rightIdx: [Int] = []
            while idx < ops.count {
                switch ops[idx] {
                case .match:
                    break
                case .substitute(let pi, let oj):
                    wrongIdx.append(pi); rightIdx.append(oj)
                    idx += 1; continue
                case .delete(let pi):
                    wrongIdx.append(pi)
                    idx += 1; continue
                case .insert(let oj):
                    rightIdx.append(oj)
                    idx += 1; continue
                }
                break
            }
            // Ignore pure deletions/insertions or multi-word rewrites.
            guard (1...2).contains(wrongIdx.count), (1...2).contains(rightIdx.count) else { continue }
            let wrong = wrongIdx.map { pasted[$0] }.joined(separator: " ")
            let right = rightIdx.map { observed[$0] }.joined(separator: " ")
            // Skip mere case-only edits on token 0 (sentence initial capitalization).
            if wrongIdx.first == 0 && wrong.lowercased() == right.lowercased() &&
               !right.dropFirst().contains(where: \.isUppercase) {
                continue
            }
            candidates.append(LearnedCorrectionCandidate(wrong: wrong, right: right))
        }
        return candidates
    }

    private static func isPlausibleCorrection(wrong: String, right: String) -> Bool {
        guard wrong != right else { return false }
        guard wrong.count >= 2, wrong.count <= 32, right.count >= 2, right.count <= 32 else { return false }
        guard wrong.contains(where: \.isLetter), right.contains(where: \.isLetter) else { return false }

        // Exact case upgrade (e.g. beeper -> Beeper, ztl -> ZTL)
        if wrong.lowercased() == right.lowercased() {
            return right.contains(where: \.isUppercase)
        }

        // Compare joined lowercase forms to catch space-split ASR mistakes ("si stava" -> "sistema", "z dl" -> "ZTL")
        let lw = wrong.lowercased().replacingOccurrences(of: " ", with: "")
        let lr = right.lowercased().replacingOccurrences(of: " ", with: "")
        let sim = similarity(lw, lr)
        if sim >= 0.45 { return true }
        // Very short acronyms/splits where first and last chars match cleanly (e.g. "zdl" vs "ztl")
        if lw.count <= 4 && lr.count <= 4 && lw.first == lr.first && sim >= 0.33 {
            return true
        }
        return false
    }

    private static func similarity(_ a: String, _ b: String) -> Double {
        let ca = Array(a), cb = Array(b)
        let maxLen = max(ca.count, cb.count)
        guard maxLen > 0 else { return 0 }
        var prev = Array(0...cb.count)
        for i in 1...ca.count {
            var cur = [Int](repeating: 0, count: cb.count + 1)
            cur[0] = i
            for j in 1...cb.count {
                let cost = ca[i - 1] == cb[j - 1] ? 0 : 1
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            }
            prev = cur
        }
        return 1.0 - Double(prev[cb.count]) / Double(maxLen)
    }

    /// Guarded check ensuring only clean, non-destructive user corrections are auto-promoted into `user_aliases`.
    public static func isSafeToAutoPromote(
        wrong: String,
        right: String,
        knownWords: Set<String> = [],
        userDictionary: [String] = []
    ) -> Bool {
        let wTrim = wrong.trimmingCharacters(in: .whitespacesAndNewlines)
        let rTrim = right.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !wTrim.isEmpty, !rTrim.isEmpty, wTrim != rTrim else { return false }

        let wLow = wTrim.lowercased()
        let wrongWords = wTrim.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        let rightWords = rTrim.split(whereSeparator: { $0.isWhitespace }).map(String.init)

        // Pure case upgrade (e.g. "beeper" -> "Beeper", "flow" -> "Flow").
        if wLow == rTrim.lowercased() {
            guard rTrim.contains(where: \.isUppercase) else { return false }
            if FlowLexiconGuard.commonWordsITEN.contains(wLow) {
                return userDictionary.contains(rTrim)
            }
            return wTrim.count >= 3 || wrongWords.count > 1
        }

        if wrongWords.count == 1 && wTrim.count < 3 {
            return false
        }

        // Reject accidental cursor-split corruption (e.g. "modelli" -> "mo delli").
        if wrongWords.count == 1 && rightWords.count >= 2 && !userDictionary.contains(rTrim) {
            for part in rightWords {
                let lowPart = part.lowercased()
                if part.count < 3 || !knownWords.contains(lowPart) {
                    return false
                }
            }
        }

        // Never allow an ordinary valid Italian/English word to be auto-rewritten by an alias.
        if wrongWords.count == 1 {
            if FlowLexiconGuard.commonWordsITEN.contains(wLow) || knownWords.contains(wLow) {
                return false
            }
        } else if wrongWords.allSatisfy({ FlowLexiconGuard.commonWordsITEN.contains($0.lowercased()) || knownWords.contains($0.lowercased()) }) {
            // Allow known multi-word ASR split only if target is explicitly in userDictionary and one side is clearly non-phrase-like?
            // Safer: only block when NOT in userDictionary, except pure acronyms/brands won't have all valid common words anyway.
            if !userDictionary.contains(rTrim) {
                return false
            }
        }

        return isPlausibleCorrection(wrong: wTrim, right: rTrim)
    }
}
