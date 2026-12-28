import XCTest
@testable import FlowCore

/// Cases taken from the real dictation history in ~/.flow/flow.sqlite, so a
/// regression here is a regression Shaun would actually hit.
final class DictionaryCorrectionTests: XCTestCase {
    private let terms = [
        "Graziella", "Braccialini", "Carrelli", "Beeper", "Hermes", "Subito",
        "Codex", "ChatGPT", "showroom", "gioielleria", "Sara Nocentini",
        "Porsche", "eToro", "iPhone", "Python", "Flow", "AIR",
    ]

    private func fix(_ s: String) -> String {
        correctDictionaryTerms(s, terms: terms)
    }

    func testFuzzyFixesRealAsrMisspellings() {
        XCTAssertEqual(fix("mandalo a Graciella"), "mandalo a Graziella")
        XCTAssertEqual(fix("scrivi su beper."), "scrivi su Beeper.")
        XCTAssertEqual(fix("chiedi a chatGPD"), "chiedi a ChatGPT")
        XCTAssertEqual(fix("mandalo a Sarrano Centini"), "mandalo a Sara Nocentini")
        XCTAssertEqual(fix("mandalo a saranno centini"), "mandalo a Sara Nocentini")
    }

    func testDoesNotRewriteOrdinaryItalianWords() {
        // "carrello" (shopping cart) is one edit from the name "Carrelli" and
        // was rewritten 8 times across the real history before it was blocked.
        XCTAssertEqual(fix("aggiungi al carrello"), "aggiungi al carrello")
        XCTAssertEqual(fix("svuota il carrello."), "svuota il carrello.")
        XCTAssertEqual(fix("ordinare carrelli omologabili"), "ordinare carrelli omologabili")
        // "subito" the adverb must not become the marketplace.
        XCTAssertEqual(fix("fallo subito per favore"), "fallo subito per favore")
        // ...but the marketplace, written as such, still canonicalises.
        XCTAssertEqual(fix("l'ho messo su Subito"), "l'ho messo su Subito")
        // A jeweller is not a jewellery shop.
        XCTAssertEqual(fix("ho parlato col gioielliere"), "ho parlato col gioielliere")
    }

    func testKeepsSentenceInitialCapitalOnLowercaseTerms() {
        XCTAssertEqual(fix("Showroom aperto domani."), "Showroom aperto domani.")
    }

    func testPreservesFirmaWithFigmaInDictionary() {
        let dictionary = terms + ["Figma"]
        let phrase = "Era un errore nella firma dell'app introdotto dal mio aggiornamento."
        XCTAssertEqual(correctDictionaryTerms(phrase, terms: dictionary), phrase)
        XCTAssertEqual(correctDictionaryTerms("Firma il documento.", terms: dictionary),
                       "Firma il documento.")
        XCTAssertEqual(correctDictionaryTerms("La firma in Figma.", terms: dictionary),
                       "La firma in Figma.")
        XCTAssertEqual(correctDictionaryTerms("apro figma", terms: dictionary), "apro Figma")
    }

    func testExactAndAliasCorrectionsStillWork() {
        XCTAssertEqual(fix("uso parakit oggi"), "uso Parakeet oggi")
        XCTAssertEqual(correctDictionaryTerms("vado in shoom.", terms: terms, aliases: ["shoom": "showroom"]), "vado in showroom.")
        XCTAssertEqual(correctDictionaryTerms("la toielleria è chiusa", terms: terms, aliases: ["toielleria": "gioielleria"]), "la gioielleria è chiusa")
        XCTAssertEqual(fix("parliamo di codex oggi"), "parliamo di Codex oggi")
    }
    func testDictionaryDoesNotConsumePunctuationNumbersOrNewlines() {
        let dictionary = terms + ["Apple Silicon", "Qwen"]
        for phrase in ["Apple 123 Silicon", "Apple. Silicon", "Apple\nSilicon", "q 2 w 3 e 4 n"] {
            XCTAssertEqual(correctDictionaryTerms(phrase, terms: dictionary), phrase, phrase)
        }
        XCTAssertEqual(correctDictionaryTerms("apple silicon", terms: dictionary), "Apple Silicon")
        XCTAssertEqual(correctDictionaryTerms("q w e n", terms: dictionary), "Qwen")
    }

    func testDoesNotTurnEnglishCodesIntoCodex() {
        XCTAssertEqual(correctDictionaryTerms("Look for these two codes", terms: terms),
                       "Look for these two codes")
    }

    func testAmbiguousFuzzyMatchesPreserveTheSpokenWord() {
        XCTAssertEqual(correctDictionaryTerms("beoper", terms: ["Beeper", "Beaper"]), "beoper")
        XCTAssertEqual(correctDictionaryTerms("sara nocentoni", terms: ["Sara Nocentini", "Sara Nocentani"]),
                       "sara nocentoni")
        XCTAssertEqual(correctDictionaryTerms("livelli A B C D", terms: terms), "livelli A B C D")
    }

    func testCustomAliasesReplaceConfiguredTermsAndSuppressRedundantSuggestions() {
        let aliases = [
            "claudio": "Claude",
            "graziella green": "Graziella Green Power",
        ]
        XCTAssertEqual(
            correctDictionaryTerms("chiedi a claudio domani", terms: terms, aliases: aliases),
            "chiedi a Claude domani"
        )
        XCTAssertEqual(
            correctDictionaryTerms("progetto graziella green oggi", terms: terms, aliases: aliases),
            "progetto Graziella Green Power oggi"
        )

        let transcripts = [
            "Oggi sento Claudio e AcmeCorp in ufficio.",
            "Poi chiamo Claudio e AcmeCorp domani.",
            "Confermo Claudio e AcmeCorp subito.",
        ]
        let suggestions = suggestDictionaryTerms(
            from: transcripts,
            existing: terms,
            aliases: aliases,
            minOccurrences: 3
        )
        XCTAssertEqual(suggestions.map(\.term), ["AcmeCorp"])
    }

    func testParakeetPrecisionImprovementsForExtendedNamesAndContextualAIR() {
        let dictionary = terms + ["Nathalie"]
        XCTAssertEqual(
            correctDictionaryTerms("Per Natali allora fammi una selezione di orecchini air", terms: dictionary),
            "Per Nathalie allora fammi una selezione di orecchini AIR"
        )
        XCTAssertEqual(
            correctDictionaryTerms("Breathe fresh air in the air outside", terms: dictionary),
            "Breathe fresh air in the air outside"
        )
    }

    func testSafeNonWordASRAliasesFixItalianRealErrors() {
        XCTAssertEqual(fix("quando arriva l'addevito del mese"), "quando arriva l'addebito del mese")
        XCTAssertEqual(fix("verifica permessi z dl"), "verifica permessi ZTL")
        XCTAssertEqual(fix("progetto Blacciarini finito"), "progetto Braccialini finito")
    }

    @MainActor
    func testRealHistoryFalsePositivePhrasesAreUntouched() {
        let realDictionary = terms + ["PEC", "Fineco", "eToro", "KYC"]
        let phrases = [
            "Poi che altro potremmo preparare per fidanzata per aiutarla a studiare queste cose?",
            "Se usi l'email aziendale è perché hanno fatto il profilo aziendale di chat per quello.",
            "Quando hanno passato tutti i check da entrambi gli agenti per correttezza.",
            "Tutto ciò che la può aiutare nel metodo di studio.",
            "Scusa, ma non c'era nessun documento della nonna nella cartella KYC?",
        ]
        for phrase in phrases {
            XCTAssertEqual(correctDictionaryTerms(phrase, terms: realDictionary), phrase)
            let lex = FlowLexiconGuard.knownWords(
                in: FlowLexiconGuard.extractUniqueWords(from: phrase),
                primaryLanguage: "it"
            )
            XCTAssertEqual(
                correctDictionaryTerms(
                    phrase,
                    terms: realDictionary,
                    knownWords: lex.anyLanguage,
                    knownPrimaryWords: lex.primaryOnly
                ),
                phrase
            )
        }
    }

    @MainActor
    func testMultilingualPhoneticAndSplitRescuesAndPrimaryLanguageProtection() {
        let phoneticDict = terms + ["Korisame", "Gioele", "Antigravity", "Braccialini", "Fineco", "Hugging Face"]
        let cases: [(input: String, expected: String)] = [
            ("scrivi a Corisame oggi", "scrivi a Korisame oggi"),
            ("chiama Joele domani", "chiama Gioele domani"),
            ("apri anti graviti subito", "apri Antigravity subito"),
            ("borsa braccia lini nuova", "borsa Braccialini nuova"),
            ("quando di solito arriva la fine eco", "quando di solito arriva la Fineco"),
        ]
        for (input, expected) in cases {
            let lex = FlowLexiconGuard.knownWords(
                in: FlowLexiconGuard.extractUniqueWords(from: input),
                primaryLanguage: "it"
            )
            XCTAssertEqual(
                correctDictionaryTerms(
                    input,
                    terms: phoneticDict,
                    knownWords: lex.anyLanguage,
                    knownPrimaryWords: lex.primaryOnly
                ),
                expected
            )
        }

        // Italian primary sentence with English misheard words ("Aging Face") rescues "Hugging Face".
        let itMixed = "Aging Face è loggato su Safari, quindi puoi fare tutto da solo."
        let lexIt = FlowLexiconGuard.knownWords(
            in: FlowLexiconGuard.extractUniqueWords(from: itMixed),
            primaryLanguage: "it"
        )
        XCTAssertEqual(
            correctDictionaryTerms(
                itMixed,
                terms: phoneticDict,
                knownWords: lexIt.anyLanguage,
                knownPrimaryWords: lexIt.primaryOnly
            ),
            "Hugging Face è loggato su Safari, quindi puoi fare tutto da solo."
        )

        // English primary sentence with valid English "aging" must NOT be rewritten to "Hugging Face".
        let enValid = "The aging face looks tired."
        let lexEn = FlowLexiconGuard.knownWords(
            in: FlowLexiconGuard.extractUniqueWords(from: enValid),
            primaryLanguage: "en"
        )
        XCTAssertEqual(
            correctDictionaryTerms(
                enValid,
                terms: phoneticDict,
                knownWords: lexEn.anyLanguage,
                knownPrimaryWords: lexEn.primaryOnly
            ),
            enValid
        )
    }

    @MainActor
    func testPauseSplitStrayShortCapsAndPontevecchioRoomingRescues() {
        XCTAssertEqual(
            normalizeMidSentenceStrayCaps("as you said, A file for the Italian AI tells"),
            "as you said, a file for the Italian AI tells"
        )
        XCTAssertEqual(
            normalizeMidSentenceStrayCaps("per esempio, Per fare"),
            "per esempio, per fare"
        )
        XCTAssertEqual(
            normalizeMidSentenceStrayCaps("Grade A quality"),
            "Grade A quality"
        )
        XCTAssertEqual(
            normalizeMidSentenceStrayCaps("vado a La Spezia"),
            "vado a La Spezia"
        )
        XCTAssertEqual(
            normalizeMidSentenceStrayCaps("pass to A Team"),
            "pass to A Team"
        )

        let hotelDict = terms + ["Graziella Pontevecchio", "Pontevecchio", "rooming list"]
        let input = "in Gracella Bontevecchio"
        let lex = FlowLexiconGuard.knownWords(
            in: FlowLexiconGuard.extractUniqueWords(from: input),
            primaryLanguage: "en"
        )
        XCTAssertEqual(
            correctDictionaryTerms(
                input,
                terms: hotelDict,
                knownWords: lex.anyLanguage,
                knownPrimaryWords: lex.primaryOnly
            ),
            "in Graziella Pontevecchio"
        )
    }

    @MainActor
    func testLast100HyphenCommaCollapseAndSafeASRRescuesWithoutRegressions() {
        let expandedDict = terms + [
            "Al-Haddad", "Antigravity", "Karim Saleh Jaouad", "Agent Wake", "Upwork",
            "Riminiwood", "FreeCAD", "Colab", "Ko-fi", "Blender", "Three.js", "Safari",
            "GT3RS", "Graziella Braccialini", "Graziella Pontevecchio", "CAPTCHA", "AI",
            "Vulto", "PEC", "RID",
        ]

        // Hyphen exact matches + comma collapse only on explicit multi-word dictionary phrase
        XCTAssertEqual(correctDictionaryTerms("puoi usare anti-gravity e al-Haddad", terms: expandedDict), "puoi usare Antigravity e Al-Haddad")
        XCTAssertEqual(correctDictionaryTerms("dona su ko-fi", terms: expandedDict), "dona su Ko-fi")
        XCTAssertEqual(correctDictionaryTerms("Allora, Karim, Saleh, Jaouad fai doppia", terms: expandedDict), "Allora, Karim Saleh Jaouad fai doppia")
        let separateGuests = "Poi per Hanan, Serena, Corinne, Eleonora, Sara, Shaun, Giacomo, le camere sono confermate."
        XCTAssertEqual(correctDictionaryTerms(separateGuests, terms: expandedDict), separateGuests)

        // Domain and code-switch ASR rescues (generic built-in rules)
        let positiveCases: [(input: String, lang: String?, mustContain: [String])] = [
            ("Abbiamo annullato il read e mandato una pack su Safari.", "it", ["il RID", "una PEC", "su Safari"]),
            ("Apri App Work che ho aperto Source Afari, poi per CAD usi free CAD.", "it", ["Upwork", "su Safari", "FreeCAD"]),
            ("Ma Suaporg funziona come Appwork?", "it", ["su Upwork", "Upwork"]),
            ("Metti il link al mio cofai.", "it", ["Ko-fi"]),
            ("Ti ricordo che ho leggi più in icon lab con Google.", "it", ["le GPU in Colab"]),
            ("Immagini con Eye, video con EI.", "it", ["con AI"]),
            ("Trending with blender or 3js.", "en", ["Blender", "Three.js"]),
            ("Risolvi il capcha subito.", "it", ["CAPTCHA"]),
        ]
        for (input, lang, expectedSubstrings) in positiveCases {
            let res = applyContextualDictionary(
                input,
                userTerms: expandedDict,
                ephemeralTerms: [],
                aliases: [:],
                language: lang
            )
            for req in expectedSubstrings {
                XCTAssertTrue(res.contains(req), "Expected '\(req)' in '\(res)' for '\(input)'")
            }
        }

        // User-defined custom rescue rules (loaded privately from ~/.flow/asr-rescues.json)
        let customRules: [FlowCustomRescueRule] = [
            FlowCustomRescueRule(
                pattern: "\\bacme\\s+way\\b",
                replacement: "AcmeWake",
                requiredTerms: ["acmewake"]
            ),
            FlowCustomRescueRule(
                pattern: "\\bvolto\\b",
                replacement: "Ortho3D",
                requiredTerms: ["ortho3d"],
                requiredCuesPattern: "\\b(?:motore|3d|cad|mesh|render\\w*)\\b"
            ),
            FlowCustomRescueRule(
                pattern: "\\bgdr\\s+engine\\b",
                replacement: "Engineering Engine",
                requiredTerms: ["engineering engine"],
                language: "it"
            ),
        ]
        let customTerms = ["AcmeWake", "Ortho3D", "Engineering Engine"]
        XCTAssertEqual(
            applyContextualDictionary(
                "Vedi acme way e aggiorna gdr engine per il motore 3D volto.",
                userTerms: customTerms,
                ephemeralTerms: [],
                aliases: [:],
                language: "it",
                customRescues: customRules
            ),
            "Vedi AcmeWake e aggiorna Engineering Engine per il motore 3D Ortho3D."
        )
        // Cue/language/term gating prevents false positives
        XCTAssertEqual(
            applyCustomASRRescues("Guarda il volto della statua.", rules: customRules, terms: customTerms, language: "it"),
            "Guarda il volto della statua."
        )
        XCTAssertEqual(
            applyCustomASRRescues("Update gdr engine today.", rules: customRules, terms: customTerms, language: "en"),
            "Update gdr engine today."
        )
        XCTAssertEqual(
            applyCustomASRRescues("Vedi acme way.", rules: customRules, terms: [], language: "it"),
            "Vedi acme way."
        )

        // Strict negative guards: ordinary IT/EN phrases and proper titles stay untouched
        let untouchedIT = [
            "Ho visto il documentario sul safari fotografico in Africa e la parola source nel codice.",
            "Guarda il volto della statua e la luce sul viso, sembra molto espressivo.",
            "Grazie mille per l'aiuto, grazie alla tua pazienza e grazie al cielo abbiamo finito.",
        ]
        for phrase in untouchedIT {
            let lex = FlowLexiconGuard.knownWords(in: FlowLexiconGuard.extractUniqueWords(from: phrase), primaryLanguage: "it")
            XCTAssertEqual(
                applyContextualDictionary(
                    phrase,
                    userTerms: expandedDict,
                    ephemeralTerms: [],
                    aliases: [:],
                    knownWords: lex.anyLanguage,
                    knownPrimaryWords: lex.primaryOnly,
                    language: "it"
                ),
                phrase
            )
        }
        let untouchedEN = [
            "Please read the pack of documents before we send the email.",
            "Look closely with the naked eye at the ring bezel and check the eye detail.",
        ]
        for phrase in untouchedEN {
            let lex = FlowLexiconGuard.knownWords(in: FlowLexiconGuard.extractUniqueWords(from: phrase), primaryLanguage: "en")
            XCTAssertEqual(
                applyContextualDictionary(
                    phrase,
                    userTerms: expandedDict,
                    ephemeralTerms: [],
                    aliases: [:],
                    knownWords: lex.anyLanguage,
                    knownPrimaryWords: lex.primaryOnly,
                    language: "en"
                ),
                phrase
            )
        }

        // Proper English title embedded in Italian stays capitalized
        XCTAssertEqual(
            normalizeMidSentenceStrayCaps("Poi andremo a messaggiare The Influencer su X. Yes."),
            "Poi andremo a messaggiare The Influencer su X. Yes."
        )
    }

    @MainActor
    func testDec18MicroFixesPhononFlowHananMantheyHeyGearsAndGuards() {
        let dict = terms + ["Hanan", "Manthey", "HeyGears", "HeyGears G1X", "Flow", "Photon"]

        // Phonon must never rewrite to Photon despite distance 1
        XCTAssertEqual(
            correctDictionaryTerms("incluso anche Phonon in Uzbekistan", terms: dict),
            "incluso anche Phonon in Uzbekistan"
        )

        // Positive rescues (generic built-in + phonetic dictionary matching)
        let positive: [(input: String, lang: String?, mustContain: [String])] = [
            ("Allora, con Floor il modello di trascrizione è più lento.", "it", ["con Flow"]),
            ("Hai fatto un ottimo lavoro sull'esterno della Mantei, ma il volante Porsche GT3 RS va rivisto.", "it", ["Manthey"]),
        ]
        for (input, lang, expectedSubstrings) in positive {
            let res = applyContextualDictionary(
                input,
                userTerms: dict,
                ephemeralTerms: [],
                aliases: [:],
                language: lang
            )
            for req in expectedSubstrings {
                XCTAssertTrue(res.contains(req), "Expected '\(req)' in '\(res)' for '\(input)'")
            }
        }

        // Custom rescue fixture for brand/proper-noun overrides
        let customRules = [
            FlowCustomRescueRule(pattern: "\\bnora\\b", replacement: "Norah", requiredTerms: ["norah"]),
            FlowCustomRescueRule(pattern: "\\bprint\\s+lab\\b", replacement: "PrintLab", requiredTerms: ["printlab"]),
        ]
        let customRes = applyContextualDictionary(
            "Allora, Nora usa la print lab X1.",
            userTerms: ["Norah", "PrintLab"],
            ephemeralTerms: [],
            aliases: [:],
            language: "it",
            customRescues: customRules
        )
        XCTAssertTrue(customRes.contains("Norah"))
        XCTAssertTrue(customRes.contains("PrintLab"))

        // Strict negative guards
        XCTAssertEqual(
            applyContextualDictionary("Leave the box on the floor today.", userTerms: dict, ephemeralTerms: [], aliases: [:], language: "en"),
            "Leave the box on the floor today."
        )
        XCTAssertEqual(
            applyContextualDictionary("Guarda sul floor della stanza.", userTerms: dict, ephemeralTerms: [], aliases: [:], language: "it"),
            "Guarda sul floor della stanza."
        )
        XCTAssertEqual(
            applyContextualDictionary("Oggi mangio un ananas fresco.", userTerms: dict, ephemeralTerms: [], aliases: [:], language: "it"),
            "Oggi mangio un ananas fresco."
        )
        XCTAssertEqual(
            applyContextualDictionary("Ho parlato con Matteo in ufficio ieri.", userTerms: dict, ephemeralTerms: [], aliases: [:], language: "it"),
            "Ho parlato con Matteo in ufficio ieri."
        )
        XCTAssertEqual(
            applyContextualDictionary("Indossa il mantello nero oggi.", userTerms: dict, ephemeralTerms: [], aliases: [:], language: "it"),
            "Indossa il mantello nero oggi."
        )
    }

    func testCandidateWordsNeedingSpellCheckPrefiltersUnrelatedWords() {
        let dict = ["Fineco", "Beeper", "Korisame", "Sara Nocentini"]
        let words = ["allora", "comunque", "potresti", "scrivi", "bepera", "fine", "eco", "Corisame", "Sarrano", "Centini", "domani", "finestra"]
        let candidates = FlowLexiconGuard.candidateWordsNeedingSpellCheck(from: words, terms: dict)
        XCTAssertTrue(candidates.contains("bepera"))
        XCTAssertTrue(candidates.contains("fine"))
        XCTAssertTrue(candidates.contains("eco"))
        XCTAssertTrue(candidates.contains("Corisame"))
        XCTAssertTrue(candidates.contains("Sarrano"))
        XCTAssertFalse(candidates.contains("allora"))
        XCTAssertFalse(candidates.contains("comunque"))
        XCTAssertFalse(candidates.contains("potresti"))
        XCTAssertFalse(candidates.contains("domani"))
    }
}

