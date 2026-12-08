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
        XCTAssertEqual(fix("vado in shoom."), "vado in showroom.")
        XCTAssertEqual(fix("la toielleria è chiusa"), "la gioielleria è chiusa")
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
}

