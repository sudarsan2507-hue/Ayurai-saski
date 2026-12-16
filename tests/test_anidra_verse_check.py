"""Anidrā claims must be checkable against the sleep verses of Aṣṭāṅgahṛdaya Sū.7.

Runs without the corpus or the models: the verses are stand-ins and MiniCheck is replaced by
a word-matching stub that, like the real English NLI model, cannot tell that "Anidrā" means
"loss of sleep" unless the claim says so.
"""
import re
import unittest
from unittest import mock

from saksi import kg, retrieval, verifier
from saksi.atomize import atomize_claims


class WordMatchCheck:
    """Supported only if the condition and the doṣa named in the claim both appear in the verse."""

    def prob(self, document, claim):
        doc, cl = document.lower(), claim.lower()
        names_condition = "loss of sleep" in cl and "loss of sleep" in doc
        doshas = [d for d in ("vāta", "pitta", "kapha") if d in cl]
        return 0.9 if names_condition and doshas and all(d in doc for d in doshas) else 0.05


class OverlapIndex:
    """Stand-in for GlossIndex: ranks glossed verses by shared words with the query."""

    def __init__(self, gloss):
        self.gloss = gloss

    def search(self, text, k=5):
        q = set(re.findall(r"\w+", text.lower()))
        return sorted(self.gloss, key=lambda i: -len(q & set(re.findall(r"\w+", self.gloss[i].lower()))))[:k]


class AnidraVerseCheckTest(unittest.TestCase):
    def setUp(self):
        verifier._vyadhi_gate_keys.__dict__.pop("_c", None)
        self.gloss = {i: g for i, g in retrieval.core_glosses().items()
                      if i in ("AH.Su.7.63", "AH.Su.7.64", "AH.Ni.10.24")}
        self.verses = {i: {"id": i, "iast": "placeholder"} for i in self.gloss}

    def run_verify(self, claims):
        with mock.patch.object(kg, "vyadhi_chapters", return_value={}):
            return verifier.verify(claims, self.verses, self.gloss, WordMatchCheck(),
                                   gloss_index=OverlapIndex(self.gloss), vyadhi="Anidrā")

    def test_screenshot_nidana_line_splits_into_causes(self):
        line = "Nidana: Aniḍa (excessive wakefulness) and Viṣamāśana (irregular eating)"
        texts = [c["text"] for c in atomize_claims([{"text": line, "cites": []}], "Anidrā")]
        self.assertEqual(texts, ["Excessive wakefulness causes Anidrā.", "Irregular eating causes Anidrā."])

    def test_repo_glosses_load_without_gloss_jsonl(self):
        with mock.patch.object(retrieval, "GLOSS", retrieval.GLOSS.with_name("missing.jsonl")), \
                mock.patch.object(kg, "load_verses", return_value={}):
            g = retrieval.load_gloss()
        for vid in ("AH.Su.7.56", "AH.Su.7.62", "AH.Su.7.63", "AH.Su.7.64"):
            self.assertIn(vid, g)

    def test_claim_names_the_condition_in_plain_words(self):
        self.assertEqual(verifier.nli_claim("Anidrā involves Vāta.", "Anidrā"),
                         "Anidrā (insomnia, loss of sleep) involves Vāta.")
        self.assertEqual(verifier.nli_claim("Prameha involves Kapha.", "Prameha"), "Prameha involves Kapha.")

    def test_vata_claim_is_backed_by_sleep_verse(self):
        r = self.run_verify([{"text": "Anidrā involves Vāta.", "cites": []}])
        c = r["claims"][0]
        self.assertTrue(c["status"].endswith("RECITED"), c)
        self.assertEqual(c["best_id"], "AH.Su.7.64")

    def test_unsupported_claim_still_shows_no_verse(self):
        r = self.run_verify([{"text": "Anidrā involves Pitta.", "cites": []}])
        self.assertEqual(r["claims"][0]["status"], "NO_CITATION")
        self.assertEqual(r["attested"], 0)

    def test_without_the_alias_the_same_claim_fails(self):
        with mock.patch.dict(kg.VYADHI["Anidrā"], {"aka": None}):
            r = self.run_verify([{"text": "Anidrā involves Vāta.", "cites": []}])
        self.assertEqual(r["claims"][0]["status"], "NO_CITATION")


if __name__ == "__main__":
    unittest.main()
