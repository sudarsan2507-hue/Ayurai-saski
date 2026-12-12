import unittest
from saksi import kg
from saksi.llm import split_claims
from saksi.retrieval import load_gloss
from saksi.verifier import verify, chapter_gate

class AlwaysSupported:
    def prob(self, document, claim):
        return 0.99

@unittest.skipUnless(kg.VERSES.exists(), "download and prepare the corpus before reference integration tests")
class ReferenceIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.verses = kg.load_verses()
        self.gloss = load_gloss()

    def test_grouped_reference_ids_are_preserved(self):
        ids = [i for i in self.verses if i.startswith("MN.Ni.51.")]
        self.assertEqual(len(ids), 6)
        claims = split_claims("Sour vomiting is described in the supplied reference [MN.Ni.51.4_6].")
        self.assertEqual(claims[0]["cites"], ["MN.Ni.51.4_6"])
        self.assertIn("MN.Ni.51.2", self.gloss)
        self.assertIn("MN.Ni.51", dict(kg.vyadhi_chapters()["Amlapitta"]))
        self.assertTrue(chapter_gate("MN.Ni.51.2", "Amlapitta", self.verses))
        self.assertFalse(chapter_gate("MN.Ni.51.2", "Jvara", self.verses))

    def test_pending_source_cannot_attest_even_when_model_support_is_high(self):
        c = {"text": "Amlapitta includes sour belching and burning.", "cites": ["MN.Ni.51.2"]}
        r = verify([c], self.verses, self.gloss, AlwaysSupported(), context_ids=["MN.Ni.51.2"], vyadhi="Amlapitta")
        self.assertEqual(r["claims"][0]["status"], "SOURCE_REVIEW_REQUIRED")
        self.assertEqual(r["attested"], 0)
        self.assertEqual(r["source_review_required"], 1)
        self.assertTrue(r["withheld"])

    def test_existing_source_can_still_attest(self):
        c = {"text": "Prameha involves kapha and medas.", "cites": ["AH.Ni.10.1"]}
        r = verify([c], self.verses, self.gloss, AlwaysSupported(), vyadhi="Prameha")
        self.assertEqual(r["claims"][0]["status"], "ATTESTED")

    def test_explicit_wrong_chapter_cannot_attest(self):
        c = {"text": "Amlapitta includes sour belching and burning.", "cites": ["AH.Ni.2.7"]}
        r = verify([c], self.verses, self.gloss, AlwaysSupported(), vyadhi="Amlapitta")
        self.assertEqual(r["attested"], 0)
        self.assertTrue(r["claims"][0]["checked"][0]["wrong_chapter"])

    def test_pending_context_cannot_attest_uncited_claim(self):
        c = {"text": "Amlapitta includes sour belching and burning.", "cites": []}
        r = verify([c], self.verses, self.gloss, AlwaysSupported(), context_ids=["MN.Ni.51.2"], vyadhi="Amlapitta")
        self.assertEqual(r["attested"], 0)
        self.assertTrue(r["withheld"])

if __name__ == "__main__":
    unittest.main()
