import unittest

from saksi.prakriti import battery, scoring


class DomainProfileTest(unittest.TestCase):
    def test_every_domain_is_reported_with_its_name(self):
        r = scoring.score({})
        self.assertEqual([d["domain"] for d in r.domain_detail["V"]], list(battery.VATA_DOMAINS))
        self.assertEqual([d["domain"] for d in r.domain_detail["P"]], list(battery.PK_DOMAINS))
        self.assertEqual(sum(d["items"] for d in r.domain_detail["V"]), 60)
        self.assertTrue(all(d["intensity_pct"] is None and not d["reliable"] for d in r.domain_detail["K"]))

    def test_mean_intensity_puts_both_scales_on_one_range(self):
        # Vata items answered at its maximum (2) and Pitta items at its maximum (4) both read 100%.
        ans = {i: 2 for i, d, *_ in battery.VATA if d == 1}
        ans.update({i: 4 for i, d, *_ in battery.PITTA if d == 1})
        r = scoring.score(ans)
        self.assertEqual(r.domain_detail["V"][0]["intensity_pct"], 100.0)
        self.assertEqual(r.domain_detail["P"][0]["intensity_pct"], 100.0)

    def test_few_answers_are_marked_unreliable(self):
        r = scoring.score({"K01": 4, "K02": 4})
        k1 = r.domain_detail["K"][0]
        self.assertEqual((k1["answered"], k1["intensity_pct"], k1["reliable"]), (2, 100.0, False))


if __name__ == "__main__":
    unittest.main()
