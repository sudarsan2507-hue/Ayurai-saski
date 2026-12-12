import unittest
from saksi.prakriti import battery, scoring

class ProgressiveBatteryTests(unittest.TestCase):
    def balanced(self, items, n):
        groups = {}
        for item in items: groups.setdefault(item[1], []).append(item)
        chosen = []
        while len(chosen) < n:
            for group in groups.values():
                if group and len(chosen) < n: chosen.append(group.pop(0))
        return chosen

    def test_short_screen_stays_insufficient(self):
        answers = {}
        for items, value in ((battery.VATA, 1), (battery.PITTA, 2), (battery.KAPHA, 2)):
            answers.update({i[0]: value for i in self.balanced(items, 10)})
        r = scoring.score(answers)
        self.assertEqual(r.answered, 30)
        self.assertEqual(r.classification, 'Insufficient')
        self.assertTrue(r.provisional)

    def test_ninety_balanced_answers_are_provisional(self):
        answers = {}
        for items, value in ((battery.VATA, 1), (battery.PITTA, 2), (battery.KAPHA, 2)):
            answers.update({i[0]: value for i in self.balanced(items, 30)})
        r = scoring.score(answers)
        self.assertEqual(r.answered, 90)
        self.assertTrue(r.provisional)
        self.assertNotEqual(r.classification, 'Insufficient')
        self.assertTrue(all(32 < r.share_pct[d] < 35 for d in ('V','P','K')))

    def test_skipped_one_module_does_not_bias_share(self):
        answers = {}
        for items, n, value in ((battery.VATA, 25, 1), (battery.PITTA, 30, 2), (battery.KAPHA, 30, 2)):
            answers.update({i[0]: value for i in self.balanced(items, n)})
        r = scoring.score(answers)
        self.assertTrue(all(32 < r.share_pct[d] < 35 for d in ('V','P','K')))

if __name__ == '__main__': unittest.main()
