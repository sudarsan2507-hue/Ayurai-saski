import os
import io
import json
import unittest
from unittest.mock import patch

from saksi.prakriti import adaptive, battery


class AdaptivePrakritiTests(unittest.TestCase):
    def test_next_question_changes_after_answer_and_keeps_battery_id(self):
        with patch.dict(os.environ, {"NVIDIA_API_KEY": ""}):
            first = adaptive.next_question({})
            second = adaptive.next_question({first["id"]: 1})
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(first["question"], first["original_question"])
        self.assertEqual(first["source"], "local")

    def test_skipped_and_invalid_answers_do_not_enter_score(self):
        with patch.dict(os.environ, {"NVIDIA_API_KEY": ""}):
            first = adaptive.next_question({})
            next_item = adaptive.next_question({"not-an-id": 4, first["id"]: 99}, [first["id"]])
        self.assertNotEqual(first["id"], next_item["id"])
        self.assertEqual(next_item["answered"], 0)

    def test_answer_values_change_next_question(self):
        ids = [item[0] for group in (battery.VATA, battery.PITTA, battery.KAPHA) for item in group[:10]]
        vata = {iid: (2 if iid.startswith("V") else 0) for iid in ids}
        kapha = {iid: (4 if iid.startswith("K") else 0) for iid in ids}
        with patch.dict(os.environ, {"NVIDIA_API_KEY": ""}):
            self.assertNotEqual(adaptive.next_question(vata)["id"], adaptive.next_question(kapha)["id"])

    def test_unavailable_nvidia_falls_back_to_reviewed_wording(self):
        with patch.object(adaptive, "_nvidia_question", return_value=None):
            item = adaptive.next_question({}, language="Hinglish")
        self.assertEqual(item["source"], "local")
        self.assertEqual(item["question"], item["original_question"])

    def test_nvidia_must_select_an_approved_question(self):
        candidates = adaptive._candidates({}, set())
        fake = {"choices": [{"message": {"content": json.dumps({
            "question_id": "not-an-item", "wording": "Would you like a diagnosis?"})}}]}
        with patch.dict(os.environ, {"NVIDIA_API_KEY": "test-only"}), patch.object(
                adaptive, "urlopen", return_value=io.BytesIO(json.dumps(fake).encode())):
            self.assertIsNone(adaptive._nvidia_question(candidates, {}, "English"))

    def test_nvidia_can_phrase_a_selected_battery_item(self):
        candidates = adaptive._candidates({}, set())
        iid = candidates[0][0]
        fake = {"choices": [{"message": {"content": json.dumps({
            "question_id": iid, "wording": "Is this usually true for you over many years?"})}}]}
        with patch.dict(os.environ, {"NVIDIA_API_KEY": "test-only"}), patch.object(
                adaptive, "urlopen", return_value=io.BytesIO(json.dumps(fake).encode())):
            item = adaptive.next_question({})
        self.assertEqual(item["id"], iid)
        self.assertEqual(item["source"], "nvidia")


if __name__ == "__main__":
    unittest.main()
