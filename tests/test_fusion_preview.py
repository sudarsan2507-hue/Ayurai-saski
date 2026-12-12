import unittest
from saksi.prakriti.fusion import CaptureConfounders, MultimodalSensorInput, compute_multimodal_prakriti

class FusionPreviewTests(unittest.TestCase):
    def make_input(self, **changes):
        data = dict(subject_id="SYN-01", age_years=30, biological_sex="F",
                    q180_probs={"V": .5, "P": .3, "K": .2},
                    photo_probs={"V": .1, "P": .4, "K": .5},
                    voice_probs={"V": .2, "P": .2, "K": .6},
                    jihva_ama_index=.5, trait_duration_years=20)
        data.update(changes)
        return MultimodalSensorInput(**data)

    def test_quality_gates_leave_questionnaire_unchanged(self):
        c = CaptureConfounders(gray_card_detected=False, acute_uri_or_hoarseness=True)
        out = compute_multimodal_prakriti(self.make_input(confounders=c))
        self.assertEqual(out["prakriti_simplex_P"], {"V": .5, "P": .3, "K": .2})
        self.assertEqual(out["effective_weights"], {"questionnaire_180": 1.0, "calibrated_vision": 0.0, "normalized_voice": 0.0})
        self.assertTrue(any("VOICE_EXCLUDED" in f for f in out["clinician_review_flags"]))

    def test_mismatch_is_review_flag_not_treatment_order(self):
        out = compute_multimodal_prakriti(self.make_input(confounders=CaptureConfounders(gray_card_detected=True, blur_laplacian_score=180, ambient_noise_db=32)))
        self.assertAlmostEqual(sum(out["prakriti_simplex_P"].values()), 1, places=3)
        self.assertTrue(any("VISION_TRAIT_MISMATCH" in f for f in out["clinician_review_flags"]))
        self.assertTrue(any("JIHVA_SAMA_ALERT" in f for f in out["clinician_review_flags"]))
        self.assertEqual(out["status"], "EXPERIMENTAL_RESEARCH_PREVIEW")

    def test_missing_quality_data_fails_closed(self):
        out = compute_multimodal_prakriti(self.make_input())
        self.assertEqual(out["effective_weights"]["calibrated_vision"], 0.0)
        self.assertEqual(out["effective_weights"]["normalized_voice"], 0.0)

    def test_rejects_invalid_probabilities(self):
        with self.assertRaises(ValueError):
            compute_multimodal_prakriti(self.make_input(photo_probs={"V": .5, "P": .5, "K": .5}))

if __name__ == "__main__": unittest.main()
