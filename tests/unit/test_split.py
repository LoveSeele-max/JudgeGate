import unittest

from judgegate.datasets.split import split_samples
from judgegate.schemas import EvalSample


def sample(pair_id, reference, test):
    return EvalSample.model_validate({
        "sample_id": f"sample_{pair_id}", "pair_id": pair_id, "split": "dev",
        "reference": {"path": f"{pair_id}_ref.png", "sha256": f"{reference:064x}"},
        "test": {"path": f"{pair_id}_test.png", "sha256": f"{test:064x}"},
    })


class SplitTests(unittest.TestCase):
    def test_transitive_links_to_day0_stay_dev(self):
        pin = sample("a", 1, 2)
        linked = [sample("b", 2, 3), sample("c", 4, 3)]
        loose = [sample("d", 5, 6), sample("e", 7, 8)]
        baseline = {pin.sample_id: pin}
        assignments = split_samples([pin, *linked, *loose], 2, baseline)
        self.assertEqual([assignments[row.sample_id] for row in linked], ["dev", "dev"])
        self.assertEqual([assignments[row.sample_id] for row in loose], ["frozen_test", "frozen_test"])

    def test_selects_exact_combination_without_separating_image_groups(self):
        earlier = [sample("a", 1, 2), sample("b", 2, 3)]
        later = [sample("c", 4, 5), sample("d", 5, 6), sample("e", 6, 7)]
        assignments = split_samples([*earlier, *later], 2, {})
        self.assertEqual([key for key, split in assignments.items() if split == "frozen_test"], ["sample_a", "sample_b"])

    def test_cannot_split_a_single_connected_group(self):
        with self.assertRaisesRegex(ValueError, "linked images"):
            split_samples([sample("a", 1, 2), sample("b", 2, 3)], 1, {})

    def test_changed_day0_sample_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "has changed"):
            split_samples([sample("a", 1, 2), sample("b", 3, 4)], 1, {"sample_a": sample("a", 5, 6)})
