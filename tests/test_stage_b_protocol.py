from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "configs/protocols/stage_b_protocol_v1.json"
REGISTRY_PATH = ROOT / "configs/protocols/protocol_registry.json"
FORBIDDEN = {"sha256_hashing", "base64_encoding", "gzip_compression", "aes_gcm_encryption", "chacha_encryption"}


class StageBProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.protocol = json.loads(PROTOCOL_PATH.read_text())
        cls.registry = json.loads(REGISTRY_PATH.read_text())

    def test_protocol_hash_matches_registry(self) -> None:
        digest = hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
        registered = self.registry["protocols"]["stage_b_protocol_v1"]["sha256"]
        self.assertEqual(digest, registered)

    def test_task_counts_are_disjoint_and_forbidden_tasks_absent(self) -> None:
        splits = self.protocol["task_splits"]
        stage_a = {item["task"] for item in splits["stage_a_debug"]}
        batch_1 = {item["task"] for item in splits["stage_b_stress"]["batch_1"]}
        batch_2 = {item["task"] for item in splits["stage_b_stress"]["batch_2"]}
        stage_b = {item["task"] for item in splits["stage_b_stress"]["all"]}
        stage_c = {item["task"] for item in splits["stage_c_general"]}
        self.assertEqual(len(stage_a), 3)
        self.assertEqual(len(batch_1), 6)
        self.assertEqual(len(batch_2), 6)
        self.assertEqual(len(stage_b), 12)
        self.assertEqual(len(stage_c), 18)
        self.assertEqual(stage_b, batch_1 | batch_2)
        self.assertFalse(stage_a & stage_b)
        self.assertFalse(stage_a & stage_c)
        self.assertFalse(stage_b & stage_c)
        self.assertFalse((stage_a | stage_b | stage_c) & FORBIDDEN)

    def test_scales_are_positive_and_strictly_increasing(self) -> None:
        all_items = list(self.protocol["task_splits"]["stage_a_debug"])
        all_items += self.protocol["task_splits"]["stage_b_stress"]["all"]
        all_items += self.protocol["task_splits"]["stage_c_general"]
        for item in all_items:
            scales = item["n_scales"]
            values = [scales[name] for name in ("n_3", "n_10", "n_30", "n_full")]
            self.assertTrue(all(isinstance(value, int) and value > 0 for value in values), item["task"])
            self.assertEqual(values, sorted(set(values)), item["task"])


if __name__ == "__main__":
    unittest.main()
