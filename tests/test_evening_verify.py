import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest import TestCase

from hanabi.evaluate import deal_seeds
from hanabi.overnight_eval import _orders, _summaries


SCRIPT = Path(__file__).resolve().parents[1] / "docs" / "training-20261205-evening" / "verify.py"
verify = ModuleType("evening_result_verifier")
exec(compile(SCRIPT.read_bytes(), str(SCRIPT), "exec"), verify.__dict__)


def game(i):
    if i % 8 == 0:
        return {"score": 0, "end": "fuse", "actions": [{"play": 2}, {"play": 1, "hint": 1}]}
    score = 25 if i % 7 == 0 else 15 + i % 10
    left = score // 2
    return {
        "score": score,
        "end": "perfect" if score == 25 else "deck",
        "actions": [
            {"play": left, "discard": 20 - left, "hint": 4},
            {"play": score - left, "discard": 20 - score + left, "hint": 4},
        ],
    }


class EveningVerifierTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.freeze_file = self.root / "freeze.json"
        payload = b'{"version":1,"weights":[0.2]}'
        (self.root / "model.json").write_bytes(payload)
        fingerprint = hashlib.sha256(payload).hexdigest()
        self.sources = self.root / "source"
        self.sources.mkdir()
        source = self.sources / "game.py"
        source.write_text("# synthetic fixture\n")
        baselines, candidates, partners = ["group"], ["actor"], ["self", "spark"]
        self.panel = {"candidates": candidates, "baselines": baselines, "partners": partners}
        self.names = baselines + candidates
        self.orders = list(
            dict.fromkeys(order for n in self.names for p in partners for order in _orders(n, p))
        )
        self.freeze = {
            "format": "hanabi-strict-freeze-v1",
            "split": "validation",
            "seed": 1907,
            "empty_clues": False,
            "deals_per_order": 7,
            "participants": {"actor": {"file": "model.json", "kind": "protocolvalue", "sha256": fingerprint}},
            "source_sha256": {source.name: hashlib.sha256(source.read_bytes()).hexdigest()},
            "panels": {
                "plain": {"file": "plain.json", **self.panel},
                "compressed": {"file": "data.json.gz", **self.panel},
            },
            "comparisons": [
                {"panel": "plain", "candidate": "actor", "reference": "group", "partner": "spark"}
            ],
        }
        rows = []
        for i in range(self.freeze["deals_per_order"]):
            deck, streams = deal_seeds("validation", self.freeze["seed"], i)
            rows.append(
                {
                    "index": i,
                    "deck_seed": deck,
                    "seat_seeds": streams,
                    "games": [game(2 * i + j) for j in range(len(self.orders))],
                }
            )
        self.report = {
            **{
                k: self.freeze[k]
                for k in ("seed", "split", "deals_per_order", "empty_clues", "source_sha256")
            },
            "format": "hanabi-matched-teams-v1",
            "baselines": baselines,
            "partners": partners,
            "orders": [list(o) for o in self.orders],
            "deals": rows,
            "participants": {
                "actor": {"kind": "protocolvalue", "sha256": fingerprint},
                "group": {"kind": "heuristic"},
                "spark": {"kind": "heuristic"},
            },
            "bootstrap": {"method": "paired-whole-deal-percentile", "samples": 2000},
            "python": "3.12.1",
        }
        self.report["summary"] = _summaries(
            rows, self.names, partners, baselines, self.orders, 1907, "validation"
        )
        encoded = json.dumps(self.report).encode()
        (self.root / "data.json.gz").write_bytes(gzip.compress(encoded))
        self.write()

    def write(self):
        (self.root / "plain.json").write_text(json.dumps(self.report))
        self.freeze_file.write_text(json.dumps(self.freeze))

    def audit(self, panels=()):
        return verify.audit(self.freeze_file, panels, self.sources)

    def test_mixed_seats_planned_effects_and_gzip(self):
        result, comparisons = self.audit()
        game_stats = result["plain"]["actor", "spark"]
        self.assertEqual(game_stats["games"], 14)
        self.assertEqual(result["plain"], result["compressed"])
        contrast = comparisons[0][-1]
        self.assertEqual(contrast["better"] + contrast["tied"] + contrast["worse"], 7)
        reference = self.report["summary"]["actor"]["spark"]["paired_lift"]["group"]
        self.assertEqual(contrast["mean"], reference["mean"])
        self.assertEqual(contrast["ci95"], reference["ci95"])
        self.freeze["comparisons"][0].update(reference)
        self.write()
        self.audit()
        self.freeze["comparisons"][0]["ci95"] = [-99, 99]
        self.write()
        with self.assertRaisesRegex(ValueError, "interval endpoint"):
            self.audit()

    def test_subset_missing_panel_and_model_hash(self):
        (self.root / "data.json.gz").unlink()
        self.assertEqual(set(self.audit(["plain"])[0]), {"plain"})
        with self.assertRaises(FileNotFoundError):
            self.audit()
        (self.root / "model.json").write_bytes(b"wrong checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint hash"):
            self.audit(["plain"])

    def test_both_seat_orders_required_even_when_scores_match(self):
        self.report["orders"][1], self.report["orders"][2] = (
            self.report["orders"][2],
            self.report["orders"][1],
        )
        self.write()
        with self.assertRaisesRegex(ValueError, "exact ordered teams"):
            self.audit(["plain"])

    def test_deck_stream_and_partition_cannot_be_swapped(self):
        row = self.report["deals"][0]
        row["seat_seeds"].reverse()
        self.write()
        with self.assertRaisesRegex(ValueError, "deal/seat streams"):
            self.audit(["plain"])
        row["seat_seeds"].reverse()
        row["deck_seed"] = 1 << 63
        self.write()
        with self.assertRaisesRegex(ValueError, "deal/seat streams"):
            self.audit(["plain"])

    def test_wrong_fuse_score_and_reported_mean(self):
        self.report["deals"][0]["games"][0]["score"] = 5
        self.write()
        with self.assertRaisesRegex(ValueError, "score/ending"):
            self.audit(["plain"])
        self.report["deals"][0]["games"][0]["score"] = 0
        self.report["summary"]["actor"]["self"]["mean_score"] += 0.5
        self.write()
        with self.assertRaisesRegex(ValueError, "mean score"):
            self.audit(["plain"])

    def test_raw_outcome_consistency_across_panels(self):
        self.report["deals"][0]["games"][1]["actions"][0]["hint"] += 1
        self.report["deals"][0]["games"][1]["actions"][1]["hint"] += 1
        self.report["summary"] = _summaries(
            self.report["deals"],
            self.names,
            self.panel["partners"],
            self.panel["baselines"],
            self.orders,
            1907,
            "validation",
        )
        self.write()
        with self.assertRaisesRegex(ValueError, "repeated team outcome"):
            self.audit()

    def test_paths_source_and_unfrozen_inference_override(self):
        self.freeze["participants"]["actor"]["file"] = "../escaped.json"
        self.write()
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.audit(["plain"])
        self.freeze["participants"]["actor"]["file"] = "model.json"
        self.report["participants"]["actor"]["threshold"] = 0.8
        self.write()
        with self.assertRaisesRegex(ValueError, "inference settings"):
            self.audit(["plain"])
        (self.sources / "extra.py").write_text("x = 1\n")
        with self.assertRaisesRegex(ValueError, "supplied native source"):
            self.audit(["plain"])

    def test_unrecognized_native_metadata_and_freeze_fingerprint(self):
        wrong = "0" * 64
        with self.assertRaisesRegex(ValueError, "manifest fingerprint"):
            verify.audit(self.freeze_file, expected_freeze_sha256=wrong)
        self.report["extra"] = {"note": "unexpected entry"}
        self.write()
        with self.assertRaisesRegex(ValueError, "panel metadata"):
            self.audit(["plain"])
