"""CPU tests for the frozen curriculum and exact metering rules."""

import tempfile
import unittest
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import curriculum
import meters


class MeterCurriculumTests(unittest.TestCase):
    def setUp(self):
        self.train = curriculum.build_split("train")
        self.eval = curriculum.build_split("eval")

    def test_balanced_and_isolated(self):
        self.assertEqual((len(self.train), len(self.eval)), (384, 96))
        self.assertEqual(self.eval, curriculum.build_split("eval"))
        self.assertEqual({row["layout"] for row in self.train}, {0, 1})
        self.assertEqual({row["layout"] for row in self.eval}, {2, 3})
        for distribution, count in ((self.train, 64), (self.eval, 16)):
            self.assertEqual(Counter(row["scenario"] for row in distribution), dict.fromkeys(meters.SCENARIOS, count))
        curriculum.audit_isolation(self.train, self.eval)
        aliases = deepcopy(self.train[0]) | {"id": "renamed", "group": "new group"}
        ledger = aliases["case"]
        original = ledger["meter"]
        ledger.update(meter="OTHER-ALIAS", start="2030-07" + ledger["start"][7:], end="2030-07" + ledger["end"][7:])
        for index, row in enumerate(ledger["readings"]):
            row.update(
                source_id=f"S998888{index:02d}",
                meter="OTHER-ALIAS" if row["meter"] == original else "DISTRACTOR-ALIAS",
                utc="2030-07" + row["utc"][7:],
            )
        with self.assertRaisesRegex(ValueError, "normalized meter facts"):
            curriculum.audit_isolation(self.train, [aliases])

    def test_unit_equivalence_one_display_change(self):
        groups = defaultdict(list)
        for row in self.train + self.eval:
            if row["kind"] == "unit_equivalence":
                groups[row["group"]].append(row)
        self.assertEqual(len(groups), 60)
        for a, b in groups.values():
            self.assertEqual(a["answer"], b["answer"])
            self.assertEqual(curriculum.semantic_key(a["case"]), curriculum.semantic_key(b["case"]))
            changes = [(x, y) for x, y in zip(a["case"]["readings"], b["case"]["readings"], strict=True) if x != y]
            self.assertEqual(len(changes), 1)
            left, right = changes[0]
            self.assertEqual({left["unit"], right["unit"]}, {"Wh", "kWh"})
            self.assertEqual(curriculum.integer_wh(left), curriculum.integer_wh(right))

    def test_scope_changes_preserve_the_ledger_and_conflict_is_local(self):
        groups = defaultdict(dict)
        for row in self.eval:
            if row["kind"] in curriculum.CONTRASTS:
                groups[row["group"]][row["scenario"]] = row
        self.assertEqual(len(groups), 12)
        for arms in groups.values():
            if "conflict" in arms:
                before, after = arms["equal_dupe"], arms["conflict"]
                self.assertNotEqual(before["answer"], meters.ABSTAIN)
                self.assertEqual(after["answer"], meters.ABSTAIN)
            elif "empty" in arms:
                before, after = arms["boundaries"], arms["empty"]
                self.assertEqual(before["case"]["readings"], after["case"]["readings"])
                self.assertEqual(len(before["answer"]["source_ids"]), 2)
                self.assertEqual(after["answer"], {"total_wh": 0, "source_ids": []})
                continue
            else:
                before, after = arms["mixed_units"], arms["ignored_conflict"]
                self.assertEqual(before["answer"], after["answer"])
            changes = [
                (x, y) for x, y in zip(before["case"]["readings"], after["case"]["readings"], strict=True) if x != y
            ]
            self.assertEqual(len(changes), 1)
            first, second = changes[0]
            self.assertEqual(
                {k: v for k, v in first.items() if k != "value"}, {k: v for k, v in second.items() if k != "value"}
            )
            self.assertEqual(curriculum.integer_wh(second) - curriculum.integer_wh(first), 1)
            self.assertEqual(curriculum.selected(before["case"], first), "conflict" in arms)

    def test_exact_scorer_and_frozen_files(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            full, replay = root / "full", root / "replay"
            curriculum.generate(full)
            curriculum.generate(replay)
            self.assertEqual(curriculum.fingerprints(full), curriculum.fingerprints(replay))
            gold = meters.read_index(full / "eval_gold.jsonl")
            rows = {key: {"id": key, "response": meters.dump(row["answer"])} for key, row in gold.items()}
            reversed_key = next(key for key, row in gold.items() if len(row["answer"]["source_ids"]) > 1)
            answer = gold[reversed_key]["answer"]
            rows[reversed_key]["response"] = meters.dump(answer | {"source_ids": answer["source_ids"][::-1]})
            observations = root / "predictions.jsonl"
            meters.write_jsonl(observations, rows.values())
            result = curriculum.score(full, observations)
            primary = meters.score_files(full, observations)
            self.assertEqual({key: result[key] for key in primary}, primary)
            self.assertEqual((result["cases"], result["exact"], result["invalid"]), (96, 95, 1))
            with (full / "eval_gold.jsonl").open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "frozen curriculum corpus changed"):
                curriculum.score(full, observations)


if __name__ == "__main__":
    unittest.main()
