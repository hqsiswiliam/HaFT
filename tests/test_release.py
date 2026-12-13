import ast
import json
import importlib.util
import unittest

from evaluation.commonsense_protocol import TASKS, extract_answer, macro_average, score_task
from evaluation.math_protocol import build_math_prompt, extract_boxed, score_rows
from evaluation.summarize_ifeval import summarize
from preprocessing.common import ROOT, canonical_bytes, manifest, read_rows, sha256, verify_records


class HaFTConfigTests(unittest.TestCase):
    @staticmethod
    def normalize(attributes):
        tree = ast.parse((ROOT / "haft/utils/config.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "normalize_haft_fields")
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "<config-migration>", "exec"), namespace)
        return namespace["normalize_haft_fields"](attributes)

    def test_legacy_checkpoint_keeps_power_and_normalization(self):
        old = {"hira_s": 3, "hira_s_normalize": True,
               "hira_s_normalize_no_dm": False, "peft_type": "hira_s"}
        self.assertEqual(self.normalize(old), {"haft": 3, "haft_normalize": True,
                         "haft_normalize_no_dm": False, "peft_type": "LORA"})
        self.assertIn("hira_s", old)

    def test_conflicting_checkpoint_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            self.normalize({"hira_s": 3, "haft": 2})

    def test_public_configuration_round_trip(self):
        config = {"haft": 4, "haft_normalize": False, "peft_type": "LORA"}
        self.assertEqual(self.normalize(json.loads(json.dumps(config))), config)


class DataReleaseTests(unittest.TestCase):
    def test_manifest_materialization_paths(self):
        entries = manifest()
        self.assertEqual(len(entries), 15)
        paths = [entry["materialize_as"] for entry in entries]
        self.assertEqual(len(set(paths)), len(paths))
        self.assertTrue(all(path.startswith("data_file/") for path in paths))

    def test_verification_detects_reordered_records(self):
        rows = [{"answer": "a"}, {"answer": "b"}]
        entry = {"materialize_as": "data_file/train.json", "records": 2,
                 "canonical_records_sha256": sha256(canonical_bytes(rows))}
        self.assertEqual(verify_records(entry, rows), rows)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify_records(entry, rows[::-1])

    def test_rlvr_exact_selection(self):
        from preprocessing.build_rlvr import select_indices

        indices = select_indices(3472)
        self.assertEqual(len(set(indices)), 1736)
        self.assertEqual(indices.tolist(), select_indices(3472).tolist())
        path = ROOT / "data_file/rlvr/rlvr_math_l123.jsonl"
        if path.is_file():
            parent = read_rows(path)
            entry = next(e for e in manifest() if e["materialize_as"].endswith("_gold50.jsonl"))
            verify_records(entry, [parent[i] for i in indices])

    @unittest.skipUnless((ROOT / "data_file/eval/math500.jsonl").is_file()
                         and (ROOT / "data_file/rlvr/rlvr_math_l123_gold50.jsonl").is_file(),
                         "Prepare RLVR data first")
    def test_no_exact_problem_overlap_rlvr_math500(self):
        training = read_rows(ROOT / "data_file/rlvr/rlvr_math_l123_gold50.jsonl")
        evaluation = read_rows(ROOT / "data_file/eval/math500.jsonl")
        self.assertFalse({r["question"].strip() for r in training} &
                         {r["question"].strip() for r in evaluation})

    @unittest.skipUnless((ROOT / "data_file/llm_adapt/boolq/test.json").is_file(),
                         "Prepare commonsense data first")
    def test_commonsense_gold_labels_valid(self):
        for task, (folder, _) in TASKS.items():
            rows = read_rows(ROOT / f"data_file/llm_adapt/{folder}/test.json")
            self.assertTrue(all(extract_answer(task, row["output"]) for row in rows), task)


class EvaluationTests(unittest.TestCase):
    def test_second_response_does_not_change_pass1(self):
        rows = [{"gold": "2", "completions": [r"\boxed{1}", r"\boxed{2}"]},
                {"gold": "3", "completions": [r"\boxed{3}", r"\boxed{0}"]}]
        result = score_rows(rows, judge=lambda gold, pred: gold == pred)
        self.assertEqual(result["pass@1"], 0.5)

    def test_unboxed_first_response_is_wrong(self):
        result = score_rows([{"gold": "2", "completions": ["2", r"\boxed{2}"]}],
                            judge=lambda gold, pred: gold == pred)
        self.assertEqual(result["pass@1"], 0)

    def test_empty_responses_fail(self):
        with self.assertRaises(ValueError):
            score_rows([{"gold": "2", "completions": []}])

    def test_last_box_is_used(self):
        self.assertEqual(extract_boxed(r"\boxed{1}, then \boxed{\frac{2}{3}}"), r"\frac{2}{3}")

    def test_prompt_matches_original_evaluator(self):
        tree = ast.parse((ROOT / "docs/provenance/legacy/eval_math_aimos.py").read_text(encoding="utf-8"))
        exemplars = next(n for n in tree.body if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "_MATH_FEWSHOT_EXEMPLARS" for t in n.targets))
        builder = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_math_prompt")
        namespace = {}
        exec(compile(ast.Module(body=[exemplars, builder], type_ignores=[]), "<original-prompt>", "exec"), namespace)
        self.assertEqual(build_math_prompt("TEST", 2), namespace["build_math_prompt"]("TEST", 2))

    def test_first_commonsense_label_is_used(self):
        self.assertEqual(extract_answer("piqa", "solution2, not solution1"), "solution2")
        self.assertEqual(extract_answer("boolq", "True"), "")

    def test_invalid_gold_is_rejected(self):
        with self.assertRaises(ValueError):
            score_task("boolq", [{"original_answer": "unknown", "generated_answer": "unknown"}])

    def test_all_eight_tasks_required_for_mean(self):
        with self.assertRaises(ValueError):
            macro_average({"boolq": {"accuracy": 1}})
        results = {task: {"accuracy": index / 7} for index, task in enumerate(TASKS)}
        self.assertAlmostEqual(macro_average(results), 0.5)

    def test_ifeval_four_metric_mean(self):
        keys = ["inst_level_strict_acc", "prompt_level_strict_acc",
                "inst_level_loose_acc", "prompt_level_loose_acc"]
        data = {"results": {"ifeval": {key + ",none": value
                                      for key, value in zip(keys, [.2, .4, .6, .8])}}}
        self.assertAlmostEqual(summarize(data)["ifeval_average"], .5)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Install training dependencies for the forward/merge check")
class SignedUpdateTests(unittest.TestCase):
    def test_legacy_forward_and_merge_match_signed_formula(self):
        import torch
        from haft.tuners.lora import Linear
        for power in [1, 2, 3, 4]:
            layer = Linear("default", 3, 2, r_ab=2, haft=power,
                           init_a="kaiming", init_b="zero", bias=False)
            with torch.no_grad():
                layer.weight.copy_(torch.tensor([[.5, -.7, .3], [-.6, .2, -.4]]))
                layer.lora_A["default"].copy_(torch.tensor([[.1, .2, -.2], [.3, -.4, .1]]))
                layer.lora_B["default"].copy_(torch.tensor([[.2, -.1], [.5, .3]]))
                weight = layer.weight + layer.weight.pow(power) * (layer.lora_B["default"] @ layer.lora_A["default"])
                x = torch.tensor([[.1, .3, -.2]])
                expected = x @ weight.T
                self.assertTrue(torch.allclose(layer(x), expected, atol=1e-6))
                layer.merge()
                self.assertTrue(torch.allclose(layer(x), expected, atol=1e-6))
                layer.unmerge()
                self.assertTrue(torch.allclose(layer(x), expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
