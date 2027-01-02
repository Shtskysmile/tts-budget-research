from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

_ROOT = Path(__file__).resolve().parents[1]
_SRC = str(_ROOT / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tts_budget.engine import TraceRecord


def _load_bench_module():
    path = _ROOT / "scripts" / "bench_throughput.py"
    spec = importlib.util.spec_from_file_location("bench_throughput", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class _MockTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def decode(self, token_ids, skip_special_tokens=True):
        return ""


class _MockEngine:
    def __init__(self, device: str = "cpu"):
        self.model = object()
        self.model_name = "mock-model"
        self.device = device
        self.tokenizer = _MockTokenizer()

    def encode(self, prompt: str, dataset: str | None = None):
        length = max(2, len(prompt.split()))
        return torch.arange(1, length + 1, dtype=torch.long).unsqueeze(0)


class TestBenchThroughput(unittest.TestCase):
    def test_schema_and_waves_q1_q2(self):
        mod = _load_bench_module()
        engine = _MockEngine()
        items = [
            {"problem_id": "p0", "problem": "Solve 1 + 1", "gold_answer": "2"},
            {"problem_id": "p1", "problem": "Solve 2 + 2 please", "gold_answer": "2"},
        ]
        calls = []

        def fake_decode(
            model,
            input_ids,
            attention_mask,
            max_new_tokens=128,
            enable_slot_compaction=True,
            temperature=0.0,
            chunk_size=16,
            tokenizer=None,
            seed=None,
            online_stop_fn=None,
            online_stop_reason="online_prune",
        ):
            batch = int(input_ids.shape[0])
            calls.append((batch, bool(enable_slot_compaction), online_stop_fn is not None, chunk_size))
            traces = []
            for i in range(batch):
                text = "Therefore \\boxed{2}" if (i % 4) in (0, 1) else f"guess {i}"
                conf = [0.95] * 8 if "boxed" in text else [0.1] * 8
                top1 = [0.95] * 8 if "boxed" in text else [0.1] * 8
                traces.append(
                    TraceRecord(
                        token_ids=[1] * 8,
                        text=text,
                        num_generated_tokens=8,
                        per_token_conf=conf,
                        per_token_top1_prob=top1,
                    )
                )
            events = batch // 2 if enable_slot_compaction else 0
            return {"traces": traces, "slot_compaction_events": events, "probe_tokens": 0}

        payload = mod.run_throughput_benchmark(
            engine,
            items,
            calibration={"tau_width": 0.5, "tau_depth": 0.5},
            q_values=[1, 2],
            max_tokens=32,
            temperature=0.7,
            seed=0,
            dataset="math500",
            decode_fn=fake_decode,
        )

        self.assertIn("meta", payload)
        self.assertIn("results", payload)
        results = payload["results"]
        expected_modes = {
            "sc8_batched": "sc8_batched_compacted",
            "veri_stop_batched": "veri_stop_batched_compacted",
            "veri_stop_nocomp_batched": "veri_stop_batched_uncompacted",
        }
        for cfg, mode in expected_modes.items():
            self.assertIn(cfg, results)
            for q_key in ("1", "2"):
                cell = results[cfg][q_key]
                self.assertEqual(cell["status"], "ok")
                self.assertEqual(cell["method_mode"], mode)
                self.assertEqual(cell["q"], int(q_key))
                self.assertEqual(cell["n_queries"], 2)
                for key in (
                    "accuracy",
                    "wall_sec",
                    "queries_per_min",
                    "total_generated_tokens",
                    "tokens_per_sec",
                    "peak_hbm_gb",
                    "mean_width",
                    "slot_compaction_events",
                    "speedup_vs_sc8",
                ):
                    self.assertIn(key, cell)
                self.assertEqual(cell["accuracy"], 1.0)
                self.assertGreater(cell["queries_per_min"], 0.0)
                self.assertGreater(cell["speedup_vs_sc8"], 0.0)

        self.assertEqual(results["sc8_batched"]["1"]["speedup_vs_sc8"], 1.0)
        # sc8_batched must use compaction (matching production SC@8).
        self.assertGreater(results["sc8_batched"]["2"]["slot_compaction_events"], 0)
        self.assertGreater(results["veri_stop_batched"]["2"]["slot_compaction_events"], 0)
        self.assertEqual(results["veri_stop_nocomp_batched"]["2"]["slot_compaction_events"], 0)
        # Ensure Wave 2 / Wave 3 escalation actually ran when queries did not resolve.
        self.assertGreater(results["veri_stop_batched"]["2"]["mean_width"], 2.0)
        # Ensure veri_stop waves passed online_stop_fn and chunk_size=64.
        veri_calls = [c for c in calls if c[2]]
        self.assertTrue(veri_calls)
        self.assertTrue(all(c[3] == 64 for c in veri_calls))

    def test_oom_handled_gracefully(self):
        mod = _load_bench_module()
        engine = _MockEngine()
        items = [{"problem_id": "p0", "problem": "Solve 1 + 1", "gold_answer": "2"}]

        def oom_decode(*args, **kwargs):
            if int(args[1].shape[0]) >= 8:
                raise RuntimeError("NPU out of memory")
            return {
                "traces": [
                    TraceRecord(
                        token_ids=[1] * 4,
                        text="\\boxed{2}",
                        num_generated_tokens=4,
                        per_token_conf=[0.9] * 4,
                        per_token_top1_prob=[0.9] * 4,
                    )
                    for _ in range(int(args[1].shape[0]))
                ],
                "slot_compaction_events": 1,
                "probe_tokens": 0,
            }

        payload = mod.run_throughput_benchmark(
            engine,
            items,
            calibration={"tau_width": 0.5, "tau_depth": 0.5},
            q_values=[1],
            max_tokens=16,
            dataset="math500",
            decode_fn=oom_decode,
        )
        self.assertEqual(payload["results"]["sc8_batched"]["1"]["status"], "oom")
        self.assertIn("error", payload["results"]["sc8_batched"]["1"])
        self.assertEqual(payload["results"]["veri_stop_batched"]["1"]["status"], "ok")
        self.assertIsNone(payload["results"]["veri_stop_batched"]["1"]["speedup_vs_sc8"])
        # Q=1 failure must cause fail-closed non-zero exit code.
        self.assertEqual(mod._check_exit_status(payload), 1)

    def test_calibration_mismatch_rejected(self):
        mod = _load_bench_module()
        base = {
            "model": "/models/Qwen2.5-7B-Instruct",
            "dataset": "math500",
            "dtype": "float32",
            "max_tokens": 512,
        }
        mod.validate_calibration(
            base,
            model="/models/Qwen2.5-7B-Instruct",
            dataset="math500",
            dtype="float32",
            max_tokens=512,
        )
        with self.assertRaises(ValueError):
            mod.validate_calibration(base, model="/models/Other", dataset="math500")
        with self.assertRaises(ValueError):
            mod.validate_calibration(base, model="/models/Qwen2.5-7B-Instruct", dataset="gsm8k")
        with self.assertRaises(ValueError):
            mod.validate_calibration(
                base,
                model="/models/Qwen2.5-7B-Instruct",
                dataset="math500",
                dtype="float16",
            )
        with self.assertRaises(ValueError):
            mod.validate_calibration(
                base,
                model="/models/Qwen2.5-7B-Instruct",
                dataset="math500",
                max_tokens=1024,
            )

    def test_require_accelerator_rejects_cpu(self):
        mod = _load_bench_module()
        with self.assertRaises(RuntimeError):
            mod._ensure_accelerator("cpu", True)
        with self.assertRaises(RuntimeError):
            mod._ensure_accelerator("cpu:0", True)
        # Allowed when flag is False or device is an accelerator.
        mod._ensure_accelerator("cpu", False)
        mod._ensure_accelerator("npu:0", True)
        mod._ensure_accelerator("cuda:0", True)

    def test_main_exits_nonzero_when_all_cells_oom_and_saves_json(self):
        mod = _load_bench_module()
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "cal.json"
            out_path = Path(tmp) / "out.json"
            cal_path.write_text(
                json.dumps(
                    {
                        "model": "mock-model",
                        "dataset": "math500",
                        "dtype": "float16",
                        "max_tokens": 32,
                        "tau_width": 0.5,
                        "tau_depth": 0.5,
                    }
                ),
                encoding="utf-8",
            )

            def always_oom(*args, **kwargs):
                raise RuntimeError("NPU out of memory")

            with (
                mock.patch.object(
                    mod,
                    "load_dataset",
                    return_value=[{"problem_id": "p0", "problem": "1+1", "gold_answer": "2"}],
                ),
                mock.patch.object(mod, "InferenceEngine", return_value=_MockEngine(device="cpu")),
                mock.patch.object(mod, "batched_decode_with_compaction", side_effect=always_oom),
            ):
                rc = mod.main(
                    [
                        "--model",
                        "mock-model",
                        "--dtype",
                        "float16",
                        "--dataset",
                        "math500",
                        "--calibration",
                        str(cal_path),
                        "--n-queries",
                        "1",
                        "--q-values",
                        "1,2",
                        "--max-tokens",
                        "32",
                        "--output",
                        str(out_path),
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertTrue(out_path.is_file())
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["results"]["sc8_batched"]["1"]["status"], "oom")
            self.assertEqual(saved["results"]["veri_stop_batched"]["2"]["status"], "oom")

    def test_depth_callback_uses_exact_prompt_boundary_entropy_hist0(self):
        mod = _load_bench_module()
        engine = _MockEngine()
        fake_probe_record = mock.Mock(num_generated_tokens=4, geom_prob=0.95, answer=None)

        # Case 1: hist[0] = 0.2, hist[1:32] = 2.0, hist[-16:] = 0.5.
        # Under hist[:32] mean, prefix_h (~1.94) > recent_h (0.5) would wrongly trigger.
        # Under exact hist[0] = 0.2, recent_h (0.5) >= prefix_h (0.2) must NOT trigger.
        hist_no_trigger = [0.2] + [2.0] * 31 + [0.5] * 32
        probe_counts_1: dict[tuple[int, int], int] = {}
        accepted_1: list[dict[int, str]] = [{}]
        stopped_slots_1: set[tuple[int, int]] = set()
        cb1 = mod._make_depth_callback(
            engine,
            kind="math",
            tau_depth=0.5,
            max_tokens=512,
            slot_map=[(0, 0)],
            probe_counts=probe_counts_1,
            accepted_by_query=accepted_1,
            depth_stop_slots=stopped_slots_1,
        )
        with (
            mock.patch.object(mod, "_decode_text", return_value="Therefore \\boxed{2}"),
            mock.patch.object(mod, "_probe", return_value=fake_probe_record) as mock_probe,
            mock.patch.object(mod, "_probe_answer", return_value="2"),
        ):
            stopped, spent = cb1(64, [0], [[1] * 64], None, [hist_no_trigger], None, None, None, None)
        self.assertEqual(stopped, [])
        self.assertEqual(spent, 0)
        mock_probe.assert_not_called()
        self.assertEqual(probe_counts_1, {})
        self.assertEqual(accepted_1, [{}])
        self.assertEqual(stopped_slots_1, set())

        # Case 2: recent_h (0.5) < hist[0] (1.0) must trigger probe and stop slot.
        hist_trigger = [1.0] + [0.1] * 31 + [0.5] * 32
        probe_counts_2: dict[tuple[int, int], int] = {}
        accepted_2: list[dict[int, str]] = [{}]
        stopped_slots_2: set[tuple[int, int]] = set()
        cb2 = mod._make_depth_callback(
            engine,
            kind="math",
            tau_depth=0.5,
            max_tokens=512,
            slot_map=[(0, 0)],
            probe_counts=probe_counts_2,
            accepted_by_query=accepted_2,
            depth_stop_slots=stopped_slots_2,
        )
        with (
            mock.patch.object(mod, "_decode_text", return_value="Therefore \\boxed{2}"),
            mock.patch.object(mod, "_probe", return_value=fake_probe_record) as mock_probe,
            mock.patch.object(mod, "_probe_answer", return_value="2"),
        ):
            stopped, spent = cb2(64, [0], [[1] * 64], None, [hist_trigger], None, None, None, None)
        self.assertEqual(stopped, [0])
        self.assertEqual(spent, 4)
        mock_probe.assert_called_once()
        self.assertEqual(probe_counts_2, {(0, 0): 1})
        self.assertEqual(accepted_2, [{0: "2"}])
        self.assertEqual(stopped_slots_2, {(0, 0)})


if __name__ == "__main__":
    unittest.main()
