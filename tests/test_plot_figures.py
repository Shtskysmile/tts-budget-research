"""Smoke tests for scripts/plot_figures.py."""
from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "plot_figures.py"
EXPECTED_STEMS = (
    "fig1_pareto",
    "fig2_l1_l5_scaling",
    "fig3_ablation_and_compaction",
    "fig4_whitebox_calibration",
)


def _write_synthetic_run(
    root: Path,
    dir_name: str,
    *,
    dataset: str,
    method: str,
    seed: int,
    base_acc: float,
    base_tok: float,
    base_lat: float = 1.5,
    hbm_gb: float = 16.0,
    ablations: dict[str, bool] | None = None,
    n_items: int = 25,
) -> None:
    run_dir = root / dir_name
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(hash((dir_name, seed)) & 0xFFFFFFFF)

    rows = []
    for idx in range(n_items):
        lv = (idx % 5) + 1
        # Harder levels lower accuracy and higher tokens
        p_ok = max(0.1, min(0.98, base_acc + 0.12 * (3 - lv)))
        correct = rng.random() < p_ok
        tok = max(32.0, base_tok * (0.55 + 0.22 * lv) + rng.uniform(-25, 25))
        depth_stop = method == "veri_stop" and lv <= 2 and rng.random() < 0.7
        width_exit = method == "veri_stop" and not depth_stop and lv <= 3 and rng.random() < 0.55
        rows.append(
            {
                "problem_id": f"{dataset}_{idx:03d}",
                "dataset": dataset,
                "difficulty_level": f"L{lv}",
                "correct": correct,
                "total_generated_tokens": round(tok, 1),
                "overthinking_tokens": round(max(0.0, tok * (0.08 if method == "veri_stop" else 0.25)), 1),
                "depth_stopped": depth_stop,
                "width_early_exited": width_exit,
                "latency_sec": round(base_lat * (0.7 + 0.15 * lv), 3),
                "peak_hbm_gb": hbm_gb,
            }
        )

    (run_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    acc = sum(r["correct"] for r in rows) / len(rows)
    tok_mean = sum(r["total_generated_tokens"] for r in rows) / len(rows)
    lat_mean = sum(r["latency_sec"] for r in rows) / len(rows)
    summary = {
        "meta": {
            "method": method,
            "dataset": dataset,
            "seed": seed,
            "n_total": len(rows),
            "ablations": ablations
            or {
                "depth": False,
                "width": False,
                "contrastive": False,
                "truncation_rescue": False,
                "slot_compaction": False,
            },
        },
        "overall": {
            "accuracy": acc,
            "total_tokens_mean": tok_mean,
            "sec_per_q": lat_mean,
            "peak_hbm_gb": hbm_gb,
        },
        "paired_stats_vs_baselines": {},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    pe_err = sum((r["depth_stopped"] or r["width_early_exited"]) and not r["correct"] for r in rows) / len(rows)
    diag = {
        "calibration": {
            "ece": 0.04,
            "auroc_conf_vs_correct": 0.78,
            "n_cal": 250,
            "sha256_overlap_count": 0,
        },
        "overthinking_dynamics": {"premature_exit_error_rate": min(0.032, pe_err)},
        "delta_vs_baseline": {"acc_delta_pp": 1.8, "tok_reduction_pct": 28.0},
    }
    (run_dir / "layer_diagnostics.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")


class TestPlotFigures(unittest.TestCase):
    def test_full_qwen_and_llama_multibenchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            qwen_dir = tmp_path / "full_qwen7b"
            llama_dir = tmp_path / "full_llama8b"
            out_dir = tmp_path / "figures"

            method_specs = {
                "greedy": (0.62, 180, 0.4, 14.5),
                "dynasor": (0.65, 290, 0.7, 15.2),
                "deer": (0.67, 360, 0.9, 15.8),
                "sc8": (0.72, 1280, 3.2, 22.0),
                "cisc": (0.71, 980, 2.5, 20.5),
                "esc": (0.70, 860, 2.1, 19.2),
                "deepconf": (0.73, 940, 2.3, 19.8),
            }
            for root, tag, shift in [
                (qwen_dir, "Qwen2.5-7B-Instruct", 0.0),
                (llama_dir, "Meta-Llama-3-8B-Instruct", -0.08),
            ]:
                for m, (acc, tok, lat, hbm) in method_specs.items():
                    _write_synthetic_run(
                        root,
                        f"{tag}_math500_{m}_seed0",
                        dataset="math500",
                        method=m,
                        seed=0,
                        base_acc=acc + shift,
                        base_tok=tok,
                        base_lat=lat,
                        hbm_gb=hbm,
                    )
                for seed in (0, 1, 2):
                    _write_synthetic_run(
                        root,
                        f"{tag}_math500_veri_stop_seed{seed}",
                        dataset="math500",
                        method="veri_stop",
                        seed=seed,
                        base_acc=0.76 + shift + 0.01 * (seed - 1),
                        base_tok=720 + 25 * (seed - 1),
                        base_lat=1.6,
                        hbm_gb=16.8,
                    )
                for suffix, ab_key, acc_d, tok_d in [
                    ("veri_stop_nodepth", "depth", -0.02, 180),
                    ("veri_stop_nowidth", "width", -0.03, 140),
                    ("veri_stop_norescue", "truncation_rescue", -0.04, -30),
                    ("veri_stop_nocomp", "slot_compaction", 0.00, 10),
                ]:
                    ab = {
                        "depth": ab_key == "depth",
                        "width": ab_key == "width",
                        "contrastive": False,
                        "truncation_rescue": ab_key == "truncation_rescue",
                        "slot_compaction": ab_key == "slot_compaction",
                    }
                    _write_synthetic_run(
                        root,
                        f"{tag}_math500_{suffix}_seed0",
                        dataset="math500",
                        method="veri_stop",
                        seed=0,
                        base_acc=0.76 + shift + acc_d,
                        base_tok=720 + tok_d,
                        base_lat=2.2 if ab_key == "slot_compaction" else 1.7,
                        hbm_gb=21.5 if ab_key == "slot_compaction" else 17.0,
                        ablations=ab,
                    )
                # Multi-benchmark GSM8K and ARC-C
                for ds in ("gsm8k", "arc_c"):
                    for m, acc, tok in [
                        ("sc8", 0.80 + shift, 1100),
                        ("esc", 0.78 + shift, 820),
                        ("deepconf", 0.79 + shift, 860),
                        ("veri_stop", 0.82 + shift, 640),
                    ]:
                        _write_synthetic_run(
                            root,
                            f"{tag}_{ds}_{m}_seed0",
                            dataset=ds,
                            method=m,
                            seed=0,
                            base_acc=acc,
                            base_tok=tok,
                        )

            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--qwen-dir",
                    str(qwen_dir),
                    "--llama-dir",
                    str(llama_dir),
                    "--out-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(res.returncode, 0)
            for stem in EXPECTED_STEMS:
                for ext in (".pdf", ".png"):
                    p = out_dir / f"{stem}{ext}"
                    self.assertTrue(p.is_file(), f"Missing {p}")
                    self.assertGreater(p.stat().st_size, 1024, f"Empty/tiny file {p}")

    def test_poc_qwen_only_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            qwen_dir = tmp_path / "poc_qwen7b"
            out_dir = tmp_path / "figures_poc"

            for m, acc, tok, lat, hbm in [
                ("greedy", 0.60, 190, 0.4, 14.2),
                ("sc8", 0.72, 1250, 3.1, 21.8),
                ("esc", 0.69, 880, 2.0, 19.0),
                ("deepconf", 0.71, 910, 2.2, 19.5),
                ("veri_stop", 0.75, 700, 1.5, 16.5),
                ("veri_stop_nocomp", 0.75, 705, 2.3, 21.2),
            ]:
                meth = "veri_stop" if m.startswith("veri_stop") else m
                ab = {
                    "depth": False,
                    "width": False,
                    "contrastive": False,
                    "truncation_rescue": False,
                    "slot_compaction": m == "veri_stop_nocomp",
                }
                _write_synthetic_run(
                    qwen_dir,
                    f"Qwen2.5-7B-Instruct_{m}_seed0",
                    dataset="math500",
                    method=meth,
                    seed=0,
                    base_acc=acc,
                    base_tok=tok,
                    base_lat=lat,
                    hbm_gb=hbm,
                    ablations=ab,
                )

            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--qwen-dir",
                    str(qwen_dir),
                    "--out-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            for stem in EXPECTED_STEMS:
                for ext in (".pdf", ".png"):
                    p = out_dir / f"{stem}{ext}"
                    self.assertTrue(p.is_file(), f"Missing {p}")
                    self.assertGreater(p.stat().st_size, 1024, f"Empty/tiny file {p}")


if __name__ == "__main__":
    unittest.main()
