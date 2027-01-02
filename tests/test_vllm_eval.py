import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tts_budget.parsing import extract_answer, extract_boxed_continuation, extract_explicit_answer


def test_arc_c_last_boxed_and_last_explicit_answers():
    assert extract_answer(r"\boxed{C}", "arc_c") == "C"
    assert extract_answer(r"Option A is wrong. Therefore, the answer is **C**", "arc_c") == "C"
    assert extract_explicit_answer(r"Option A is wrong. Therefore, the answer is **C**", "arc_c") == "C"
    assert extract_answer(r"Answer: B, but final answer is \boxed{(\text{D})}", "arc_c") == "D"
    assert extract_explicit_answer(r"Answer: B, but final answer is \boxed{\text{D}}", "arc_c") == "D"
    assert extract_answer("Reasoning (A), final line: (E)", "arc_c") == "E"
    assert extract_boxed_continuation("C}", "arc_c") == "C"


def test_arc_c_bold_and_last_phrase():
    assert extract_answer("The answer is **C**", "arc_c") == "C"
    assert extract_explicit_answer("Option A is tempting. Correct answer: E.", "arc_c") == "E"


def load_runner():
    spec = importlib.util.spec_from_file_location("run_vllm_eval", ROOT / "scripts/run_vllm_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "CHAT:" + messages[-1]["content"]


class FakeLLM:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate(self, prompts, params, use_tqdm=False):
        self.calls.append((list(prompts), params))
        batch = []
        n = params.get("n", 1) if isinstance(params, dict) else getattr(params, "n", 1)
        for _ in prompts:
            outs = []
            for _ in range(n):
                text, reason, toks = self.outputs.pop(0) if self.outputs else (r"\boxed{42}", "stop", 3)
                outs.append(type("Out", (), {"text": text, "finish_reason": reason, "token_ids": list(range(toks)), "logprobs": []})())
            batch.append(type("Req", (), {"outputs": outs})())
        return batch


def test_runner_module_is_lazy_and_has_aggregation():
    runner = load_runner()
    assert hasattr(runner, "aggregate_shards")
    assert "pandas" not in sys.modules
    merged = runner.aggregate_shards([
        {"greedy": {"accuracy_pct": 50, "total_wall_sec": 2, "num_queries": 1}},
        {"greedy": {"accuracy_pct": 100, "total_wall_sec": 1, "num_queries": 3}},
    ], "greedy")
    assert merged["accuracy_pct"] == 87.5
    assert merged["num_queries"] == 4


def test_vllm_fake_end_to_end_methods_and_rescue(tmp_path):
    runner = load_runner()
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps({"problem_id": "q1", "problem": "Compute 6*7", "answer": "42"}) + "\n")
    outputs = [
        (r"\boxed{42}", "stop", 3),  # greedy
        (r"\boxed{42}", "stop", 3), (r"\boxed{42}", "stop", 3),  # sc8 batch
        ("<think>work", "length", 8),  # sc8_rescue trace
        ("42", "stop", 1),  # rescue continuation
    ]
    fake = FakeLLM(outputs)
    args = runner.build_parser().parse_args(["--model_path", "fake", "--task", "math500", "--data_path", str(data), "--methods", "greedy sc8 sc8_rescue", "--num_paths", "2", "--out_dir", str(tmp_path / "out"), "--allow_partial_dataset"])
    result = runner.run(args, llm=fake, tokenizer=FakeTokenizer())
    assert {"greedy", "sc8", "sc8_rescue", "matched_pool_replay"}.issubset(result["methods"])
    assert (tmp_path / "out" / "sc8_traces.jsonl").exists()
    assert any("</think>" in prompt for prompts, _ in fake.calls for prompt in prompts)
    assert (tmp_path / "out" / "metrics_sc8_rescue.jsonl").exists()
    replay = result["methods"]["matched_pool_replay"]
    assert isinstance(replay["shared_pool_wall_sec"], float)
    for policy in ("sc8", "esc", "deepconf"):
        assert replay[policy]["total_wall_sec"] is None
        assert replay[policy]["sec_per_query"] is None
        assert replay[policy]["qps"] is None
    for live in ("greedy", "sc8", "sc8_rescue"):
        assert isinstance(result["methods"][live]["start_ts"], float)
        assert isinstance(result["methods"][live]["end_ts"], float)
        assert result["methods"][live]["end_ts"] >= result["methods"][live]["start_ts"]


def test_depth_check_runs_only_once_on_first_explicit_answer(tmp_path):
    runner = load_runner()
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps({"problem_id": "q1", "problem": "Compute 6*7", "answer": "42"}) + "\n")
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"tau_depth": 0.99, "tau_width": 0.4, "model_path": "fake", "sha256_overlap_count": 0, "n_cal": 250, "max_new_tokens": 12}))

    class ConfLLM:
        def __init__(self):
            self.calls = 0

        def generate(self, prompts, params, use_tqdm=False):
            self.calls += 1
            batch = []
            for _ in prompts:
                if self.calls == 1:
                    # Low confidence on first explicit answer -> must NOT stop on chunk 1.
                    lps = [{f"t{i}": -3.0 for i in range(20)}]
                    out = type("Out", (), {"text": r"work \boxed{42}", "finish_reason": "length", "token_ids": [1, 2, 3, 4], "logprobs": lps})()
                else:
                    # High confidence on second chunk -> must NOT re-check tau_depth!
                    lps = [{"t0": -0.0001}]
                    out = type("Out", (), {"text": " more", "finish_reason": "length", "token_ids": [5, 6, 7, 8], "logprobs": lps})()
                batch.append(type("Req", (), {"outputs": [out]})())
            return batch

    args = runner.build_parser().parse_args([
        "--model_path", "fake", "--task", "math500", "--data_path", str(data),
        "--calib_json", str(calibration), "--methods", "veri_stop_no_rescue", "--num_paths", "2",
        "--max_new_tokens", "12", "--chunk_tokens", "4", "--out_dir", str(tmp_path / "out"), "--allow_partial_dataset",
    ])
    runner.run(args, llm=ConfLLM(), tokenizer=FakeTokenizer())
    row = json.loads((tmp_path / "out" / "metrics_veri_stop_no_rescue.jsonl").read_text())
    assert row["depth_stopped"] is False


def test_veri_stop_is_two_wave_cascade_and_esc_stays_four_wave(tmp_path):
    runner = load_runner()
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps({"problem_id": "q1", "problem": "Compute", "answer": "42"}) + "\n")
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"tau_depth": None, "tau_width": None, "model_path": "fake", "sha256_overlap_count": 0, "n_cal": 250, "max_new_tokens": 16}))
    fake_vs = FakeLLM([("Let us compute", "stop", 2)] * 8)
    args_vs = runner.build_parser().parse_args([
        "--model_path", "fake", "--task", "math500", "--data_path", str(data),
        "--calib_json", str(calibration), "--methods", "veri_stop_no_rescue", "--num_paths", "8",
        "--max_new_tokens", "16", "--out_dir", str(tmp_path / "out_vs"), "--allow_partial_dataset",
    ])
    runner.run(args_vs, llm=fake_vs, tokenizer=FakeTokenizer())
    assert [len(prompts) for prompts, _ in fake_vs.calls] == [2, 6]

    fake_esc = FakeLLM([("Let us compute", "stop", 2)] * 8)
    args_esc = runner.build_parser().parse_args([
        "--model_path", "fake", "--task", "math500", "--data_path", str(data),
        "--methods", "esc", "--num_paths", "8", "--max_new_tokens", "16",
        "--out_dir", str(tmp_path / "out_esc"), "--allow_partial_dataset",
    ])
    runner.run(args_esc, llm=fake_esc, tokenizer=FakeTokenizer())
    assert [len(prompts) for prompts, _ in fake_esc.calls] == [2, 2, 2, 2]


def test_parallel_shard_merge_uses_makespan_not_sum():
    script = (ROOT / "scripts/run_8npu_vllm_eval.sh").read_text()
    start = script.index("def merge(rows):")
    end = script.index("aggregates=[]", start)
    ns = {}
    exec(script[start:end], ns)
    merge = ns["merge"]
    merged = merge([
        {"num_queries": 10, "total_wall_sec": 100.0, "start_ts": 1000.0, "end_ts": 1100.0},
        {"num_queries": 10, "total_wall_sec": 120.0, "start_ts": 1005.0, "end_ts": 1125.0},
    ])
    assert merged["makespan_wall_sec"] == 125.0
    assert merged["total_wall_sec"] == 125.0
    assert merged["device_wall_sec"] == 220.0
    assert merged["sec_per_query"] == pytest.approx(125.0 / 20)
    assert merged["qps"] == pytest.approx(20 / 125.0)
    replay_merged = merge([
        {"num_queries": 10, "total_wall_sec": None},
        {"num_queries": 10, "total_wall_sec": None},
    ])
    assert replay_merged["total_wall_sec"] is None
    assert replay_merged["sec_per_query"] is None
    assert replay_merged["qps"] is None


def test_calibration_overlap_guard_and_calibrate_only(tmp_path):
    runner = load_runner()
    cal = tmp_path / "cal.jsonl"
    test = tmp_path / "test.jsonl"
    row = lambda pid, problem: {"problem_id": pid, "problem": problem, "answer": "42"}
    cal.write_text("\n".join(json.dumps(row(f"c{i}", f"cal {i}")) for i in range(250)) + "\n")
    test.write_text(json.dumps(row("t", "test unique")) + "\n")
    fake = FakeLLM([])
    args = runner.build_parser().parse_args(["--model_path", "fake", "--task", "math500", "--data_path", str(test), "--cal_data_path", str(cal), "--calibrate_only", "--out_dir", str(tmp_path / "out"), "--allow_partial_dataset"])
    calibrated = runner.run(args, llm=fake, tokenizer=FakeTokenizer())
    assert calibrated["calibrated"] is True
    assert fake.calls[0][1]["n"] == 1
    assert fake.calls[0][1]["logprobs"] == 20
    assert fake.calls[0][1]["temperature"] == args.temperature
    assert fake.calls[0][1]["top_p"] == args.top_p
    assert fake.calls[0][1]["top_k"] == args.top_k
    saved = calibrated["calibration"]
    assert saved["n_cal"] == 250
    assert saved["sha256_overlap_count"] == 0
    assert saved["max_new_tokens"] == args.max_new_tokens
    assert saved["chunk_tokens"] == args.chunk_tokens
    assert "ece" in saved and "auroc_conf_vs_correct" in saved
    test.write_text(json.dumps(row("t", "cal 1")) + "\n")
    with pytest.raises(ValueError, match="overlap"):
        runner.run(args, llm=fake, tokenizer=FakeTokenizer())


def test_wave_methods_write_metrics_and_rescue_before_consensus(tmp_path):
    runner = load_runner()
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps({"problem_id": "q1", "problem": "Compute 6*7", "answer": "42"}) + "\n")
    args = runner.build_parser().parse_args([
        "--model_path", "fake", "--task", "math500", "--data_path", str(data),
        "--methods", "esc esc_rescue veri_stop_no_rescue veri_stop", "--num_paths", "4",
        "--max_new_tokens", "16", "--chunk_tokens", "4", "--out_dir", str(tmp_path / "out"), "--allow_partial_dataset",
    ])
    result = runner.run(args, llm=FakeLLM([]), tokenizer=FakeTokenizer())
    for method in ("esc", "esc_rescue", "veri_stop_no_rescue", "veri_stop"):
        assert result["methods"][method]["num_queries"] == 1
        row = json.loads((tmp_path / "out" / f"metrics_{method}.jsonl").read_text())
        assert row["pred_answer"] == "42"
        assert row["num_rounds"] == 1


def test_esc_rescue_runs_one_wave_batched_qwen_think_rescue(tmp_path):
    runner = load_runner()
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps({"problem_id": "q1", "problem": "Compute 6*7", "answer": "42"}) + "\n")
    fake = FakeLLM([("<think>unfinished", "length", 4), ("<think>also unfinished", "length", 4), ("42}", "stop", 1), ("42}", "stop", 1)])
    args = runner.build_parser().parse_args([
        "--model_path", "fake", "--task", "math500", "--data_path", str(data),
        "--methods", "esc_rescue", "--num_paths", "4", "--chunk_tokens", "4",
        "--max_new_tokens", "8", "--out_dir", str(tmp_path / "out"), "--allow_partial_dataset",
    ])
    runner.run(args, llm=fake, tokenizer=FakeTokenizer())
    assert len(fake.calls) == 2
    generation_prompts, generation_params = fake.calls[0]
    assert len(generation_prompts) == 2
    assert generation_params["max_tokens"] == 8
    rescue_prompts, rescue_params = fake.calls[1]
    assert rescue_params["stop"] == ["\n"]
    assert len(rescue_prompts) == 2
    assert all("</think>" in prompt for prompt in rescue_prompts)


def test_veri_stop_depth_and_width_exit_with_calibrated_thresholds(tmp_path):
    runner = load_runner()
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps({"problem_id": "q1", "problem": "Compute 6*7", "answer": "42"}) + "\n")
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"tau_depth": 0.0, "tau_width": 0.4, "model_path": "fake", "sha256_overlap_count": 0, "n_cal": 250, "max_new_tokens": 16}))
    fake = FakeLLM([(r"work \boxed{42}", "length", 4), (r"work \boxed{42}", "length", 4)])
    args = runner.build_parser().parse_args([
        "--model_path", "fake", "--task", "math500", "--data_path", str(data),
        "--calib_json", str(calibration), "--methods", "veri_stop", "--num_paths", "4",
        "--max_new_tokens", "16", "--chunk_tokens", "4", "--out_dir", str(tmp_path / "out"), "--allow_partial_dataset",
    ])
    runner.run(args, llm=fake, tokenizer=FakeTokenizer())
    row = json.loads((tmp_path / "out" / "metrics_veri_stop.jsonl").read_text())
    assert row["depth_stopped"] is True
    assert row["width_exited"] is True
    assert row["num_rounds"] == 1


def test_confidence_uses_top_k_residual_tail_entropy():
    runner = load_runner()
    peaked = [{"t0": -0.001, "t1": -10.0}]
    assert runner._confidence(peaked) > 0.9
    uniform = [{f"token{i}": -6.907755278982137 for i in range(20)}]
    assert runner._confidence(uniform) < 0.05

def test_vote_clusters_equivalent_math_answers():
    runner=load_runner()
    traces=[{"explicit_answer":a,"conf":1.} for a in ["1/2","0.5","0","0","1/2"]]
    assert runner._vote(traces,"math500")[0] == "1/2"

def test_explicit_missing_calibration_cache_fails_closed(tmp_path):
    runner=load_runner()
    data=tmp_path/"test.jsonl"; data.write_text(json.dumps({"problem_id":"q","problem":"p","answer":"1"})+"\n")
    missing=tmp_path/"absent.json"
    args=runner.build_parser().parse_args(["--model_path","fake","--task","math500","--data_path",str(data),"--calib_json",str(missing),"--methods","veri_stop","--allow_partial_dataset","--out_dir",str(tmp_path/"out")])
    with pytest.raises(FileNotFoundError): runner.run(args,llm=FakeLLM([]),tokenizer=FakeTokenizer())

def test_width_none_fails_closed_and_consensus_needs_explicit_answers(tmp_path):
    runner = load_runner()
    data = tmp_path / "test.jsonl"
    data.write_text(json.dumps({"problem_id": "q1", "problem": "Compute", "answer": "42"}) + "\n")
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({"tau_depth": None, "tau_width": None, "model_path": "fake", "sha256_overlap_count": 0, "n_cal": 250, "max_new_tokens": 16}))
    fake = FakeLLM([("Let us compute", "stop", 2)] * 8)
    args = runner.build_parser().parse_args(["--model_path", "fake", "--task", "math500", "--data_path", str(data), "--calib_json", str(calibration), "--methods", "veri_stop_no_rescue esc", "--num_paths", "4", "--max_new_tokens", "16", "--out_dir", str(tmp_path / "out"), "--allow_partial_dataset"])
    runner.run(args, llm=fake, tokenizer=FakeTokenizer())
    assert len(fake.calls) == 4  # two full, unchunked ESC waves; two full VERI-STOP waves

def test_official_dataset_denominator_checked_before_sharding(tmp_path):
    runner = load_runner()
    data = tmp_path / "tiny.jsonl"
    data.write_text(json.dumps({"problem_id": "q1", "problem": "p", "answer": "1", "difficulty_level": 1}) + "\n")
    args = runner.build_parser().parse_args(["--model_path", "fake", "--task", "math500", "--data_path", str(data), "--num_shards", "100", "--shard_idx", "0", "--out_dir", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="exactly 500"):
        runner.run(args, llm=FakeLLM([]), tokenizer=FakeTokenizer())


def test_depth_calibration_fails_closed_without_eligible_observations(tmp_path):
    runner = load_runner()
    cal = tmp_path / "cal.jsonl"
    test = tmp_path / "test.jsonl"
    row = lambda pid, problem: {"problem_id": pid, "problem": problem, "answer": "42"}
    cal.write_text("\n".join(json.dumps(row(f"c{i}", f"cal {i}")) for i in range(250)) + "\n")
    test.write_text(json.dumps(row("t", "test unique")) + "\n")
    # Every calibration trace stops naturally (reason="stop"), so zero are depth-eligible.
    fake = FakeLLM([(r"\boxed{42}", "stop", 4)] * 750)
    args = runner.build_parser().parse_args([
        "--model_path", "fake", "--task", "math500", "--data_path", str(test),
        "--cal_data_path", str(cal), "--calibrate_only", "--max_new_tokens", "16",
        "--chunk_tokens", "4", "--out_dir", str(tmp_path / "out"), "--allow_partial_dataset",
    ])
    res = runner.run(args, llm=fake, tokenizer=FakeTokenizer())
    assert res["calibration"]["tau_depth"] is None
