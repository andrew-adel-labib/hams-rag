"""Task runner, two-pass judging and the error-analysis guard (CPU, no network, no Docker)."""
import importlib.util
import json
import sys

import pytest
from conftest import ROOT

from hams_rag.eval.generation import JUDGE_KEYS, build_report, score_answer
from hams_rag.eval.judge import HeuristicJudge


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sys.path.insert(0, str(ROOT / "scripts"))
tasks = _load("tasks", "tasks.py")
judge_outputs = _load("judge_outputs", "scripts/judge_outputs.py")
native_stack = _load("native_stack", "scripts/native_stack.py")
error_analysis = _load("error_analysis", "scripts/error_analysis.py")

CTX = [{"chunk_id": "c1", "text": "Delivery inside Riyadh costs 150 SAR and takes 3 working days."},
       {"chunk_id": "c2", "text": "Delivery to Jeddah costs 200 SAR and takes 5 working days."}]
PAYLOAD = {"answer": "Delivery inside Riyadh costs 150 SAR [1]. It takes 3 working days [1].", "not_found": False,
           "contexts": CTX, "citations": [{"id": 1, "chunk_id": "c1", "snippet": CTX[0]["text"][:40]}], "grounding": {}}
QUESTION, REFERENCE = "How much is delivery in Riyadh?", "Delivery inside Riyadh costs 150 SAR."


# ------------------------------------------------------------------------------------ two-pass judge
def test_two_pass_scores_equal_one_pass():
    judge = HeuristicJudge()
    one_pass = score_answer(judge, QUESTION, PAYLOAD, REFERENCE, True, "en")
    row = {"id": "q1", "mode": "smart_ai_search", "bucket": "en", "tags": [], "question": QUESTION,
           "answer": PAYLOAD["answer"], "reference": REFERENCE, "citations": PAYLOAD["citations"], "contexts": CTX,
           "s": score_answer(None, QUESTION, PAYLOAD, REFERENCE, True, "en")}
    assert not any(k in row["s"] for k in JUDGE_KEYS)          # pass 1 has no judge metrics
    row["s"].update(judge_outputs.judge_row(judge, row))        # pass 2
    assert row["s"] == one_pass


def test_not_found_rows_get_no_judge_metrics():
    row = {"id": "q2", "mode": "smart_ai_search", "question": "x", "answer": "NOT_FOUND", "reference": "",
           "s": {"not_found": True, "answerable": False}}
    assert judge_outputs.judge_row(HeuristicJudge(), row) == {}


def test_judge_outputs_rewrites_reports(tmp_path):
    rows = []
    for i in range(3):
        rows.append({"id": f"q{i}", "mode": "smart_ai_search", "bucket": "en", "tags": [], "question": QUESTION,
                     "answer": PAYLOAD["answer"], "reference": REFERENCE, "citations": PAYLOAD["citations"],
                     "contexts": CTX, "s": score_answer(None, QUESTION, PAYLOAD, REFERENCE, True, "en")})
    (tmp_path / "generation_outputs_base.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    header = {"profile": "base", "judge": "none:", "models": {"llm": "m"}}
    (tmp_path / "generation_base.json").write_text(json.dumps(build_report(rows, header, judged=False)))

    class Args:
        limit, dry_run, fresh, judge = None, False, False, "heuristic"

    assert judge_outputs.process_profile("base", HeuristicJudge(), "heuristic:", tmp_path, Args())
    rep = json.loads((tmp_path / "generation_base.json").read_text())
    assert rep["judge"] == "heuristic:" and rep["models"] == {"llm": "m"} and "judged_at" in rep
    assert rep["smart_ai_search"]["overall"]["faithfulness"] == 1.0
    assert "hallucination_rate_answerable" in rep["smart_ai_search"]["overall"]
    assert (tmp_path / "judge_cache_base_heuristic.jsonl").exists()
    # resume: a second run judges nothing new and gives the same report
    assert judge_outputs.process_profile("base", HeuristicJudge(), "heuristic:", tmp_path, Args())
    assert json.loads((tmp_path / "generation_base.json").read_text())["smart_ai_search"] == rep["smart_ai_search"]


# --------------------------------------------------------------------------------------- task runner
def test_every_task_has_help_and_listing_shows_groups(capsys):
    assert all(group and help_text for group, help_text, _ in tasks.TASKS.values())
    assert tasks.main([]) == 0
    out = capsys.readouterr().out
    for group in ("Setup", "Quality", "Data", "Training", "Serving", "Benchmarks", "Judge", "Reports", "Local"):
        assert group in out


def test_unknown_task_is_rejected():
    assert tasks.main(["no-such-task"]) == 2


def test_dry_run_prints_commands_without_running(capsys):
    assert tasks.main(["bench-retrieval", "bench-generation", "--profile", "base", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "HAMS_PROFILE=base" in out and "benchmark_retrieval.py --profile base" in out
    assert "benchmark_generation.py --profile base --judge none" in out


def test_judge_task_stops_stack_before_starting_judge(capsys):
    assert tasks.main(["judge", "--dry-run"]) == 0
    out = capsys.readouterr().out
    down, up = out.index(" down"), out.index("--profile judge up")
    assert down < up and "judge_outputs.py" in out and out.rindex("--profile judge down") > up


def test_serving_tasks_reject_mock_profile():
    assert tasks.main(["serve", "--profile", "mock", "--dry-run"]) == 1


def test_data_refuses_to_overwrite_teacher_dataset(tmp_path, monkeypatch):
    (tmp_path / "data" / "splits").mkdir(parents=True)
    (tmp_path / "data" / "splits" / "manifest.json").write_text(json.dumps({"llm": "openai"}))
    monkeypatch.setattr(tasks, "ROOT", tmp_path)
    assert tasks.main(["data", "--dry-run"]) == 1
    assert tasks.main(["data", "--dry-run", "--force"]) == 0


def test_clean_keeps_hand_written_results(tmp_path, monkeypatch):
    res = tmp_path / "results"
    (res / "train_logs").mkdir(parents=True)
    keep = ["optimization_log.md", "error_analysis.md", "human_eval.json", ".gitkeep", "train_logs/embedder_l4.json"]
    smoke = ["generation_mock.json", "latency_mock.json"]
    real = ["generation_base.json", "before_after.md"]
    for f in keep + smoke + real:
        (res / f).write_text("x")
    monkeypatch.setattr(tasks, "ROOT", tmp_path)
    monkeypatch.setattr(tasks, "RESULTS", res)
    assert tasks.main(["clean"]) == 0
    assert all((res / f).exists() for f in keep + real) and not any((res / f).exists() for f in smoke)
    assert tasks.main(["clean", "--all-results"]) == 0
    assert all((res / f).exists() for f in keep) and not any((res / f).exists() for f in real)


@pytest.mark.parametrize("task", sorted(tasks.TASKS))
def test_every_task_dry_runs(task, tmp_path, monkeypatch):
    """No task may crash before running its first command (bad option, typo, missing helper)."""
    if task in ("doctor", "clean", "set-hf-user", "requirements"):
        pytest.skip("inspects or edits files rather than launching commands")
    args = [task, "--dry-run", "--profile", "base", "--hf-user", "someone", "--sheets", "a.csv"]
    assert tasks.main(args) == 0


@pytest.mark.parametrize("task", sorted(tasks.TASKS))
def test_every_task_dry_runs_natively(task):
    if task in ("doctor", "clean", "set-hf-user", "requirements"):
        pytest.skip("inspects or edits files rather than launching commands")
    args = [task, "--dry-run", "--native", "--profile", "base", "--hf-user", "someone", "--sheets", "a.csv"]
    assert tasks.main(args) == 0


# -------------------------------------------------------------------------------- native (no Docker)
def test_native_env_uses_local_models_and_localhost():
    env = native_stack.native_env("finetuned")
    assert env["HAMS__EMBEDDER__BACKEND"] == env["HAMS__RERANKER__BACKEND"] == "local"
    assert env["HAMS__EMBEDDER__MODEL"].endswith("models/hams-bge-m3-ft/final")
    assert not env["HAMS__EMBEDDER__MODEL"].startswith("/models/")          # container path mapped
    assert env["HAMS__LLM__URL"] == "http://localhost:8001/v1" and env["HAMS__SESSIONS__BACKEND"] == "memory"
    assert native_stack.native_env("base")["HAMS__EMBEDDER__MODEL"] == "BAAI/bge-m3"
    assert "CUDA_VISIBLE_DEVICES" not in native_stack.native_env("mock")


def test_native_tasks_pass_native_env_to_scripts(capsys):
    assert tasks.main(["bench-retrieval", "--native", "--profile", "base", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "HAMS__VECTOR_STORE__URL=http://localhost:6333" in out and "HAMS_PROFILE=base" in out


def test_native_judge_stops_stack_first(capsys):
    assert tasks.main(["judge", "--native", "--dry-run"]) == 0
    out = capsys.readouterr().out
    down, up = out.index("native_stack.py down"), out.index("native_stack.py judge-up")
    assert down < up < out.index("judge_outputs.py") < out.index("native_stack.py judge-down")
    assert "docker" not in out


def test_native_awq_flags_fall_back_from_marlin():
    assert native_stack.quant_flags("--quantization awq_marlin") == ["--quantization", "awq"]
    assert native_stack.quant_flags("") == []


def test_fp16_only_on_cuda_by_default():
    from hams_rag.models.embedder import use_half

    assert use_half("auto", "cuda:0") and not use_half("auto", "cpu")
    assert use_half("float16", "cpu") and not use_half("float32", "cuda:0")


# ------------------------------------------------------------------------------- error-analysis guard
def test_error_analysis_detects_hand_written_root_causes():
    generated = "\n".join(error_analysis.PLACEHOLDERS)
    assert not error_analysis.hand_edited(generated)
    assert error_analysis.hand_edited(generated.replace("_to fill after reading_", "reranker gate too strict"))


# ------------------------------------------------------------------------------------ MIRACL download
download_public = _load("download_public_data", "scripts/download_public_data.py")


class _FakeDS(list):
    column_names = ["query_id", "query", "positive_passages", "negative_passages", "emb"]

    def remove_columns(self, col):
        out = _FakeDS(self)
        out.column_names = [c for c in self.column_names if c != col]
        return out


def test_miracl_reads_parquet_mirror_without_scripts():
    calls = []

    def fake_load(*args, split, **kw):
        calls.append((args, kw))
        return _FakeDS([{"query": "q", "positive_passages": [], "negative_passages": []}])

    ds = download_public.load_split("ar", "train", load_dataset=fake_load)
    assert calls == [(("Cohere/miracl-ar-queries-22-12",), {})]          # no trust_remote_code
    assert "emb" not in ds.column_names
    assert download_public.USED["ar/train"].startswith("cohere-parquet-mirror")


def test_miracl_falls_back_then_reports_every_error():
    def fake_load(*args, split, **kw):
        if args[0].startswith("Cohere/"):
            raise FileNotFoundError("gone")
        return _FakeDS([])

    download_public.load_split("en", "train", load_dataset=fake_load)
    assert download_public.USED["en/train"].startswith("official-parquet-branch")

    def always_fail(*args, split, **kw):
        raise ValueError("nope")

    with pytest.raises(RuntimeError, match="Cohere/miracl-en-queries-22-12"):
        download_public.load_split("en", "train", load_dataset=always_fail)


# --------------------------------------------------------------------------- single-GPU training guard
@pytest.mark.parametrize("before,after", [(None, "0"), ("0,1", "0"), ("1", "1"), ("", "")])
def test_single_gpu_keeps_one_device(monkeypatch, before, after):
    import _bootstrap

    monkeypatch.delenv("LOCAL_RANK", raising=False)
    if before is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", before)
    _bootstrap.single_gpu("test")
    assert __import__("os").environ["CUDA_VISIBLE_DEVICES"] == after


def test_single_gpu_leaves_torchrun_alone(monkeypatch):
    import _bootstrap

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    _bootstrap.single_gpu("test")
    assert __import__("os").environ["CUDA_VISIBLE_DEVICES"] == "0,1"
