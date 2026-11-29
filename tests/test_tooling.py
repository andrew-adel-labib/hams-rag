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
    if task == "data":
        args.append("--force")   # its guard refuses when data/ holds a teacher dataset (e.g. after pull-data)
    assert tasks.main(args) == 0


@pytest.mark.parametrize("task", sorted(tasks.TASKS))
def test_every_task_dry_runs_natively(task):
    if task in ("doctor", "clean", "set-hf-user", "requirements"):
        pytest.skip("inspects or edits files rather than launching commands")
    args = [task, "--dry-run", "--native", "--profile", "base", "--hf-user", "someone", "--sheets", "a.csv"]
    if task == "data":
        args.append("--force")   # its guard refuses when data/ holds a teacher dataset (e.g. after pull-data)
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


def _fake_miracl(tmp_path):
    import gzip

    files = {
        ("miracl/miracl", "miracl-v1.0-ar/topics/topics.miracl-v1.0-ar-train.tsv"): "1\tما عاصمة مصر؟\n2\tسؤال بلا إجابة\n",
        ("miracl/miracl", "miracl-v1.0-ar/qrels/qrels.miracl-v1.0-ar-train.tsv"): "1 Q0 10#0 1\n1 Q0 11#0 0\n2 Q0 12#0 0\n",
        ("miracl/miracl", "miracl-v1.0-ar/topics/topics.miracl-v1.0-ar-dev.tsv"): "3\tمن كتب الرواية؟\n",
        ("miracl/miracl", "miracl-v1.0-ar/qrels/qrels.miracl-v1.0-ar-dev.tsv"): "3 Q0 13#0 1\n",
        ("miracl/miracl", "miracl.py"): "",
    }
    docs = [{"docid": d, "title": f"t{d}", "text": f"text {d}"} for d in ("10#0", "11#0", "12#0", "13#0", "99#0")]
    shard = tmp_path / "docs-0.jsonl.gz"
    with gzip.open(shard, "wt", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(d) + "\n" for d in docs))

    class Api:
        def list_repo_files(self, repo, repo_type):
            names = [n for r, n in files if r == repo]
            return names + (["miracl-corpus-v1.0-ar/docs-0.jsonl.gz"] if repo == "miracl/miracl-corpus" else [])

    def download(repo, name):
        if repo == "miracl/miracl-corpus":
            return str(shard)
        path = tmp_path / name.replace("/", "_")
        path.write_text(files[(repo, name)], encoding="utf-8")
        return str(path)

    return download_public.Miracl(api=Api(), download=download)


def test_miracl_reads_raw_files_without_scripts(tmp_path):
    import random

    m = _fake_miracl(tmp_path)
    data = m.load("ar", {"train": None, "dev": None}, random.Random(0))
    assert [r["query"] for r in data["train"]] == ["ما عاصمة مصر؟"]          # query without a positive dropped
    row = data["train"][0]
    assert [p["docid"] for p in row["positive_passages"]] == ["10#0"]
    assert [p["docid"] for p in row["negative_passages"]] == ["11#0"]      # judged non-relevant, not random
    assert [p["docid"] for p in data["dev"][0]["positive_passages"]] == ["13#0"]
    assert not any("miracl.py" in u for u in m.used)                     # the loading script is never read


def test_miracl_reports_missing_language(tmp_path):
    import random

    with pytest.raises(RuntimeError, match="miracl-v1.0-xx"):
        _fake_miracl(tmp_path).load("xx", {"train": None}, random.Random(0))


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


# ------------------------------------------------------------------------------- mixed precision choice
@pytest.mark.parametrize("capability,reported,expected", [((7, 5), True, "fp16"),    # T4: emulated BF16 only
                                                          ((8, 9), True, "bf16"),    # L4
                                                          ((7, 0), False, "fp16")])  # V100
def test_precision_uses_bf16_only_in_hardware(monkeypatch, capability, reported, expected):
    torch = pytest.importorskip("torch")
    from hams_rag.training import common

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: reported)
    flags = common.precision_flags()
    assert flags[expected] and not flags["bf16" if expected == "fp16" else "fp16"]


# ------------------------------------------------------------------------------- T4 training presets
def test_t4_presets_validate_within_the_run_and_push_into_existing_repos():
    from hams_rag.training.common import load_training_config

    emb = load_training_config(ROOT / "configs/training_config.yaml", "embedder", "t4")
    rer = load_training_config(ROOT / "configs/training_config.yaml", "reranker", "t4")
    # a T4 embedder run is ~60 optimizer steps: validation/checkpoints must happen inside it
    assert emb["eval_steps"] <= 20 and emb["save_steps"] == emb["eval_steps"] and emb["save_only_model"]
    assert rer["eval_steps"] <= 100 and rer["save_only_model"]
    for script in ("train_embeddings.py", "train_reranker.py"):
        text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
        assert '"exist_ok": True' in text and "mark_final_on_hub(" in text
    assert "mark_final_on_hub(" in (ROOT / "scripts" / "train_lora.py").read_text(encoding="utf-8")


def test_fp16_amp_preparation_leaves_no_bf16_and_fp32_trainables():
    torch = pytest.importorskip("torch")
    from hams_rag.training.common import prepare_for_fp16_amp

    m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4), torch.nn.Linear(4, 2)).to(torch.bfloat16)
    m[0].requires_grad_(False)
    m[1].requires_grad_(False)
    m.register_buffer("scale", torch.ones(2, dtype=torch.bfloat16))
    assert prepare_for_fp16_amp(m) > 0
    assert all(p.dtype == torch.float32 for p in m.parameters() if p.requires_grad)
    assert all(t.dtype != torch.bfloat16 for t in [*m.parameters(), *m.buffers()])


def test_native_stack_has_no_prefix_caching_on_t4_by_default():
    # vLLM's Triton prefix-prefill kernel does not compile on Turing (T4): first request -> HTTP 500
    assert native_stack.cache_flags() == ["--no-enable-prefix-caching"]
    assert native_stack.cache_flags(chunked_prefill=True) == ["--no-enable-prefix-caching", "--no-enable-chunked-prefill"]


def test_split_lora_strips_vllm_lora_options():
    flags, adapters = native_stack.split_lora("--enable-lora --max-lora-rank 16 --lora-modules hams-rag=/m/a/final --seed 1")
    assert flags == ["--seed", "1"] and adapters == {"hams-rag": "/m/a/final"}
    assert native_stack.split_lora("") == ([], {})


def test_native_merge_mode_serves_merged_fp16_under_the_adapter_names():
    assert native_stack.LAYOUT["lora"] == "merge"
    base, ft = native_stack.serving_plan("base"), native_stack.serving_plan("finetuned")
    # same FP16 generator before and after (the LoRA's training base), no AWQ, no runtime LoRA
    assert base["gen"]["model"] == "Qwen/Qwen3-4B" and base["gen"]["flags"] == [] and base["gen"]["adapter"] is None
    assert ft["gen"]["model"].replace("\\", "/").endswith("models/hams-qwen3-rag-lora/merged")
    assert ft["gen"]["served"] == "hams-rag" and ft["rewrite"]["served"] == "hams-rewriter"
    assert not any("lora" in f for spec in ft.values() for f in spec["flags"])
    assert native_stack.native_env("base")["HAMS__LLM__MODEL"] == "Qwen/Qwen3-4B"
    assert native_stack.native_env("finetuned")["HAMS__REWRITER__MODEL"] == "hams-rewriter"


def test_native_runtime_lora_mode_keeps_docker_flags(monkeypatch):
    monkeypatch.setitem(native_stack.LAYOUT, "lora", "runtime")
    ft = native_stack.serving_plan("finetuned")
    assert ft["gen"]["model"] == "Qwen/Qwen3-4B-AWQ" and ft["gen"]["served"] is None
    assert "--enable-lora" in ft["gen"]["flags"] and ft["gen"]["flags"][:2] == ["--quantization", "awq"]


def test_merge_lora_skips_when_up_to_date(tmp_path):
    merge_lora = _load("merge_lora", "scripts/merge_lora.py")
    adapter, out = tmp_path / "final", tmp_path / "merged"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"base_model_name_or_path": "Qwen/Qwen3-4B"}', encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"w")
    assert merge_lora.base_of(adapter) == "Qwen/Qwen3-4B"
    out.mkdir()
    (out / "config.json").write_text("{}", encoding="utf-8")
    (out / "merge_info.json").write_text(json.dumps({"adapter_digest": merge_lora.adapter_digest(adapter)}), encoding="utf-8")
    assert merge_lora.merge(adapter, out) == out            # no torch needed: nothing to do
    (adapter / "adapter_model.safetensors").write_bytes(b"w2")
    assert not merge_lora.is_current(out, merge_lora.adapter_digest(adapter))



def test_resume_skips_only_complete_stages(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tasks, "RESULTS", tmp_path)
    (tmp_path / "retrieval_base.json").write_text("{}", encoding="utf-8")
    (tmp_path / "generation_base.json").write_text("{}", encoding="utf-8")       # outputs jsonl missing
    (tmp_path / "latency_base.json").write_text('{"quick_search@inprocess": {}}', encoding="utf-8")  # partial
    assert tasks.main(["bench-retrieval", "bench-generation", "bench-latency", "--profile", "base",
                       "--resume", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "bench-retrieval: --resume" in out and "benchmark_retrieval.py" not in out
    assert "benchmark_generation.py" in out and "--corpus-sizes" in out
    assert tasks.main(["bench-retrieval", "--profile", "base", "--dry-run"]) == 0     # no --resume: always runs
    assert "benchmark_retrieval.py" in capsys.readouterr().out


def test_resume_redoes_http_latency_and_concurrency_measured_with_the_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tasks, "RESULTS", tmp_path)
    lat = {"corpus_scaling": {}, "quick_search@inprocess": {}, "quick_search@http": {},
           "smart_ai_search@http": {}, "interactive@http": {"no_cache": True}}            # smart: old, cached run
    (tmp_path / "latency_base.json").write_text(json.dumps(lat), encoding="utf-8")
    (tmp_path / "concurrency_base.json").write_text('{"levels": []}', encoding="utf-8")   # no "no_cache": old run
    assert tasks.main(["bench-latency", "bench-concurrency", "--profile", "base", "--resume", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "--corpus-sizes" not in out                                   # in-process results are kept
    assert "--api http://localhost:8000 --modes smart_ai_search --out" in out
    assert "benchmark_concurrency.py" in out
    lat["smart_ai_search@http"] = {"no_cache": True}
    (tmp_path / "latency_base.json").write_text(json.dumps(lat), encoding="utf-8")
    (tmp_path / "concurrency_base.json").write_text('{"no_cache": true, "levels": []}', encoding="utf-8")
    assert tasks.main(["bench-latency", "bench-concurrency", "--profile", "base", "--resume", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "benchmark_latency.py" not in out and "benchmark_concurrency.py" not in out


def test_latency_corpus_scaling_reuses_loaded_models():
    import inspect

    src = inspect.getsource(_load("benchmark_latency", "scripts/benchmark_latency.py").corpus_scaling)
    assert "build_embedder" not in src and "build_reranker" not in src
