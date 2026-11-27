import json
import subprocess
import sys

from tests.conftest import ROOT


def test_prepare_data_template_mode(tmp_path):
    out = tmp_path / "data"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_data.py"), "--llm", "none", "--out", str(out)],
                          capture_output=True, text=True, cwd=ROOT)
    assert proc.returncode == 0, proc.stderr
    stats = json.loads((out / "dataset_stats.json").read_text(encoding="utf-8"))
    assert stats["facts_unlocated"] == []
    manifest = json.loads((out / "splits" / "manifest.json").read_text(encoding="utf-8"))
    split_of = manifest["document_split"]
    chunk_ids = set()
    import sqlite3

    con = sqlite3.connect(out / "prep_index" / "kb.sqlite")
    chunk_ids = {r[0] for r in con.execute("SELECT chunk_id FROM chunks")}
    buckets = set()
    for split in ("train", "validation", "test"):
        rows = [json.loads(l) for l in (out / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert rows
        for r in rows:
            assert split_of[r["doc_id"]] == split                      # document-level split, no leakage
            assert set(r["positive_chunk_ids"]) <= chunk_ids             # labels point at real chunks
            assert not set(r["hard_negative_chunk_ids"]) & set(r["positive_chunk_ids"])
            buckets.add(r["bucket"])
    assert {"ar", "en", "mixed", "dialect", "xl_ar2en", "xl_en2ar"} <= buckets
    qa = [json.loads(l) for l in (out / "qa_test.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(not q["answerable"] and q["reference_answer"] == "NOT_FOUND" for q in qa)
    convs = (out / "conversations_train.jsonl").read_text(encoding="utf-8").splitlines()
    assert convs and len(json.loads(convs[0])["turns"]) >= 2
    formats = {p.suffix for p in (out / "corpus").iterdir()}
    assert {".md", ".docx", ".html"} <= formats
