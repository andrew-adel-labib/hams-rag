from pathlib import Path

from hams_rag.config import ChunkingConfig
from hams_rag.ingest.chunker import chunk_document
from hams_rag.ingest.loaders import load_document


def test_markdown_front_matter_pages_sections():
    doc = load_document(Path(__file__).parents[1] / "demo/sample_docs/sla_support_en.md")
    assert doc.doc_id == "sla_support_en" and doc.language == "en"
    chunks = chunk_document(doc, ChunkingConfig())
    premium = next(c for c in chunks if "Premium" in c.section)
    assert premium.page == 3 and "1 hour" in premium.text
    assert all("Standard tier" not in c.text for c in chunks if "Premium" in c.section)  # no cross-section


def test_mixed_document_detected():
    doc = load_document(Path(__file__).parents[1] / "demo/sample_docs/pricing_plans_mixed.md")
    assert doc.language == "mixed"


def test_long_paragraph_is_split_with_overlap(tmp_path):
    sentences = " ".join(f"هذه الجملة رقم {i} عن سياسة الضمان والاسترجاع." for i in range(120))
    p = tmp_path / "long_ar.txt"
    p.write_text(sentences, encoding="utf-8")
    chunks = chunk_document(load_document(p), ChunkingConfig(target_words=100, max_words=150, overlap_words=20))
    assert len(chunks) > 3
    assert all(len(c.text.split()) <= 150 + 20 for c in chunks)


def test_docx_with_table(tmp_path):
    import docx

    d = docx.Document()
    d.add_heading("سياسة الشحن", level=1)
    d.add_paragraph("الشحن مجاني داخل الرياض للطلبات فوق ١٠٠٠ ريال.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "City", "Fee"
    t.cell(1, 0).text, t.cell(1, 1).text = "Jeddah", "SAR 149"
    path = tmp_path / "shipping.docx"
    d.save(path)
    doc = load_document(path)
    assert doc.title == "سياسة الشحن"
    text = " ".join(b.text for b in doc.blocks)
    assert "Jeddah | SAR 149" in text


def test_reingestion_is_idempotent_and_updates(kb, corpus_copy):
    # Same content (same doc_ids via front matter, same hashes) -> nothing is re-indexed.
    first = kb.ingest_path(corpus_copy)
    assert {f.status for f in first.files} == {"unchanged"}
    target = corpus_copy / "delivery_en.md"
    target.write_text(target.read_text(encoding="utf-8").replace("SAR 99", "SAR 79"), encoding="utf-8")
    second = kb.ingest_path(corpus_copy)
    statuses = {Path(f.path).name: f.status for f in second.files}
    assert statuses["delivery_en.md"] == "updated"
    assert statuses["sla_support_en.md"] == "unchanged"
    assert kb.keyword.num_docs() == kb.store.count_chunks()


def test_delete_document(kb):
    before = kb.store.count_chunks()
    assert kb.delete_document("warranty_ar")
    assert kb.store.count_chunks() < before
    assert kb.keyword.num_docs() == kb.store.count_chunks()
