import numpy as np

from hams_rag.calibration import choose_abstain_threshold, expected_calibration_error, fit_platt, plausible_platt, sigmoid
from hams_rag.eval.metrics import mrr_at_k, ndcg_at_k, paired_bootstrap, query_metrics, recall_at_k
from hams_rag.eval.text_metrics import rouge_l_f
from hams_rag.training.samplers import conflict_free_batches


def test_retrieval_metrics_known_values():
    ranked, rel = ["x", "a", "y", "b"], {"a", "b"}
    assert recall_at_k(ranked, rel, 2) == 0.5 and mrr_at_k(ranked, rel) == 0.5
    ideal = 1 + 1 / np.log2(3)
    assert abs(ndcg_at_k(ranked, rel) - (1 / np.log2(3) + 1 / np.log2(5)) / ideal) < 1e-9
    m = query_metrics(ranked, rel)
    assert m["hit@1"] == 0.0 and m["hit@5"] == 1.0 and m["recall@20"] == 1.0


def test_paired_bootstrap_detects_real_gain():
    before = [0.2] * 40
    after = [0.8] * 40
    res = paired_bootstrap(before, after)
    assert abs(res["delta"] - 0.6) < 1e-9 and res["p_value"] < 0.01
    same = paired_bootstrap([0.5, 0.6] * 20, [0.6, 0.5] * 20)
    assert same["p_value"] > 0.5


def test_platt_recovers_parameters_and_improves_ece():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, 5000)
    labels = (rng.random(5000) < sigmoid(0.5 * logits - 1.0)).astype(float)
    a, b = fit_platt(logits, labels)
    assert abs(a - 0.5) < 0.1 and abs(b + 1.0) < 0.15
    assert expected_calibration_error(sigmoid(a * logits + b), labels) < expected_calibration_error(sigmoid(logits), labels)


def test_abstain_threshold_respects_false_abstain_cap():
    ans = [0.9] * 95 + [0.1] * 5
    una = [0.05] * 18 + [0.6] * 2
    res = choose_abstain_threshold(ans, una, max_false_abstain=0.05)
    assert res["false_abstain_rate"] <= 0.05 and res["recall"] >= 0.9


def test_rouge_l_works_for_arabic():
    assert rouge_l_f("مدة الضمان خمس سنوات [1]", "مدة الضمان خمس سنوات") == 1.0
    assert 0 < rouge_l_f("الضمان سنتان", "مدة الضمان خمس سنوات") < 1


def test_conflict_free_batches():
    keys = [["f1"], ["f1"], ["f2"], ["f3"], ["f2", "f4"], ["f4"]] * 10
    batches = conflict_free_batches(keys, 4, seed=3)
    assert sorted(i for b in batches for i in b) == list(range(len(keys)))
    for b in batches:
        seen = set()
        for i in b:
            assert not (seen & set(keys[i]))
            seen |= set(keys[i])


def test_platt_is_finite_and_graded_on_separable_scores():
    # A good reranker separates in-domain positives from negatives; plain Newton diverged here
    # (seen on Kaggle: a=2.2e6, b=-1.8e12, i.e. every calibrated relevance 0 and the reranker inert).
    rng = np.random.default_rng(1)
    logits = np.concatenate([rng.uniform(-11, -6, 2365), rng.uniform(1, 9, 115)])
    labels = np.r_[np.zeros(2365), np.ones(115)]
    a, b = fit_platt(logits, labels)
    assert np.isfinite([a, b]).all() and 0 < a < 10 and plausible_platt(a, b, logits)
    p = sigmoid(a * logits + b)
    assert p[labels == 1].mean() > 0.9 and p[labels == 0].mean() < 0.05


def test_plausible_platt_rejects_step_functions():
    logits = np.linspace(-11, 9, 200)
    assert not plausible_platt(2.2e6, -1.8e12, logits)
    assert not plausible_platt(-1.0, 0.0, logits) and not plausible_platt(float("nan"), 0.0, logits)
    assert plausible_platt(1.0, 0.0, logits)


def test_read_jsonl_keeps_unicode_line_separators_inside_strings(tmp_path):
    import json

    from hams_rag.training.common import read_jsonl

    rows = [{"q": "سطر\u2028ثان\u2029و\x85ثالث"}, {"q": "ok"}]
    path = tmp_path / "x.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert read_jsonl(path) == rows

