"""Reference-free benchmark. Selection uses validation only; test is report-only."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from .summarization import MODEL_NAMES, summarize_topic, build_summary_texts

WEIGHTS = {"candidate_coverage": .50, "keyword_coverage": .25, "diversity": .25}


def exact_evidence_rate(selected, docs):
    lookup = {}
    for row in docs.itertuples(index=False):
        try:
            variants = json.loads(getattr(row, "source_variants", "[]"))
            if not variants:
                variants = [{"content": row.content, "source_review_ids": json.loads(row.source_review_ids)}]
            for v in variants:
                for rid in v["source_review_ids"]:
                    lookup.setdefault(str(rid), set()).add(str(v["content"]))
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
    good = 0
    for row in selected.itertuples(index=False):
        ids = json.loads(row.source_review_ids)
        good += bool(ids) and all(any(row.sentence in raw for raw in lookup.get(str(rid), ())) for rid in ids)
    return good / max(1, len(selected))


def benchmark_split(assignments, keywords, cfg, split):
    subset = assignments[(assignments.topic_split == split) & (assignments.topic_id >= 0)]
    kwmap = keywords.set_index("topic_id")["keywords"].to_dict() if not keywords.empty else {}
    rows = []
    for tid, group in subset.groupby("topic_id", sort=True):
        if len(group) < 2:
            continue
        group = group.sort_values("doc_id")
        cap = int(cfg.get("benchmark_docs_per_topic", 50))
        if len(group) > cap:
            group = group.sample(cap, random_state=int(cfg.get("random_state", 42)) + int(tid)).sort_values("doc_id")
        kw = [k.strip() for k in str(kwmap.get(tid, "")).split("|") if k.strip()]
        sources, metrics = summarize_topic(group, int(cfg.get("summary_sentences", 5)), float(cfg.get("mmr_lambda", .72)), kw, int(tid), int(cfg.get("textrank_neighbors", 15)))
        if sources.empty:
            continue
        for row in build_summary_texts(sources).itertuples(index=False):
            if row.selected_sentence_count < 2:
                continue
            m = metrics[row.model]
            evidence = exact_evidence_rate(sources[sources.model == row.model], group)
            diversity = 1 - m["redundancy"]
            # Fixed predeclared heuristic, not an accuracy measure. Exact evidence is a gate.
            quality = .50*m["candidate_coverage"] + .25*m["keyword_coverage"] + .25*diversity
            rows.append(dict(split=split, topic_id=int(tid), model=row.model, documents=len(group),
                             summary=row.summary, **m, exact_evidence_rate=evidence, diversity=diversity,
                             quality_score=quality, selected_sentences=row.selected_sentence_count))
    return pd.DataFrame(rows)


def rank_models(cases):
    if cases.empty:
        return pd.DataFrame()
    common = cases.groupby("topic_id").model.nunique()
    cases = cases[cases.topic_id.isin(common[common == len(MODEL_NAMES)].index)]
    if cases.empty:
        return pd.DataFrame()
    columns = ["candidate_coverage", "keyword_coverage", "redundancy", "diversity", "compression_ratio", "exact_evidence_rate", "processing_seconds", "quality_score"]
    table = cases.groupby("model")[columns].mean().reset_index()
    table["evaluated_topics"] = cases.groupby("model").topic_id.nunique().reindex(table.model).to_numpy()
    table["eligible"] = table.exact_evidence_rate >= 1 - 1e-12
    return table.sort_values(["eligible", "quality_score", "candidate_coverage", "model"], ascending=[False, False, False, True]).reset_index(drop=True)


def run_benchmark(assignments, keywords, out: Path, cfg):
    validation = benchmark_split(assignments, keywords, cfg, "validation")
    ranking = rank_models(validation)
    test = benchmark_split(assignments, keywords, cfg, "test")
    test_ranking = rank_models(test)
    ranking.to_csv(out / "validation_model_comparison.csv", index=False)
    test_ranking.to_csv(out / "test_model_comparison.csv", index=False)
    pd.concat([validation, test], ignore_index=True).to_csv(out / "benchmark_cases.csv", index=False)
    selected = None if ranking.empty or not bool(ranking.iloc[0].eligible) else str(ranking.iloc[0].model)
    result = {"selected_model": selected, "status": "selected_by_validation_proxy" if selected else "insufficient_validation_or_evidence", "weights": WEIGHTS, "validation_topics": int(ranking.iloc[0].evaluated_topics) if not ranking.empty else 0, "test_topics": int(test_ranking.iloc[0].evaluated_topics) if not test_ranking.empty else 0}
    (out / "model_selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
