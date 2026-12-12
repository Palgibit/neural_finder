"""Сравнивает готовые ответы с эталонами. Поиск и генерация не получают эталонную разметку."""
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

from agents import literal_filters, semantic_part
from retrieval import rrf
from question_bank import contains
from traces import write_trace


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def matches(text, alternatives):
    return any(re.search(r"(?<!\w)" + re.escape(a.casefold()) + r"(?!\w)", text.casefold()) for a in alternatives)


def retrieval_scores(ranking, relevant):
    positions = [pos for pos, (cid, _) in enumerate(ranking, 1) if cid in relevant]
    return {"recall": len(positions) / len(relevant), "rr": 1 / min(positions) if positions else 0}


def evidence_scores(ranking, facts):
    targets = {tuple(group) for fact in facts for group in
               (fact["evidence"] if "evidence" in fact else [[fact["chunk_id"]]])}
    ranked = [cid for cid, _ in ranking]
    covered = sum(any(cid in group for cid in ranked) for group in targets)
    positions = [pos for pos, cid in enumerate(ranked, 1) if any(cid in group for group in targets)]
    return {"recall": covered / len(targets), "rr": 1 / min(positions) if positions else 0}


def grade(run, facts, index):
    claims = run["claims"]
    credited = set()
    found, grounded = [], []
    for f in facts:
        groups = f["groups"] if "groups" in f else [f["accept"]]
        ids = f["chunk_ids"] if "chunk_ids" in f else [f["chunk_id"]]
        present, supported = [], []
        for alternatives in groups:
            seen = cited = False
            for i, c in enumerate(claims):
                if not any(contains(c["text"], a) for a in alternatives):
                    continue
                seen = True
                src = index.by_id.get(c["chunk_id"])
                if (src and src.chunk_id in ids and c["quote"] in src.text and
                        any(contains(c["quote"], a) for a in alternatives)):
                    credited.add(i)
                    cited = True
            present.append(seen)
            supported.append(cited)
        found.append(all(present))
        grounded.append(all(supported))
    source_ok = bool(claims) and len(credited) == len(claims)
    return {"completeness": mean(found) if facts else None,
            "all_facts": all(found) if facts else run["status"] == "not_found",
            "attributed": source_ok,
            "fully_correct": (source_ok and all(grounded)) if facts else run["status"] == "not_found",
            "invalid_quote": any(c["chunk_id"] not in index.by_id or
                                 c["quote"] not in index.by_id[c["chunk_id"]].text for c in claims)}


def summarize(rows):
    positives = [r for r in rows if r["facts"]]
    negatives = [r for r in rows if not r["facts"]]
    answered = [r for r in rows if r["run"]["status"] == "answered"]
    counts = [Counter(e["event"] for e in r["run"]["trace"]) for r in rows]
    calls = sum(c["agent_call"] for c in counts)
    latencies = [r["run"]["latency_ms"] for r in rows]
    def avg(values):
        values = list(values)
        return mean(values) if values else None
    return {"queries": len(rows), "answered": len(answered),
            "errors": sum(r["run"]["status"] == "error" for r in rows),
            "checklist_completeness": avg(r["grade"]["completeness"] for r in positives),
            "fully_correct": avg(r["grade"]["fully_correct"] for r in rows),
            "attribution_among_answered": avg(r["grade"]["attributed"] for r in answered),
            "invalid_quote_among_answered": avg(r["grade"]["invalid_quote"] for r in answered),
            "trap_false_positive_rate": avg(r["run"]["status"] == "answered" for r in negatives),
            "llm_calls_mean": avg(c["agent_call"] if r["run"]["backend"] == "llm" else 0 for c, r in zip(counts, rows)),
            "agent_calls_mean": calls / len(rows), "skill_calls_mean": avg(c["skill"] for c in counts),
            "format_error_rate": sum(c["format_error"] for c in counts) / calls if calls else None,
            "format_retries": sum(e["event"] == "agent_call" and e["attempt"] > 1 for r in rows for e in r["run"]["trace"]),
            "refinements_total": sum(c["refine"] for c in counts),
            "queries_refined": sum(c["refine"] > 0 for c in counts),
            "latency_mean_ms": mean(latencies), "latency_median_ms": median(latencies)}


def evaluate(harness, questions, out):
    index, k = harness.index, harness.k
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "questions.jsonl", questions)
    (out / "inventory.json").write_text(json.dumps(index.inventory, ensure_ascii=False, indent=2), encoding="utf-8")
    by_variant = {1: [], 2: []}
    retrieved = []
    review = []
    for q in questions:
        facts = q["facts"]
        relevant = {cid for f in facts for cid in (f["chunk_ids"] if "chunk_ids" in f else [f["chunk_id"]])}
        if relevant - index.by_id.keys():
            raise ValueError(f"{q['id']}: эталонный ID отсутствует в корпусе")
        filters = literal_filters(q["question"], index)
        paths = index.search_metadata(filters)
        query = semantic_part(q["question"], filters)
        lex, sem = index.lexical_search(query, paths, k), index.semantic_search(query, paths, k)
        ranks = {"bm25": lex, "semantic": sem, "rrf": rrf([lex, sem], k)}
        retrieved.append({"id": q["id"], "filters": filters, "query": query, "ranking": ranks,
                          "metrics": {m: evidence_scores(hits, facts) for m, hits in ranks.items()} if relevant else {}})
        # Alternate order to distribute single-process warm-up effects.
        for variant in ([1, 2] if len(retrieved) % 2 else [2, 1]):
            run = harness.run(q["question"], verified=(variant == 2))
            write_trace(out / "traces" / f"{q['id']}-v{variant}.md", run)
            row = {"id": q["id"], "category": q["category"], "facts": facts,
                   "grade": grade(run, facts, index), "run": run}
            by_variant[variant].append(row)
            review.append({"id": q["id"], "variant": variant, "question": q["question"],
                           "status": run["status"], "claims": run["claims"], "hallucinated": None})
    write_jsonl(out / "retrieval.jsonl", retrieved)
    for variant, rows in by_variant.items():
        write_jsonl(out / f"variant-{variant}.jsonl", rows)
    # A new run may have different answers. Never overwrite a human-labelled review.
    write_jsonl(out / "review-template.jsonl", review)
    measured = [r["metrics"] for r in retrieved if r["metrics"]]
    summary = {"backend": harness.backend.name, "model": harness.backend.model,
               "provider": getattr(harness.backend, "provider", None),
               "encoder": type(index.encoder).__name__, "documents": len(index.docs), "chunks": len(index.chunks),
               "questions": len(questions), "retrieval_questions": len(measured), "k": k,
               "max_iterations": harness.max_iterations, "format_retries_limit": harness.format_retries,
               "retrieval": {m: {key: mean(x[m][key] for x in measured) for key in ["recall", "rr"]}
                             for m in ["bm25", "semantic", "rrf"]} if measured else {},
               "answers": {v: summarize(rows) for v, rows in by_variant.items()}}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def reviewed_rates(rows):
    rates = {}
    for variant in [1, 2]:
        selected = [r for r in rows if r["variant"] == variant and r["status"] == "answered"]
        if any(type(r["hallucinated"]) is not bool for r in selected):
            raise ValueError(f"Вариант {variant}: заполните hallucinated у каждого answered")
        rates[variant] = {"answered": len(selected), "hallucination_rate":
                          mean(r["hallucinated"] for r in selected) if selected else None}
    return rates
