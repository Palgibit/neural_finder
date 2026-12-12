"""Управляет поиском, подготовкой черновика и проверкой цитат для обоих вариантов."""
import json
from dataclasses import asdict
from time import perf_counter

from agents import IncompleteReply, literal_filters, parse_reply, semantic_part
from retrieval import rrf


DEFAULT_TOP_CHUNKS = 5


class Orchestrator:
    def __init__(self, index, backend, k=DEFAULT_TOP_CHUNKS, max_iterations=1, format_retries=0):
        if k < 1 or min(max_iterations, format_retries) < 0:
            raise ValueError("k ≥ 1, лимиты повторов ≥ 0")
        self.index = index
        self.backend = backend
        self.k = k
        self.max_iterations = max_iterations
        self.format_retries = format_retries

    def run(self, question, verified=True):
        started = perf_counter()
        trace = []
        context = {}
        draft = None
        refinements = 0
        note = None
        supported = []

        def log(event, **details):
            trace.append({"step": len(trace) + 1, "ms": round((perf_counter() - started) * 1000, 3),
                          "event": event, **details})

        def agent(role, data):
            payload = dict(data)
            for attempt in range(self.format_retries + 1):
                messages = self.backend.messages(role, payload) if self.backend.name == "llm" else []
                log("agent_call", role=role, attempt=attempt + 1, messages=messages)
                try:
                    raw = self.backend.complete(role, payload)
                except IncompleteReply as exc:
                    log("agent_reply", role=role, raw=exc.content)
                    raise
                log("agent_reply", role=role, raw=raw)
                try:
                    output = parse_reply(role, raw)
                except (TypeError, ValueError) as exc:
                    log("format_error", role=role, detail=str(exc))
                    if attempt == self.format_retries:
                        raise ValueError(f"{role}: ответ не прошёл проверку формата. "
                                         f"Попыток: {attempt + 1}. Причина: {exc}") from exc
                    payload["format_correction"] = str(exc)
                    continue
                log("agent_output", role=role, output=output)
                return output

        def skill(name, *args):
            result = getattr(self.index, name)(*args)
            shown = [c.chunk_id for c in result] if name == "read_context" else result
            log("skill", name=name, args=args, result=shown)
            return result

        status = "error"
        error = None
        try:
            hard = literal_filters(question, self.index)
            part = semantic_part(question, hard)
            common = {"question": question, "semantic_part": part, "required_filters": hard}
            log("filters", required=hard, query=part)
            paths = skill("search_metadata", hard) if hard else None
            eligible_file_count = len(self.index.docs if paths is None else paths)
            if not eligible_file_count:
                status = "not_found"
                note = "В каталоге нет документов, удовлетворяющих условиям вопроса: " + json.dumps(hard, ensure_ascii=False)
            query = part
            history = []
            searches = set()
            while eligible_file_count:
                searches.add(query.casefold())
                lex = skill("lexical_search", query, paths, self.k)
                sem = skill("semantic_search", query, paths, self.k)
                fused = rrf([lex, sem], len(lex) + len(sem))
                winners = [cid for cid, _ in fused[:self.k]]
                log("rrf", ranking=fused, selected=winners)
                history.append(query)
                window = {}
                for cid in winners:
                    for c in skill("read_context", cid, 1):
                        window[c.chunk_id] = c
                previous = context
                context = {cid: asdict(c) for cid, c in window.items()}
                for cid, c in window.items():
                    log("context", chunk_id=cid, section=c.section, text=c.text,
                        selected=cid in winners, new=cid not in previous, sent=True)
                data = {**common, "context": list(context.values()), "eligible_file_count": eligible_file_count,
                        "search_history": history[-2:], "refinements": refinements}
                draft = agent("draft", data)
                if not verified:
                    status = draft["status"]
                    break
                verdict = agent("verify", {**data, "draft": draft})
                invalid = []
                for i, claim in enumerate(draft["claims"]):
                    c = context.get(claim["chunk_id"])
                    if not c or claim["quote"] not in c["text"] or (paths is not None and c["path"] not in paths):
                        invalid.append(i)
                    elif "year" in hard and not c["meta"]["year"] and str(hard["year"]) not in c["text"]:
                        invalid.append(i)
                accepted = range(len(draft["claims"])) if verdict["accept"] else verdict.get("supported", [])
                for i, claim in enumerate(draft["claims"]):
                    if i in accepted and i not in invalid and claim not in supported:
                        supported.append(claim)
                if invalid:
                    verdict = {"accept": False, "reason": "Цитата, ID или метаданные не подтверждены",
                               "query": part, "radius": 1}
                log("verdict", **verdict)
                if verdict["accept"]:
                    status = draft["status"]
                    if status == "not_found":
                        note = verdict["reason"]
                        if supported:
                            status, draft = "answered", {"claims": supported}
                    break
                next_query = verdict["query"]
                repeated = next_query.casefold() in searches
                if refinements >= self.max_iterations or repeated:
                    status = "answered" if supported else "not_found"
                    draft = {"claims": supported}
                    note = "После проверки остался пробел. " + verdict["reason"]
                    break
                refinements += 1
                query = next_query
                log("refine", query=query, radius=1, reason=verdict["reason"])
                common["feedback"] = verdict["reason"]
        except (RuntimeError, ValueError) as exc:
            error = str(exc)
        log("finish", status=status, error=error, note=note)
        claims = draft["claims"] if status == "answered" else []
        sources = []
        for claim in claims:
            c = context.get(claim["chunk_id"])
            if not c and claim in supported:
                c = asdict(self.index.by_id[claim["chunk_id"]])
            sources.append({**claim, "path": c["path"] if c else None,
                            "section": c["section"] if c else None,
                            "line_start": c["line_start"] if c else None, "line_end": c["line_end"] if c else None})
        return {"question": question, "variant": 2 if verified else 1, "backend": self.backend.name,
                "model": self.backend.model, "status": status, "claims": sources, "error": error,
                "answer": " ".join([c["text"] for c in claims] + ([note] if note else [])) or
                ("В указанном корпусе подтверждение не найдено." if status == "not_found" else error),
                "refinements": refinements, "latency_ms": trace[-1]["ms"], "trace": trace}
