"""Читаемое представление машинной трассы одного вопроса."""
import json


def write_trace(path, run):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# Вариант {run['variant']} · {run['question']}", "",
             f"{run['backend']} · {run['model']}", ""]

    def block(value):
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, indent=2)
        lines.extend("    " + line for line in value.splitlines())
        lines.append("")

    def ranking(items):
        for pos, (cid, score) in enumerate(items, 1):
            lines.append(f"{pos}. {cid} · {score:.8f}")
        if not items:
            lines.append("Пустая выдача")
        lines.append("")

    for e in run["trace"]:
        kind = e["event"]
        title = {"agent_call": "Вызов агента", "agent_reply": "Ответ агента", "agent_output": "Разобранный ответ",
                 "format_error": "Ошибка формата", "filters": "Ограничения", "skill": e.get("name"),
                 "rrf": "Общий рейтинг RRF", "context": "Прочитанный фрагмент", "verdict": "Вердикт",
                 "refine": "Уточнение", "fallback": "Изменение области поиска", "finish": "Завершение"}[kind]
        lines.extend([f"## {e['step']}. {title} · {e['ms']:.1f} мс", ""])
        if kind == "agent_call":
            lines.append(f"{e['role']} · попытка {e['attempt']}")
            for msg in e["messages"]:
                lines.extend(["", f"**{msg['role']}**", ""])
                if msg["role"] == "user":
                    block(json.loads(msg["content"]))
                else:
                    block(msg["content"])
        elif kind == "agent_reply":
            block(e["raw"])
        elif kind == "skill":
            if e["name"] in ("lexical_search", "semantic_search"):
                lines.extend([f"Запрос «{e['args'][0]}» · K = {e['args'][2]}", ""])
                ranking(e["result"])
            elif e["name"] == "search_metadata":
                block(e["args"][0])
                lines.extend(["Оставшиеся файлы", ""] + ["- " + p for p in e["result"]])
            else:
                block(dict(центр=e["args"][0], радиус=e["args"][1], окно=e["result"]))
        elif kind == "rrf":
            ranking(e["ranking"])
            lines.append("Выбраны: " + ", ".join(e["selected"]))
        elif kind == "context":
            label = "Победитель" if e["selected"] else "Сосед"
            seen = "впервые прочитан" if e["new"] else "уже читали"
            used = "в контексте" if e.get("sent", True) else "вне бюджета контекста"
            lines.extend([f"{label} · {seen} · {used} · {e['chunk_id']} · {e['section']}", ""])
            block(e["text"])
        else:
            block({k: v for k, v in e.items() if k not in {"event", "ms", "step"}})
        lines.append("")
    calls = sum(e["event"] == "agent_call" for e in run["trace"]) if run["backend"] == "llm" else 0
    lines.extend(["## Итог", "", f"{run['status']} · вызовов модели {calls} · {run['latency_ms']:.1f} мс", "",
                  run["answer"], ""])
    for c in run["claims"]:
        lines.extend([f"{c['chunk_id']} · {c['section']} · строки {c['line_start']}–{c['line_end']}", ""])
        block(c["quote"])
    path.write_text("\n".join(lines), encoding="utf-8")

