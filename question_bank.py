"""Сборка проверяемых эталонов непосредственно из формы requests.md."""
import re
from pathlib import Path


def normalize(text):
    return " ".join(text.casefold().replace("ё", "е").split())


def contains(text, phrase):
    return bool(re.search(r"(?<!\w)" + re.escape(normalize(phrase)) + r"(?!\w)", normalize(text)))


def load_requests(path, index):
    questions, seen = [], set()
    category, q, pending, sources = None, None, [], None

    def finish():
        if q is None:
            return
        positive = q.get("status") == "answered"
        if (q.get("status") not in {"answered", "not_found"} or positive != bool(q["facts"])
                or pending or sources is not None or not positive and not q.get("reason")):
            raise ValueError(f"{q['id']}: проверьте статус, факты, обоснование и источники")
        questions.append(q)

    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        def fail(reason):
            raise ValueError(f"{path}:{line_no}: {reason}")
        if re.fullmatch(r".+ — \d+", line) or line.startswith("## "):
            category = re.sub(r" — \d+$", "", line.removeprefix("## "))
            continue
        heading = re.fullmatch(r"(\d+)\. (.+)", line)
        if heading:
            finish()
            identity = f"q{int(heading[1]):02}"
            if not category or identity in seen:
                fail("нужна категория и уникальный номер")
            seen.add(identity)
            q = dict(id=identity, category=category, question=heading[2], facts=[])
            pending, sources = [], None
            continue
        field, sep, value = line.partition(":")
        value = value.strip()
        if q is None or not sep or not value:
            fail("ожидалось заполненное поле карточки")
        if field == "Ожидаемый результат":
            q["status"] = value
        elif re.fullmatch(r"Факт \d+", field):
            fact = {"text": value}
            pending.append(fact)
            q["facts"].append(fact)
        elif field == "Ключи" and pending:
            groups = [[x.strip() for x in group.split("|")] for group in value.split("&")]
            if not all(all(g) for g in groups):
                fail("пустой ключ")
            pending[-1]["groups"] = groups
        elif field.startswith("Файл"):
            filename, _, section = value.partition(", ")
            sources = list(index.by_path.get(filename, []))
            slide = re.search(r"слайд (\d+)", section, re.I)
            if slide:
                sources = [c for c in sources if c.section == "Слайд " + slide[1]]
            if not sources:
                fail("файл или слайд отсутствует в индексе")
        elif field == "Другой источник" and sources:
            if value not in index.by_path:
                fail("дополнительный источник отсутствует в индексе")
            sources.extend(index.by_path[value])
        elif field.startswith("Дословная цитата") and sources:
            quotes = value.removeprefix("«").removesuffix("»").split("»; «")
            evidence = []
            for quote in quotes:
                hits = [c for c in sources if normalize(quote) in normalize(c.text)]
                if not hits:
                    fail(f"цитата отсутствует в указанном файле или пересекает границу чанка: {quote}")
                evidence.extend((c, quote) for c in hits)
            if pending:
                # Для вопросов с двумя разрешёнными источниками одинаковая цитата
                # образует одну цель поиска, даже если ей соответствуют несколько ID.
                for fact in pending:
                    groups = fact.setdefault("groups", [[fact["text"].rstrip(".")]])
                    selected = [(c, quote) for c, quote in evidence if any(
                        contains(quote, key) for group in groups for key in group)]
                    if not all(any(contains(quote, key) for c, quote in selected for key in group) for group in groups):
                        fail("для каждого ключа нужна опора хотя бы в одной цитате")
                    fact["chunk_ids"] = sorted({c.chunk_id for c, quote in selected})
                    fact["quotes"] = list(dict.fromkeys(quote for c, quote in selected))
                    fact["evidence"] = [sorted({c.chunk_id for c, text in selected if text == quote})
                                        for quote in fact["quotes"]]
                pending = []
            elif q.get("status") == "not_found":
                q["distractors"] = [{"chunk_id": c.chunk_id, "quote": quote} for c, quote in evidence]
            else:
                fail("у цитаты отсутствует факт")
            sources = None
        elif field == "Для not_found":
            q["reason"] = value
        elif field == "Похожий материал":
            q["similar"] = value
        else:
            fail(f"неожиданное поле {field}")
    finish()
    if not questions:
        raise ValueError("Список вопросов пуст")
    return questions

