"""Проверки загрузки документов, поиска, цитат и обмена с моделью."""
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from agents import Extractive, LocalChat, literal_filters, parse_reply
from evaluation import grade, read_jsonl, retrieval_scores
from harness import Orchestrator
from question_bank import load_requests
from retrieval import Index, load_chunks, rrf


ROOT = Path(__file__).resolve().parent


class LabTests(unittest.TestCase):
    @property
    def index(self):
        if not (ROOT / "corpus").is_dir():
            self.skipTest("Требуется исходный учебный corpus/")
        return Index(ROOT / "corpus")

    @property
    def questions(self):
        return {q["id"]: q for q in read_jsonl(ROOT / "questions.jsonl")}

    def test_gold_and_positions(self):
        for chunk in self.index.chunks:
            source = (ROOT / "corpus" / chunk.path).read_text(encoding="utf-8-sig")
            self.assertEqual(source[chunk.start:chunk.end], chunk.text)
            self.assertEqual(source.count("\n", 0, chunk.start) + 1, chunk.line_start)
            self.assertEqual(source.count("\n", 0, chunk.end - 1) + 1, chunk.line_end)
        for q in self.questions.values():
            self.assertEqual(bool(q["facts"]), q["status"] == "answered")
            for fact in q["facts"]:
                text = self.index.by_id[fact["chunk_id"]].text.casefold()
                self.assertTrue(any(v in text for v in fact["accept"]))

    def test_cloudflare_credentials(self):
        # Проверяем на вымышленных значениях, что ключ идёт только в заголовок.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "credentials.txt"
            account = "a" * 32
            path.write_text(f"API token: test-secret\nAccount ID: {account}", encoding="utf-8-sig")
            with patch.dict(os.environ, {"HARNESS_BASE_URL": "http://localhost"}):
                client = LocalChat(path)
            reply = io.BytesIO(b'{"choices":[{"message":{"content":"{}"}}]}')
            with patch("urllib.request.urlopen", return_value=reply) as send:
                client.complete("draft", {"question": "пример"})
            req = send.call_args.args[0]
            self.assertEqual(req.full_url, f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1/chat/completions")
            self.assertEqual(req.get_header("Authorization"), "Bearer test-secret")
            self.assertNotIn(b"test-secret", req.data)

    def test_added_plain_text_and_long_paragraph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "new.txt"
            path.write_bytes(("# Заголовок\r\n\r\n  Строка\r\n" + "текст " * 180 + "\r\n\r\n#код").encode())
            chunks = load_chunks(root)
            self.assertTrue(all(c.section == "Заголовок" and len(c.text) <= 700 for c in chunks))
            self.assertEqual(chunks[-1].text, "#код")
            normalized = path.read_text(encoding="utf8")
            self.assertTrue(all(normalized[c.start:c.end] == c.text for c in chunks))
            index = Index(root)
            self.assertEqual(index.search_metadata({"filename": "new.txt"}), ["new.txt"])
            self.assertEqual(index.semantic_search("несуществующийтермин", ["new.txt"], 2), [])
            self.assertEqual(index.lexical_search("Строка", [], 2), [])

    def test_rrf_and_retrieval_metric(self):
        ranking = rrf([[("c", 998), ("b", .3)], [("b", .5), ("a", .4)]], 3)
        self.assertEqual([x[0] for x in ranking], ["b", "c", "a"])
        self.assertEqual(retrieval_scores(ranking[:2], {"a", "c"}), {"recall": .5, "rr": .5})

    def test_docx_search_and_citations(self):
        # Word делит слово на несколько фрагментов, например при смене форматирования.
        xml = """<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
          <w:body>
            <w:p><w:r><w:t># План</w:t></w:r></w:p>
            <w:p><w:r><w:t>Мастер</w:t></w:r><w:hyperlink><w:r><w:t>ская</w:t><w:tab/>
              <w:t>открыта</w:t><w:br/><w:t>утром.</w:t></w:r></w:hyperlink></w:p>
            <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Начало занятий</w:t></w:r></w:p></w:tc>
              <w:tc><w:p><w:r><w:t>10:30</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
          </w:body></w:document>"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "Мой план.DOCX"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", xml.encode())
            (root / "~$план.docx").touch()
            index = Index(root)
            expected = ["# План", "Мастерская\tоткрыта\nутром.", "Начало занятий | 10:30"]
            self.assertEqual([c.text for c in index.chunks], expected)
            source = "\n\n".join(expected)
            for c in index.chunks:
                self.assertEqual(source[c.start:c.end], c.text)
                self.assertEqual(c.line_start, source.count("\n", 0, c.start) + 1)
                self.assertEqual(c.line_end, source.count("\n", 0, c.end - 1) + 1)
            question = "Начало занятий в «Мой план.DOCX»?"
            self.assertEqual(literal_filters(question, index)["filename"], path.name)
            result = Orchestrator(index, Extractive()).run(question, verified=False)
            self.assertEqual(result["status"], "answered")
            self.assertEqual(result["claims"][0]["quote"], expected[-1])

    def test_demo_cases(self):
        harness = Orchestrator(self.index, Extractive())
        q = self.questions["q14"]
        baseline = harness.run(q["question"], False)
        verified = harness.run(q["question"])
        self.assertFalse(grade(baseline, q["facts"], self.index)["fully_correct"])
        self.assertTrue(grade(verified, q["facts"], self.index)["fully_correct"])
        self.assertEqual(verified["refinements"], 1)
        self.assertTrue(all(c.path == "mayak-route-24.md" for c in self.index.read_context("mayak-route-24.md#001", 2)))
        trap = harness.run(self.questions["q21"]["question"])
        self.assertEqual(trap["status"], "not_found")
        self.assertFalse(any(e.get("name") == "read_context" for e in trap["trace"]))
        direct = harness.run(self.questions["q18"]["question"])
        self.assertEqual((direct["status"], direct["refinements"]), ("answered", 0))

    def test_format_repair_over_http_contract(self):
        responses = ["{}",
                     '```json\n{"status":"not_found","claims":[]}\n```']
        def respond(req, timeout):
            self.assertEqual(req.full_url, "http://127.0.0.1:8000/v1/chat/completions")
            body = json.loads(req.data)
            self.assertEqual(body["model"], "test-model")
            if len(responses) == 1:
                self.assertIn("format_correction", json.loads(body["messages"][1]["content"]))
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": responses.pop(0)}}]}).encode())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "note.txt").write_text("Первая запись.", encoding="utf-8")
            idx = Index(root)
        with patch.dict(os.environ, {"HARNESS_MODEL": "test-model", "HARNESS_BASE_URL": "http://127.0.0.1:8000/v1"}):
            with patch("urllib.request.urlopen", side_effect=respond):
                result = Orchestrator(idx, LocalChat(model="test-model"), format_retries=1).run("запись", False)
        self.assertEqual(result["status"], "not_found")
        self.assertFalse(responses)
        self.assertEqual(sum(e["event"] == "format_error" for e in result["trace"]), 1)
        calls = [e for e in result["trace"] if e["event"] == "agent_call"]
        replies = [e["raw"] for e in result["trace"] if e["event"] == "agent_reply"]
        self.assertEqual([e["attempt"] for e in calls], [1, 2])
        self.assertIn("format_correction", json.loads(calls[1]["messages"][1]["content"]))
        self.assertTrue(replies[-1].startswith("```json"))

    def test_bad_json_exhaustion(self):
        backend = Extractive()
        with patch.object(backend, "complete", return_value="not json"):
            r = Orchestrator(self.index, backend, format_retries=1).run("цена")
        self.assertEqual(r["status"], "error")
        self.assertIn("Попыток: 2. Причина:", r["error"])
        self.assertEqual(sum(e["event"] == "agent_call" for e in r["trace"]), 2)

    def test_rejects_unread_citation_and_stops(self):
        backend = Extractive()
        original = backend.complete
        def invalid(role, payload):
            if role == "draft":
                return json.dumps({"status": "answered", "claims": [{"text": "85 рублей", "quote": "85 рублей",
                                                                     "chunk_id": "unseen#001"}]})
            if role == "verify":
                return json.dumps({"accept": True, "reason": "OK", "query": "", "radius": 0})
            return original(role, payload)
        with patch.object(backend, "complete", side_effect=invalid):
            result = Orchestrator(self.index, backend, max_iterations=1).run(self.questions["q06"]["question"])
        self.assertEqual((result["status"], result["refinements"], result["claims"]), ("not_found", 0, []))
        self.assertIn("Цитата", result["answer"])

    def test_partial_answer_and_neighbours(self):
        backend = Extractive()
        original = backend.complete
        def partial(role, payload):
            if role == "verify":
                return json.dumps(dict(accept=False, reason="Не установлен второй факт",
                                       query="второй факт", supported=[0], radius=0))
            return original(role, payload)
        with patch.object(backend, "complete", side_effect=partial):
            result = Orchestrator(self.index, backend, k=1, max_iterations=0).run(self.questions["q06"]["question"])
        self.assertEqual(result["status"], "answered")
        self.assertTrue(result["claims"])
        self.assertIn("Не установлен второй факт", result["answer"])
        self.assertTrue(any(e["event"] == "context" and not e["selected"] for e in result["trace"]))

    def test_unknown_year_and_explicit_empty_scope(self):
        result = Orchestrator(self.index, Extractive()).run("Где хранят семена за 2022 год?")
        self.assertEqual(result["status"], "not_found")
        self.assertEqual([e["role"] for e in result["trace"] if e["event"] == "agent_call"], [])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.txt").write_text("Отчёт за 2022 год.", encoding="utf-8")
            (root / "Service Two-Factor backup codes.txt").touch()
            personal = Index(root)
            self.assertEqual(personal.search_metadata({"year": 2022}), ["notes.txt"])
            self.assertEqual(personal.inventory["Service Two-Factor backup codes.txt"], "файл доступа")

    def test_request_form_and_multi_fact_grading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "source.txt").write_text("Первый цвет синий.\n\nВторой цвет белый.", encoding="utf-8")
            idx = Index(root)
            form = root / "questions.md"
            form.write_text("## Цвета\n1. Какие цвета?\nОжидаемый результат: answered\n"
                            "Факт 1: синий и белый.\nКлючи: синий & белый\nФайл: source.txt\n"
                            "Дословная цитата: «Первый цвет синий.»; «Второй цвет белый.»", encoding="utf-8")
            facts = load_requests(form, idx)[0]["facts"]
            claims = [dict(chunk_id=c.chunk_id, quote=c.text, text=c.text) for c in idx.chunks]
            self.assertTrue(grade(dict(status="answered", claims=claims), facts, idx)["fully_correct"])
            self.assertFalse(grade(dict(status="answered", claims=claims[:1]), facts, idx)["fully_correct"])
            form.write_text(form.read_text(encoding="utf-8").replace("Первый цвет", "Иной цвет"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "цитата"):
                load_requests(form, idx)


class DiagnosticTests(unittest.TestCase):
    def test_provider_routing(self):
        for provider, variable, host in [
                ("groq", "GROQ_API_KEY", "https://api.groq.com/openai/v1"),
                ("gemini", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai")]:
            with self.subTest(provider=provider), patch.dict(os.environ, {"HARNESS_API_KEY": "other"}, clear=True):
                with self.assertRaisesRegex(ValueError, variable):
                    LocalChat(provider=provider)
                os.environ[variable] = "test-key"
                client = LocalChat(provider=provider, model="test-model")
                reply = io.BytesIO(b'{"choices":[{"message":{"content":"{}"}}]}')
                with patch("urllib.request.urlopen", return_value=reply) as send:
                    self.assertEqual(client.complete("draft", {}), "{}")
                req = send.call_args.args[0]
                self.assertEqual(req.full_url, host + "/chat/completions")
                self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
                self.assertEqual(json.loads(req.data)["model"], "test-model")

    def test_persistent_index_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "notes"
            corpus.mkdir()
            cache = Path(tmp) / "cache"
            path = corpus / "one.txt"
            path.write_text("Первый альбом.", encoding="utf-8")
            idx, hit = Index.cached(corpus, None, cache)
            self.assertFalse(hit)
            with patch("retrieval.document_text", side_effect=AssertionError("Повторное чтение")):
                cached, hit = Index.cached(corpus, None, cache)
            self.assertTrue(hit)
            for name in ("lexical_search", "semantic_search"):
                self.assertEqual(getattr(idx, name)("альбом", idx.docs, 3),
                                 getattr(cached, name)("альбом", cached.docs, 3))
            path.write_text("Второй альбом группы.", encoding="utf-8")
            changed, hit = Index.cached(corpus, None, cache)
            self.assertFalse(hit)
            self.assertEqual(changed.chunks[0].text, "Второй альбом группы.")
            path.rename(corpus / "renamed.txt")
            renamed, hit = Index.cached(corpus, None, cache)
            self.assertFalse(hit)
            self.assertEqual(set(renamed.docs), {"renamed.txt"})
            next(cache.glob("*.npz")).write_bytes(b"partial")
            self.assertFalse(Index.cached(corpus, None, cache)[1])

    def test_json_with_comment_and_ambiguous_objects(self):
        raw = '{"status":"not_found","claims":[]}'
        self.assertEqual(parse_reply("draft", "Ответ модели:\n" + raw + "\nГотово.")["status"], "not_found")
        for invalid in [raw + raw, "[" + raw + "]", '{"claims":[]}']:
            with self.assertRaises(ValueError):
                parse_reply("draft", invalid)

    def test_bounded_context_and_local_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, subject in enumerate(["тополь", "клён", "берёза", "ель"]):
                (root / f"{i}.txt").write_text("\n\n".join(f"{subject} — запись {n}" for n in range(8)), encoding="utf-8")
            idx = Index(root)
        backend = Extractive()
        calls = []
        contexts = []
        def complete(role, payload):
            calls.append(role)
            ids = [c["chunk_id"] for c in payload["context"]]
            self.assertLessEqual(len(ids), 15)
            self.assertEqual(len(ids), len(set(ids)))
            contexts.append(set(ids))
            if role == "draft":
                return '{"status":"not_found","claims":[]}'
            return json.dumps(dict(accept=False, reason="нет даты", radius=2,
                                   query=["клён", "берёза", "ель"][payload["refinements"]]))
        with patch.object(backend, "complete", side_effect=complete):
            run = Orchestrator(idx, backend, max_iterations=2).run("тополь")
        self.assertEqual(calls, ["draft", "verify"] * 3)
        for i, stage in enumerate(e for e in run["trace"] if e["event"] == "rrf"):
            self.assertEqual(stage["selected"], [cid for cid, _ in stage["ranking"][:5]])
            self.assertEqual(len(stage["selected"]), 5)
            expected = {c.chunk_id for cid in stage["selected"] for c in idx.read_context(cid, 1)}
            self.assertEqual(contexts[2*i:2*i+2], [expected, expected])

    def test_ask_directories(self):
        from lab import ask_directory
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode, name in [("offline", "local-Герой_нашего_времени"),
                               ("llm", "server-Герой_нашего_времени"),
                               ("llm", "server-Герой_нашего_времени-2")]:
                self.assertEqual(ask_directory(root, "Герой / нашего: времени?", mode).name, "ask-" + name)

    def test_cloudflare_daily_quota_and_capacity(self):
        import urllib.error
        account = "a" * 32
        with patch.dict(os.environ, {"HARNESS_BASE_URL": f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
                                     "HARNESS_MODEL": "test"}):
            client = LocalChat()
        for error, expected in [
                ({"code": 4006, "message": "you have used up your daily free allocation of 10,000 neurons"}, "03:00 МСК"),
                ({"code": 3036}, "суточная"), ({"code": 3040}, "заняты"), ({"code": 429}, "Проверьте расход")]:
            with self.subTest(error=error):
                reply = io.BytesIO(json.dumps({"errors": [error]}).encode())
                exc = urllib.error.HTTPError(client.base, 429, "Too Many Requests", {"Retry-After": "30"}, reply)
                with patch("urllib.request.urlopen", side_effect=exc), self.assertRaises(RuntimeError) as caught:
                    client.complete("draft", {})
                self.assertIn(expected, str(caught.exception))
                self.assertIn("Retry-After: 30", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
