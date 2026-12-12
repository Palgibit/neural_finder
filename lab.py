"""Командная строка для индексации, поиска по документам и оценки результатов."""
import argparse
import json
import re
from itertools import count
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

from agents import Extractive, LocalChat, PROVIDERS
from evaluation import evaluate, read_jsonl, reviewed_rates, write_jsonl
from harness import DEFAULT_TOP_CHUNKS, Orchestrator
from retrieval import Index
from question_bank import load_requests
from traces import write_trace


ROOT = Path(__file__).resolve().parent
CHUNK_CATALOG = ROOT / "runs" / "chunks.jsonl"


def ask_directory(root, question, backend):
    words = re.sub(r"[^\w-]+", "_", question, flags=re.UNICODE)
    title = words.strip("_")[:80].rstrip("_") or "запрос"
    mode = "local" if backend == "offline" else "server"
    for number in count(1):
        suffix = "" if number == 1 else f"-{number}"
        path = root / f"ask-{mode}-{title}{suffix}"
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            continue


def show_chunk(path, chunk_id):
    if not path.is_file():
        raise ValueError(f"Нет каталога {path}. Создайте его командой lab.py --corpus my_files index")
    with path.open(encoding="utf-8-sig") as src:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row["chunk_id"] == chunk_id:
                print(f"{row['chunk_id']} · {row['section']} · строки текста {row['line_start']}–{row['line_end']}")
                print(f"Каталог: {path}, строка {line_no}\n")
                print(row["text"])
                return
    raise ValueError(f"В каталоге {path} нет чанка {chunk_id}. Проверьте ID и выбранный корпус.")


def show(run):
    print(f"\nВариант {run['variant']} · {run['backend']} · {run['status']}")
    for event in run["trace"]:
        if event["event"] == "skill":
            print(f"  {event['name']}: {event['result']}")
        elif event["event"] == "rrf":
            print("  RRF:", [cid for cid, _ in event["ranking"]])
        elif event["event"] in {"fallback", "verdict", "refine"}:
            print(f"  {event['event']}: {event['reason']}")
    print(run["answer"])
    for c in run["claims"]:
        print(f"  {c['chunk_id']}, {c['section']}, строки {c['line_start']}–{c['line_end']}: {c['quote']}")


def main():
    parser = argparse.ArgumentParser(description="Лабораторная №4. Локальный поиск по документам")
    parser.add_argument("--corpus", type=Path, help="Директория документов для этой команды")
    parser.add_argument("--encoder", type=Path, help="Директория локальной модели sentence-transformers")
    parser.add_argument("--backend", choices=["offline", "llm"])
    parser.add_argument("--provider", choices=PROVIDERS, help="Профиль совместимого облачного API")
    parser.add_argument("--model", help="Имя модели в API (приоритет над HARNESS_MODEL)")
    parser.add_argument("--cloudflare-credentials", type=Path, help="Файл со строками API token и Account ID")
    parser.add_argument("--top-chunks", "--k", dest="k", type=int, default=DEFAULT_TOP_CHUNKS,
                        help="Сколько лидеров брать после RRF (также глубина каждой ветви), по умолчанию %(default)s")
    parser.add_argument("--max-iterations", type=int, default=1, help="Максимум уточнений после первого черновика")
    parser.add_argument("--format-retries", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)
    catalog = sub.add_parser("index")
    catalog.add_argument("--out", type=Path, default=CHUNK_CATALOG)
    chunk = sub.add_parser("chunk", help="Показать текст по полному ID в сохранённом каталоге")
    chunk.add_argument("chunk_id")
    chunk.add_argument("--catalog", type=Path, default=CHUNK_CATALOG)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--variant", choices=["1", "2", "both"], default="1")
    ask.add_argument("--trace", type=Path)
    sub.add_parser("demo")
    exp = sub.add_parser("evaluate")
    exp.add_argument("--questions", type=Path, help="Карточки Markdown или готовые эталоны JSONL")
    exp.add_argument("--out", type=Path)
    review = sub.add_parser("review")
    review.add_argument("labels", type=Path)
    args = parser.parse_args()
    if args.provider and (args.backend == "offline" or args.cloudflare_credentials):
        parser.error("--provider несовместим с --backend offline и --cloudflare-credentials")
    args.backend = args.backend or ("llm" if args.provider else "offline")
    if args.command == "chunk":
        show_chunk(args.catalog, args.chunk_id)
        return 0
    if args.command == "review":
        print(json.dumps(reviewed_rates(read_jsonl(args.labels)), indent=2))
        return 0
    example_dir = ROOT / "corpus"
    if not example_dir.is_dir() or not (ROOT / "questions.jsonl").is_file():
        example_dir = ROOT / "my_files"
    default_dir = example_dir if args.command in {"demo", "evaluate"} else ROOT / "my_files" / "Презентации"
    corpus = args.corpus or (ROOT / "my_files" if args.command == "evaluate" and
                             args.questions and args.questions.suffix.lower() == ".md" else default_dir)
    if args.cloudflare_credentials and args.cloudflare_credentials.resolve().is_relative_to(corpus.resolve()):
        raise ValueError("Файл доступа должен находиться за пределами индексируемой папки")
    encoder = ROOT / "models" / "paraphrase-multilingual-MiniLM-L12-v2" if args.encoder == Path("minilm") else args.encoder
    index, cached = Index.cached(corpus, encoder, ROOT / ".index-cache")
    print("Индекс прочитан из кэша." if cached else "Индекс построен и сохранён.")
    if args.command == "index":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.out, (asdict(c) for c in index.chunks))
        print(f"{len(index.docs)} документов, {len(index.chunks)} чанков. Каталог: {args.out}")
        return 0
    backend = LocalChat(args.cloudflare_credentials, args.model, args.provider) if args.backend == "llm" else Extractive()
    harness = Orchestrator(index, backend, args.k, args.max_iterations, args.format_retries)
    if args.command == "evaluate":
        personal = corpus.resolve() == (ROOT / "my_files").resolve()
        bank = args.questions or ROOT / ("requests.md" if personal else "questions.jsonl")
        questions = load_requests(bank, index) if bank.suffix.lower() == ".md" else read_jsonl(bank)
        name = args.provider or args.backend
        out = args.out or ROOT / "runs" / (f"my-files-{name}" if personal else name)
        summary = evaluate(harness, questions, out)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return int(any(v["errors"] for v in summary["answers"].values()))
    if args.command == "ask":
        queries = [args.question]
        variants = [1, 2] if args.variant == "both" else [int(args.variant)]
    else:
        if corpus.resolve() == (ROOT / "my_files").resolve():
            examples = load_requests(ROOT / "requests.md", index)
        else:
            examples = read_jsonl(ROOT / "questions.jsonl")
        queries = [q["question"] for q in examples if q["id"] in {"q14", "q21", "q18"}]
        variants = [1, 2]
    runs = []
    if args.command == "ask" and args.trace:
        trace_path = args.trace
        trace_dir = trace_path.parent / (trace_path.stem + "-traces")
    elif args.command == "ask":
        trace_dir = ask_directory(ROOT / "runs", args.question, args.backend)
        trace_path = trace_dir / "runs.jsonl"
    else:
        (ROOT / "runs").mkdir(exist_ok=True)
        trace_dir = Path(mkdtemp(prefix=args.command + "-", dir=ROOT / "runs"))
        trace_path = trace_dir / "runs.jsonl"
    print(f"Читаемые трассы: {trace_dir}")
    for pos, question in enumerate(queries, 1):
        print("\n" + question)
        for variant in variants:
            run = harness.run(question, verified=variant == 2)
            show(run)
            write_trace(trace_dir / f"q{pos:02}-v{variant}.md", run)
            runs.append(run)
    write_jsonl(trace_path, runs)
    return int(any(r["status"] == "error" for r in runs))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError) as exc:
        sys.exit(str(exc))
