"""Каталог фрагментов и два способа поиска по нему — по словам и по смыслу."""
import json
import hashlib
import math
import re
import tempfile
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from documents import SUPPORTED_SUFFIXES, document_text
import documents


STOP = set("""а без в во вы где для до его за зачем и из или к как какая какие каким какой
каком каков какова каковы какую кто ли на над нужен нужно о об один одного он от откуда
по под при про с согласно сколько со составляет у указано указан что чем через это этот
год году года проект проекта проекте файл файлу файле""".split())
ENDING = re.compile(r"(иями|ями|ами|ого|его|ому|ему|ыми|ими|ую|юю|ая|яя|ые|ие|ой|ей|ом|ем|ов|ев|ам|ям|ах|ях|а|я|у|ю|ы|и|е|о)$")


def tokens(text):
    words = re.findall(r"[a-zа-я0-9]+", text.casefold().replace("ё", "е"))
    return [ENDING.sub("", w) if len(w) > 4 else w for w in words if w not in STOP]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    path: str
    ordinal: int
    start: int
    end: int
    line_start: int
    line_end: int
    section: str
    meta: dict
    text: str


def blocks(source, start, *, markdown_headings=True):
    """Возвращает позиции заголовков и абзацев в извлечённом тексте."""
    cursor = start
    paragraph = None
    for line in source[start:].splitlines(keepends=True):
        stripped = line.strip()
        heading = markdown_headings and re.match(r"^#{1,6}\s+", stripped)
        if not stripped or heading:
            if paragraph is not None:
                yield paragraph, source[paragraph:cursor].rstrip("\n"), False
                paragraph = None
            if heading:
                yield cursor, stripped, True
        elif paragraph is None:
            paragraph = cursor
        cursor += len(line)
    if paragraph is not None:
        yield paragraph, source[paragraph:cursor].rstrip("\n"), False


def skip_reason(path):
    if path.name.startswith("~$"):
        return "временный файл Office"
    if path.name.casefold().endswith("two-factor backup codes.txt") or path.resolve() == (Path(__file__).resolve().parent / "env.txt"):
        return "файл доступа"
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        return "формат без извлечения текста"


def corpus_files(root):
    ignored = {Path(__file__).resolve().parent / name for name in (".index-cache", ".venv", "models")}
    for folder, dirs, filenames in root.walk():
        dirs[:] = [name for name in dirs if folder / name not in ignored]
        for name in filenames:
            path = folder / name
            if path.is_file():
                yield path


def load_chunks(root, inventory=None):
    chunks = []
    root = root.resolve()
    # При поиске из корня проекта исключаем локальный файл доступа и в офлайн-режиме.
    for path in sorted(corpus_files(root)):
        rel = path.relative_to(root).as_posix()
        reason = skip_reason(path)
        if inventory is not None:
            inventory[rel] = reason or "нет извлечённого текста"
        if reason:
            continue
        source = document_text(path)
        meta = {"title": path.stem, "year": "", "project": "", "type": path.suffix[1:], "tags": []}
        is_docx = path.suffix.lower() == ".docx"
        header = None if is_docx else re.match(r"<!--\s*(\{[^\n]*\})\s*-->\s*\n", source)
        if header:
            try:
                meta.update(json.loads(header[1]))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{rel}: ошибка заголовка метаданных") from exc
        meta.update(path=rel, filename=path.name)
        section = meta["title"]
        number = 0
        # Смещения считаются в том же тексте, из которого затем берём цитату.
        body_start = header.end() if header else 0
        for start, block, heading in blocks(source, body_start, markdown_headings=not is_docx):
            if heading:
                section = block.lstrip("# ").strip()
                continue
            for piece in re.finditer(r".{1,700}(?=\s|$)|.{1,700}", block, re.S):
                raw = piece[0]
                if not raw.strip():
                    continue
                a = start + piece.start() + len(raw) - len(raw.lstrip())
                b = start + piece.start() + len(raw.rstrip())
                number += 1
                chunks.append(Chunk(f"{rel}#{number:03}", rel, number, a, b,
                                    source.count("\n", 0, a) + 1, source.count("\n", 0, b - 1) + 1,
                                    section, meta, source[a:b]))
        if number and inventory is not None:
            inventory[rel] = "в индексе"
    if not chunks:
        raise ValueError(f"В {root} нет текстового содержимого в файлах {', '.join(SUPPORTED_SUFFIXES)}")
    return chunks


def _normalized(matrix):
    lengths = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.maximum(lengths, 1e-12)


class LocalLSA:
    """Строит локальные векторы из TF-IDF и сравнивает их по косинусному сходству."""
    def __init__(self, texts):
        bags = [Counter(tokens(s)) for s in texts]
        self.vocab = {t: i for i, t in enumerate(sorted(set().union(*bags)))}
        if not self.vocab:
            raise ValueError("В корпусе нет индексируемых слов")
        if len(bags) * len(self.vocab) > 2_000_000:
            self.fit_sparse(bags)
            return
        counts = np.stack([self.vector(bag) for bag in bags])
        self.idf = np.log((1 + len(bags)) / (1 + (counts > 0).sum(axis=0))) + 1
        matrix = _normalized(counts * self.idf)
        _, _, axes = np.linalg.svd(matrix, full_matrices=False)
        self.axes = axes[:min(32, max(1, len(axes) // 2))]
        self.vectors = _normalized(matrix @ self.axes.T)

    def fit_sparse(self, bags):
        """Рандомизированный SVD разреженной TF-IDF с фиксированным начальным состоянием."""
        rows, cols, weights = [], [], []
        for i, bag in enumerate(bags):
            for term, count in bag.items():
                rows.append(i)
                cols.append(self.vocab[term])
                weights.append(1 + math.log(count))
        rows, cols = np.asarray(rows), np.asarray(cols)
        self.idf = np.log((1 + len(bags)) / (1 + np.bincount(cols))) + 1
        weights = np.asarray(weights) * self.idf[cols]
        weights /= np.sqrt(np.bincount(rows, weights ** 2)[rows])

        def multiply(matrix, transpose=False):
            dest, src = (cols, rows) if transpose else (rows, cols)
            size = len(self.vocab) if transpose else len(bags)
            return np.column_stack([np.bincount(dest, weights * col[src], minlength=size)
                                    for col in matrix.T])

        width = min(48, len(bags), len(self.vocab))
        sample = np.random.default_rng(42).standard_normal((len(self.vocab), width))
        basis, _ = np.linalg.qr(multiply(sample))
        for _ in range(3):
            basis, _ = np.linalg.qr(multiply(multiply(basis, transpose=True)))
        _, _, axes = np.linalg.svd(multiply(basis, transpose=True).T, full_matrices=False)
        self.axes = axes[:32]
        self.vectors = _normalized(multiply(self.axes.T))

    def vector(self, bag):
        result = np.zeros(len(self.vocab))
        for t, count in bag.items():
            if t in self.vocab:
                result[self.vocab[t]] = 1 + math.log(count)
        return result

    def scores(self, query):
        v = (self.vector(Counter(tokens(query))) * self.idf) @ self.axes.T
        return self.vectors @ _normalized(v)


class SentenceEncoder:
    def __init__(self, texts, directory, vectors=None):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(str(Path(directory).resolve(strict=True)), local_files_only=True)
        self.vectors = vectors if vectors is not None else self.model.encode(texts, normalize_embeddings=True)

    def scores(self, query):
        return self.vectors @ self.model.encode(query, normalize_embeddings=True)


def rrf(rankings, k, constant=60):
    scores = Counter()
    for ranking in rankings:
        for rank, (cid, _) in enumerate(ranking, 1):
            scores[cid] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


class Index:
    def __init__(self, directory, encoder=None):
        self.inventory = {}
        self.chunks = load_chunks(Path(directory), self.inventory)
        texts = [f"{c.meta['title']} {c.section} {c.text}" for c in self.chunks]
        self.bags = [Counter(tokens(t)) for t in texts]
        self.encoder = SentenceEncoder(texts, encoder) if encoder else LocalLSA(texts)
        self.prepare_lookup()

    def prepare_lookup(self):
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.docs = {}
        self.by_path = {}
        for c in self.chunks:
            self.docs[c.path] = c.meta
            self.by_path.setdefault(c.path, []).append(c)
        self.lengths = [sum(bag.values()) for bag in self.bags]
        self.avg_length = sum(self.lengths) / len(self.chunks) or 1
        df = Counter(t for bag in self.bags for t in bag)
        self.idf = {t: math.log1p((len(self.chunks) - n + .5) / (n + .5)) for t, n in df.items()}

    @classmethod
    def cached(cls, directory, encoder, cache_dir):
        root = Path(directory).resolve(strict=True)
        model = Path(encoder).resolve(strict=True) if encoder else None
        key = hashlib.sha256(str((root, model)).encode()).hexdigest()[:24]
        path = cache_dir / (key + ".npz")

        def signature():
            # Параметры разбиения, токенизации и LSA заданы в этих модулях.
            digest = hashlib.sha256(Path(__file__).read_bytes() + Path(documents.__file__).read_bytes())
            digest.update(np.__version__.encode())
            groups = [(root, corpus_files(root))]
            if model:
                from importlib.metadata import version
                digest.update(version("sentence-transformers").encode())
                groups.append((model, (p for p in model.rglob("*") if p.is_file())))
            for base, files in groups:
                for p in sorted(files):
                    stat = p.stat()
                    digest.update(repr((p.relative_to(base).as_posix(), stat.st_size, stat.st_mtime_ns)).encode())
            return digest.hexdigest()

        stamp = signature()
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["signature"]) == stamp:
                    state = json.loads(data["metadata"].tobytes())
                    obj = cls.__new__(cls)
                    obj.chunks = [Chunk(**row) for row in state["chunks"]]
                    obj.inventory, obj.bags = state["inventory"], state["bags"]
                    if model:
                        obj.encoder = SentenceEncoder(None, model, data["vectors"])
                    else:
                        obj.encoder = LocalLSA.__new__(LocalLSA)
                        obj.encoder.vocab = state["vocab"]
                        obj.encoder.axes, obj.encoder.idf = data["axes"], data["idf"]
                        obj.encoder.vectors = data["vectors"]
                    obj.prepare_lookup()
                    return obj, True
        except (FileNotFoundError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
            pass
        obj = cls(root, model)
        if signature() != stamp:
            raise ValueError("Файлы изменились во время индексации. Повторите команду.")
        state = dict(chunks=[asdict(c) for c in obj.chunks], inventory=obj.inventory, bags=obj.bags)
        arrays = {"vectors": obj.encoder.vectors}
        if not model:
            state["vocab"] = obj.encoder.vocab
            arrays.update(axes=obj.encoder.axes, idf=obj.encoder.idf)
        metadata = json.dumps(state, ensure_ascii=False, separators=(",", ":")).encode()
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False, delete_on_close=False) as tmp:
            temp_path = Path(tmp.name)
            try:
                np.savez(tmp, signature=stamp, metadata=np.frombuffer(metadata, dtype=np.uint8), **arrays)
                tmp.close()
                temp_path.replace(path)
            finally:
                tmp.close()
                temp_path.unlink(missing_ok=True)
        return obj, False

    def search_metadata(self, filters):
        def match(meta):
            for key, value in filters.items():
                if key == "year" and not meta[key]:
                    continue  # Неизвестный год оставляем для проверки по содержимому.
                values = meta[key] if key == "tags" else [meta[key]]
                if not any(str(v).casefold() == str(value).casefold() for v in values):
                    return False
            return True
        return [path for path, meta in self.docs.items() if match(meta)]

    def lexical_search(self, query, paths, k):
        terms = set(tokens(query))
        scores = []
        for bag, size in zip(self.bags, self.lengths):
            norm = 1.2 * (.25 + .75 * size / self.avg_length)
            scores.append(sum(self.idf[t] * bag[t] * 2.2 / (bag[t] + norm)
                              for t in sorted(terms.intersection(bag))))
        return self.rank(scores, paths, k)

    def semantic_search(self, query, paths, k):
        return self.rank(self.encoder.scores(query), paths, k)

    def rank(self, scores, paths, k):
        allowed = set(paths) if paths is not None else None
        hits = [(c.chunk_id, float(s)) for c, s in zip(self.chunks, scores)
                if s > 1e-10 and (allowed is None or c.path in allowed)]
        return sorted(hits, key=lambda pair: (-pair[1], pair[0]))[:k]

    def read_context(self, cid, radius):
        c = self.by_id[cid]
        return self.by_path[c.path][max(0, c.ordinal - 1 - radius):c.ordinal + radius]
