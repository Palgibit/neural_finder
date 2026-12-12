"""Чтение документов в простой текст. Поисковые индексы работают уже с этим текстом."""
import posixpath
import zipfile
from xml.etree import ElementTree


SUPPORTED_SUFFIXES = (".md", ".txt", ".pptx", ".docx")


def _docx_text(path):
    """Сохраняет порядок абзацев и строк таблиц в основном тексте Word."""
    try:
        with zipfile.ZipFile(path) as archive:
            document = ElementTree.fromstring(archive.read("word/document.xml"))
        body = document.find("{*}body")
        if body is None:
            raise ValueError("отсутствует основной текст документа")
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError, ValueError) as exc:
        raise ValueError(f"{path}: не удалось прочитать DOCX ({exc})") from exc

    # Берём пространство имён самого документа, чтобы читать обе версии формата Word.
    prefix = body.tag.removesuffix("body")

    def visible_text(node):
        tag = node.tag.removeprefix(prefix)
        if tag == "t":
            return node.text or ""
        if tag in ("br", "cr"):
            return "\n"
        if tag == "tab":
            return "\t"
        if tag == "tr":
            cells = [visible_text(cell).strip() for cell in node.findall(prefix + "tc")]
            return " | ".join(cells) + "\n\n" if any(cells) else ""
        # Обходим только видимое содержимое, пропуская свойства, рисунки и удалённые правки.
        if tag in ("body", "p", "r", "tbl", "tc", "hyperlink", "sdt", "sdtContent",
                   "ins", "moveTo", "fldSimple", "smartTag", "customXml"):
            content = "".join(visible_text(child) for child in node)
            return content + "\n\n" if tag == "p" else content
        return ""

    return visible_text(body).rstrip("\n")


def _pptx_text(path):
    slides = []
    with zipfile.ZipFile(path) as archive:
        # Порядок показа задан в презентации и может отличаться от порядка файлов в ZIP.
        rels = ElementTree.fromstring(archive.read("ppt/_rels/presentation.xml.rels"))
        targets = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        presentation = ElementTree.fromstring(archive.read("ppt/presentation.xml"))
        for number, slide in enumerate(presentation.findall("./{*}sldIdLst/{*}sldId"), 1):
            rel_id = next(v for k, v in slide.attrib.items() if k.endswith("}id"))
            name = posixpath.normpath(posixpath.join("ppt", targets[rel_id])).lstrip("/")
            xml = ElementTree.fromstring(archive.read(name))
            paragraphs = ["".join(node.text or "" for node in p.findall(".//{*}t"))
                          for p in xml.findall(".//{*}p")]
            slides.append(f"## Слайд {number}\n\n" + "\n".join(filter(str.strip, paragraphs)))
    return "\n\n".join(slides)


def document_text(path):
    suffix = path.suffix.lower()
    if suffix == ".docx":
        return _docx_text(path)
    if suffix == ".pptx":
        return _pptx_text(path)
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp1251")
