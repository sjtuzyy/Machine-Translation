"""Translate the readable contents of uploaded Word and PDF documents in memory."""

from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from itertools import chain
from statistics import median
from zipfile import BadZipFile, ZipFile

import pymupdf
from lxml import etree


MAX_BYTES = 20 * 1024 * 1024
MAX_CHARS = 500_000
MAX_PAGES = 200
MAX_EXPANDED = 100 * 1024 * 1024
Translate = Callable[[list[str]], list[str]]

_LIGATURES = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
    "\u00ad": "",
})
_HYPHEN_BREAK = re.compile(r"(?<=[A-Za-z])[-‐‑]\s*\n\s*(?=[a-z])")
_REFERENCES_HEADING = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?(?:references|bibliography|参考文献)\s*$", re.I
)
_APPENDIX_HEADING = re.compile(
    r"^(?:appendix\b|supplementary\s+material|附录|[A-Z]\.\s+\S)", re.I
)
_ABSTRACT_HEADING = re.compile(
    r"^(?:abstract|摘要|1\.?\s+introduction|1\.?\s+引言)\b", re.I
)
_CAPTION_PREFIX = re.compile(r"^(?:Fig\.|Figure|Table|Tab\.|Algorithm|Alg\.)\s*\d+[:.\s]", re.I)
_EMAIL_OR_AFFIL = re.compile(
    r"(?:[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\b(?:University|Institute|Laboratory|Lab|Department|School|College|Research|Academy|Google|Microsoft|Meta|OpenAI|DeepMind)\b)",
    re.I,
)
_MATH_FONT = re.compile(r"(?:cmmi|cmsy|cmex|msam|msbm|mtmi|mtsy|stix|cambria\s*math|symbol|euclid|mtex|math)", re.I)
_MONO_FONT = re.compile(r"(?:cmtt|courier|mono|consolas|menlo|fira\s*code|inconsolata|typewriter)", re.I)
_PAGE_NUMBER = re.compile(r"^(?:-\s*)?\d{1,4}(?:\s*-)?$")
_MATH_SYMBOL = re.compile(r"[=≤≥≈≠±×÷∑∏∫∂∇∈∉⊂⊆∪∩∀∃→←↔⇒⇔√∞α-ωΑ-Ω]")
_TERMINAL_PUNCT = (".", "!", "?", ":", ";", "。", "！", "？", "：", "；", "”", "\"", ")", "]")


@dataclass
class PdfBlock:
    text: str
    role: str = "body"  # "title" | "author" | "heading" | "caption" | "body" | "code" | "table" | "reference" | "equation"
    translate: bool = True
    font_size: float = 10.5
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def clean_pdf_text(raw: str, *, dehyphenate: bool = True) -> str:
    """Normalize PDF ligatures, soft hyphens, and optionally rejoin hyphenated line breaks."""
    text = raw.translate(_LIGATURES)
    if dehyphenate:
        text = _HYPHEN_BREAK.sub("", text)
    return " ".join(text.split())


def _is_equation_block(text: str, *, math_font_ratio: float = 0.0) -> bool:
    stripped = text.strip()
    if not stripped or len(stripped) > 350:
        return False
    # Prose sentences have multiple consecutive 4+ letter words.
    prose_pairs = len(re.findall(r"\b[A-Za-z]{4,}\s+[A-Za-z]{4,}\b", stripped))
    if math_font_ratio >= 0.45 and prose_pairs < 2:
        return True
    if prose_pairs >= 2:
        return False
    symbols = len(_MATH_SYMBOL.findall(stripped))
    if symbols >= 2:
        return True
    # Single equation like "(1) y = Wx + b" or "L(θ) = ..."
    if symbols >= 1 and re.search(r"\(\d+(?:\.\d+)*\)\s*$", stripped):
        return True
    return False


def _is_code_block(text: str, *, mono_font_ratio: float = 0.0) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if mono_font_ratio >= 0.65:
        return True
    return False


def _can_merge_body(prev: PdfBlock, nxt: PdfBlock) -> bool:
    return (
        prev.role == "body"
        and nxt.role == "body"
        and prev.translate
        and nxt.translate
        and abs(prev.font_size - nxt.font_size) <= 1.5
        and not prev.text.rstrip().endswith(_TERMINAL_PUNCT)
        and bool(nxt.text)
        and (nxt.text[0].islower() or nxt.text[0] in ",;)]")
    )


def _join_block_text(prev: PdfBlock, nxt: PdfBlock) -> None:
    if prev.text.endswith(("-", "‐", "‑")) and nxt.text[0].islower():
        prev.text = prev.text[:-1] + nxt.text
    else:
        prev.text = prev.text + " " + nxt.text


def _merge_academic_paragraphs(blocks: list[PdfBlock]) -> list[PdfBlock]:
    """Merge body blocks split across columns or lines mid-sentence."""
    merged: list[PdfBlock] = []
    for block in blocks:
        if merged and _can_merge_body(merged[-1], block):
            _join_block_text(merged[-1], block)
            continue
        merged.append(block)
    return merged


def _merge_cross_page_paragraphs(pages: list[list[PdfBlock]]) -> list[list[PdfBlock]]:
    """Merge the last body block on page N with the first body block on page N+1 across floating figures/tables."""
    floating_roles = {"caption", "table", "code", "equation"}
    for idx in range(len(pages) - 1):
        curr = pages[idx]
        nxt = pages[idx + 1]
        if not curr or not nxt:
            continue
        last_body_idx = None
        for i in range(len(curr) - 1, -1, -1):
            if curr[i].role == "body":
                last_body_idx = i
                break
            if curr[i].role not in floating_roles:
                break
        first_body_idx = None
        for j in range(len(nxt)):
            if nxt[j].role == "body":
                first_body_idx = j
                break
            if nxt[j].role not in floating_roles:
                break
        if last_body_idx is not None and first_body_idx is not None:
            if _can_merge_body(curr[last_body_idx], nxt[first_body_idx]):
                _join_block_text(curr[last_body_idx], nxt[first_body_idx])
                nxt.pop(first_body_idx)
    return pages


class DocumentError(ValueError):
    """A document processing error with a localized explanation for the user."""

    def __init__(self, chinese: str, english: str):
        super().__init__(chinese)
        self.english = english


def _translate(texts: list[str], callback: Translate) -> list[str]:
    if not texts:
        raise DocumentError("文档中没有可翻译的文字。", "The document contains no text to translate.")
    if sum(map(len, texts)) > MAX_CHARS:
        raise DocumentError(
            "文档文字超过 50 万字符，请拆分后上传。",
            "The document exceeds 500,000 characters. Split it into smaller files and try again.",
        )
    output = callback(texts)
    if len(output) != len(texts) or any(not isinstance(t, str) or not t.strip() for t in output):
        raise DocumentError(
            "部分段落未生成译文，无法导出完整文档。",
            "Some paragraphs could not be translated, so the document could not be exported.",
        )
    return output


def _word_text_groups(root):
    """Combine adjacent runs for context, keeping hyperlinks, fields and breaks separate."""
    namespace = etree.QName(root).namespace
    if namespace not in ("http://schemas.openxmlformats.org/wordprocessingml/2006/main",
                         "http://purl.oclc.org/ooxml/wordprocessingml/main"):
        raise DocumentError("DOCX 中的 Word XML 部件无效。", "The DOCX contains invalid Word XML.")
    w = "{" + namespace + "}"
    if next(root.iter(w + "altChunk"), None) is not None:
        raise DocumentError(
            "文档包含嵌入的外部正文。请使用 Word 打开并另存为普通 DOCX 后重试。",
            "The document contains embedded external text. Open it in Word and save it as a standard DOCX file.",
        )
    text_tag = w + "t"
    boundaries = {w + t for t in ("tab", "br", "cr", "sym", "drawing", "object", "fldChar",
                                    "fldSimple", "instrText", "hyperlink", "footnoteReference",
                                    "endnoteReference", "noBreakHyphen")}
    for para in root.iter(w + "p"):
        nodes = []
        for event, elem in etree.iterwalk(para, events=("start", "end")):
            if elem.tag in boundaries or (elem is not para and elem.tag == w + "p"):
                if nodes:
                    yield nodes
                    nodes = []
            if event != "start" or elem.tag != text_tag or not elem.text:
                continue
            # A drawing in a paragraph can contain another paragraph (text box).
            if next(elem.iterancestors(w + "p"), None) is para:
                nodes.append(elem)
        if nodes:
            yield nodes


_STORY_PART = re.compile(
    r"word/(?:document|header[^/]*|footer[^/]*|footnotes|endnotes|comments)\.xml$"
)
_GRAPHIC_PART = re.compile(r"word/(?:charts|diagrams)/[^/]+\.xml$")


def _graphic_text_groups(root):
    # Text boxes, WordArt, chart titles and SmartArt share DrawingML text paragraphs.
    for namespace in ("http://schemas.openxmlformats.org/drawingml/2006/main",
                      "http://purl.oclc.org/ooxml/drawingml/main"):
        a = "{" + namespace + "}"
        for paragraph in root.iter(a + "p"):
            nodes = []
            for elem in paragraph.iter():
                if elem.tag == a + "br" and nodes:
                    yield nodes
                    nodes = []
                if elem.tag == a + "t" and elem.text:
                    nodes.append(elem)
            if nodes:
                yield nodes
    # These string caches supply category / series labels in Office charts.
    for namespace in ("http://schemas.openxmlformats.org/drawingml/2006/chart",
                      "http://purl.oclc.org/ooxml/drawingml/chart"):
        c = "{" + namespace + "}"
        for value in root.iter(c + "v"):
            if value.text and any(node.tag in (c + "strCache", c + "strLit", c + "tx")
                                  for node in value.iterancestors()):
                yield [value]


def _docx(data: bytes, callback: Translate) -> bytes:
    try:
        archive = ZipFile(BytesIO(data))
    except BadZipFile as exc:
        raise DocumentError(
            "无效的 DOCX 文件，请使用 Word 重新另存为 .docx。",
            "Invalid DOCX file. Open the original in Word and save it as a .docx file.",
        ) from exc
    with archive:
        parts = archive.infolist()
        names = archive.namelist()
        if (len(parts) > 4096 or sum(p.file_size for p in parts) > MAX_EXPANDED
                or len(set(names)) != len(names)):
            raise DocumentError(
                "DOCX 解压体积、文件数量或结构超出支持范围。",
                "The DOCX is too large when unpacked, contains too many files, or has an unsupported structure.",
            )
        if "word/document.xml" not in names or "[Content_Types].xml" not in names:
            raise DocumentError("文件不是支持的 Word DOCX 文档。", "This file is not a supported Word DOCX document.")
        if any(p.flag_bits & 1 for p in parts):
            raise DocumentError("请先解除 DOCX 文件的密码保护。", "Remove password protection from the DOCX file and try again.")
        roots = {}
        records = []
        texts = []
        for name in names:
            story = _STORY_PART.fullmatch(name)
            if not story and not _GRAPHIC_PART.fullmatch(name):
                continue
            root = etree.fromstring(archive.read(name), parser=etree.XMLParser(
                resolve_entities=False, load_dtd=False, no_network=True))
            if root.getroottree().docinfo.doctype:
                raise DocumentError("不支持含有 DTD 的 Word 文档。", "Word documents containing a DTD are not supported.")
            roots[name] = root
            word_groups = _word_text_groups(root) if story else ()
            for nodes in chain(word_groups, _graphic_text_groups(root)):
                text = "".join(node.text for node in nodes)
                if text.strip():
                    texts.append(text.strip())
                    records.append((nodes, text))
        for (nodes, source), result in zip(records, _translate(texts, callback), strict=True):
            # Preserve boundary spacing when a sentence has a hyperlink or field inside it.
            left = source[:len(source) - len(source.lstrip())]
            right = source[len(source.rstrip()):]
            nodes[0].text = left + result.strip() + right
            nodes[0].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            for node in nodes[1:]:
                node.text = ""
        target = BytesIO()
        with ZipFile(target, "w") as out:
            for part in parts:
                root = roots.get(part.filename)
                content = (archive.read(part) if root is None else
                           etree.tostring(root, encoding="UTF-8", xml_declaration=True))
                out.writestr(part, content)
        return target.getvalue()


def _old_word(data: bytes, callback: Translate) -> bytes:
    from docx import Document
    from legacy_doc import LegacyDocError, extract_text

    try:
        contents = extract_text(data).text
    except LegacyDocError as exc:
        raise DocumentError(
            "无法读取此 DOC。请用 Word 打开文件、移除密码并另存为 DOCX。",
            "Unable to read this DOC file. Open it in Word, remove any password and save it as DOCX.",
        ) from exc
    paragraphs = [p.strip() for p in contents.splitlines() if p.strip()]
    doc = Document()
    for translated in _translate(paragraphs, callback):
        doc.add_paragraph(translated)
    target = BytesIO()
    doc.save(target)
    return target.getvalue()


def _ocr(page, clip=None):
    from pdf_ocr import read_image_text

    try:
        return read_image_text(page, clip=clip).strip()
    except Exception as exc:
        raise DocumentError(
            f"PDF 第 {page.number + 1} 页文字识别失败：{exc}",
            f"Text recognition failed on PDF page {page.number + 1}.",
        ) from exc


def _image_blocks(page, native):
    """Read uncovered raster regions; compare OCR lines against overlapping native text."""
    seen = set()
    for info in page.get_image_info():
        box = pymupdf.Rect(info["bbox"])
        clip = (box * page.rotation_matrix) & page.rect
        key = tuple(round(x, 1) for x in clip)
        if clip.is_empty or key in seen:
            continue
        seen.add(key)
        matching = [b for b in native if (box & pymupdf.Rect(b[:4])).get_area() > 0]
        covered = sum((box & pymupdf.Rect(b[:4])).get_area() for b in matching)
        if covered >= box.get_area() * 0.55:
            continue
        recognized = _ocr(page, clip)
        if not recognized and clip.get_area() >= 0.65 * page.rect.get_area() and not matching:
            raise DocumentError(
                f"PDF 第 {page.number + 1} 页的大幅图像无法识别，请上传清晰扫描件。",
                f"The image on PDF page {page.number + 1} could not be read. Upload a clearer scan.",
            )
        # Image-backed PDFs may also contain an OCR layer. Avoid copying it twice.
        visible = "".join("".join(b[4].split()) for b in matching)
        lines = [t for t in recognized.splitlines() if t.strip() and "".join(t.split()) not in visible]
        if lines:
            yield (*box, "\n".join(lines))


def _reading_order(blocks, page_width):
    """Read common two-column prose column by column between full-width headings."""
    blocks = sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))
    middle = page_width / 2
    band = []
    for block in [*blocks, None]:
        if block is not None and (block[2] <= middle - 3 or block[0] >= middle + 3):
            band.append(block)
            continue
        left = [b for b in band if b[2] <= middle - 3]
        right = [b for b in band if b[0] >= middle + 3]
        if left and right:
            overlap = min(max(b[3] for b in side) for side in (left, right)) - max(left[0][1], right[0][1])
        else:
            overlap = 0
        if overlap >= 25 and any(b[4].strip().count("\n") >= 1 for b in band):
            yield from left
            yield from right
        else:
            yield from band
        band.clear()
        if block is not None:
            yield block


def _extract_dict_blocks(page, *, skip_vertical: bool = False):
    """Extract native text blocks with dominant font size, math/mono font ratios, and bbox."""
    raw = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    extracted = []
    for block in raw.get("blocks", ()):
        if block.get("type") != 0:
            continue
        lines_text = []
        sizes = []
        total_chars = 0
        math_chars = 0
        mono_chars = 0
        for line in block.get("lines", ()):
            direction = line.get("dir", (1.0, 0.0))
            if skip_vertical and abs(direction[0]) < 0.5:
                continue
            span_parts = []
            for span in line.get("spans", ()):
                txt = span.get("text", "")
                if txt:
                    span_parts.append(txt)
                    stripped = "".join(txt.split())
                    if stripped:
                        n = len(stripped)
                        total_chars += n
                        sizes.append((span.get("size", 10.0), n))
                        font_name = span.get("font", "") or ""
                        if _MATH_FONT.search(font_name):
                            math_chars += n
                        if _MONO_FONT.search(font_name):
                            mono_chars += n
            joined = "".join(span_parts)
            if joined.strip():
                lines_text.append(joined)
        if not lines_text:
            continue
        full_text = "\n".join(lines_text)
        dominant_size = max(sizes, key=lambda item: item[1])[0] if sizes else 10.0
        math_ratio = math_chars / total_chars if total_chars else 0.0
        mono_ratio = mono_chars / total_chars if total_chars else 0.0
        x0, y0, x1, y1 = block["bbox"]
        extracted.append((x0, y0, x1, y1, full_text, dominant_size, math_ratio, mono_ratio))
    return extracted


def _detect_table_rects(page) -> list[pymupdf.Rect]:
    """Safely detect table bounding boxes using PyMuPDF's built-in table finder."""
    try:
        finder = page.find_tables()
    except Exception:
        return []
    rects = []
    for table in getattr(finder, "tables", ()) or ():
        bbox = getattr(table, "bbox", None)
        if bbox is not None:
            rect = pymupdf.Rect(bbox)
            if not rect.is_empty and rect.width > 40 and rect.height > 20:
                rects.append(rect)
    return rects


def _inside_any_table(bbox: tuple[float, float, float, float], table_rects: list[pymupdf.Rect]) -> bool:
    if not table_rects:
        return False
    rect = pymupdf.Rect(bbox)
    area = rect.get_area()
    if area <= 0:
        return False
    return any((rect & tr).get_area() / area >= 0.6 for tr in table_rects)


def _extract_pages(data, *, academic_mode: bool = False) -> list[list[PdfBlock]]:
    if b"%PDF-" not in data[:1024]:
        raise DocumentError("文件内容不是有效的 PDF。", "This file is not a valid PDF.")
    with pymupdf.open(stream=data, filetype="pdf") as document:
        if document.needs_pass:
            raise DocumentError("请先解除 PDF 文件的密码保护。", "Remove password protection from the PDF and try again.")
        if document.page_count > MAX_PAGES:
            raise DocumentError(
                f"PDF 超过 {MAX_PAGES} 页，请拆分后上传。",
                f"The PDF exceeds {MAX_PAGES} pages. Split it into smaller files and try again.",
            )
        raw_pages: list[tuple[float, list[tuple], list[pymupdf.Rect]]] = []
        unreadable = []
        all_body_sizes: list[float] = []
        margin_counter: Counter[str] = Counter()

        for page in document:
            native = _extract_dict_blocks(page, skip_vertical=academic_mode)
            # Missing Unicode mappings can look selectable while extracting only tofu/PUA.
            broken_mapping = any(ch == "\ufffd" or unicodedata.category(ch) == "Co"
                                 for b in native for ch in b[4])
            page_height = page.cropbox.height or 792.0
            table_rects = _detect_table_rects(page) if (academic_mode and native and not broken_mapping) else []
            if native and not broken_mapping:
                if academic_mode:
                    combined = native
                else:
                    native_compat = [(b[0], b[1], b[2], b[3], b[4]) for b in native]
                    ocr_extras = [(ib[0], ib[1], ib[2], ib[3], ib[4], 10.5, 0.0, 0.0)
                                  for ib in _image_blocks(page, native_compat)]
                    combined = [*native, *ocr_extras]
                ordered = list(_reading_order(combined, page.cropbox.width))
                if academic_mode:
                    for b in ordered:
                        if len(b[4].strip()) >= 40:
                            all_body_sizes.append(b[5])
                        if b[1] < page_height * 0.08 or b[3] > page_height * 0.92:
                            norm = re.sub(r"\d+", "#", " ".join(b[4].split()).lower())
                            if norm and len(norm) <= 120:
                                margin_counter[norm] += 1
                raw_pages.append((page_height, ordered, table_rects))
            elif page.get_bboxlog():
                text = _ocr(page)
                lines = [(0.0, float(i * 15), page.cropbox.width, float((i + 1) * 15), line.strip(), 10.5, 0.0, 0.0)
                         for i, line in enumerate(text.splitlines()) if line.strip()]
                if not lines:
                    unreadable.append(str(page.number + 1))
                raw_pages.append((page_height, lines, []))
            else:
                raw_pages.append((page_height, [], []))

        if unreadable:
            raise DocumentError(
                f"PDF 第 {', '.join(unreadable)} 页无法识别文字，请上传清晰扫描件。",
                f"Text recognition failed. Upload a clearer scan of the affected PDF pages ({', '.join(unreadable)}).",
            )

        body_size = median(all_body_sizes) if all_body_sizes else 10.0
        repeated_margins = {k for k, count in margin_counter.items() if count >= 2}
        in_references = False
        seen_title = False
        seen_abstract = False
        pages: list[list[PdfBlock]] = []
        characters = 0

        for page_index, (page_height, ordered, table_rects) in enumerate(raw_pages):
            page_blocks: list[PdfBlock] = []
            for x0, y0, x1, y1, raw_text, font_size, math_ratio, mono_ratio in ordered:
                cleaned = clean_pdf_text(raw_text, dehyphenate=True)
                if not cleaned:
                    continue
                bbox = (x0, y0, x1, y1)
                if academic_mode:
                    is_margin = y0 < page_height * 0.08 or y1 > page_height * 0.92
                    if is_margin:
                        if _PAGE_NUMBER.fullmatch(cleaned):
                            continue
                        norm = re.sub(r"\d+", "#", cleaned.lower())
                        if norm in repeated_margins:
                            continue
                    # Detect References / Appendix section transitions.
                    if _REFERENCES_HEADING.fullmatch(cleaned):
                        in_references = True
                        page_blocks.append(PdfBlock(cleaned, role="heading", translate=True,
                                                    font_size=font_size, bbox=bbox))
                        continue
                    if in_references and _APPENDIX_HEADING.match(cleaned) and len(cleaned) <= 80:
                        in_references = False
                    if in_references:
                        page_blocks.append(PdfBlock(cleaned, role="reference", translate=False,
                                                    font_size=font_size, bbox=bbox))
                        continue
                    # Preserve table cell blocks so metrics and layouts are not mangled.
                    if _inside_any_table(bbox, table_rects) and not _CAPTION_PREFIX.match(cleaned):
                        page_blocks.append(PdfBlock(cleaned, role="table", translate=False,
                                                    font_size=font_size, bbox=bbox))
                        continue
                    # Page 1 title & author/affiliation detection.
                    if page_index == 0 and _ABSTRACT_HEADING.match(cleaned):
                        seen_abstract = True
                    if page_index == 0 and not seen_abstract and font_size >= body_size * 1.35 and len(cleaned) <= 220:
                        seen_title = True
                        page_blocks.append(PdfBlock(cleaned, role="title", translate=True,
                                                    font_size=font_size, bbox=bbox))
                        continue
                    if page_index == 0 and seen_title and not seen_abstract and len(cleaned) <= 300:
                        # Author names, affiliations, and emails between title and Abstract.
                        if _EMAIL_OR_AFFIL.search(cleaned) or len(cleaned) <= 160:
                            page_blocks.append(PdfBlock(cleaned, role="author", translate=False,
                                                        font_size=font_size, bbox=bbox))
                            continue
                    if _CAPTION_PREFIX.match(cleaned):
                        page_blocks.append(PdfBlock(cleaned, role="caption", translate=True,
                                                    font_size=font_size, bbox=bbox))
                        continue
                    if font_size >= body_size * 1.15 and len(cleaned) <= 140:
                        page_blocks.append(PdfBlock(cleaned, role="heading", translate=True,
                                                    font_size=font_size, bbox=bbox))
                        continue
                    if _is_code_block(cleaned, mono_font_ratio=mono_ratio):
                        page_blocks.append(PdfBlock(cleaned, role="code", translate=False,
                                                    font_size=font_size, bbox=bbox))
                        continue
                    if _is_equation_block(cleaned, math_font_ratio=math_ratio):
                        page_blocks.append(PdfBlock(cleaned, role="equation", translate=False,
                                                    font_size=font_size, bbox=bbox))
                        continue
                    page_blocks.append(PdfBlock(cleaned, role="body", translate=True,
                                                font_size=font_size, bbox=bbox))
                else:
                    page_blocks.append(PdfBlock(cleaned, role="body", translate=True,
                                                font_size=font_size, bbox=bbox))

            if academic_mode:
                page_blocks = _merge_academic_paragraphs(page_blocks)

            characters += sum(len(b.text) for b in page_blocks)
            if characters > MAX_CHARS:
                raise DocumentError(
                    "文档文字超过 50 万字符，请拆分后上传。",
                    "The document exceeds 500,000 characters. Split it into smaller files and try again.",
                )
            pages.append(page_blocks)

        if academic_mode:
            pages = _merge_cross_page_paragraphs(pages)
        return pages


def _wrapped_lines(text, measure, width):
    """Prefer Latin word boundaries, and wrap long tokens and CJK between characters."""
    for paragraph in text.splitlines():
        remaining = paragraph.strip()
        while remaining:
            advance = 0
            boundary = 0
            for index, char in enumerate(remaining):
                advance += measure(char)
                if advance > width:
                    cut = boundary or max(1, index)
                    break
                if char.isspace() or ord(char) >= 0x2E80:
                    boundary = index + 1
            else:
                cut = len(remaining)
            yield remaining[:cut].rstrip()
            remaining = remaining[cut:].lstrip()


def _pdf_side_by_side(data: bytes, pages: list[list[PdfBlock]], translated_iter) -> bytes:
    """Create a double-width PDF: exact original paper page on the left, translated text on the right."""
    font = pymupdf.Font("cjk")
    role_styles = {
        "title": (13.5, 19.5, (0.08, 0.16, 0.14)),
        "author": (8.5, 12.5, (0.36, 0.42, 0.39)),
        "heading": (11.5, 17.0, (0.08, 0.35, 0.27)),
        "caption": (9.2, 14.0, (0.15, 0.30, 0.25)),
        "body": (9.8, 15.0, (0.09, 0.12, 0.11)),
        "code": (8.5, 12.5, (0.22, 0.26, 0.24)),
        "reference": (8.5, 12.5, (0.35, 0.39, 0.37)),
        "equation": (9.0, 13.5, (0.20, 0.26, 0.24)),
    }

    @lru_cache(maxsize=16384)
    def measure(char: str, fontsize: float) -> float:
        return font.text_length(char, fontsize=fontsize)

    with pymupdf.open(stream=data, filetype="pdf") as src_doc, pymupdf.open() as output:
        for page_index, blocks in enumerate(pages):
            src_page = src_doc[page_index]
            w, h = src_page.rect.width, src_page.rect.height
            margin = max(28.0, min(42.0, w * 0.06))
            right_x = w + margin
            right_width = w - 2 * margin

            def new_spread(show_source: bool):
                spread = output.new_page(width=w * 2, height=h)
                if show_source:
                    spread.show_pdf_page(pymupdf.Rect(0, 0, w, h), src_doc, page_index)
                else:
                    note_writer = pymupdf.TextWriter(spread.rect)
                    note_writer.append((margin, margin + 12.0), f"第 {page_index + 1} 页译文续页", font=font, fontsize=9.5)
                    note_writer.write_text(spread, color=(0.45, 0.50, 0.47))
                spread.draw_line((w, 0), (w, h), color=(0.82, 0.86, 0.83), width=0.8)
                return spread

            out_page = new_spread(show_source=True)
            y = margin + 11.0

            def write_right(text: str, fontsize: float, line_height: float, color: tuple[float, float, float]):
                nonlocal out_page, y
                writer = pymupdf.TextWriter(out_page.rect)
                for line in _wrapped_lines(text, lambda ch: measure(ch, fontsize), right_width):
                    if y > h - margin:
                        if not writer.text_rect.is_empty:
                            writer.write_text(out_page, color=color)
                        out_page = new_spread(show_source=False)
                        writer = pymupdf.TextWriter(out_page.rect)
                        y = margin + fontsize
                    if line:
                        writer.append((right_x, y), line, font=font, fontsize=fontsize)
                    y += line_height
                if not writer.text_rect.is_empty:
                    writer.write_text(out_page, color=color)

            for block in blocks:
                # Tables are already rendered crisply on the left original page; skip raw cell dumps on the right.
                if block.role == "table":
                    continue
                fontsize, line_height, color = role_styles.get(block.role, role_styles["body"])
                if block.role == "heading":
                    y += 5.0
                text_to_render = next(translated_iter) if block.translate else block.text
                write_right(text_to_render, fontsize, line_height, color)
                y += 4.5
        return output.tobytes(garbage=3, deflate=True)


def _pdf(data: bytes, callback: Translate, *, academic_mode: bool = False,
         output_mode: str = "translated") -> bytes:
    if output_mode not in ("translated", "bilingual", "side_by_side"):
        raise DocumentError(
            "不支持的 PDF 输出格式，请选择 translated、bilingual 或 side_by_side。",
            "Choose translated, bilingual or side_by_side for PDF output.",
        )
    pages = _extract_pages(data, academic_mode=academic_mode)
    if not any(pages):
        raise DocumentError("文档中没有可翻译的文字。", "The document contains no text to translate.")
    to_translate = [block.text for page in pages for block in page if block.translate]
    translated_iter = iter(_translate(to_translate, callback)) if to_translate else iter(())

    if output_mode == "side_by_side":
        return _pdf_side_by_side(data, pages, translated_iter)

    # The font is bundled with MuPDF, embeds both Chinese and Latin glyphs, and works offline.
    font = pymupdf.Font("cjk")
    margin = 48
    paper = pymupdf.paper_rect("a4")
    max_width = paper.width - 2 * margin

    role_styles = {
        "title": (15.0, 22.0, (0.08, 0.16, 0.14)),
        "author": (9.2, 13.5, (0.36, 0.42, 0.39)),
        "heading": (12.5, 19.0, (0.08, 0.35, 0.27)),
        "caption": (9.8, 15.0, (0.15, 0.30, 0.25)),
        "body": (10.5, 16.5, (0.09, 0.12, 0.11)),
        "code": (9.0, 13.5, (0.22, 0.26, 0.24)),
        "table": (9.0, 13.5, (0.28, 0.33, 0.31)),
        "reference": (9.0, 13.5, (0.32, 0.36, 0.34)),
        "equation": (9.5, 14.5, (0.20, 0.26, 0.24)),
    }
    source_color = (0.40, 0.45, 0.42)

    @lru_cache(maxsize=16384)
    def measure(char: str, fontsize: float) -> float:
        return font.text_length(char, fontsize=fontsize)

    with pymupdf.open() as output:
        for blocks in pages:
            page = output.new_page(width=paper.width, height=paper.height)
            y = margin + 12.0

            def write_paragraph(text: str, fontsize: float, line_height: float, color: tuple[float, float, float]):
                nonlocal page, y
                writer = pymupdf.TextWriter(paper)
                for line in _wrapped_lines(text, lambda ch: measure(ch, fontsize), max_width):
                    if y > paper.height - margin:
                        if not writer.text_rect.is_empty:
                            writer.write_text(page, color=color)
                        page = output.new_page(width=paper.width, height=paper.height)
                        writer = pymupdf.TextWriter(paper)
                        y = margin + fontsize
                    if line:
                        writer.append((margin, y), line, font=font, fontsize=fontsize)
                    y += line_height
                if not writer.text_rect.is_empty:
                    writer.write_text(page, color=color)

            for block in blocks:
                fontsize, line_height, color = role_styles.get(block.role, role_styles["body"])
                if block.role == "heading":
                    y += 6.0
                if block.translate:
                    translated_text = next(translated_iter)
                    if output_mode == "bilingual":
                        src_size = max(8.5, fontsize - 1.5)
                        write_paragraph(block.text, src_size, src_size * 1.45, source_color)
                        y += 1.5
                    write_paragraph(translated_text, fontsize, line_height, color)
                else:
                    write_paragraph(block.text, fontsize, line_height, color)
                y += 7.0 if output_mode == "bilingual" else 5.0
        return output.tobytes(garbage=3, deflate=True)


def translate_document(data: bytes, extension: str, translate_blocks: Translate, *,
                       academic_mode: bool = False, output_mode: str = "translated") -> tuple[bytes, str]:
    """Translate all collected blocks once and return the complete output and its suffix."""
    if not data or len(data) > MAX_BYTES:
        raise DocumentError("请上传非空且不超过 20 MiB 的文档。", "Choose a nonempty document of up to 20 MiB.")
    if extension == ".pdf":
        try:
            return _pdf(data, translate_blocks, academic_mode=academic_mode, output_mode=output_mode), ".pdf"
        except (pymupdf.FileDataError, pymupdf.mupdf.FzErrorBase) as exc:
            raise DocumentError("PDF 损坏，无法读取。", "The PDF is damaged and could not be read.") from exc
    if extension == ".docx":
        try:
            return _docx(data, translate_blocks), ".docx"
        except (BadZipFile, etree.XMLSyntaxError, zlib.error, NotImplementedError, EOFError) as exc:
            raise DocumentError(
                "DOCX 包含损坏的文件，无法读取。",
                "The DOCX contains damaged files and could not be read.",
            ) from exc
    if extension == ".doc":
        return _old_word(data, translate_blocks), ".docx"
    raise DocumentError("请选择 PDF、DOCX 或 Word 97–2003 DOC 文件。", "Choose a PDF, DOCX or Word 97–2003 DOC file.")
