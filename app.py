"""Local web interface for the trained Chinese-English translation model."""

import argparse
import json
import logging
from io import BytesIO
from pathlib import Path, PureWindowsPath
from secrets import token_hex
from threading import Lock

import torch
from flask import Flask, abort, jsonify, request, send_file
from waitress import serve
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from document_translation import MAX_BYTES, DocumentError, translate_document
from opus_engine import BidirectionalOpusTranslator
from project_paths import PROJECT_ROOT, default_checkpoint
from terminology import build_glossary, parse_custom_glossary
from tokenizer import DIRECTIONS
from translate import Translator
from web_translation import SourceTokenBudgetError, translate_blocks


TEXT_LIMIT = 20_000
ENGINES = ("transformer", "opus-mt")
OUTPUT_MODES = ("translated", "bilingual", "side_by_side")
MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def interface_language():
    return request.accept_languages.best_match(("zh", "en"), default="zh")


def api_error(code, chinese, english):
    language = interface_language()
    response = jsonify(error=english if language == "en" else chinese, error_zh=chinese, error_en=english)
    response.status_code = code
    response.headers["Content-Language"] = language
    response.vary.add("Accept-Language")
    return response


def checked_direction(value):
    if value not in DIRECTIONS:
        abort(api_error(400, "请选择中译英或英译中。", "Choose Chinese to English or English to Chinese."))
    return value


def checked_engine(value):
    if value is None:
        return "transformer"
    if value not in ENGINES:
        abort(api_error(400, "不支持的模型引擎，请选择 transformer 或 opus-mt。",
                        "Choose either transformer or opus-mt as the translation engine."))
    return value


def checked_bool_form(value, name, default=False):
    if value is None:
        return default
    if value not in ("true", "false"):
        abort(api_error(400, f"{name} 需要为 true 或 false。", f"{name} must be true or false."))
    return value == "true"


def document_with_warnings(app, document, suffix, download_name, warnings, vocabulary_available,
                           matched_terms=None):
    """Send the binary file and its diagnostics together without changing the document."""
    boundary = token_hex(24)
    metadata = {
        "download_name": download_name,
        "word_warnings": list(warnings.values()) if warnings else [],
        "training_vocabulary_available": vocabulary_available,
        "matched_terms": matched_terms or [],
    }
    parts = [
        (f'--{boundary}\r\nContent-Disposition: form-data; name="document"; filename="translation{suffix}"\r\n'
         f'Content-Type: {MIME_TYPES[suffix]}\r\n\r\n').encode("ascii"),
        document,
        (f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="metadata"\r\n'
         'Content-Type: application/json; charset=utf-8\r\n\r\n').encode("ascii"),
        json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
        f'\r\n--{boundary}--\r\n'.encode("ascii"),
    ]
    return app.response_class(parts, content_type=f"multipart/form-data; boundary={boundary}")


def create_app(checkpoint=None, device="auto", opus_offline=False):
    app = Flask(__name__, static_folder=str(PROJECT_ROOT / "web"), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 64 * 1024  # multipart headers
    translator = Translator(default_checkpoint() if checkpoint is None else Path(checkpoint), device)
    opus_translator = BidirectionalOpusTranslator(device=device, offline=opus_offline)
    model_lock = Lock()
    document_lock = Lock()  # PyMuPDF documents must not be processed concurrently in threads.

    def select_engine(engine: str):
        return opus_translator if engine == "opus-mt" else translator

    def generate(blocks, direction, *, engine="transformer", document=False,
                 spelling_changes=None, spelling_suggestions=None, word_warnings=None,
                 protect_academic=False, use_builtin_glossary=True, custom_glossary_text="",
                 matched_terms=None):
        active_translator = select_engine(engine)
        custom_dict = parse_custom_glossary(custom_glossary_text)
        full_glossary = build_glossary(
            direction, use_builtin=use_builtin_glossary, custom_glossary=custom_dict,
        )
        with model_lock:
            try:
                return translate_blocks(
                    active_translator, blocks, direction, preserve_target=document,
                    spelling_changes=spelling_changes, spelling_suggestions=spelling_suggestions,
                    word_warnings=word_warnings, protect_academic=protect_academic,
                    glossary=full_glossary, custom_glossary=custom_dict or None,
                    matched_terms=matched_terms,
                )
            except SourceTokenBudgetError as exc:
                abort(api_error(422, "模型的输入长度上限过小，无法编码原文中的字符。", str(exc)))
            except Exception as exc:
                if engine == "opus-mt":
                    logging.exception("OPUS-MT translation failed")
                    abort(api_error(
                        503, f"预训练 OPUS-MT 模型加载或推理失败（首次使用需联网下载权重，或切换回自训 Transformer）：{exc}",
                        "OPUS-MT could not load the model or translate the text. Connect to download the model "
                        "on first use, or switch to the project-trained Transformer.",
                    ))
                raise

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/models")
    def list_models():
        language = interface_language()
        if language == "en":
            models = [
                {"id": "transformer", "name": "Project-trained Transformer (mixed corpus)",
                 "recommended_for": "Everyday language, talks and course comparisons"},
                {"id": "opus-mt", "name": "Pretrained OPUS-MT (recommended for papers)",
                 "recommended_for": "Academic papers and complex sentences"},
            ]
        else:
            models = [
                {"id": "transformer", "name": "自训 Transformer（混合语料）", "recommended_for": "日常/演讲与课程对比"},
                {"id": "opus-mt", "name": "预训练 OPUS-MT（推荐论文）", "recommended_for": "学术论文与长难句"},
            ]
        response = jsonify(models=models)
        response.headers["Content-Language"] = language
        response.vary.add("Accept-Language")
        return response

    @app.post("/api/translate")
    def text_translation():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return api_error(400, "请以 JSON 提交翻译文本和方向。", "Send the text and translation direction as JSON.")
        direction = checked_direction(payload.get("direction"))
        engine = checked_engine(payload.get("engine"))
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return api_error(400, "请输入要翻译的文本。", "Enter the text to translate.")
        if len(text) > TEXT_LIMIT:
            return api_error(413, "单次文本翻译最多支持 20,000 个字符。", "Enter up to 20,000 characters per request.")
        correct_spelling = payload.get("correct_spelling", False)
        if not isinstance(correct_spelling, bool):
            return api_error(400, "correct_spelling 需要为 true 或 false。", "correct_spelling must be true or false.")
        academic_mode = payload.get("academic_mode", False)
        if not isinstance(academic_mode, bool):
            return api_error(400, "academic_mode 需要为 true 或 false。", "academic_mode must be true or false.")
        use_builtin_glossary = payload.get("use_builtin_glossary", True)
        if not isinstance(use_builtin_glossary, bool):
            return api_error(400, "use_builtin_glossary 需要为 true 或 false。",
                             "use_builtin_glossary must be true or false.")
        custom_glossary = payload.get("custom_glossary", "")
        if not isinstance(custom_glossary, str) or len(custom_glossary) > 10_000:
            return api_error(400, "custom_glossary 需要为不超过 10,000 字符的文本。",
                             "Enter up to 10,000 characters of text for custom_glossary.")
        changes = {} if correct_spelling else None
        suggestions = []
        warnings = {}
        matched_terms = []
        translation = generate(
            [text], direction, engine=engine,
            spelling_changes=changes, spelling_suggestions=suggestions, word_warnings=warnings,
            protect_academic=academic_mode, use_builtin_glossary=use_builtin_glossary,
            custom_glossary_text=custom_glossary, matched_terms=matched_terms,
        )[0]
        active = select_engine(engine)
        available = active.english_training_vocabulary() is not None if direction == "en-zh" else None
        return jsonify(
            translation=translation, engine=engine, corrections=changes or {},
            spelling_suggestions=suggestions, word_warnings=list(warnings.values()),
            training_vocabulary_available=available, matched_terms=matched_terms,
        )

    @app.post("/api/document")
    def document_translation():
        direction = checked_direction(request.form.get("direction"))
        engine = checked_engine(request.form.get("engine"))
        correct_spelling = checked_bool_form(request.form.get("correct_spelling"), "correct_spelling", False)
        academic_mode = checked_bool_form(request.form.get("academic_mode"), "academic_mode", False)
        use_builtin_glossary = checked_bool_form(request.form.get("use_builtin_glossary"), "use_builtin_glossary", True)
        output_mode = request.form.get("output_mode", "translated")
        if output_mode not in OUTPUT_MODES:
            return api_error(400, "output_mode 需要为 translated、bilingual 或 side_by_side。",
                             "Choose translated, bilingual or side_by_side as the output mode.")
        custom_glossary = request.form.get("custom_glossary", "")
        if len(custom_glossary) > 10_000:
            return api_error(400, "自定义术语表过长，请控制在 10,000 字符以内。", "Limit the custom glossary to 10,000 characters.")
        changes = {} if correct_spelling else None
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return api_error(400, "请选择要翻译的 PDF 或 Word 文档。", "Choose a PDF or Word document to translate.")
        filename = PureWindowsPath(upload.filename)
        extension = filename.suffix.lower()
        if extension not in (".pdf", ".docx", ".doc"):
            return api_error(415, "支持的文档格式为 PDF、DOCX 和 DOC。", "Choose a PDF, DOCX or DOC document.")
        output_mime = MIME_TYPES[".pdf" if extension == ".pdf" else ".docx"]
        response_type = request.accept_mimetypes.best_match([output_mime, "multipart/form-data"])
        wants_multipart = response_type == "multipart/form-data"
        warnings = {} if direction == "en-zh" and wants_multipart else None
        matched_terms = [] if wants_multipart else None
        data = upload.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            return api_error(413, "文件超过 20 MiB，请拆分后上传。", "The file exceeds 20 MiB. Split it and try again.")
        if not data:
            return api_error(400, "上传的文件为空。", "The uploaded file is empty.")
        try:
            with document_lock:
                result, suffix = translate_document(
                    data, extension,
                    lambda blocks: generate(
                        blocks, direction, engine=engine, document=True,
                        spelling_changes=changes, word_warnings=warnings,
                        protect_academic=academic_mode, use_builtin_glossary=use_builtin_glossary,
                        custom_glossary_text=custom_glossary, matched_terms=matched_terms,
                    ),
                    academic_mode=academic_mode,
                    output_mode=output_mode,
                )
        except DocumentError as exc:
            return api_error(422, str(exc), exc.english)
        except ValueError:
            app.logger.exception("Document processing failed")
            return api_error(422, "文档处理失败，请检查文档后重试。",
                             "Unable to process this document. Check the file and try again.")
        stem = "".join(c for c in filename.stem if c.isprintable())[:120] or "translation"
        mode_tag = ""
        if extension == ".pdf":
            if output_mode == "bilingual":
                mode_tag = "_bilingual"
            elif output_mode == "side_by_side":
                mode_tag = "_sidebyside"
        download_name = f"{stem}_{direction.split('-')[1]}{mode_tag}{suffix}"
        if not wants_multipart:
            response = send_file(BytesIO(result), mimetype=MIME_TYPES[suffix], as_attachment=True,
                                 download_name=download_name, max_age=0)
        else:
            active = select_engine(engine)
            vocab_avail = active.english_training_vocabulary() is not None if direction == "en-zh" else None
            response = document_with_warnings(app, result, suffix, download_name, warnings,
                                              vocab_avail, matched_terms=matched_terms)
        response.headers["X-Spelling-Corrections"] = str(len(changes or {}))
        return response

    @app.after_request
    def response_headers(response):
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        if request.path.startswith("/api/"):
            if isinstance(error, RequestEntityTooLarge):
                return api_error(413, "上传内容过大，文档上限为 20 MiB。", "The upload exceeds the 20 MiB limit.")
            chinese = {404: "找不到请求的接口。", 405: "此接口不支持该请求方法。"}.get(error.code, "请求无效，请重试。")
            return api_error(error.code, chinese, error.description)
        return error

    @app.errorhandler(500)
    def server_error(_error):
        return api_error(500, "翻译未能完成，请查看服务终端中的错误信息。",
                         "Translation failed. Check the server terminal for details.")

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5489)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--checkpoint", type=Path, help="Model weights (default: latest mixed model)")
    parser.add_argument("--opus-offline", action="store_true",
                        help="Load OPUS-MT only from local Hugging Face cache")
    args = parser.parse_args()
    torch.set_num_threads(4)
    logging.basicConfig(level=logging.INFO)
    application = create_app(args.checkpoint, args.device, opus_offline=args.opus_offline)
    print(f"Translation workspace: http://127.0.0.1:{args.port}/", flush=True)
    serve(application, host="127.0.0.1", port=args.port, threads=4)
