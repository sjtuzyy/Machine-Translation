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

from document_translation import MAX_BYTES, translate_document
from opus_engine import BidirectionalOpusTranslator
from project_paths import PROJECT_ROOT, default_checkpoint
from terminology import build_glossary, parse_custom_glossary
from tokenizer import DIRECTIONS
from translate import Translator
from web_translation import translate_blocks


TEXT_LIMIT = 20_000
ENGINES = ("transformer", "opus-mt")
OUTPUT_MODES = ("translated", "bilingual", "side_by_side")
MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def checked_direction(value):
    if value not in DIRECTIONS:
        abort(400, description="请选择中译英或英译中。")
    return value


def checked_engine(value):
    if value is None:
        return "transformer"
    if value not in ENGINES:
        abort(400, description="不支持的模型引擎，请选择 transformer 或 opus-mt。")
    return value


def checked_bool_form(value, name, default=False):
    if value is None:
        return default
    if value not in ("true", "false"):
        abort(400, description=f"{name} 需要为 true 或 false。")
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
            except Exception as exc:
                if engine == "opus-mt":
                    logging.exception("OPUS-MT translation failed")
                    abort(503, description=f"预训练 OPUS-MT 模型加载或推理失败（首次使用需联网下载权重，或切换回自训 Transformer）：{exc}")
                raise

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/models")
    def list_models():
        return jsonify(models=[
            {"id": "transformer", "name": "自训 Transformer（混合语料）", "recommended_for": "日常/演讲与课程对比"},
            {"id": "opus-mt", "name": "预训练 OPUS-MT（推荐论文）", "recommended_for": "学术论文与长难句"},
        ])

    @app.post("/api/translate")
    def text_translation():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            abort(400, description="请以 JSON 提交翻译文本和方向。")
        direction = checked_direction(payload.get("direction"))
        engine = checked_engine(payload.get("engine"))
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            abort(400, description="请输入要翻译的文本。")
        if len(text) > TEXT_LIMIT:
            abort(413, description="单次文本翻译最多支持 20,000 个字符。")
        correct_spelling = payload.get("correct_spelling", False)
        if not isinstance(correct_spelling, bool):
            abort(400, description="correct_spelling 需要为 true 或 false。")
        academic_mode = payload.get("academic_mode", False)
        if not isinstance(academic_mode, bool):
            abort(400, description="academic_mode 需要为 true 或 false。")
        use_builtin_glossary = payload.get("use_builtin_glossary", True)
        if not isinstance(use_builtin_glossary, bool):
            abort(400, description="use_builtin_glossary 需要为 true 或 false。")
        custom_glossary = payload.get("custom_glossary", "")
        if not isinstance(custom_glossary, str) or len(custom_glossary) > 10_000:
            abort(400, description="custom_glossary 需要为不超过 10,000 字符的文本。")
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
            abort(400, description="output_mode 需要为 translated、bilingual 或 side_by_side。")
        custom_glossary = request.form.get("custom_glossary", "")
        if len(custom_glossary) > 10_000:
            abort(400, description="自定义术语表过长，请控制在 10,000 字符以内。")
        changes = {} if correct_spelling else None
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            abort(400, description="请选择要翻译的 PDF 或 Word 文档。")
        filename = PureWindowsPath(upload.filename)
        extension = filename.suffix.lower()
        if extension not in (".pdf", ".docx", ".doc"):
            abort(415, description="支持的文档格式为 PDF、DOCX 和 DOC。")
        output_mime = MIME_TYPES[".pdf" if extension == ".pdf" else ".docx"]
        response_type = request.accept_mimetypes.best_match([output_mime, "multipart/form-data"])
        wants_multipart = response_type == "multipart/form-data"
        warnings = {} if direction == "en-zh" and wants_multipart else None
        matched_terms = [] if wants_multipart else None
        data = upload.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            abort(413, description="文件超过 20 MiB，请拆分后上传。")
        if not data:
            abort(400, description="上传的文件为空。")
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
        except ValueError as exc:
            abort(422, description=str(exc))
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
            message = error.description
            if error.code == 413 and message == RequestEntityTooLarge.description:
                message = "上传内容过大，文档上限为 20 MiB。"
            return jsonify(error=message), error.code
        return error

    @app.errorhandler(500)
    def server_error(_error):
        return jsonify(error="翻译未能完成，请查看服务终端中的错误信息。"), 500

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
