"""Academic terminology glossary and span protection for Chinese-English MT."""

from __future__ import annotations

import re
from dataclasses import dataclass


# Curated English -> Chinese academic & AI/ML terminology glossary.
BUILTIN_GLOSSARY_EN_ZH: dict[str, str] = {
    # Architecture & Attention
    "self-attention": "自注意力",
    "multi-head attention": "多头注意力",
    "cross-attention": "交叉注意力",
    "scaled dot-product attention": "缩放点积注意力",
    "positional encoding": "位置编码",
    "rotary position embedding": "旋转位置编码",
    "encoder-decoder": "编码器-解码器",
    "feed-forward network": "前馈网络",
    "residual connection": "残差连接",
    "skip connection": "跳跃连接",
    "layer normalization": "层归一化",
    "batch normalization": "批归一化",
    "hidden state": "隐藏状态",
    "attention mechanism": "注意力机制",
    "attention weight": "注意力权重",
    "attention weights": "注意力权重",
    "context window": "上下文窗口",
    "receptive field": "感受野",
    "feature map": "特征图",
    "latent space": "隐空间",
    "latent representation": "隐表示",
    # Training & Optimization
    "pre-training": "预训练",
    "pretraining": "预训练",
    "fine-tuning": "微调",
    "finetuning": "微调",
    "instruction tuning": "指令微调",
    "backpropagation": "反向传播",
    "gradient descent": "梯度下降",
    "stochastic gradient descent": "随机梯度下降",
    "gradient clipping": "梯度裁剪",
    "gradient accumulation": "梯度累积",
    "learning rate": "学习率",
    "weight decay": "权重衰减",
    "label smoothing": "标签平滑",
    "cross-entropy": "交叉熵",
    "loss function": "损失函数",
    "objective function": "目标函数",
    "hyperparameter": "超参数",
    "hyperparameters": "超参数",
    "overfitting": "过拟合",
    "underfitting": "欠拟合",
    "regularization": "正则化",
    "generalization": "泛化能力",
    "convergence": "收敛",
    "teacher forcing": "教师强制",
    "curriculum learning": "课程学习",
    "knowledge distillation": "知识蒸馏",
    "data augmentation": "数据增强",
    "domain adaptation": "领域自适应",
    "transfer learning": "迁移学习",
    "contrastive learning": "对比学习",
    "reinforcement learning": "强化学习",
    "supervised learning": "监督学习",
    "unsupervised learning": "无监督学习",
    "self-supervised learning": "自监督学习",
    "few-shot learning": "少样本学习",
    "zero-shot": "零样本",
    "few-shot": "少样本",
    "in-context learning": "上下文学习",
    # Decoding & NLP
    "beam search": "束搜索",
    "greedy decoding": "贪心解码",
    "length penalty": "长度惩罚",
    "autoregressive": "自回归",
    "non-autoregressive": "非自回归",
    "tokenization": "分词",
    "subword": "子词",
    "word embedding": "词嵌入",
    "embeddings": "嵌入",
    "embedding": "嵌入",
    "vocabulary": "词表",
    "out-of-vocabulary": "未登录词",
    "perplexity": "困惑度",
    "hallucination": "幻觉",
    "chain-of-thought": "思维链",
    "prompt engineering": "提示工程",
    "retrieval-augmented generation": "检索增强生成",
    "machine translation": "机器翻译",
    "neural machine translation": "神经机器翻译",
    "natural language processing": "自然语言处理",
    "large language model": "大语言模型",
    "large language models": "大语言模型",
    "vision-language model": "视觉语言模型",
    "multimodal": "多模态",
    "named entity recognition": "命名实体识别",
    "question answering": "问答",
    "information retrieval": "信息检索",
    "sentiment analysis": "情感分析",
    "machine reading comprehension": "机器阅读理解",
    # Vision & Models
    "neural network": "神经网络",
    "convolutional neural network": "卷积神经网络",
    "recurrent neural network": "循环神经网络",
    "graph neural network": "图神经网络",
    "diffusion model": "扩散模型",
    "generative adversarial network": "生成对抗网络",
    "computer vision": "计算机视觉",
    "object detection": "目标检测",
    "semantic segmentation": "语义分割",
    "speech recognition": "语音识别",
    # Systems & Efficiency
    "quantization": "量化",
    "pruning": "剪枝",
    "inference": "推理",
    "throughput": "吞吐量",
    "latency": "延迟",
    "memory footprint": "显存占用",
    # Evaluation & Paper Writing
    "ablation study": "消融实验",
    "ablation studies": "消融实验",
    "state-of-the-art": "最先进的",
    "benchmark": "基准测试",
    "benchmarks": "基准测试",
    "baseline": "基线模型",
    "baselines": "基线模型",
    "downstream task": "下游任务",
    "downstream tasks": "下游任务",
    "out-of-distribution": "分布外",
    "ground truth": "真实标签",
    "evaluation metric": "评估指标",
    "evaluation metrics": "评估指标",
    "confusion matrix": "混淆矩阵",
    "dataset": "数据集",
    "datasets": "数据集",
    "corpus": "语料库",
    "corpora": "语料库",
    "parallel corpus": "平行语料库",
    "annotation": "标注",
    "experimental setup": "实验设置",
    "related work": "相关工作",
    "supplementary material": "补充材料",
}

# Proper names / acronyms that should stay intact in English during en-zh translation.
KEEP_EN_TERMS: tuple[str, ...] = (
    "Transformer", "OPUS-MT", "SentencePiece", "PyTorch", "TensorFlow",
    "BERT", "RoBERTa", "GPT", "LLaMA", "Qwen", "ViT", "ResNet", "CLIP", "LoRA",
    "BLEU", "chrF2", "ROUGE", "METEOR", "AdamW", "LayerNorm", "BatchNorm",
    "ReLU", "GELU", "Softmax", "CUDA", "IWSLT", "OpenSubtitles2016",
    "ImageNet", "SQuAD", "GLUE", "MMLU", "arXiv", "LaTeX", "GitHub",
)

# Reverse Chinese -> English glossary (deduplicated, preferring canonical singular forms).
BUILTIN_GLOSSARY_ZH_EN: dict[str, str] = {}
for _en, _zh in BUILTIN_GLOSSARY_EN_ZH.items():
    BUILTIN_GLOSSARY_ZH_EN.setdefault(_zh, _en)

# Academic spans that should be protected from translation corruption.
_PROTECTED_SPAN = re.compile(
    r"""
    \$\$[^$\n]+\$\$                                           # display math
    | \$(?!\s)[^$\n]+?(?<!\s)\$                               # inline LaTeX math
    | https?://[^\s<>)\]]+                                    # URLs
    | \bdoi:\s*10\.\d{4,9}/[^\s,;)\]]+                        # DOIs
    | \barXiv:\d{4}\.\d{4,5}(?:v\d+)?                         # arXiv IDs
    | \[(?:\d+(?:\s*[-–—]\s*\d+)?(?:\s*,\s*\d+(?:\s*[-–—]\s*\d+)?)*)\]  # numeric citations [1, 2-4]
    | \((?:[A-Z][A-Za-z'-]+(?:\s+(?:et\s+al\.|(?:and|&)\s+[A-Z][A-Za-z'-]+))?,?\s*\d{4}[a-z]?(?:\s*;\s*[A-Z][A-Za-z'-]+(?:\s+(?:et\s+al\.|(?:and|&)\s+[A-Z][A-Za-z'-]+))?,?\s*\d{4}[a-z]?)*)\)  # (Vaswani et al., 2017)
    | \b(?:Fig\.|Figure|Table|Tab\.|Eq\.|Eqs\.|Equation|Sec\.|Section|Alg\.|Algorithm|Appendix)\s*\(?\d+(?:\.\d+)*(?:[a-z])?\)?  # Fig. 1, Eq. (3)
    """,
    re.VERBOSE,
)

# Numeric-bracket sentinel unlikely to collide with real citations (9001..9999).
_SENTINEL_BASE = 9001
_SENTINEL_RE = re.compile(r"\[(\d{4})\]")


def parse_custom_glossary(text: str | None) -> dict[str, str]:
    """Parse user-supplied glossary lines (`src = tgt`, `src -> tgt`, `src\\ttgt`, or `src: tgt`)."""
    if not text or not text.strip():
        return {}
    glossary: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        for sep in ("\t", "->", "=>", "=", "：", ":"):
            if sep in line:
                left, right = line.split(sep, 1)
                left, right = left.strip(), right.strip()
                if left and right:
                    glossary[left] = right
                break
    return glossary


def build_glossary(direction: str, *, use_builtin: bool = True,
                   custom_glossary: dict[str, str] | str | None = None) -> dict[str, str]:
    """Combine built-in academic glossary with optional user overrides."""
    merged: dict[str, str] = {}
    if use_builtin:
        if direction == "en-zh":
            merged.update(BUILTIN_GLOSSARY_EN_ZH)
        elif direction == "zh-en":
            merged.update(BUILTIN_GLOSSARY_ZH_EN)
    if isinstance(custom_glossary, str):
        merged.update(parse_custom_glossary(custom_glossary))
    elif custom_glossary:
        merged.update({k.strip(): v.strip() for k, v in custom_glossary.items() if k.strip() and v.strip()})
    return merged


def _term_pattern(terms: list[str], direction: str) -> re.Pattern[str] | None:
    if not terms:
        return None
    ordered = sorted(set(terms), key=len, reverse=True)
    if direction == "en-zh":
        parts = [rf"(?<![A-Za-z0-9]){re.escape(t)}(?![A-Za-z0-9])" for t in ordered]
        return re.compile("|".join(parts), re.IGNORECASE)
    parts = [re.escape(t) for t in ordered]
    return re.compile("|".join(parts))


def find_glossary_matches(text: str, direction: str, glossary: dict[str, str]) -> list[dict[str, str]]:
    """Return unique glossary entries that appear in `text`, in order of appearance."""
    if not text or not glossary:
        return []
    pattern = _term_pattern(list(glossary.keys()), direction)
    if pattern is None:
        return []
    lookup = {k.lower(): (k, v) for k, v in glossary.items()} if direction == "en-zh" else {k: (k, v) for k, v in glossary.items()}
    seen: set[str] = set()
    matches: list[dict[str, str]] = []
    for m in pattern.finditer(text):
        key = m.group(0).lower() if direction == "en-zh" else m.group(0)
        if key in seen or key not in lookup:
            continue
        seen.add(key)
        canonical_src, tgt = lookup[key]
        matches.append({"source": canonical_src, "target": tgt})
    return matches


@dataclass
class ProtectedText:
    text: str
    placeholders: dict[str, str]  # sentinel token -> replacement string
    custom_enforcements: list[tuple[str, str]]  # (source_term, target_term)


def protect_academic_spans(text: str, direction: str, *,
                           protect_spans: bool = True,
                           custom_glossary: dict[str, str] | None = None) -> ProtectedText:
    """Replace citations, inline math, URLs, and optional custom glossary terms with numeric sentinels."""
    placeholders: dict[str, str] = {}
    counter = _SENTINEL_BASE

    def next_token(value: str) -> str:
        nonlocal counter
        token = f"[{counter}]"
        counter += 1
        placeholders[token] = value
        return token

    working = text
    if protect_spans:
        def _replace_span(match: re.Match[str]) -> str:
            span = match.group(0)
            # Avoid colliding with our own sentinel range.
            if _SENTINEL_RE.fullmatch(span) and int(span[1:-1]) >= _SENTINEL_BASE:
                return span
            return next_token(span)

        working = _PROTECTED_SPAN.sub(_replace_span, working)

    # Record custom glossary pairs for post-translation enforcement (and keep-as-is acronyms in en-zh).
    enforcements: list[tuple[str, str]] = []
    if custom_glossary:
        pattern = _term_pattern(list(custom_glossary.keys()), direction)
        if pattern is not None:
            lookup = (
                {k.lower(): (k, v) for k, v in custom_glossary.items()}
                if direction == "en-zh"
                else {k: (k, v) for k, v in custom_glossary.items()}
            )
            seen_terms: set[str] = set()
            for m in pattern.finditer(working):
                key = m.group(0).lower() if direction == "en-zh" else m.group(0)
                if key in lookup and key not in seen_terms:
                    seen_terms.add(key)
                    enforcements.append(lookup[key])

    return ProtectedText(text=working, placeholders=placeholders, custom_enforcements=enforcements)


def restore_academic_spans(translated: str, protected: ProtectedText, direction: str) -> str:
    """Restore protected spans safely; never leave raw sentinel tokens behind."""
    result = translated
    missing_citations: list[str] = []
    for token, original in protected.placeholders.items():
        if token in result:
            result = result.replace(token, original)
        else:
            # Handle spaces inserted by tokenizers inside brackets, e.g. "[ 9001 ]" or "【9001】".
            num = token[1:-1]
            spaced = re.compile(rf"[\[\【]\s*{re.escape(num)}\s*[\]\】]")
            if spaced.search(result):
                result = spaced.sub(lambda _m, orig=original: orig, result, count=1)
            elif original.startswith(("[", "(")) or original.startswith("http"):
                missing_citations.append(original)

    # Apply custom glossary post-enforcement when the model copied the source term verbatim.
    for src_term, tgt_term in protected.custom_enforcements:
        if direction == "en-zh":
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(src_term)}(?![A-Za-z0-9])", re.IGNORECASE)
            if pat.search(result):
                result = pat.sub(tgt_term, result)
        else:
            if src_term in result:
                result = result.replace(src_term, tgt_term)

    # If a small model dropped a citation or URL completely, append it cleanly before final punctuation.
    if missing_citations:
        suffix = " " + " ".join(missing_citations)
        m = re.search(r"([。！？.!?]+)\s*$", result)
        if m:
            result = result[:m.start()] + suffix + m.group(1)
        else:
            result = result + suffix

    return result
