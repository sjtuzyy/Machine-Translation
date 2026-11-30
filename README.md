<a id="english"></a>

# Bidirectional Chinese–English Machine Translation

[中文](#中英双向机器翻译) · English

![Translation Studio 英文界面，展示文本翻译和文档翻译功能](docs/images/translation-studio.png)

This project trains a bidirectional Transformer on **IWSLT 2017 TED talks and OpenSubtitles2016 film subtitles**. The web app and command line use the same model by default. Both this Transformer and the pretrained OPUS-MT models are evaluated on the same mixed test set. [Course background, Chapter 12](https://web.stanford.edu/~jurafsky/slp3/12.pdf)

## Install and run

Activate your Python environment and open a terminal in the project directory. The project has been tested with Python 3.12. OPUS-MT evaluation requires PyTorch 2.6 or later. If a compatible version is already installed, start with the second command. For GPU support, choose a PyTorch build compatible with your driver. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```shell
python -m pip install "torch>=2.6"
python -m pip install -r requirements.txt
python app.py
```

Open the [local translation workspace](http://127.0.0.1:5489). At startup, the app selects the newest completed training run directly under `runs/` by its directory timestamp. Until the first such run completes, it uses the [bundled checkpoint](runs/mixed-zh-en/best.pt). The engine selected in the workspace applies to both text and documents. Restart the app after training to load the new model. To run on the CPU, add `--device cpu`.

Use **中文 / English** in the page header to choose the interface language. The browser remembers your selection. Text and document translation each have their own control for choosing the translation direction. [Chinese interface](http://127.0.0.1:5489/?lang=zh) · [English interface](http://127.0.0.1:5489/?lang=en)

- **Translation engines.** Choose the project’s mixed-corpus Transformer or pretrained OPUS-MT for papers and long sentences. OPUS-MT loads the model for each direction on first use. After the weights are cached, start the app with `python app.py --opus-offline` to load them locally.
- **Terminology and academic text.** The workspace includes a glossary of academic and AI terms. Enter custom terms in the chosen translation direction, one `source = translation` pair per line. For English to Chinese, one example is `self-attention = 自注意力`. Academic protection handles inline formulas such as `$...$`, citations such as `[1]` and `(Vaswani et al., 2017)`, figure and equation references such as `Fig. 1` and `Eq. (3)`, and links.
- **Text translation** works in both directions and accepts up to 20,000 characters per request. When translating into Chinese, the app flags possible misspellings and English words absent from the model’s training vocabulary. If a word has several suggested corrections, select one to translate the text again.
- **Document translation** accepts PDF, DOCX and DOC files up to 20 MiB and 500,000 characters each. PDFs can contain up to 200 pages. Academic PDF mode repairs words split by line breaks and normalizes ligatures, joins sentence fragments across columns and pages, and filters repeated headers, footers and page numbers. It uses font metadata to identify first-page authors and affiliations, separates tables, equations and code, retains the references section, and skips OCR on illustrations when a page already has native text. Scanned pages can use local OCR. Choose a side-by-side PDF to keep the original page, figures and equations on the left and the translation on the right. Other export options show the two languages paragraph by paragraph or the translation alone. For DOCX files, it translates paragraphs, tables, headers and footers while preserving the document structure. Legacy DOC files are exported as DOCX.

The command line can translate a single sentence or a UTF-8 text file with one sentence per line. The second example includes a misspelling to demonstrate English spelling correction.

```shell
python translate.py --direction zh-en --text "棉花糖必须放在最上面。" --beam-size 3
python translate.py --direction en-zh --text "See you tomorow." --correct-spelling --beam-size 3
python translate.py --direction zh-en --input chinese.txt --output english.txt --beam-size 3
```

## Mixed dataset

The preparation script writes the training, validation and test files to `data/mixed-en-zh/`. Each row contains English text in `src`, Chinese text in `tgt`, and the name of the source corpus in `corpus`. The same sentence pairs support both translation directions. The generated `data/mixed-en-zh/manifest.json` records the split rules, corpus versions and file SHA-256 checksums.

| Split | IWSLT 2017 | OpenSubtitles2016 | Total sentence pairs |
| --- | ---: | ---: | ---: |
| Training | 228,918 | 118,424 | **347,342** |
| Validation | 868 | 2,000 | **2,868** |
| Test | 8,549 | 2,000 | **10,549** |

The TED test sentences come from `tst2010` through `tst2015`. Subtitle splits are grouped by film. During preparation, the script removes training pairs whose English or Chinese side overlaps with an original validation or test sentence, then deduplicates the training pairs. [IWSLT 2017 dataset](https://huggingface.co/datasets/IWSLT/iwslt2017) · [OpenSubtitles2016 paper](https://aclanthology.org/L16-1147/)

Before training or evaluating for the first time, run the first command to download both source archives and build the mixed dataset. It cleans up intermediate files. Run it again to verify the existing files offline. If you already have the archives, the second command builds the dataset in a separate directory. Rebuilding from raw subtitles requires `OpenCC==1.1.9`, included in `requirements.txt`.

```shell
python prepare_data.py
python prepare_data.py --iwslt-archive "path/to/en-zh.zip" --opensubtitles-archive "path/to/en-zh.txt.zip" --output data/mixed-rebuilt
```

## Train your own model

The first command trains from scratch. For domain fine-tuning, supply your own parallel file and run the second command instead. The example TSV uses UTF-8 with English in the first column and Chinese in the second, separated by a tab. You can also use JSONL with `src` and `tgt` fields.

```shell
python train.py --epochs 10 --batch-size 128
# Fine-tune from existing weights, mix in-domain pairs into training and apply label smoothing.
python train.py --init-from runs/mixed-zh-en/best.pt --extra-data data/academic_pairs.tsv --extra-repeat 3 --label-smoothing 0.1 --lr 0.0003 --epochs 5
```

Each training run gets its own directory named with its local start time. The default pattern is **`runs/mixed-zh-en-YYYYMMDD-HHMMSS/`**. For example, a run started on November 29, 2026 at 09:05:03 could write to `runs/mixed-zh-en-20261129-090503/`. Additional runs started in the same second get suffixes such as `-2` and `-3`. Each directory contains `best.pt`, the checkpoint with the lowest average validation loss across both directions, along with the tokenizer in `tokenizer.model` and per-epoch losses in `history.json`.

The terminal shows the output path, batch progress, loss, learning rate and validation progress for each direction. If GPU memory runs out, reduce `--batch-size`. To choose a different parent directory, use an option such as `--output-dir runs/experiments`. The checkpoint will then be saved to `runs/experiments/mixed-zh-en-YYYYMMDD-HHMMSS/best.pt`. To use a custom or older checkpoint for evaluation, command-line translation or the web app, pass the printed `best.pt` path to `--checkpoint`.

## Compare models on the mixed test set

The following commands evaluate the current mixed-corpus Transformer in both directions on the full test set with beam size 3. Both `evaluate.py` and `translate.py` use the same default checkpoint selection as the web app.

```shell
python evaluate.py --direction zh-en --beam-size 3
python evaluate.py --direction en-zh --beam-size 3
```

To compare the Transformer with pretrained OPUS-MT, run this loop in PowerShell. The OPUS-MT evaluator downloads the published weights for each direction on first use. Once cached, they can be loaded with `--offline`.

```powershell
foreach ($direction in @("zh-en", "en-zh")) {
    python evaluate.py --direction $direction --beam-size 3
    python evaluate_pretrained.py --direction $direction --beam-size 3 --batch-size 64
}
```

The evaluator writes `evaluation_results.txt` in the **current working directory**. Its columns show the model, direction, BLEU, chrF2, EM (%) and copy-source baseline scores. Checkpoints from different training directories receive separate entries. Each evaluation also writes `predictions.jsonl` with line numbers, source text, references and predictions, and `metrics.json` with full-precision scores and breakdowns by corpus and sentence length. To check the pipeline on a sample, add `--limit 100`. Sampled runs are recorded separately from full evaluations. [Example Transformer results, Chinese to English](runs/mixed-zh-en/zh-en/test-beam3) · [Example OPUS-MT results, English to Chinese](runs/opus-mt/eval-mixed/en-zh/test-beam3)

- **BLEU** measures token n-gram overlap with the reference. **chrF2** measures character n-gram overlap. Higher scores are better for both. BLEU uses `zh` tokenization for Chinese targets and `13a` for English targets. Compare model scores within the same direction.
- **EM** is the percentage of translations that exactly match the single reference. A valid translation with different wording scores zero for that sentence. **Copy BLEU / Copy chrF2** are baseline scores obtained by copying the source text as the output.

### Models and papers

| Model | Experimental setup | Original paper |
| --- | --- | --- |
| Transformer (mixed) | Two encoder layers and two decoder layers. Both directions share a vocabulary and model weights. The reported model trained for 10 epochs on the mixed training set. | Vaswani et al. (2017), *Attention Is All You Need*. [Published paper](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) |
| Helsinki-NLP OPUS-MT | `Helsinki-NLP/opus-mt-zh-en` for Chinese to English. `Helsinki-NLP/opus-mt-en-zh` for English to Chinese, with the Simplified Mandarin target tag `>>cmn_Hans<<`. | Tiedemann and Thottingal (2020), *OPUS-MT – Building open translation services for the World*. [Published paper](https://aclanthology.org/2020.eamt-1.61.pdf) |

On the full test set, OPUS-MT scored **8.57 BLEU points higher** than the mixed-corpus Transformer for Chinese to English and **5.31 points higher** for English to Chinese. TED accounts for about 81% of this test set. OPUS-MT’s pretraining data may overlap with the subtitle test samples. [Chinese-to-English model card](https://huggingface.co/Helsinki-NLP/opus-mt-zh-en) · [English-to-Chinese model card](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh)

| Model | Direction | TED BLEU | Subtitle BLEU | Number retention on the full test set |
| --- | --- | ---: | ---: | ---: |
| OPUS-MT | Chinese to English | 21.21 | 22.17 | 94.51% |
| OPUS-MT | English to Chinese | 21.73 | 22.16 | 92.15% |
| Transformer (mixed) | Chinese to English | 12.81 | 11.74 | 81.95% |
| Transformer (mixed) | English to Chinese | 16.56 | 15.04 | 79.91% |

In test sentence 3, the mixed-corpus Transformer rendered “棉花糖” as `cotton`, while OPUS-MT produced `marshmallows`. Sentence 2017 mentions nine countries and seventeen museums. The Transformer preserved both details and OPUS-MT omitted them. The following command checks how often a translation preserves numerals that appear in both its source and its reference. It counts `12` rendered as `twelve` as missing. [Transformer predictions](runs/mixed-zh-en/zh-en/test-beam3/predictions.jsonl) · [OPUS-MT predictions](runs/opus-mt/eval-mixed/zh-en/test-beam3/predictions.jsonl)

```shell
python analyze_numbers.py runs/mixed-zh-en/zh-en/test-beam3/predictions.jsonl runs/opus-mt/eval-mixed/zh-en/test-beam3/predictions.jsonl
```

## Project directories and main files

### Top-level directories

| Directory | Purpose |
| --- | --- |
| [corpora/](corpora/) | Readers and preprocessing code for cleaning and aligning the TED and subtitle corpora. |
| `data/` | Created by the preparation script to hold the mixed training, validation and test splits, plus the manifest with split details and checksums. |
| [runs/](runs/) | Model checkpoints, training histories, predictions and evaluation metrics, grouped by experiment. |
| [tests/](tests/) | Tests for academic span protection, glossary entries, document handling and fine-tuning options. |
| [web/](web/) | The translation workspace’s page, styles and browser interaction code. |

### Main files in the project root

| File | Purpose |
| --- | --- |
| [analyze_numbers.py](analyze_numbers.py) | Reports by corpus how often translations retain the numerals shared by the source and reference. |
| [app.py](app.py) | Runs the local web app and handles text translation, document uploads and translated downloads. |
| [document_translation.py](document_translation.py) | Extracts PDF and Word text, sends it for translation and generates the translated documents. |
| [english_vocabulary.py](english_vocabulary.py) | Builds the English vocabulary from the model’s training pairs so the web app can flag unseen words. |
| [evaluate.py](evaluate.py) | Evaluates models on the mixed validation or test set, computes BLEU, chrF2 and exact match, and records predictions. |
| [evaluate_pretrained.py](evaluate_pretrained.py) | Loads the pretrained OPUS-MT model for each direction and runs the shared evaluation pipeline. |
| [evaluation_report.py](evaluation_report.py) | Writes scores by model and direction, updating the matching row when the same checkpoint and settings are evaluated again. |
| [model.py](model.py) | Defines the Transformer encoder and decoder and implements greedy decoding and beam search. |
| [opus_engine.py](opus_engine.py) | Loads direction-specific OPUS-MT models on demand for web translation. |
| [pdf_ocr.py](pdf_ocr.py) | Recognizes Chinese and English text in scanned PDF pages and embedded images locally. |
| [prepare_data.py](prepare_data.py) | Prepares the mixed corpus, removes overlap between splits and verifies existing dataset files. |
| [project_paths.py](project_paths.py) | Defines shared paths for data, training output and default checkpoints, and provides checksum and manifest helpers. |
| [spell_correction.py](spell_correction.py) | Checks English spelling and offers corrections or candidates for common misspellings. |
| [terminology.py](terminology.py) | Matches built-in and custom terms and protects academic spans such as inline formulas and citations during translation. |
| [tokenizer.py](tokenizer.py) | Trains the shared SentencePiece tokenizer and converts text to token IDs and back. |
| [train.py](train.py) | Trains the bidirectional model and saves the checkpoint with the lowest mean validation loss across both directions. |
| [translate.py](translate.py) | Loads trained checkpoints, exposes the translation interface and translates single sentences or line-by-line text files from the command line. |
| [web_translation.py](web_translation.py) | Splits web input and document text to fit the model’s token budget and reassembles the translations in order. |

---


# 中英双向机器翻译



中文 · [English](#english)

项目统一使用 **IWSLT 2017 TED 演讲 + OpenSubtitles2016 影视字幕**的混合中英语料。网页和命令行默认加载同一个双向 Transformer，模型比较也使用同一份混合测试集。课程背景见[教材第 12 章](https://web.stanford.edu/~jurafsky/slp3/12.pdf)。

## 安装和运行

在自己的 Python 环境中进入项目目录。项目已在 Python 3.12 上验证。评估 OPUS-MT 需要 PyTorch 2.6 或以上；已有合适版本时可跳过第一行。GPU 用户可按驱动选择对应的安装命令。[PyTorch 安装指南](https://pytorch.org/get-started/locally/)

```shell
python -m pip install "torch>=2.6"
python -m pip install -r requirements.txt
python app.py
```

打开 [http://127.0.0.1:5489](http://127.0.0.1:5489)。网页启动时从 `runs/` 下已完成的训练中，按目录时间戳选择最新一份权重。首次使用默认目录的训练完成之前，使用项目附带的 [runs/mixed-zh-en/best.pt](runs/mixed-zh-en/best.pt)。文本和文档共用网页所选的翻译引擎。新模型训练完成后，重启网页服务即可加载。可用 `--device cpu` 指定 CPU。

使用页首的 **中文 / English** 切换界面语言，浏览器会记住你的选择。文本和文档各有独立的翻译方向，可在相应模块内设置。[中文界面](http://127.0.0.1:5489/?lang=zh) · [英文界面](http://127.0.0.1:5489/?lang=en)

- **多模型切换**：网页工作台支持在**自训 Transformer（混合语料）**与**预训练 OPUS-MT（推荐学术论文与长难句）**之间直接切换；OPUS-MT 按方向在首次翻译时加载，缓存模型后可用 `python app.py --opus-offline` 启动。
- **专业术语表与学术片段保护**：内置常见学术/AI 领域中英术语参考，支持自定义术语表（每行一组 `原文 = 译文`，例如英译中可填写 `self-attention = 自注意力`），并在翻译时自动保护公式（`$...$`）、引用（`[1]`、`(Vaswani et al., 2017)`）、图表编号（`Fig. 1`、`Eq. (3)`）和链接。
- **文本翻译**支持中英双向切换，最多输入 20,000 个字符。英译中会在译文旁提示疑似错拼或训练集中未收录的英文词。对于有多个纠正候选的词，可在网页中选择后重新翻译。
- **文档翻译**支持 PDF、DOCX 和 DOC，单份最多 20 MiB、50 万字符，PDF 最多 200 页。PDF 新增**学术论文模式**（自动修复跨行连字符断词与连字、合并跨栏与跨页断句、过滤页眉页脚与页码、基于字体元信息保留首页作者/机构块、独立公式与代码块、检测表格防止数据被拆散误翻、保留 References 参考文献、跳过原生 PDF 插图误 OCR）。可选**左右对照 PDF（左原页保留全部图表公式 + 右译文）**、**逐段双语对照**和**仅输出译文**三种 PDF 导出方式。DOCX 沿用原文档结构，翻译段落、表格和页眉页脚等文字。旧版 DOC 导出为 DOCX。

也可以在终端翻译单句，或翻译每行一句的 UTF-8 文本文件。

```shell
python translate.py --direction zh-en --text "棉花糖必须放在最上面。" --beam-size 3
python translate.py --direction en-zh --text "See you tomorow." --correct-spelling --beam-size 3
python translate.py --direction zh-en --input chinese.txt --output english.txt --beam-size 3
```

## 混合数据集

数据准备脚本将训练、验证、测试文件写入 `data/mixed-en-zh/`。每行的 `src` 是英文，`tgt` 是中文，`corpus` 标明来源。同一批句对可用于两个翻译方向。划分规则、各来源的版本和文件 SHA-256 记录在 `data/mixed-en-zh/manifest.json`。

| 划分 | IWSLT 2017 | OpenSubtitles2016 | 合计句对 |
| --- | ---: | ---: | ---: |
| 训练 | 228,918 | 118,424 | **347,342** |
| 验证 | 868 | 2,000 | **2,868** |
| 测试 | 8,549 | 2,000 | **10,549** |

TED 测试句来自 `tst2010` 至 `tst2015`，字幕按影片分组留出。合并时，训练集会剔除英文或中文任一侧与原验证集、测试集重复的句对，并对训练句对去重。[IWSLT 2017 数据集](https://huggingface.co/datasets/IWSLT/iwslt2017) · [OpenSubtitles2016 论文](https://aclanthology.org/L16-1147/)

首次训练或评估前运行第一条命令生成混合数据。它会下载两份原始语料，合并后清理中间文件。再次运行可离线校验已有数据。已有原始压缩包时，可用第二条命令指定 ZIP 路径并将结果写入另一目录。从原始字幕重建会用到 `requirements.txt` 中的 `OpenCC==1.1.9`。

```shell
python prepare_data.py
python prepare_data.py --iwslt-archive "path/to/en-zh.zip" --opensubtitles-archive "path/to/en-zh.txt.zip" --output data/mixed-rebuilt
```

## 训练自己的模型

第一条命令从头训练。若要进行领域微调，可先准备自己的双语文件，再单独运行第二条命令。示例中的 `data/academic_pairs.tsv` 需自行提供，使用 UTF-8 编码，每行先英文、后中文，以制表符分隔。也支持带有 `src` 和 `tgt` 字段的 JSONL 文件。

```shell
python train.py --epochs 10 --batch-size 128
# 领域微调示例：在已有权重基础上混入学术/专业平行语料（.jsonl 或 .tsv）并开启标签平滑
python train.py --init-from runs/mixed-zh-en/best.pt --extra-data data/academic_pairs.tsv --extra-repeat 3 --label-smoothing 0.1 --lr 0.0003 --epochs 5
```

每次训练按本机开始训练的时间新建目录，默认格式为 **`runs/mixed-zh-en-YYYYMMDD-HHMMSS/`**。例如，11 月 29 日上午 9 点 05 分 03 秒启动的一次训练可保存到 `runs/mixed-zh-en-20261129-090503/`。同一秒内再次启动会在目录名末尾追加 `-2`、`-3` 等序号。每次训练单独保存双向平均验证损失最低的权重 `best.pt`、分词器 `tokenizer.model` 和每轮损失记录 `history.json`。

终端会显示实际保存路径、训练批次、损失、学习率和双向验证进度。若显存不足，可调低 `--batch-size`。使用 `--output-dir` 可以指定父目录，例如 `--output-dir runs/experiments` 会将权重保存到 `runs/experiments/mixed-zh-en-YYYYMMDD-HHMMSS/best.pt`。要在评估、命令行翻译或网页中加载自定义位置或较早一次训练的模型，请把终端打印的 `best.pt` 路径传给 `--checkpoint`。

## 在同一混合测试集上比较模型

直接运行以下命令可测试当前混合语料 Transformer 的两个方向。`evaluate.py` 和 `translate.py` 与网页采用同一默认选模规则。以下命令均使用完整测试集和束宽 3。

```shell
python evaluate.py --direction zh-en --beam-size 3
python evaluate.py --direction en-zh --beam-size 3
```

要比较混合语料 Transformer 和预训练 OPUS-MT，可在 PowerShell 中运行以下循环。OPUS-MT 直接使用发布的方向专用权重，第一次需下载，缓存后可加 `--offline`。

```powershell
foreach ($direction in @("zh-en", "en-zh")) {
    python evaluate.py --direction $direction --beam-size 3
    python evaluate_pretrained.py --direction $direction --beam-size 3 --batch-size 64
}
```

结果按“模型、方向、BLEU、chrF2、EM（%）、复制原文基线得分”的顺序写入**当前工作目录**的 `evaluation_results.txt`。不同训练目录的权重分别记入汇总表。每个模型的 `predictions.jsonl` 保存行号、原文、参考译文和系统译文，`metrics.json` 保存完整精度的指标及按语料来源、句子长度分组的结果。可用 `--limit 100` 抽样检查流程，抽样与完整测试结果单独保存。[已有混合模型中译英结果](runs/mixed-zh-en/zh-en/test-beam3) · [已有 OPUS-MT 英译中结果](runs/opus-mt/eval-mixed/en-zh/test-beam3)

- **BLEU** 衡量译文与参考译文的词串匹配，**chrF2** 衡量字符片段匹配，两者均越高越好。英译中 BLEU 使用 `zh` 分词，中译英使用 `13a`，适合在同一方向内比较模型。
- **EM** 表示整句译文与唯一参考译文逐字完全一致的比例。措辞不同的合理翻译也会被计为不匹配。**Copy BLEU / Copy chrF2** 是直接复制原文得到的对照分数。

### 模型和论文

| 模型 | 实验设置 | 原论文 |
| --- | --- | --- |
| Transformer（混合） | 两层编码器和两层解码器，双向共享词表与权重，使用混合训练集训练 10 轮 | Vaswani 等，2017，*Attention Is All You Need*。[论文原文](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) |
| Helsinki-NLP OPUS-MT | 中译英使用 `Helsinki-NLP/opus-mt-zh-en`，英译中使用 `Helsinki-NLP/opus-mt-en-zh` 并指定简体普通话 `>>cmn_Hans<<` | Tiedemann 与 Thottingal，2020，*OPUS-MT – Building open translation services for the World*。[论文原文](https://aclanthology.org/2020.eamt-1.61.pdf) |

已有测试中，OPUS-MT 相对于混合语料 Transformer，中译英 BLEU 高 **8.57** 分，英译中高 **5.31** 分。混合测试集中约 81% 的句子来自 TED，OPUS-MT 的预训练语料与字幕测试样本可能有重合。[中译英模型卡](https://huggingface.co/Helsinki-NLP/opus-mt-zh-en) · [英译中模型卡](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh)

| 模型 | 方向 | TED 子集 BLEU | 字幕子集 BLEU | 数字保留率（完整测试集） |
| --- | --- | ---: | ---: | ---: |
| OPUS-MT | 中译英 | 21.21 | 22.17 | 94.51% |
| OPUS-MT | 英译中 | 21.73 | 22.16 | 92.15% |
| Transformer（混合） | 中译英 | 12.81 | 11.74 | 81.95% |
| Transformer（混合） | 英译中 | 16.56 | 15.04 | 79.91% |

混合语料 Transformer 将混合测试第 3 句中的“棉花糖”译成 `cotton`，OPUS-MT 译成 `marshmallows`。第 2017 句提到 9 个国家和 17 个博物馆，混合模型保留了两项信息，OPUS-MT 漏译了这部分。要统计各模型保留原文和参考译文共有的阿拉伯数字的比例，可运行下面的命令。此统计会把 `12` 译成 `twelve` 计为未保留。[混合模型逐句译文](runs/mixed-zh-en/zh-en/test-beam3/predictions.jsonl) · [OPUS-MT 逐句译文](runs/opus-mt/eval-mixed/zh-en/test-beam3/predictions.jsonl)

```shell
python analyze_numbers.py runs/mixed-zh-en/zh-en/test-beam3/predictions.jsonl runs/opus-mt/eval-mixed/zh-en/test-beam3/predictions.jsonl
```

## 项目目录与主要文件

### 顶层文件夹

| 文件夹 | 用途 |
| --- | --- |
| [corpora/](corpora/) | 存放读取、清洗和对齐 TED 演讲与影视字幕原始语料的代码，供数据准备脚本调用。 |
| `data/` | 运行数据准备脚本后存放处理好的混合训练集、验证集、测试集及记录划分和校验值的清单。 |
| [runs/](runs/) | 按实验保存训练权重、训练记录、逐句译文和评估指标。 |
| [tests/](tests/) | 检查学术片段保护、术语、文档处理和微调参数等功能。 |
| [web/](web/) | 存放翻译工作台的页面、样式和浏览器端交互代码。 |

### 根目录主要文件

| 文件 | 用途 |
| --- | --- |
| [analyze_numbers.py](analyze_numbers.py) | 检查原文与参考译文共有的阿拉伯数字是否也出现在模型译文中，按语料来源统计保留率。 |
| [app.py](app.py) | 启动本地翻译网站，处理浏览器发来的文本翻译、文档上传和译文下载请求。 |
| [document_translation.py](document_translation.py) | 从 PDF 和 Word 文档提取文字，调用翻译模型，再生成可下载的译文文档。 |
| [english_vocabulary.py](english_vocabulary.py) | 从模型实际使用的训练句对提取英文词表，供网页判断输入词是否在训练中出现过。 |
| [evaluate.py](evaluate.py) | 在混合验证集或测试集上评估模型，计算 BLEU、chrF2、整句匹配率并保存逐句译文。 |
| [evaluate_pretrained.py](evaluate_pretrained.py) | 加载两个方向的预训练 OPUS-MT 权重，调用相同的评估流程，便于与自训模型比较。 |
| [evaluation_report.py](evaluation_report.py) | 将得分按模型和翻译方向写入汇总表，相同权重和评估设置重测时更新对应行。 |
| [model.py](model.py) | 定义 Transformer 编码器和解码器，实现生成译文时使用的贪心解码与束搜索。 |
| [opus_engine.py](opus_engine.py) | 按翻译方向加载 OPUS-MT 模型，为网页提供推理接口。 |
| [pdf_ocr.py](pdf_ocr.py) | 在本机识别上传的 PDF 中扫描页和图片里的中英文文字。 |
| [prepare_data.py](prepare_data.py) | 准备混合语料，过滤跨集合重复的句子，并校验已有数据。 |
| [project_paths.py](project_paths.py) | 统一设置混合数据、训练输出和默认模型权重的路径，并提供文件校验和语料清单读取函数。 |
| [spell_correction.py](spell_correction.py) | 检查英文拼写，为常见错拼提供纠正或候选词。 |
| [terminology.py](terminology.py) | 匹配内置和自定义术语，保护、还原公式和引用等学术片段。 |
| [tokenizer.py](tokenizer.py) | 训练中英共享的 SentencePiece 分词器，将文本转成模型使用的词元编号，并将输出还原成文本。 |
| [train.py](train.py) | 训练双向翻译模型，按两个方向的平均验证损失保存最佳权重。 |
| [translate.py](translate.py) | 加载项目训练的模型，提供翻译接口，也可在终端翻译单句或逐行翻译文本文件。 |
| [web_translation.py](web_translation.py) | 将网页输入和文档段落按模型长度限制拆分，翻译后按原顺序拼回。 |


