# 中英双向机器翻译

项目统一使用 **IWSLT 2017 TED 演讲 + OpenSubtitles2016 影视字幕**的混合中英语料。网页和命令行默认加载同一个双向 Transformer，模型比较也使用同一份混合测试集。课程背景见[教材第 12 章](12.pdf)。

## 安装和运行

在自己的 Python 环境中进入项目目录。项目已在 Python 3.12 上验证。评估 OPUS-MT 需要 PyTorch 2.6 或以上；已有合适版本时可跳过第一行。GPU 用户可按驱动选择对应的安装命令。[PyTorch 安装指南](https://pytorch.org/get-started/locally/)

```shell
python -m pip install "torch>=2.6"
python -m pip install -r requirements.txt
python app.py
```

打开 [http://127.0.0.1:5489](http://127.0.0.1:5489)。网页启动时从 `runs/` 下已完成的训练中，按目录时间戳选择最新一份权重。首次使用默认目录的训练完成之前，使用项目附带的 [runs/mixed-zh-en/best.pt](runs/mixed-zh-en/best.pt)。文本和文档共用启动时加载的模型。新模型训练完成后，重启网页服务即可加载。可用 `--device cpu` 指定 CPU。

- **多模型切换**：网页工作台支持在**自训 Transformer（混合语料）**与**预训练 OPUS-MT（推荐学术论文与长难句）**之间直接切换；OPUS-MT 按方向按需懒加载，不影响启动速度。
- **专业术语表与学术片段保护**：内置常见学术/AI 领域中英术语参考，支持自定义术语表（`英文 = 中文` 覆盖），并在翻译时自动保护公式（`$...$`）、引用（`[1]`、`(Vaswani et al., 2017)`）、图表编号（`Fig. 1`、`Eq. (3)`）和链接。
- **文本翻译**支持中英双向切换，最多输入 20,000 个字符。英译中会在译文旁提示疑似错拼或训练集中未收录的英文词。对于有多个纠正候选的词，可在网页中选择后重新翻译。
- **文档翻译**支持 PDF、DOCX 和 DOC，单份最多 20 MiB、50 万字符，PDF 最多 200 页。PDF 新增**学术论文模式**（自动修复跨行连字符断词与连字、合并跨栏与跨页断句、过滤页眉页脚与页码、基于字体元信息保留首页作者/机构块、独立公式与代码块、检测表格防止数据被拆散误翻、保留 References 参考文献、跳过原生 PDF 插图误 OCR）以及**左右对照 PDF（左原页保留全部图表公式 + 右译文）**与**逐段双语对照 PDF**导出。DOCX 沿用原文档结构，翻译段落、表格和页眉页脚等文字。旧版 DOC 导出为 DOCX。

也可以在终端翻译单句，或翻译每行一句的 UTF-8 文本文件。

```shell
python translate.py --direction zh-en --text "棉花糖必须放在最上面。" --beam-size 3
python translate.py --direction en-zh --text "See you tomorow." --correct-spelling --beam-size 3
python translate.py --direction zh-en --input chinese.txt --output english.txt --beam-size 3
```

## 混合数据集

训练、验证、测试文件均在 [data/mixed-en-zh](data/mixed-en-zh)。每行的 `src` 是英文，`tgt` 是中文，`corpus` 标明来源。同一批句对可用于两个翻译方向。划分规则、各来源的版本和文件 SHA-256 记录在 [manifest.json](data/mixed-en-zh/manifest.json)。

| 划分 | IWSLT 2017 | OpenSubtitles2016 | 合计句对 |
| --- | ---: | ---: | ---: |
| 训练 | 228,918 | 118,424 | **347,342** |
| 验证 | 868 | 2,000 | **2,868** |
| 测试 | 8,549 | 2,000 | **10,549** |

TED 测试句来自 `tst2010` 至 `tst2015`，字幕按影片分组留出。合并时，训练集会剔除英文或中文任一侧与原验证集、测试集重复的句对，并对训练句对去重。[IWSLT 2017 数据集](https://huggingface.co/datasets/IWSLT/iwslt2017) · [OpenSubtitles2016 论文](https://aclanthology.org/L16-1147/)

项目已包含准备好的混合数据。运行第一条命令即可离线校验现有文件。若混合数据目录尚不存在，脚本会下载两份原始语料，合并后清理中间文件。已有原始压缩包时，可用第二条命令指定 ZIP 路径并将结果写入另一目录。从原始字幕重建会用到 `requirements.txt` 中的 `OpenCC==1.1.9`。

```shell
python prepare_data.py
python prepare_data.py --iwslt-archive "path/to/en-zh.zip" --opensubtitles-archive "path/to/en-zh.txt.zip" --output data/mixed-rebuilt
```

## 训练自己的模型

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

结果按“模型、方向、BLEU、chrF2、EM（%）、复制原文基线得分”的顺序写入**当前工作目录**的 [evaluation_results.txt](evaluation_results.txt)。不同训练目录的权重分别记入汇总表。每个模型的 `predictions.jsonl` 保存行号、原文、参考译文和系统译文，`metrics.json` 保存完整精度的指标及按语料来源、句子长度分组的结果。可用 `--limit 100` 抽样检查流程，抽样与完整测试结果单独保存。[已有混合模型中译英结果](runs/mixed-zh-en/zh-en/test-beam3) · [已有 OPUS-MT 英译中结果](runs/opus-mt/eval-mixed/en-zh/test-beam3)

- **BLEU** 衡量译文与参考译文的词串匹配，**chrF2** 衡量字符片段匹配，两者均越高越好。英译中 BLEU 使用 `zh` 分词，中译英使用 `13a`，适合在同一方向内比较模型。
- **EM** 表示整句译文与唯一参考译文逐字完全一致的比例。措辞不同的合理翻译也会被计为不匹配。**Copy BLEU / Copy chrF2** 是直接复制原文得到的对照分数。

### 模型和论文

| 模型 | 实验设置 | 原论文 |
| --- | --- | --- |
| Transformer（混合） | 两层编码器和两层解码器，双向共享词表与权重，使用混合训练集训练 10 轮 | Vaswani 等，2017，*Attention Is All You Need*。[本地 PDF](papers/Attention-Is-All-You-Need-2017.pdf) · [论文原文](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) |
| Helsinki-NLP OPUS-MT | 中译英使用 `Helsinki-NLP/opus-mt-zh-en`，英译中使用 `Helsinki-NLP/opus-mt-en-zh` 并指定简体普通话 `>>cmn_Hans<<` | Tiedemann 与 Thottingal，2020，*OPUS-MT – Building open translation services for the World*。[本地 PDF](papers/OPUS-MT-2020.pdf) · [论文原文](https://aclanthology.org/2020.eamt-1.61.pdf) |

已有测试中，OPUS-MT 相对于混合语料 Transformer，中译英 BLEU 高 **8.57** 分，英译中高 **5.31** 分。混合测试集中约 81% 的句子来自 TED，OPUS-MT 的预训练语料与字幕测试样本可能有重合。[完整结果表](evaluation_results.txt) · [中译英模型卡](https://huggingface.co/Helsinki-NLP/opus-mt-zh-en) · [英译中模型卡](https://huggingface.co/Helsinki-NLP/opus-mt-en-zh)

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
| [data/](data/) | 存放处理好的混合训练集、验证集、测试集及记录划分和校验值的清单。 |
| [papers/](papers/) | 存放模型比较所引用的论文原文。 |
| [runs/](runs/) | 按实验保存训练权重、训练记录、逐句译文和评估指标。 |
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
| [pdf_ocr.py](pdf_ocr.py) | 在本机识别上传的 PDF 中扫描页和图片里的中英文文字。 |
| [prepare_data.py](prepare_data.py) | 准备混合语料，过滤跨集合重复的句子，并校验已有数据。 |
| [project_paths.py](project_paths.py) | 统一设置混合数据、训练输出和默认模型权重的路径，并提供文件校验和语料清单读取函数。 |
| [spell_correction.py](spell_correction.py) | 检查英文拼写，为常见错拼提供纠正或候选词。 |
| [tokenizer.py](tokenizer.py) | 训练中英共享的 SentencePiece 分词器，将文本转成模型使用的词元编号，并将输出还原成文本。 |
| [train.py](train.py) | 训练双向翻译模型，按两个方向的平均验证损失保存最佳权重。 |
| [translate.py](translate.py) | 加载项目训练的模型，提供翻译接口，也可在终端翻译单句或逐行翻译文本文件。 |
| [web_translation.py](web_translation.py) | 将网页输入和文档段落按模型长度限制拆分，翻译后按原顺序拼回。 |
