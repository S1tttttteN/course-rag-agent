# 评估工具

当前可复跑的公开基准及其指标见[公开评测结果](EVALUATION_PUBLIC.md)。先前基于真实课程旧题库的实验见[历史评测结果](EVALUATION_RESULTS.md)。

## 确定性回归

`backend/tests/` 使用临时数据库、测试向量、脚本化模型和模拟网络，检查课程范围、资料发布、对话状态、工具预算、来源保存、取消/恢复及配置。这些用例验证应用流程，运行命令见[构建与本地检查](GETTING_STARTED.md#构建与本地检查)。

## 公开与内部基准

新版基准通过同一套代码验证关键词与向量的互补性、RRF 排序、重排以及这些变化能否改善回答。公开语料由 8 份自编 Markdown 组成，内部语料使用既有 HTML 快照。每套 60 道新检索题同时用于单轮问答，另有 24 个专项场景。 [公开题库和语料](../backend/evaluation/public_os/) · [公开评测结果](EVALUATION_PUBLIC.md)

### 复跑公开集

在 `.env` 设置 `DASHSCOPE_API_KEY` 和 `SILICONFLOW_API_KEY`。基准进程使用百炼的 `deepseek-v4.1-flash-1017` 回答和生成候选，用 `deepseek-v4-pro` 评分，向量与重排使用硅基流动的 `BAAI/bge-m3` 和 `BAAI/bge-reranker-v2-m3`。基准配置在当前进程生效。依赖可安装到项目的 Python 3.13 虚拟环境，或额外建一个评测环境。

```powershell
backend/.venv/Scripts/python.exe -m pip install -r backend/requirements-eval.txt
backend/.venv/Scripts/python.exe backend/evaluation/benchmark.py validate --suite public
backend/.venv/Scripts/python.exe backend/evaluation/benchmark.py run --suite public --smoke --workers 2
backend/.venv/Scripts/python.exe backend/evaluation/benchmark.py run --suite public --workers 4
backend/.venv/Scripts/python.exe backend/evaluation/benchmark.py score --suite public --workers 12
backend/.venv/Scripts/python.exe backend/evaluation/benchmark.py review --suite public
backend/.venv/Scripts/python.exe backend/evaluation/benchmark.py report --suite public
```

`validate` 无需密钥。`run --smoke` 提前验证发布、检索、追问、分页、隔离及消融。正式运行每套共 675 个计划回答轮次，另有索引、检索和评分请求。仅跑检索可加 `--retrieval-only` 并用 `--output` 指定独立原始报告。`score` 可重复执行以补齐失败的评分；`score`、`review`、`report` 用 `--raw` 读取另存的原始结果。Linux 或 macOS 将 Python 路径换成 `backend/.venv/bin/python`。

### 如何解读

- `Recall@4` 按四条结果覆盖的必需证据组计分。先看 BM25 前 20、向量前 20 和两路候选并集中的证据，再看它们是否进入 RRF 前 20、前 4 和重排后的前 4。六个同预算策略送入重排的候选最多 20 条。产品行使用混合候选池的实际大小。
- 配对比较只纳入相应策略均正常且有该指标的记录。胜平负按检索题或问答场景计数，95% 区间以场景为单位自举。分开看两路互补题与其余题型，避免平均值掩盖某一类收益或退化。
- 查阅覆盖按本轮登记来源计分，正文引用覆盖按实际写出的引用编号计分。Ragas 事实 F1 比较回答与参考答案，忠实度比较回答与当轮实际提供的证据。资料不足与隔离用专门判据，分页另查工具是否成功列目录并读取两个不同偏移。固定 RAG 和 Agent 的耗时分别记录进程内执行与 API 提交到轮询完成的时间。
- `review` 产生最多 12 对匿名回答。按每题参考答案和引用原文，以 0–2 分填写完整性和引用支持，以 0 或 1 填写缺口判断。用 `report --reviews .cache/benchmark/public/blind` 汇总人工分值。运行与评分保留失败记录以及有效分母。

### 内部集与重新出题

内部默认快照为 `.cache/os-benchmark/snapshot/`。`benchmark.py candidates --suite internal` 从实际入库片段生成 Ragas 候选，`benchmark.py draft --suite internal` 按四类配额生成题库及独立模型审核文件。检查题目、参考答案与锚点后，将定稿放入 `.cache/benchmark/internal/cases.json`，再按公开流程将命令改为 `--suite internal` 运行。历史 30 题保留作为历史记录。内部测试数据、构建草稿、追踪和评测原始结果保存在忽略的缓存目录。发往百炼的内容包括出题、生成和评分所需文本，发往硅基流动的内容包括向量化及重排输入。

Ragas 候选、原始报告和评分默认写入 `.cache/benchmark/`。运行期间关闭 Ragas 遥测和 LangSmith 自动追踪。外部读者可直接使用仓库已冻结的公开题库复跑。

## 真实模型对照

`backend/evaluation/fixtures/` 和 `cases.json` 提供虚构资料与问题，涵盖单次查询、跨资料比较、分页阅读、追问、资料不足和指令边界。

配置好模型和嵌入后，可在项目根目录运行：

```powershell
backend/.venv/Scripts/python.exe backend/evaluation/run.py --output .cache/evaluation.json
backend/.venv/Scripts/python.exe backend/evaluation/summarize.py .cache/evaluation.json --output .cache/evaluation.md
```

先安装 `backend/requirements-dev.txt`。脚本使用独立临时课程库，会调用所选对话、嵌入及可选重排服务，可能产生费用。两组共用产品的检索策略和模型配置，各自维护多轮上下文。Agent 走正常问答 API，固定 RAG 在离线脚本中执行，联网关闭。

报告记录模型、参数、运行结果、来源、用量及耗时。词组覆盖和编号检查不能当作事实正确率，需要人工核对来源支持、完整性及解释质量。报告可能包含模型输出与环境信息，默认不提交，分享前自行审核。

## 真实课程对照

冻结课件只读取指定课程的当前已发布原件，默认把快照、题库和结果放在忽略的 `.cache/os-benchmark/`。快照记录原件哈希、版本、当前分块和嵌入配置。该目录的操作系统题库包含 30 道检索题和 24 个问答场景，复跑需要对应课程和单独准备的标注题库。使用下列命令校验和运行。

```powershell
backend/.venv/Scripts/python.exe backend/evaluation/real_course.py freeze
backend/.venv/Scripts/python.exe backend/evaluation/real_course.py validate
backend/.venv/Scripts/python.exe backend/evaluation/real_course.py run --smoke --output .cache/os-benchmark/smoke.json
backend/.venv/Scripts/python.exe backend/evaluation/real_course.py run
```

已有快照时从 `validate` 开始。换课程时指定 `--course`、`--snapshot` 和 `--cases`。题库 JSON 包含 `retrieval` 和 `qa`。检索题用 `R01` 这样的题号、题型、问题、参考要点和证据组。每个证据组列出可互换的 `document`、`section` 和 `anchor`，分页资料可附 `page`。问答题用 `Q01` 这样的题号，可通过 `from_retrieval` 复用检索题，也可直接标注 `turns`。资料不足题单独标记 `gap`。

正式运行分别度量 BM25、纯向量、融合和融合加重排，并对照固定 RAG 与 Agent 的问答表现。当前脚本中，固定 RAG 记录进程内耗时，Agent 耗时包含 API 排队和轮询。问答默认串行、重复 3 次。`--workers` 可并发不同场景，比较耗时时须记录并发数。真实课程评测关闭 LangSmith 自动追踪。嵌入、重排和回答仍使用项目已配置的模型服务，远程服务会接收相应输入。

仅比较检索时使用 `--retrieval-only`。它使用同一重排器对照 BM25、纯向量和混合检索的重排前后结果，各策略最多送入 20 条候选并输出前 4 条。它会重新建立评测索引和执行检索，无需调用对话模型。完整 30 题最多发起 90 次重排，远程嵌入和重排服务会接收相应课程文本和查询。已有结果文件时，用 `--output` 指定新路径。

```powershell
backend/.venv/Scripts/python.exe backend/evaluation/real_course.py run --retrieval-only
backend/.venv/Scripts/python.exe backend/evaluation/course_report.py report --raw .cache/os-benchmark/retrieval-rerank.json --output .cache/os-benchmark/retrieval-rerank.md
```

```powershell
backend/.venv/Scripts/python.exe backend/evaluation/course_report.py review
backend/.venv/Scripts/python.exe backend/evaluation/course_report.py report --reviews .cache/os-benchmark/blind
backend/.venv/Scripts/python.exe backend/evaluation/course_report.py export --reviews .cache/os-benchmark/blind
backend/.venv/Scripts/python.exe backend/evaluation/course_report.py upload --reviews .cache/os-benchmark/blind
```

在 `blind/review.json` 逐题填分。完整性与引用支撑度各 0–2 分，分别代表无有效内容或证据、部分满足、满足全部主要要点或证据。资料不足题的 `gap_correct` 记 0 或 1，判断是否明确指出相应缺口且没有编造结论。可在评分前用 `report` 查看自动指标，空白分数会保留为空。

`export` 只在本地生成匿名请求。复核导出后再用 `upload` 把结果发到 LangSmith 实验，两步都复用已有运行结果。导出字段限匿名题号、题型、配置、时间、指标和用量。题目、文件名、来源和回答保留在原始报告。

## 本地工具调用检查

```powershell
backend/.venv/Scripts/python.exe backend/evaluation/smoke_ollama.py --model "你的已安装模型标签"
```

替换标签后执行。脚本只连接标准本机 Ollama 地址，使用虚构工具检查一次工具调用和最终回答，不读取个人课程。单个问题通过不代表完整模型能力评估。
