# 架构与模块

## 运行形态

一个源码仓库、独立 React 前端和单进程 FastAPI 后端。Agent、检索、索引任务与业务服务均在后端中协作。

```mermaid
flowchart TD
    UI[React 页面] -->|REST / SSE| API[FastAPI]
    API --> S[课程 / 资料 / 对话 / 运行服务]
    S --> A[LangChain Agent]
    A --> T[绑定课程范围的工具]
    T --> K[资料检索与阅读]
    T --> W[公开搜索与网页摘录]
    K --> V[Chroma / BM25 / RRF / 可选重排]
    S --> DB[SQLite]
    S --> F[本地上传文件]
    A --> M[配置的模型服务]
```

## 从上传资料到多轮问答

```mermaid
flowchart TD
    subgraph INDEX[资料入库]
        Upload[上传资料，创建待处理版本] --> BuildIndex[后台解析、切片并写入向量]
        BuildIndex --> Ready{索引是否完整？}
        Ready -->|成功| Publish[保存片段并发布可检索版本]
        Ready -->|失败| Keep[记录失败，已有版本继续可查]
    end

    subgraph QA[问答与工具循环]
        Ask[提交问题和本轮联网许可] --> Run[创建 Run 和消息，启动后台任务]
        Run --> History[加载已完成历史，按需摘要]
        History --> Agent[create_agent 装配模型、工具和中间件]
        Agent --> Decide{模型下一步做什么？}
        Decide -->|继续查阅| Budget{工具预算是否充足？}
        Budget -->|充足| Tools{调用哪个工具？}
        Tools --> Search[课程搜索：BM25、向量召回、RRF 和可选重排]
        Tools --> Catalog[列出课程资料]
        Tools --> Read[按资料版本分页阅读]
        Tools --> Web[搜索或阅读公开网页，仅本轮允许联网时提供]
        Publish -.->|提供可用片段| Search
        Publish -.->|提供可用版本| Read
        Search --> Sources{新来源是否在引用预算内？}
        Read --> Sources
        Web --> Sources
        Sources -->|是| Snapshot[保存引用快照，重复来源复用编号]
        Snapshot --> Result[将工具结果交回模型]
        Catalog --> Result
        Result --> Decide
        Sources -->|否| Fallback[用已登记的来源做无工具总结]
        Budget -->|耗尽| Fallback
        Decide -->|开始回答| Answer[流式生成回答]
        Fallback --> Answer
    end

    subgraph OUTPUT[流式显示、结束与续聊]
        Events[保存工具进度、引用、正文增量和结束事件]
        SSE[浏览器通过 SSE 更新，断线后按事件 ID 续接]
        Complete[提交成功终态及可用检查点 ID]
        Stop[提交取消或失败终态，保留已发布内容]
        Next[用户继续追问]

        Tools -.->|查阅进度| Events
        Snapshot -.->|引用更新| Events
        Answer -.->|正文增量| Events
        Events --> SSE
        Answer -->|成功| Complete
        Run -.->|取消或执行失败| Stop
        Complete -.->|结束事件| Events
        Stop -.->|结束事件| Events
        Complete --> Next
        Stop --> Next
        Next --> Ask
    end
```

默认 Top K 为 4，限制单次课程搜索返回的片段数。一次问答可多次搜索和阅读，引用面板展示本轮累计登记的来源。

下一轮从最近一次成功提交的检查点继续，并从业务库补入此后已完成的问答。缺少可用检查点时，从业务库加载最近的已完成问答。取消或失败的回答可在页面回看，后续模型上下文只使用已完成的问答。参见[对话、引用与流式运行](CONVERSATIONS.md)。

## 职责

| 目录 | 职责 |
| --- | --- |
| `frontend/src/features/` | 课程、资料和学习对话页面 |
| `frontend/src/api/` | HTTP 和 SSE 客户端 |
| `backend/app/api/` | 路由、输入验证与 HTTP 错误 |
| `backend/app/services/` | 业务事务、状态变更与运行事件 |
| `backend/app/repositories/` | 数据访问与历史查询 |
| `backend/app/qa/` | Agent、工具中间件、上下文、运行调度和用量记录 |
| `backend/app/retrieval/` | 解析、索引、混合召回、重排和网页工具 |
| `backend/app/jobs/` | 自动建库、清理与恢复 |
| `backend/app/db/` | SQLAlchemy 数据模型、连接 |
| `backend/app/core/` | 配置、模型工厂与并发锁 |
| `backend/migrations/` | Alembic 数据库基线和后续迁移 |
| `backend/evaluation/` | 离线固定 RAG 基线和对照评测 |

### 源码目录树

关键函数和类的入口标在对应文件旁。

```text
course-rag-agent/
├── frontend/                                    # React 界面和浏览器端交互
│   ├── vite.config.ts                           # 配置开发和预览环境的 /api 代理及 PDF 阅读资源
│   └── src/
│       ├── main.tsx                             # 挂载 React 应用并启用浏览器路由
│       ├── app/
│       │   └── App.tsx                          # 管理课程首页、课程导航和页面路由
│       ├── api/                                 # 对接后端 HTTP 和 SSE 接口
│       │   ├── client.ts                        # 封装 fetch，统一解析响应与错误
│       │   ├── courses.ts                       # 封装课程列表、创建、编辑和删除请求
│       │   ├── documents.ts                     # 封装资料上传、版本操作、预览和原件读取请求
│       │   └── conversations.ts                 # 封装对话、问答和取消请求，并创建 EventSource
│       ├── features/                            # 按课程、资料和对话组织业务界面
│       │   ├── courses/
│       │   │   └── CourseEditor.tsx             # 编辑课程名称和描述
│       │   ├── documents/
│       │   │   └── DocumentLibrary.tsx          # 管理资料上传、替换、重试、删除和原文入口
│       │   └── conversations/
│       │       ├── ChatWorkspace.tsx            # send() 提交问题，订阅运行事件并更新对话
│       │       ├── Answer.tsx                   # 渲染 Markdown 回答并把有效引用编号变成可点击链接
│       │       ├── SourceDetails.tsx            # 展示引用快照、资料版本、页码和来源状态
│       │       └── recentConversation.ts        # 在浏览器中记录最近打开的会话
│       ├── components/                          # 公共交互和站内原文阅读
│       │   ├── Dialog.tsx                       # 提供新建、编辑和删除等操作使用的弹窗
│       │   ├── DocumentReadingWindow.tsx        # 按文件格式选择阅读器，管理桌面浮窗和窄屏面板
│       │   ├── ReadingPanel.tsx                 # 在窄屏显示底部阅读面板
│       │   ├── PdfReader.tsx                    # 用 PDF.js 渲染原件，支持页码定位、滚动和缩放
│       │   ├── TextDocumentReader.tsx           # 显示 TXT 或 Markdown，并定位、高亮引用
│       │   ├── RichDocumentReader.tsx           # 在隔离的阅读框中显示 HTML 或 DOCX，并定位引用
│       │   └── useMediaQuery.ts                 # 订阅媒体查询，提供导航和阅读布局的响应式断点
│       ├── types/
│       │   ├── course.ts                        # 定义课程数据与表单输入类型
│       │   ├── document.ts                      # 定义资料、版本、预览和资料库配置类型
│       │   └── conversation.ts                  # 定义对话、消息、Run、引用和工具记录类型
│       ├── styles/
│       │   └── global.css                       # 定义全局样式和响应式布局
│       └── vite-env.d.ts                        # 引入 Vite 客户端类型
├── backend/                                     # FastAPI 后端、数据库迁移、测试与评测
│   ├── app/
│   │   ├── main.py                              # 注册路由和异常处理，初始化数据库并管理后台资源的启停
│   │   ├── api/                                 # 声明 HTTP 接口，校验请求并调用业务代码
│   │   │   ├── courses.py                       # 课程增删改查接口和请求、响应模型
│   │   │   ├── documents.py                     # 资料管理、内容预览和原件读取接口
│   │   │   └── conversations.py                 # 对话、提问、取消和引用接口，run_events() 回放 SSE 事件
│   │   ├── services/                            # 组织业务操作和数据库事务
│   │   │   ├── courses.py                       # 处理课程目录，删除课程时登记存储清理任务
│   │   │   ├── documents.py                     # 保存上传原件及版本，处理替换、重试、删除和分段阅读
│   │   │   ├── conversations.py                 # 创建对话和 Run，组织消息、引用及 SSE 游标的详情快照
│   │   │   ├── runs.py                          # snapshot() 保存引用，append() 提交正文增量，finish() 提交终态及事件
│   │   │   └── rich_preview.py                  # 将 HTML 和 DOCX 转成隔离阅读器使用的静态预览
│   │   ├── repositories/                        # 集中维护数据读写和查询条件
│   │   │   ├── courses.py                       # CourseRepository 查询、保存和删除课程记录
│   │   │   ├── documents.py                     # 查询资料和版本，active_chunks() 统一筛选课程当前可用片段
│   │   │   └── conversations.py                 # 查询对话和消息，completed_turns() 读取已完成问答
│   │   ├── qa/                                  # 调度问答、执行 Agent 并管理会话上下文
│   │   │   ├── manager.py                       # RunManager 登记后台任务，控制并发、超时、取消和停机
│   │   │   ├── agent.py                         # execute_agent() 装配 Agent，消费模型流并处理预算耗尽后的总结
│   │   │   ├── history.py                       # 读取已完成历史和检查点，按需摘要并保存可续接状态
│   │   │   ├── tools.py                         # 定义课程和联网工具，绑定本轮课程范围和引用上下文
│   │   │   ├── tool_middleware.py               # manage_tool_call() 串行执行工具，限制次数和超时并记录进度
│   │   │   ├── messages.py                      # 构造带来源的回答输入，提取正文并检测输出截断
│   │   │   └── metrics.py                       # 统计对话模型调用次数和服务商返回的 Token 用量
│   │   ├── retrieval/                           # 解析原件和检索课程或网页证据
│   │   │   ├── loader.py                        # load_and_split() 提取正文、分块并保留来源位置
│   │   │   ├── index.py                         # 管理本地 Chroma 客户端及课程向量集合，清理失效索引
│   │   │   ├── search.py                        # 执行 BM25 和向量召回、RRF 融合、可选重排与版本复核
│   │   │   ├── reranker.py                      # 调用重排服务，失败时退回初排结果
│   │   │   └── web.py                           # 搜索公开网页并提取限长正文，校验目标地址和跳转
│   │   ├── jobs/                                # 处理后台资料索引和清理
│   │   │   └── indexing.py                      # IndexWorker 消费索引任务，发布成功版本并恢复中断任务
│   │   ├── db/                                  # 声明业务数据库模型并管理连接
│   │   │   ├── models.py                        # 定义课程、资料版本、Run、事件、引用等 ORM 表和约束
│   │   │   └── session.py                       # 创建 SQLAlchemy 引擎和会话，设置 SQLite 外键和 WAL
│   │   └── core/                                # 共享配置、模型工厂和锁
│   │       ├── config.py                        # 加载环境变量并定义数据路径、允许的来源和上传上限
│   │       ├── models.py                        # 登记模型服务商，创建聊天与嵌入客户端并计算嵌入配置标识
│   │       └── locks.py                         # 提供资料目录和问答状态共用的 catalog_lock
│   ├── alembic.ini                              # 配置 Alembic 迁移入口
│   ├── migrations/                              # 管理业务数据库结构
│   │   ├── env.py                               # 用应用的数据库引擎运行 Alembic 迁移
│   │   ├── script.py.mako                       # 生成迁移脚本的模板
│   │   └── versions/
│   │       └── 0001_initial_agent.py            # 定义当前业务库的初始表结构
│   ├── evaluation/                              # 运行离线问答及检索对照
│   │   ├── cases.json                           # 公开虚构课程的问答题目和检查项
│   │   ├── fixtures/                            # 公开虚构课程的资料样本
│   │   ├── run.py                               # 在临时资料库运行公开题集的模型对照
│   │   ├── fixed_rag.py                         # 实现固定 RAG 的离线问答基线
│   │   ├── real_course.py                       # 运行冻结课程的检索与问答对照
│   │   ├── course_dataset.py                    # 冻结课件快照并校验证据标注
│   │   ├── course_report.py                     # 生成盲评表、汇总报告和 LangSmith 匿名实验数据
│   │   ├── summarize.py                         # 把公开题集的运行记录汇总成 Markdown 报告
│   │   └── smoke_ollama.py                      # 用虚构工具检查本地 Ollama 模型的工具调用
│   └── tests/                                   # 确定性回归测试
│       ├── agent_fakes.py                       # 提供脚本化聊天模型和流式测试替身
│       ├── test_agent.py                        # 验证工具参数、预算、执行轨迹和引用登记
│       ├── test_natural_agent.py                # 验证检查点、摘要恢复、联网许可和失败处理
│       ├── test_conversations.py                # 验证对话持久化、SSE、取消和中断恢复
│       ├── test_courses.py                      # 验证课程接口、持久化、参数校验和 CORS
│       ├── test_documents.py                    # 验证资料版本发布、课程隔离、清理和索引恢复
│       ├── test_model_config.py                 # 验证对话与嵌入模型的服务商配置
│       ├── test_web.py                          # 用模拟网络验证网页地址检查和正文抽取
│       ├── test_course_benchmark.py             # 验证证据计分、评测隔离和匿名导出
│       └── test_repository_checks.py            # 验证仓库检查脚本对构造样例的检测
├── scripts/                                     # 本地配置和仓库维护工具
│   ├── env_config.py                            # 检查环境变量模板并同步本地 .env 的字段布局
│   └── check_repository.py                      # 检查敏感路径及可能泄漏凭据的文件和 Git 记录
└── .github/
    └── workflows/
        └── ci.yml                               # 自动检查仓库与配置，运行后端测试和前端构建
```

## 数据与一致性

业务表的核心字段、外键和应用引用见[数据库关系图](DATABASE.md)。

SQLite 保存课程、资料版本、原文片段、对话、运行事件和引用。Chroma 保存向量，课程与嵌入配置共同决定集合。资料当前可用版本由 SQLite 决定，未发布向量不参与检索。

替换资料时先处理新版本，完整成功后切换可用版本；失败则继续使用当前版本。删除业务记录时同时保存清理任务，后台回收原件和向量。

引用独立保存回答当时的内容，删除或替换原资料不会改写既有回答依据。只有已完成问答进入后续上下文；中止和失败内容保留展示。

LangGraph 用独立 SQLite 文件保存 Agent 图状态。业务库只在回答完成时提交可继续使用的检查点 ID。下一轮以该检查点为起点，补入之后完成的问答。可续接的检查点保存摘要与已发布问答。

## 运行控制

后端绑定课程范围，模型不能传入任意存储路径或选择其他课程。每段对话最多一个活动运行，工具次数、文本量与时间受限。SSE 读取持久化事件，断线重连不会重复调用模型。重启将未完成任务标为中断。

课程隔离属于业务范围控制，应用目前没有用户身份和多用户授权。使用限制见 [SECURITY.md](../SECURITY.md)。
