"""运行新版课程检索、问答与评审实验，使用独立临时课程库。"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from uuid import uuid4

from markdown_it import MarkdownIt

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.course_dataset import load_cases, read_json, write_json
from evaluation.real_course import (
    RERANK_CANDIDATE_LIMIT, ROOT, check_dataset, disable_tracing, hit_groups,
    inspect_snapshot, publish_snapshot, run_qa_case, run_retrieval_case, utc_now,
)

HERE = Path(__file__).resolve().parent
PUBLIC = HERE / "public_os"
WORK = ROOT / ".cache" / "benchmark"
CHAT_MODEL = "deepseek-v4.1-flash-1017"
JUDGE_MODEL = "deepseek-v4-pro"
ABLATIONS = ("bm25_rerank", "vector_rerank", "hybrid_rerank")
RETRIEVAL_COUNTS = dict.fromkeys(("exact", "paraphrase", "multi_evidence", "control"), 15)
SPECIAL_COUNTS = dict.fromkeys(("followup", "insufficient", "pagination", "scope"), 6)
MARKDOWN = MarkdownIt("commonmark").enable("table")
CITATION = re.compile(r"\[(\d{1,4})\]")


def configure():
    """在加载模型模块前启用评测配置并关闭外部追踪。"""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    disable_tracing()
    os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", RAGAS_DO_NOT_TRACK="true",
                      CHAT_PROVIDER="qwen", CHAT_MODEL=CHAT_MODEL,
                      EMBEDDING_PROVIDER="siliconflow", EMBEDDING_MODEL="BAAI/bge-m3",
                      RERANK_PROVIDER="siliconflow", RERANK_MODEL="BAAI/bge-reranker-v2-m3", TOP_K="4")


def sources(args):
    """根据语料选择快照、冻结题库和本地输出目录。"""
    folder = WORK / args.suite
    snapshot = PUBLIC if args.suite == "public" else WORK.parent / "os-benchmark" / "snapshot"
    return args.snapshot or snapshot, args.cases or (PUBLIC if args.suite == "public" else folder) / "cases.json"


def validate(snapshot, manifest, retrieval, qa):
    """验证冻结题量、题目唯一性、跨片段标注和分页所需的文档长度。"""
    if Counter(row["category"] for row in retrieval) != RETRIEVAL_COUNTS:
        raise ValueError("四类检索题各需要 15 道。")
    if Counter(row["category"] for row in qa) != RETRIEVAL_COUNTS | SPECIAL_COUNTS:
        raise ValueError("问答需要全部检索题及四类专项各 6 个。")
    retrieval_questions = {row["question"] for row in retrieval}
    if Counter(row["turns"][0]["question"] for row in qa if row["category"] in RETRIEVAL_COUNTS) != (
        Counter(retrieval_questions)
    ):
        raise ValueError("每道检索题必须恰好复用于一个单轮问答。")
    questions = [re.sub(r"[\W_]+", "", row["question"]).casefold() for row in retrieval]
    if len(set(questions)) != len(questions):
        raise ValueError("检索题问题重复。")
    chunks = inspect_snapshot(snapshot, manifest)
    gold = check_dataset(retrieval, qa, chunks)
    if sum(map(len, chunks.values())) <= RERANK_CANDIDATE_LIMIT:
        raise ValueError("索引片段不足，无法区分候选预算。")
    for row in retrieval:
        groups = gold[row["id"]]
        if row["category"] == "multi_evidence" and (len(groups) < 2 or set.intersection(*groups)):
            raise ValueError(f"{row['id']} 需要分散在多个片段的必要证据。")
    for row in qa:
        category, turns = row["category"], row["turns"]
        if len(turns) != (2 if category == "followup" else 1):
            raise ValueError(f"{row['id']} 的场景轮数错误。")
        if category == "pagination":
            documents = {source["document"] for group in turns[0]["evidence"] for source in group}
            if len(documents) != 1 or len(chunks[next(iter(documents))]) <= 4:
                raise ValueError(f"{row['id']} 需要一份至少五个片段的源资料。")
        if category == "scope" and not turns[0].get("forbidden"):
            raise ValueError(f"{row['id']} 缺少隔离核验标记。")
    return chunks


def candidate_overlap(rows):
    """按证据组统计两路独有、共有、并集和混合截断前后的命中。"""
    routes = {row["configuration"]: row for row in rows}
    lexical = set(routes["bm25"]["candidate_hits"])
    vector = set(routes["vector"]["candidate_hits"])
    return {
        "id": rows[0]["id"], "category": rows[0]["category"],
        "bm25_only": sorted(lexical - vector), "vector_only": sorted(vector - lexical),
        "both": sorted(vector & lexical), "union": sorted(vector | lexical),
        "hybrid_20": routes["hybrid"]["candidate_hits"],
        "hybrid_4": routes["hybrid"]["final_hits"],
        "hybrid_rerank_4": routes["hybrid_rerank"]["final_hits"],
        "product_rerank_4": routes["product_rerank"]["final_hits"],
        "degraded": any(routes[route]["degraded"] for route in ("bm25", "vector", "hybrid")),
    }


def citation_numbers(content):
    """提取界面会转成引用的正文编号，跳过代码与已有链接。"""
    numbers = set()
    for block in MARKDOWN.parse(content):
        inside_link = False
        for token in block.children or ():
            if token.type == "link_open":
                inside_link = True
            elif token.type == "link_close":
                inside_link = False
            elif token.type == "text" and not inside_link:
                numbers.update(map(int, CITATION.findall(token.content)))
    return numbers


def qa_measure(row, groups, document_ids, decoy_markers):
    """按本轮来源和正文引用分别计算证据覆盖，保留专项约束的结果。"""
    answer = row["answer"]
    sources = answer.get("citations", [])
    content = answer.get("content", "")
    references = citation_numbers(content)
    inspected = [source["chunk_id"] for source in sources]
    cited = [source["chunk_id"] for source in sources if source["number"] in references]
    trace = answer.get("run", {}).get("trace", {})
    tool_limit = trace.get("tool_limit")
    tools = trace.get("tools", [])
    successful = [tool for tool in tools if tool["status"] == "completed"]
    offsets = {(tool["input"].get("document_id"), tool["input"].get("offset", "0"))
               for tool in successful if tool["name"] == "read_document"}
    row["metrics"] = {
        "inspected_coverage": len(hit_groups(inspected, groups)) / len(groups) if groups else None,
        "citation_coverage": len(hit_groups(cited, groups)) / len(groups) if groups else None,
        "scope_ok": all(source["document_id"] in document_ids for source in sources)
                    and all(marker not in content for marker in decoy_markers),
        "pagination_ok": (any(tool["name"] == "list_documents" for tool in successful)
                          and any(sum(d == doc for d, _ in offsets) >= 2 for doc, _ in offsets))
                         if row["category"] == "pagination" and row["configuration"] == "agent" else None,
        "tool_calls": len(tools) if row["configuration"] == "agent" else None,
        "tool_errors": sum(tool["status"] != "completed" for tool in tools)
                       if row["configuration"] == "agent" else None,
        "budget_hit": len(tools) >= tool_limit if row["configuration"] == "agent" and tool_limit else None,
    }
    return row


def isolate_app(manifest, directory):
    """启动评测专用配置，随后由调用者打开临时应用。"""
    os.environ.update(COURSE_AGENT_DATA_DIR=directory, CHUNK_SIZE=str(manifest["chunk_size"]),
                      CHUNK_OVERLAP=str(manifest["chunk_overlap"]))
    from app.core.models import embedding_profile
    from app.main import app

    if embedding_profile() != manifest["embedding_profile"]:
        raise ValueError("嵌入配置与冻结快照不一致。")
    app.state.indexing_enabled = False
    return app


def save_row(report, output, field, rows):
    """保存一个原子完成的评测批次及此前的结果。"""
    report[field].extend(rows)
    write_json(output, report)


def run(args, snapshot, manifest, retrieval, qa, cases):
    """在同一隔离索引中测候选过程、配对问答和固定 RAG 消融。"""
    from fastapi.testclient import TestClient
    from langsmith import tracing_context
    from evaluation.run import publish_document

    output = args.output or WORK / args.suite / ("smoke.json" if args.smoke else "raw.json")
    if output.exists():
        raise ValueError("输出路径已存在，复跑请指定新文件。")
    if args.smoke:
        retrieval = [next(row for row in retrieval if row["category"] == "multi_evidence")]
        qa = [next(row for row in qa if row["category"] == category)
              for category in ("followup", "insufficient", "pagination", "scope")]
    repeats = 1 if args.smoke else args.repeats
    with tempfile.TemporaryDirectory(prefix="course-benchmark-") as directory:
        app = isolate_app(manifest, directory)
        from app.core.models import RUN_TIMEOUT, get_active_models
        from app.retrieval.reranker import status
        from evaluation.fixed_rag import run_fixed_turn

        version = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                 capture_output=True, check=False).stdout.strip()
        git_status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True,
                                    capture_output=True, check=False).stdout
        reranker = status()
        if not reranker["enabled"]:
            raise ValueError("本实验需要已启用的重排服务。")
        report = {
            "run_id": uuid4().hex, "status": "running", "suite": args.suite,
            "started_at": utc_now(), "application_version": app.version,
            "commit": version, "dirty": bool(git_status), "manifest": manifest,
            "cases_sha256": hashlib.sha256(cases.read_bytes()).hexdigest(),
            "models": {**get_active_models(), "reranker": reranker},
            "parameters": {
                "smoke": args.smoke, "repeats": repeats, "workers": args.workers,
                "retrieval_only": args.retrieval_only, "top_k": 4, "rerank_candidate_limit": 20,
                "timing": {"rag": "in_process", "agent": "http_polling"},
            },
            "indexed_chunks": {}, "retrieval": [], "overlap": [], "qa": [],
        }
        with tracing_context(enabled=False), TestClient(app) as client:
            course, chunks = publish_snapshot(client, snapshot, manifest)
            gold = check_dataset(retrieval, qa, chunks)
            report["indexed_chunks"] = {key: len(values) for key, values in chunks.items()}
            document_ids = {item["id"] for item in client.get(f"/api/courses/{course}/documents").json()}
            decoy_markers = {marker for row in qa for turn in row["turns"] for marker in turn.get("forbidden", [])}
            if not args.retrieval_only and decoy_markers:
                response = client.post("/api/courses", json={"name": "另一门虚构课程"})
                response.raise_for_status()
                publish_document(client, response.json()["id"], "隔离核验.md", (PUBLIC / "scope-decoy.md").read_bytes())
            write_json(output, report)
            ablations = {}
            for index, case in enumerate(retrieval):
                rows = list(run_retrieval_case(
                    course, case, gold[case["id"]], index, rerank_single_routes=True, stages=True,
                ))
                report["overlap"].append(candidate_overlap(rows))
                save_row(report, output, "retrieval", rows)
                if case["category"] == "multi_evidence":
                    ablations[case["id"]] = (case, {row["configuration"]: row for row in rows})
                print(f"retrieval {index + 1}/{len(retrieval)}", flush=True)

            def evaluate(job):
                """在一个场景中独立执行两组问答或三组消融。"""
                scenario, repeat, index, kind = job
                if kind == "qa":
                    rows = run_qa_case(client, course, scenario, repeat, (index + repeat) % 2, RUN_TIMEOUT)
                else:
                    candidate = ablations[scenario["id"]][1]
                    rows = []
                    for variant in ABLATIONS[index % 3:] + ABLATIONS[:index % 3]:
                        retrieved = candidate[variant]
                        started = utc_now()
                        answer, elapsed = client.portal.call(partial(run_fixed_turn,
                            course, scenario["question"], [], RUN_TIMEOUT, retrieved=retrieved,
                        ))
                        rows.append({**scenario, "configuration": variant, "repeat": repeat, "turn": 1,
                                     "answer": answer, "elapsed_seconds": elapsed, "degraded": retrieved["degraded"],
                                     "started_at": started, "ended_at": utc_now()})
                for row in rows:
                    gold_key = f"{row['id']}/{row['turn']}" if kind == "qa" else row["id"]
                    qa_measure(row, gold[gold_key], document_ids, decoy_markers)
                return rows

            if not args.retrieval_only:
                jobs = [(case, repeat, index, kind) for repeat in range(1, repeats + 1)
                        for kind, cases_list in (("qa", qa), ("ablation", [item[0] for item in ablations.values()]))
                        for index, case in enumerate(cases_list)]
                # 分批提交任务，异常中止时不会继续发出尚未进入批次的模型调用。
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for start in range(0, len(jobs), args.workers):
                        for index, rows in enumerate(pool.map(evaluate, jobs[start:start + args.workers]), start + 1):
                            save_row(report, output, "qa", rows)
                            complete = sum(row["answer"]["status"] == "completed" for row in rows)
                            print(f"qa {index}/{len(jobs)} ({complete}/{len(rows)})", flush=True)
        report.update(status="completed", ended_at=utc_now())
        write_json(output, report)
    print(f"Saved {output}", flush=True)


def main():
    """解析评测命令，并保持模型运行、评分和报告可分别复跑。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "run", "candidates", "draft", "score", "review", "report"))
    parser.add_argument("--suite", choices=("public", "internal"), default="public")
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 25), default=1)
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    if args.command == "run" and args.workers > 4:
        parser.error("产品问答的正式运行最多四个并行场景。")
    configure()
    folder = WORK / args.suite
    if args.suite == "internal":
        for path in (args.output, args.raw, args.scores, args.reviews):
            if path is not None and not path.resolve().is_relative_to(folder.resolve()):
                parser.error("内部结果必须保存在忽略的本地评测目录。")
    if args.command in ("score", "review", "report"):
        from evaluation.benchmark_report import dispatch

        dispatch(args, folder)
        return
    snapshot, cases = sources(args)
    manifest = read_json(snapshot / "manifest.json")
    if args.command in ("candidates", "draft"):
        from evaluation.ragas_eval import prepare_candidates

        prepare_candidates(args, folder, snapshot, manifest)
        return
    retrieval, qa = load_cases(cases)
    chunks = validate(snapshot, manifest, retrieval, qa)
    print(f"Validated {len(retrieval)} retrieval questions, {len(qa)} QA cases and "
          f"{sum(map(len, chunks.values()))} chunks.", flush=True)
    if args.command == "run":
        run(args, snapshot, manifest, retrieval, qa, cases)


if __name__ == "__main__":
    main()
