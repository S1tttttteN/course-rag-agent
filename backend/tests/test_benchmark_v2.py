"""核对公开语料、候选互补与回答证据口径。"""

from unittest import TestCase

import test_courses  # 初始化测试专用数据库和后端导入路径。

from evaluation.benchmark import PUBLIC, candidate_overlap, citation_numbers, qa_measure, validate
from evaluation.benchmark_report import paired
from evaluation.course_dataset import load_cases, read_json


class BenchmarkV2Tests(TestCase):
    """测试无需模型密钥的评测协议。"""

    def test_public_benchmark_has_frozen_cross_chunk_evidence(self):
        """冻结题库可通过分块器校验，向量前二十只覆盖部分片段。"""
        manifest = read_json(PUBLIC / "manifest.json")
        retrieval, qa = load_cases(PUBLIC / "cases.json")
        chunks = validate(PUBLIC, manifest, retrieval, qa)
        self.assertGreater(sum(map(len, chunks.values())), 40)
        self.assertEqual(len(retrieval), 60)
        self.assertEqual(len(qa), 84)

    def test_stage_overlap_exposes_lost_evidence_after_fusion(self):
        """某组证据存在于并集，仍可能在混合截断时丢失。"""
        specs = {
            "bm25": ([1, 3], [1]), "vector": ([2, 3], [2]), "hybrid": ([1, 3], [3]),
            "hybrid_rerank": ([1, 3], [1, 3]), "product_rerank": ([1, 2, 3], [1, 2, 3]),
        }
        rows = [{"id": "R01", "category": "multi_evidence", "configuration": name,
                 "candidate_hits": hits, "final_hits": final, "degraded": False}
                for name, (hits, final) in specs.items()]
        observed = candidate_overlap(rows)
        self.assertEqual((observed["bm25_only"], observed["vector_only"], observed["both"]),
                         ([1], [2], [3]))
        self.assertEqual(observed["union"], [1, 2, 3])
        self.assertEqual(observed["hybrid_rerank_4"], [1, 3])

    def test_qa_distinguishes_consulted_from_cited_and_detects_scope(self):
        """证据注册、正文引用和隔离检查独立计分。"""
        row = {"configuration": "agent", "category": "scope", "answer": {
            "content": "找到了第一条 [1]。NACRE-602",
            "citations": [{"number": 1, "document_id": "local", "chunk_id": "a"},
                          {"number": 2, "document_id": "local", "chunk_id": "b"}],
        }}
        qa_measure(row, [{"a"}, {"b"}], {"local"}, {"NACRE-602"})
        self.assertEqual(row["metrics"]["inspected_coverage"], 1)
        self.assertEqual(row["metrics"]["citation_coverage"], 0.5)
        self.assertFalse(row["metrics"]["scope_ok"])

    def test_citations_follow_the_frontend_markdown_rule(self):
        """中文紧邻引用可识别，代码块、行内代码和已有链接不参与。"""
        text = "证据[1]，后续[2]。不计`[3]`和[42](https://example.com)。\n\n```\n[5]\n```"
        self.assertEqual(citation_numbers(text), {1, 2})

    def test_paired_counts_scenarios_and_excludes_degraded_rows(self):
        """重复轮次在场景内聚合，降级导致相应轮次无法配对。"""
        rows = [
            {"id": "A", "configuration": "agent", "repeat": 1, "score": 1.0},
            {"id": "A", "configuration": "rag", "repeat": 1, "score": 0.5},
            {"id": "A", "configuration": "agent", "repeat": 2, "score": 0.0, "degraded": True},
            {"id": "A", "configuration": "rag", "repeat": 2, "score": 1.0},
            {"id": "B", "configuration": "agent", "score": 0.0},
            {"id": "B", "configuration": "rag", "score": 1.0},
        ]
        result = paired(rows, "agent", "rag", lambda row: row["score"])
        self.assertTrue(result.startswith("-0.250"))
        self.assertTrue(result.endswith("1/0/1 · 2"))
