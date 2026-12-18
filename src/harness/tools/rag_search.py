"""rag_search: read-only hybrid semantic + BM25 + Decisions rerank locator tool for UC-02."""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from harness.rag.retriever import CodebaseRetriever
from harness.tools.base import Scope, Tool, ToolResult


class RagSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        description="Câu hỏi tự nhiên hoặc tên symbol/khái niệm cần định vị trong codebase.",
    )
    top_k: int = Field(default=5, ge=1, le=10, description="Số ứng viên tối đa cần trả về.")


class RagSearch(Tool):
    name: ClassVar[str] = "rag_search"
    description: ClassVar[str] = (
        "Tìm nhanh các đoạn code/tài liệu ứng viên theo ngữ nghĩa + tên symbol (Hybrid RAG + "
        "Decisions rerank). Trả về danh sách gợi ý gọn `path:Lstart-Lend | symbol` để bạn dùng "
        "`read_file` đọc và kiểm chứng chính xác trước khi trích dẫn."
    )
    scope: ClassVar[Scope] = Scope.READ
    input_model = RagSearchArgs

    def __init__(self, retriever: CodebaseRetriever) -> None:
        self.retriever = retriever

    def run(self, args: RagSearchArgs) -> ToolResult:
        result = self.retriever.retrieve(args.query, top_k=args.top_k, auto_sync=False)
        if not result.hits:
            return ToolResult.success("Không tìm thấy ứng viên nào trong chỉ mục RAG.")
        return ToolResult.success(result.format_hints(max_items=args.top_k))
