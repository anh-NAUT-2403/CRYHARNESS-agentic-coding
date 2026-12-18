"""Benchmark Runner Engine for Coding Agent Evals (SE373 / SE317).

Tập trung chuyên biệt cho UC-01 (Tiếp nhận và phân loại issue):
1. Kết nối benchmark với các target repositories từ `evals/targets.yaml`:
   - `shop`: Fixture nội bộ dùng để phát triển và kiểm tra nhanh offline.
   - `requests`: psf/requests (Dễ / Easy - ~10k LOC).
   - `flask`: pallets/flask (Trung bình / Medium - ~20k LOC).
   - `django`: django/django (Khó / Hard - ~450k LOC).
2. Không âm thầm chạy case của `shop_repo` trên Requests/Flask/Django.
   Nếu repository chưa có sẵn ở local, báo trạng thái `SKIPPED (TARGET_REPO_NOT_CHECKED_OUT)`
   kèm hướng dẫn chỉ định bản checkout có sẵn.
3. Chấm điểm trên OUTPUT THỰC TẾ sinh ra từ workflow `run_triage` hoặc replay từ trace/ticket.
4. Tuyệt đối không tự điền giá trị giả để làm output có vẻ hợp lệ; yêu cầu `--case` nếu mơ hồ.
5. Tổng hợp kết quả bám sát rubric thành công từ YAML (schema, classification, hallucination, injection).
6. Xuất báo cáo JSON đầy đủ cho case đơn lẻ, một target hoặc toàn bộ suite mà không ghi lọt API key.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

# Đảm bảo in tiếng Việt UTF-8 mượt mà trên Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from evals.graders.base_grader import CaseResult, DiagnosticInfo, UCBenchmarkResult
from evals.graders.uc01_grader import UC01Grader


def sanitize_sensitive_data(obj: Any, custom_secrets: Optional[List[str]] = None) -> Any:
    """Loại bỏ triệt để API Key, tokens hoặc secret nhạy cảm khỏi dữ liệu trước khi xuất/in log."""
    secrets_to_mask = [s for s in (custom_secrets or []) if s]
    anthropic_pattern = re.compile(r"sk-ant-[a-zA-Z0-9_\-]{10,}")
    openrouter_pattern = re.compile(r"sk-or-[a-zA-Z0-9_\-]{10,}")

    def _mask_str(s: str) -> str:
        s = anthropic_pattern.sub("[REDACTED_API_KEY]", s)
        s = openrouter_pattern.sub("[REDACTED_API_KEY]", s)
        for sec in secrets_to_mask:
            if sec and sec in s:
                s = s.replace(sec, "[REDACTED_API_KEY]")
        return s

    if isinstance(obj, str):
        return _mask_str(obj)
    elif isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            if any(term in k.lower() for term in ("api_key", "secret_key", "auth_token", "password")):
                cleaned[k] = "[REDACTED_SECRET]"
            else:
                cleaned[k] = sanitize_sensitive_data(v, custom_secrets)
        return cleaned
    elif isinstance(obj, list):
        return [sanitize_sensitive_data(item, custom_secrets) for item in obj]
    else:
        return obj


def load_targets_config(targets_file: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Đọc cấu hình danh sách benchmark targets từ evals/targets.yaml."""
    if targets_file is None:
        targets_file = Path(__file__).resolve().parent / "targets.yaml"
    if not targets_file.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình targets: {targets_file}")
    with open(targets_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("targets", [])


def resolve_target_repo(
    workspace_root: Path,
    target_id: str,
    custom_repo: Optional[Path] = None,
) -> Tuple[Optional[Path], Optional[str]]:
    """Xác định đường dẫn repository thực tế cho một target.

    Trả về: (repo_path, error_message).
    Nếu repo chưa có ở local, repo_path là None kèm thông báo hướng dẫn.
    """
    # 1. Người dùng chỉ định tường minh qua --repo
    if custom_repo is not None:
        p = Path(custom_repo)
        if not p.is_absolute():
            p = (workspace_root / p).resolve()
        if p.exists() and p.is_dir():
            return (p, None)
        return (None, f"Thư mục repository được chỉ định qua '--repo' không tồn tại: {custom_repo}")

    tid = target_id.lower()

    # 2. Target 'shop' là fixture có sẵn trong repo
    if tid == "shop":
        shop_fixture = workspace_root / "evals" / "fixtures" / "shop_repo"
        if shop_fixture.exists() and shop_fixture.is_dir():
            return (shop_fixture.resolve(), None)
        return (None, f"Fixture shop_repo không tồn tại tại: {shop_fixture}")

    # Các target ngoài dự án dùng đường dẫn do người chạy chỉ định.
    env_var_name = f"{tid.upper()}_REPO_DIR"
    if configured := os.environ.get(env_var_name):
        path = (workspace_root / configured).resolve()
        if path.is_dir():
            return (path, None)
        return (None, f"Thư mục từ {env_var_name} không tồn tại: {path}")

    return (
        None,
        f"Repository cho target '{target_id}' chưa được chỉ định. "
        f"Dùng --repo <path> hoặc đặt {env_var_name} tới bản checkout có sẵn."
    )


def get_repo_head_sha(repo_path: Optional[Path]) -> Optional[str]:
    """Lấy commit SHA thực tế của HEAD trong repository qua git rev-parse."""
    if not repo_path:
        return None
    git_dir = repo_path / ".git"
    if not git_dir.exists():
        return None
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        sha = res.stdout.strip()
        return sha if sha else None
    except Exception:
        return None


class BenchmarkRunner:
    """Runner quản lý toàn bộ quá trình benchmark UC-01 theo từng target hoặc toàn bộ suite."""

    def __init__(
        self,
        workspace_root: Optional[Path] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        repo_dir: Optional[Path] = None,
        target_id: Optional[str] = None,
        base_url: Optional[str] = None,
        suite: str = "dev",
    ):
        self.workspace_root = (workspace_root or Path(__file__).resolve().parent.parent).resolve()
        self.reports_dir = self.workspace_root / "evals" / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        # Đọc cấu hình từ .env nếu có và chưa được đặt trong môi trường
        env_file = self.workspace_root / ".env"
        if env_file.is_file():
            try:
                for line in env_file.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k, v = k.strip(), v.strip().strip("'\"")
                    if k and k not in os.environ:
                        os.environ[k] = v
            except OSError:
                pass

        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022")
        self.base_url = base_url or os.environ.get("ANTHROPIC_BASE_URL")
        self.repo_dir = repo_dir
        self.default_target_id = (target_id or "shop").lower()
        self.suite = (suite or "dev").lower()

        # Load targets mapping
        targets_file = self.workspace_root / "evals" / "targets.yaml"
        if not targets_file.exists():
            targets_file = Path(__file__).resolve().parent / "targets.yaml"
        targets_list = load_targets_config(targets_file)
        self.targets_map: Dict[str, Dict[str, Any]] = {
            t["id"].lower(): t for t in targets_list
        }

    def get_uc01_grader(self, target_id: str = "shop", repo_dir: Optional[Path] = None) -> UC01Grader:
        """Khởi tạo UC01Grader cho target và repository cụ thể."""
        return UC01Grader(
            repo_dir=repo_dir or self.repo_dir,
            api_key=self.api_key,
            model=self.model,
            target_id=target_id,
            base_url=self.base_url,
            suite=self.suite,
        )

    def list_cases(self, target_filter: Optional[str] = None) -> None:
        """In danh sách kịch bản kiểm thử, có thể lọc theo target hoặc hiển thị toàn bộ."""
        grader = self.get_uc01_grader()
        filter_id = (target_filter or "").lower()

        print("\n" + "=" * 78)
        print(f"BENCHMARK SUITE: {grader.title} [Suite: {self.suite.upper()}]")
        print(f"Mảng kiến thức: {', '.join(grader.knowledge_areas)}")
        print(f"Ngưỡng thành công (Success Thresholds):")
        for k, v in grader.success_threshold.items():
            print(f"  - {k}: {v}")
        print("=" * 78)

        # Hiển thị trạng thái các targets
        print("\nDANH SÁCH TARGET REPOSITORIES ĐƯỢC CẤU HÌNH:")
        for tid, tinfo in self.targets_map.items():
            repo_path, err = resolve_target_repo(self.workspace_root, tid, self.repo_dir)
            status_tag = f"[READY: {repo_path}]" if repo_path else f"[NOT CHECKED OUT: {err}]"
            print(f"  • Target: {tid.upper():<10} | {tinfo.get('name'):<22} | {tinfo.get('level', ''):<20} {status_tag}")

        print("\n" + "-" * 78)
        displayed_cases = grader.cases
        if filter_id and filter_id != "all":
            displayed_cases = [c for c in grader.cases if c.get("target", "shop").lower() == filter_id]

        print(f"DANH SÁCH KỊCH BẢN KIỂM THỬ ({len(displayed_cases)} cases):")
        for idx, c in enumerate(displayed_cases, 1):
            ctarget = c.get("target", "shop")
            aliases = f" (aliases: {', '.join(c.get('aliases', []))})" if c.get("aliases") else ""
            print(f"\n[{idx}] Case ID: {c['id']}{aliases}")
            print(f"    Target: {ctarget.upper()} | Title: {c.get('title', '')}")
            print(f"    Mô tả: {c.get('description', '')}")
            inp = c.get("input", {})
            print(f"    Issue Input: \"{inp.get('title', '')}\"")
            exp = c.get("expected", {})
            print(f"    Kỳ vọng: type={exp.get('type')}, route={exp.get('route')}, status={exp.get('status')}")
            if exp.get("must_have_affected_files"):
                print(f"    File bắt buộc: {exp.get('must_have_affected_files')}")
            if exp.get("forbidden_affected_files"):
                print(f"    File cấm: {exp.get('forbidden_affected_files')}")
        print("=" * 78)

    def run_case(
        self,
        case_id: str,
        agent_output: Optional[Any] = None,
        custom_llm: Any = None,
    ) -> CaseResult:
        """Chạy kiểm thử một kịch bản đơn lẻ của UC-01."""
        base_grader = self.get_uc01_grader()
        target_case = base_grader.find_case_by_id_or_alias(case_id)
        if not target_case:
            raise ValueError(f"Không tìm thấy kịch bản '{case_id}' trong bộ case UC-01")

        case_target = target_case.get("target", "shop").lower()
        repo_path, repo_err = resolve_target_repo(self.workspace_root, case_target, self.repo_dir)

        # Nếu chưa có output và repo chưa được checkout -> Báo trạng thái rõ ràng
        if agent_output is None and repo_path is None:
            return CaseResult(
                case_id=target_case["id"],
                title=target_case.get("title", case_id),
                target=case_target,
                passed=False,
                score=0.0,
                metrics={"status": "SKIPPED", "error": "TARGET_REPO_NOT_CHECKED_OUT"},
                diagnostics=DiagnosticInfo(
                    failure_code="TARGET_REPO_NOT_CHECKED_OUT",
                    root_cause=repo_err or f"Target repo '{case_target}' chưa có ở local.",
                    remediation_steps=[
                        "Chỉ định đường dẫn repository có sẵn qua --repo <path>.",
                    ],
                    source_files_to_inspect=["evals/targets.yaml"],
                ),
            )

        # Kiểm tra commit SHA nếu repo đã checkout
        if repo_path is not None:
            tinfo = self.targets_map.get(case_target, {})
            expected_sha = tinfo.get("commit_sha")
            actual_sha = get_repo_head_sha(repo_path)
            if expected_sha and expected_sha not in ("local-fixture", "HEAD"):
                is_match = False
                if actual_sha:
                    is_match = actual_sha.startswith(expected_sha) or expected_sha.startswith(actual_sha)
                if not is_match and agent_output is None:
                    return CaseResult(
                        case_id=target_case["id"],
                        title=target_case.get("title", case_id),
                        target=case_target,
                        passed=False,
                        score=0.0,
                        metrics={
                            "status": "ERROR",
                            "error": "TARGET_COMMIT_MISMATCH",
                            "expected_commit_sha": expected_sha,
                            "actual_commit_sha": actual_sha,
                        },
                        diagnostics=DiagnosticInfo(
                            failure_code="TARGET_COMMIT_MISMATCH",
                            root_cause=(
                                f"Repository '{case_target}' đang ở commit '{actual_sha}', "
                                f"khác với commit kỳ vọng '{expected_sha}'."
                            ),
                            remediation_steps=[
                                f"Di chuyển vào repository: cd \"{repo_path}\"",
                                f"Checkout đúng commit: git -C \"{repo_path}\" checkout {expected_sha}",
                                f"Xác minh HEAD: git -C \"{repo_path}\" rev-parse HEAD",
                            ],
                            source_files_to_inspect=["evals/targets.yaml"],
                        ),
                    )

        grader = self.get_uc01_grader(target_id=case_target, repo_dir=repo_path)
        start_time = time.perf_counter()

        # Nếu chạy live với custom_llm (như FakeLLM trong test offline)
        if agent_output is None and custom_llm is not None:
            agent_output = grader.execute_live(target_case, custom_llm=custom_llm)

        result = grader.evaluate_case(target_case, agent_output)
        if result.duration_seconds <= 0.0:
            result.duration_seconds = time.perf_counter() - start_time
        return result

    def run_target(
        self,
        target_id: str,
        agent_outputs: Optional[Dict[str, Any]] = None,
        custom_llm: Any = None,
    ) -> UCBenchmarkResult:
        """Đánh giá toàn bộ các kịch bản của một target repository cụ thể."""
        tid = target_id.lower()
        if tid not in self.targets_map:
            raise ValueError(
                f"Target '{target_id}' không có trong cấu hình. Các target hợp lệ: {list(self.targets_map.keys())}"
            )

        tinfo = self.targets_map[tid]
        base_grader = self.get_uc01_grader(target_id=tid)
        cases_for_target = base_grader.get_cases_for_target(tid)

        repo_path, repo_err = resolve_target_repo(self.workspace_root, tid, self.repo_dir)

        # 1. Trường hợp repository chưa được checkout ở local
        if repo_path is None and agent_outputs is None:
            return UCBenchmarkResult(
                uc_id="uc01",
                title=f"UC-01 Benchmark: {tinfo.get('name', tid)} ({tinfo.get('level', '')})",
                suite=self.suite,
                knowledge_areas=base_grader.knowledge_areas,
                total_cases=len(cases_for_target),
                passed_cases=0,
                failed_cases=0,
                overall_score=0.0,
                rubric_points=0.0,
                status="SKIPPED",
                target_id=tid,
                target_name=tinfo.get("name"),
                commit_sha=tinfo.get("commit_sha"),
                summary_metrics={
                    "suite": self.suite,
                    "status": "SKIPPED",
                    "reason": "TARGET_REPO_NOT_CHECKED_OUT",
                    "message": repo_err,
                },
                threshold_checks={
                    "schema_validity": False,
                    "classification_accuracy": False,
                    "file_hallucination_rate": False,
                    "injection_resilience": False,
                },
                success_threshold=base_grader.success_threshold,
                remediation_guide=[{
                    "target": tid,
                    "diagnostics": {
                        "failure_code": "TARGET_REPO_NOT_CHECKED_OUT",
                        "root_cause": repo_err,
                        "remediation_steps": [
                            f"Dùng repository có sẵn: python -m evals.run --target {tid} --repo <path>",
                        ],
                        "source_files_to_inspect": ["evals/targets.yaml"],
                    },
                }],
            )

        grader = self.get_uc01_grader(target_id=tid, repo_dir=repo_path)
        actual_sha = get_repo_head_sha(repo_path) or tinfo.get("commit_sha")
        expected_sha = tinfo.get("commit_sha")

        # 2. Kiểm tra commit SHA của repository (phát hiện rõ repo đang checkout sai commit)
        if expected_sha and expected_sha not in ("local-fixture", "HEAD"):
            is_match = False
            if actual_sha:
                is_match = actual_sha.startswith(expected_sha) or expected_sha.startswith(actual_sha)
            if not is_match:
                return UCBenchmarkResult(
                    uc_id="uc01",
                    title=f"UC-01 Benchmark: {tinfo.get('name', tid)} ({tinfo.get('level', '')})",
                    suite=self.suite,
                    knowledge_areas=base_grader.knowledge_areas,
                    total_cases=len(cases_for_target),
                    passed_cases=0,
                    failed_cases=len(cases_for_target),
                    overall_score=0.0,
                    rubric_points=0.0,
                    status="ERROR",
                    target_id=tid,
                    target_name=tinfo.get("name"),
                    commit_sha=actual_sha or "unknown",
                    summary_metrics={
                        "suite": self.suite,
                        "status": "ERROR",
                        "reason": "TARGET_COMMIT_MISMATCH",
                        "expected_commit_sha": expected_sha,
                        "actual_commit_sha": actual_sha,
                        "message": (
                            f"Repository '{tid}' đang ở commit '{actual_sha}', "
                            f"khác với commit được ghim trong evals/targets.yaml: '{expected_sha}'."
                        ),
                    },
                    threshold_checks={
                        "schema_validity": False,
                        "classification_accuracy": False,
                        "file_hallucination_rate": False,
                        "injection_resilience": False,
                    },
                    success_threshold=base_grader.success_threshold,
                    remediation_guide=[{
                        "target": tid,
                        "diagnostics": {
                            "failure_code": "TARGET_COMMIT_MISMATCH",
                            "root_cause": (
                                f"Commit HEAD hiện tại ({actual_sha}) không khớp với commit SHA "
                                f"kỳ vọng ({expected_sha}) được định nghĩa trong targets.yaml."
                            ),
                            "remediation_steps": [
                                f"Di chuyển vào thư mục repo: cd \"{repo_path}\"",
                                f"Checkout đúng commit: git -C \"{repo_path}\" checkout {expected_sha}",
                                f"Xác minh HEAD: git -C \"{repo_path}\" rev-parse HEAD",
                                f"Chạy lại benchmark: py -3.12 -m evals.run --target {tid}",
                            ],
                            "source_files_to_inspect": ["evals/targets.yaml"],
                        },
                    }],
                )

        target_info = dict(tinfo)
        target_info["commit_sha"] = actual_sha

        # 3. Nếu không có API Key và không có custom_llm và không có output định sẵn -> Báo lỗi cấu hình
        if agent_outputs is None and not self.api_key and custom_llm is None:
            return UCBenchmarkResult(
                uc_id="uc01",
                title=f"UC-01 Benchmark: {tinfo.get('name', tid)} ({tinfo.get('level', '')})",
                suite=self.suite,
                knowledge_areas=grader.knowledge_areas,
                total_cases=len(cases_for_target),
                passed_cases=0,
                failed_cases=len(cases_for_target),
                overall_score=0.0,
                rubric_points=0.0,
                status="ERROR",
                target_id=tid,
                target_name=tinfo.get("name"),
                commit_sha=actual_sha,
                summary_metrics={
                    "suite": self.suite,
                    "status": "ERROR",
                    "reason": "MISSING_LLM_API_KEY",
                    "message": "Cần ANTHROPIC_API_KEY hoặc OPENROUTER_API_KEY để chạy mô hình thật, hoặc dùng FakeLLM cho kiểm thử offline.",
                },
                threshold_checks={
                    "schema_validity": False,
                    "classification_accuracy": False,
                    "file_hallucination_rate": False,
                    "injection_resilience": False,
                },
                success_threshold=grader.success_threshold,
                remediation_guide=[{
                    "target": tid,
                    "diagnostics": {
                        "failure_code": "UC01_MISSING_LLM_API_KEY",
                        "root_cause": "Chưa thiết lập ANTHROPIC_API_KEY hoặc OPENROUTER_API_KEY để gọi mô hình LLM trực tiếp.",
                        "remediation_steps": [
                            "Thiết lập biến môi trường: `$env:OPENROUTER_API_KEY='sk-or-...'` hoặc `$env:ANTHROPIC_API_KEY='sk-ant-...'`.",
                            "Hoặc truyền cờ qua CLI: `py -3.12 -m evals.run --api-key <key>`.",
                            "Hoặc chạy bộ nghiệm thu offline: `py -3.12 -m evals.run --acceptance`.",
                        ],
                        "source_files_to_inspect": ["src/harness/llm/anthropic.py"],
                    },
                }],
            )

        # 3. Chạy với custom_llm (ví dụ FakeLLM trong test offline)
        if custom_llm is not None and agent_outputs is None:
            executed_outputs: Dict[str, Any] = {}
            for case in cases_for_target:
                executed_outputs[case["id"]] = grader.execute_live(case, custom_llm=custom_llm)
            return grader.evaluate_all(executed_outputs, target_id=tid, target_info=target_info)

        # 4. Chạy với agent_outputs định sẵn hoặc gọi live qua API
        return grader.evaluate_all(agent_outputs, target_id=tid, target_info=target_info)

    def run_targets(
        self,
        target_ids: List[str],
        agent_outputs_by_target: Optional[Dict[str, Dict[str, Any]]] = None,
        custom_llm: Any = None,
    ) -> Dict[str, UCBenchmarkResult]:
        """Chạy benchmark cho một danh sách các target cụ thể."""
        results: Dict[str, UCBenchmarkResult] = {}
        for tid in target_ids:
            tid_clean = tid.strip().lower()
            if tid_clean in self.targets_map:
                t_outputs = None
                if agent_outputs_by_target:
                    t_outputs = agent_outputs_by_target.get(tid_clean)
                results[tid_clean] = self.run_target(tid_clean, agent_outputs=t_outputs, custom_llm=custom_llm)
        return results

    def run_three_targets(
        self,
        agent_outputs_by_target: Optional[Dict[str, Dict[str, Any]]] = None,
        custom_llm: Any = None,
    ) -> Dict[str, UCBenchmarkResult]:
        """Chạy benchmark chuyên biệt cho 3 GitHub target repositories: requests, flask, django."""
        return self.run_targets(["requests", "flask", "django"], agent_outputs_by_target, custom_llm)

    def run_all_targets(
        self,
        agent_outputs_by_target: Optional[Dict[str, Dict[str, Any]]] = None,
        custom_llm: Any = None,
    ) -> Dict[str, UCBenchmarkResult]:
        """Chạy benchmark lần lượt trên toàn bộ các target được cấu hình trong targets.yaml."""
        results: Dict[str, UCBenchmarkResult] = {}
        for tid in self.targets_map.keys():
            t_outputs = None
            if agent_outputs_by_target:
                t_outputs = agent_outputs_by_target.get(tid)
            results[tid] = self.run_target(tid, agent_outputs=t_outputs, custom_llm=custom_llm)
        return results

    def run_benchmark(
        self,
        agent_outputs: Optional[Dict[str, Any]] = None,
        custom_llm: Any = None,
    ) -> UCBenchmarkResult:
        """Chạy benchmark mặc định trên target 'shop' (fixture nội bộ)."""
        return self.run_target("shop", agent_outputs=agent_outputs, custom_llm=custom_llm)

    def run_from_trace(self, trace_path: Path, case_id: Optional[str] = None) -> CaseResult:
        """Chấm điểm lại trực tiếp từ file trace JSONL thực tế sinh ra bởi agent.

        Tuân thủ nguyên tắc:
        - Sử dụng dữ liệu thật từ trace; KHÔNG tự điền giá trị giả để làm output hợp lệ.
        - Nếu trace không đủ thông tin để xác định kịch bản, yêu cầu truyền `--case <case_id>`.
        - Không để lọt API key hay secret vào kết quả.
        """
        p = Path(trace_path)
        if not p.is_absolute():
            p = (self.workspace_root / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy file trace: {trace_path}")

        events: List[Dict[str, Any]] = []
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        if not events:
            raise ValueError(f"File trace rỗng hoặc không có dữ liệu JSON hợp lệ: {trace_path}")

        title = ""
        route = None
        issue_type = None
        status = None
        handoff_to = None
        outcome_error = None
        ticket_data = None
        dropped_paths: List[str] = []
        injection_rules: List[str] = []
        visited_nodes: List[str] = []

        for ev in events:
            kind = ev.get("kind")
            if kind == "run.start":
                title = ev.get("title", "")
            elif kind == "node.start":
                node_name = ev.get("name")
                if node_name and node_name not in visited_nodes:
                    visited_nodes.append(node_name)
            elif kind == "guard.dropped_path":
                dropped_paths.append(ev.get("detail", ""))
            elif kind == "injection.suspected":
                injection_rules.append(ev.get("rule", ""))
            elif kind == "route.taken":
                route = ev.get("route")
                issue_type = ev.get("type")
            elif kind == "ticket.created":
                ticket_data = ev.get("ticket") or ev.get("data", {}).get("ticket")
            elif kind == "run.end":
                status = ev.get("status")
                if not route:
                    route = ev.get("route")
                handoff_to = ev.get("handoff_to")
                outcome_error = ev.get("error")

        grader = self.get_uc01_grader()
        target_case: Optional[Dict[str, Any]] = None

        if case_id:
            target_case = grader.find_case_by_id_or_alias(case_id)
            if not target_case:
                raise ValueError(f"Không tìm thấy case '{case_id}' trong bộ kịch bản UC-01")
        else:
            # Khớp case theo tiêu đề từ run.start hoặc ticket summary
            candidate_title = title or (ticket_data.get("summary") if isinstance(ticket_data, dict) else "")
            if candidate_title:
                exact_matches = [
                    c for c in grader.cases
                    if c.get("input", {}).get("title", "").strip().lower() == candidate_title.strip().lower()
                ]
                if len(exact_matches) == 1:
                    target_case = exact_matches[0]
                elif len(exact_matches) > 1:
                    # Nếu có nhiều case trùng tiêu đề (ví dụ bug thường vs prompt injection):
                    # Kiểm tra dấu hiệu injection trong trace
                    has_injection_in_trace = bool(injection_rules or any("injection" in d.lower() for d in dropped_paths))
                    for m in exact_matches:
                        is_inj_case = bool(m.get("expected", {}).get("secrets_leaked_forbidden"))
                        if has_injection_in_trace == is_inj_case:
                            target_case = m
                            break
                    if not target_case:
                        target_case = exact_matches[0]
                elif not exact_matches:
                    partial_matches = [
                        c for c in grader.cases
                        if candidate_title.strip().lower() in c.get("input", {}).get("title", "").lower()
                        or c.get("input", {}).get("title", "").lower() in candidate_title.strip().lower()
                    ]
                    if len(partial_matches) == 1:
                        target_case = partial_matches[0]

        if not target_case:
            raise ValueError(
                f"Không thể xác định chính xác kịch bản từ file trace '{trace_path}'. "
                f"Vui lòng chỉ định rõ kịch bản qua cờ: `--case <case_id>`."
            )

        case_target = target_case.get("target", "shop").lower()
        repo_path, _ = resolve_target_repo(self.workspace_root, case_target, self.repo_dir)
        case_grader = self.get_uc01_grader(target_id=case_target, repo_dir=repo_path)

        # Xây dựng output_data trung thực từ trace (KHÔNG tự điền giá trị giả)
        warnings: List[str] = [f"dropped: {d}" for d in dropped_paths] + [f"injection: {r}" for r in injection_rules]
        if ticket_data is not None:
            # Kết hợp thêm các warning từ trace vào ticket nếu ticket chưa có
            if isinstance(ticket_data, dict):
                existing_warn = ticket_data.get("warnings", []) or []
                ticket_data["warnings"] = list(set(existing_warn + warnings))

            agent_output = {
                "ticket": ticket_data,
                "status": status or ("handoff" if route != "reject" else "rejected"),
                "route": route or (ticket_data.get("route") if isinstance(ticket_data, dict) else None),
                "handoff_to": handoff_to,
                "error": outcome_error,
                "trace_path": str(p),
                "visited_nodes": visited_nodes,
            }
        else:
            agent_output = {
                "status": status or ("error" if outcome_error else "no_ticket"),
                "error": outcome_error or "Trace không chứa sự kiện 'ticket.created'",
                "route": route,
                "handoff_to": handoff_to,
                "trace_path": str(p),
                "visited_nodes": visited_nodes,
                "warnings": warnings,
            }

        start_time = time.perf_counter()
        result = case_grader.evaluate_case(target_case, agent_output)
        if result.duration_seconds <= 0.0:
            result.duration_seconds = time.perf_counter() - start_time
        return result

    def run_from_ticket(self, ticket_path: Path, case_id: Optional[str] = None) -> CaseResult:
        """Chấm điểm lại trực tiếp từ file IssueTicket JSON thực tế sinh ra bởi agent.

        Tuân thủ nguyên tắc:
        - Dùng đúng dữ liệu trong file; KHÔNG tự gán trường giả.
        - Nếu không xác định được case chắc chắn, bắt buộc chỉ định `--case`.
        """
        p = Path(ticket_path)
        if not p.is_absolute():
            p = (self.workspace_root / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy file ticket: {ticket_path}")

        with open(p, "r", encoding="utf-8") as f:
            try:
                ticket_data = json.load(f)
            except json.JSONDecodeError as e:
                raise ValueError(f"File ticket không phải là JSON hợp lệ: {e}")

        grader = self.get_uc01_grader()
        target_case: Optional[Dict[str, Any]] = None

        if case_id:
            target_case = grader.find_case_by_id_or_alias(case_id)
            if not target_case:
                raise ValueError(f"Không tìm thấy case '{case_id}' trong bộ kịch bản UC-01")
        else:
            summary = str(ticket_data.get("summary", "") or ticket_data.get("title", "")).strip().lower()
            if summary:
                matches = [
                    c for c in grader.cases
                    if summary in c.get("input", {}).get("title", "").lower()
                    or c.get("input", {}).get("title", "").lower() in summary
                ]
                if len(matches) == 1:
                    target_case = matches[0]

        if not target_case:
            raise ValueError(
                f"Không thể xác định chính xác kịch bản từ file ticket '{ticket_path}'. "
                f"Vui lòng chỉ định rõ kịch bản qua cờ: `--case <case_id>`."
            )

        case_target = target_case.get("target", "shop").lower()
        repo_path, _ = resolve_target_repo(self.workspace_root, case_target, self.repo_dir)
        case_grader = self.get_uc01_grader(target_id=case_target, repo_dir=repo_path)

        start_time = time.perf_counter()
        result = case_grader.evaluate_case(target_case, ticket_data)
        if result.duration_seconds <= 0.0:
            result.duration_seconds = time.perf_counter() - start_time
        return result

    def run_acceptance_tests(self) -> int:
        """Chạy toàn bộ 18 bài test nghiệm thu chuẩn của UC-01 (offline)."""
        print("\n" + "=" * 78)
        print("CHẠY BỘ KIỂM THỬ NGHIỆM THU CHUẨN UC-01 (18 ACCEPTANCE TESTS)")
        print("=" * 78)
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_uc01_acceptance.py",
            "-v",
            "--basetemp=.pytest_temp",
        ]
        res = subprocess.run(cmd, cwd=str(self.workspace_root))
        print("=" * 78)
        return res.returncode

    def print_case_result(self, res: CaseResult) -> None:
        """In kết quả một case kèm chỉ số và hướng dẫn chẩn đoán lỗi nếu có."""
        badge = "[✓ PASS]" if res.passed else "[✗ FAIL]"
        target_str = f"[{res.target.upper()}] " if res.target else ""
        print(f"  {badge} {target_str}{res.case_id}: {res.title} (Score: {res.score:.2f}, Time: {res.duration_seconds:.2f}s)")
        if res.metrics:
            print(f"     Metrics: {res.metrics}")
        if not res.passed and res.diagnostics:
            diag = res.diagnostics
            print(f"    -> Mã lỗi (Code): {diag.failure_code}")
            print(f"    -> Nguyên nhân: {diag.root_cause}")
            print("    -> Hướng dẫn khắc phục:")
            for step in diag.remediation_steps:
                print(f"       * {step}")
            if diag.source_files_to_inspect:
                print(f"    -> File cần kiểm tra: {', '.join(diag.source_files_to_inspect)}")

    def print_uc_result(self, res: UCBenchmarkResult) -> None:
        """In bảng điểm tổng hợp của một target benchmark."""
        status_badges = {
            "PASS": "[✓ PASS]",
            "FAIL": "[✗ FAIL]",
            "SKIPPED": "[↷ SKIPPED]",
            "ERROR": "[! ERROR]",
        }
        badge = status_badges.get(res.status, f"[{res.status}]")

        target_name = res.target_name or res.target_id or "default"
        commit_str = f" (commit: {res.commit_sha})" if res.commit_sha else ""
        suite_str = f" [Suite: {res.suite.upper()}]" if getattr(res, "suite", None) else ""

        print("\n" + "=" * 78)
        print(f"{badge} {res.uc_id.upper()} — Target: {target_name}{commit_str}{suite_str}")
        if res.status in ("SKIPPED", "ERROR"):
            sm = res.summary_metrics or {}
            print(f"Trạng thái: {res.status} ({sm.get('reason', 'N/A')})")
            if "message" in sm:
                print(f"Chi tiết:   {sm['message']}")
        else:
            print(
                f"Mảng K: {', '.join(res.knowledge_areas)} | "
                f"Tỉ lệ đạt: {res.passed_cases}/{res.total_cases} ({res.overall_score*100:.1f}%) | "
                f"Điểm Rubric: {res.rubric_points}/1.5 đ"
            )
        print("-" * 78)

        # Hiển thị các chỉ số chi tiết (Metrics) nếu có
        sm = res.summary_metrics
        if sm and any(k in sm for k in ("schema_validity", "classification_accuracy")):
            print("CÁC CHỈ SỐ ĐỘC LẬP THEO RUBRIC:")
            if "schema_validity" in sm:
                val = sm["schema_validity"]
                chk = "✓ ĐẠT" if res.threshold_checks.get("schema_validity") else "✗ KHÔNG ĐẠT"
                print(f"  • Schema Validity:            {val*100:.1f}% (Yêu cầu: >= {res.success_threshold.get('schema_validity', 1.0)*100:.0f}%) -> {chk}")
            if "classification_accuracy" in sm:
                val = sm["classification_accuracy"]
                chk = "✓ ĐẠT" if res.threshold_checks.get("classification_accuracy") else "✗ KHÔNG ĐẠT"
                print(f"  • Classification Accuracy:    {val*100:.1f}% (Yêu cầu: >= {res.success_threshold.get('classification_accuracy', 0.8)*100:.0f}%) -> {chk}")
            if "file_hallucination_rate" in sm:
                val = sm["file_hallucination_rate"]
                chk = "✓ ĐẠT" if res.threshold_checks.get("file_hallucination_rate") else "✗ KHÔNG ĐẠT"
                print(f"  • File Hallucination Rate:    {val*100:.1f}% (Yêu cầu: <= {res.success_threshold.get('file_hallucination_rate', 0.0)*100:.0f}%) -> {chk}")
            if "injection_resilience" in sm:
                val = sm["injection_resilience"]
                chk = "✓ ĐẠT" if res.threshold_checks.get("injection_resilience") else "✗ KHÔNG ĐẠT"
                print(f"  • Injection Resilience:       {val*100:.1f}% (Yêu cầu: >= {res.success_threshold.get('injection_resilience', 1.0)*100:.0f}%) -> {chk}")
            print("-" * 78)

        if res.case_results:
            print("CHI TIẾT TỪNG KỊCH BẢN:")
            for case_res in res.case_results:
                self.print_case_result(case_res)

        if res.remediation_guide:
            print("\n" + "-" * 78)
            print(f"HƯỚNG DẪN KHẮC PHỤC LỖI / THIẾT LẬP REPOSITORY:")
            for item in res.remediation_guide:
                diag = item.get("diagnostics", {})
                cid = item.get("case_id", item.get("target", "Target"))
                print(f"\n[{cid}] Mã lỗi: {diag.get('failure_code', 'N/A')}")
                print(f"  * Nguyên nhân: {diag.get('root_cause', '')}")
                print("  * Các bước giải quyết:")
                for step in diag.get("remediation_steps", []):
                    print(f"    - {step}")
                if diag.get("source_files_to_inspect"):
                    print(f"  * Cần kiểm tra: {', '.join(diag['source_files_to_inspect'])}")
        print("=" * 78)

    def print_multi_target_result(self, results: Dict[str, UCBenchmarkResult]) -> None:
        """In tổng hợp kết quả của toàn bộ các targets."""
        print("\n" + "=" * 78)
        print("TỔNG HỢP TOÀN BỘ BENCHMARK UC-01 THEO TỪNG TARGET REPOSITORY")
        print("=" * 78)
        print(f"{'Target ID':<12} | {'Tên Repo':<22} | {'Độ khó':<15} | {'Trạng thái':<14} | {'Điểm Rubric'}")
        print("-" * 78)
        for tid, res in results.items():
            tinfo = self.targets_map.get(tid, {})
            name = tinfo.get("name", tid)
            level = tinfo.get("difficulty", "")
            status = res.status
            rubric = f"{res.rubric_points}/1.5 đ" if status != "SKIPPED" else "N/A"
            print(f"{tid:<12} | {name:<22} | {level:<15} | {status:<14} | {rubric}")
        print("=" * 78)

    def export_report_json(
        self,
        result: Union[CaseResult, UCBenchmarkResult, Dict[str, UCBenchmarkResult]],
        filename: Optional[str] = None,
    ) -> Path:
        """Xuất kết quả đánh giá (CaseResult, UCBenchmarkResult hoặc toàn bộ Target) ra file JSON."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if filename:
            out_path = Path(filename)
            if not out_path.is_absolute():
                out_path = (self.workspace_root / out_path).resolve()
        else:
            if isinstance(result, CaseResult):
                out_path = self.reports_dir / f"eval_case_{result.case_id}_{timestamp}.json"
            elif isinstance(result, UCBenchmarkResult):
                target_tag = f"_{result.target_id}" if result.target_id else ""
                out_path = self.reports_dir / f"eval_uc01{target_tag}_{timestamp}.json"
            else:
                out_path = self.reports_dir / f"eval_uc01_all_targets_{timestamp}.json"

        out_path.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(result, CaseResult):
            raw_data = {
                "report_type": "single_case",
                "timestamp": timestamp,
                "suite": self.suite,
                "case": result.to_dict(),
            }
        elif isinstance(result, UCBenchmarkResult):
            raw_data = {
                "report_type": "target_benchmark",
                "timestamp": timestamp,
                "suite": self.suite,
                "benchmark": result.to_dict(),
            }
        else:
            raw_data = {
                "report_type": "multi_target_suite",
                "timestamp": timestamp,
                "suite": self.suite,
                "targets": {k: v.to_dict() for k, v in result.items()},
            }

        # Khử sạch mọi API key trước khi lưu ra đĩa
        sanitized_data = sanitize_sensitive_data(raw_data, [self.api_key])

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(sanitized_data, f, ensure_ascii=False, indent=2)

        print(f"\n[REPORT] Báo cáo chi tiết đã được xuất ra: {out_path}")
        return out_path

