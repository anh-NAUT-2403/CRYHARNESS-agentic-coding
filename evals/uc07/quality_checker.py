"""AST-based Test Quality Checker for UC7 (Unit Test Generator & Evaluation).

Kiểm tra tự động để:
- Loại bỏ test rỗng (pass, ellipsis, docstring only).
- Loại bỏ test chỉ có assertion vô nghĩa (assert True, assert 1 == 1, assert not False).
- Ràng buộc assertion với hàm đích:
  + Xác minh assertion kiểm tra kết quả trả về của hàm đích, hoặc
  + Ngoại lệ (pytest.raises) được ném từ chính hàm đích.
- Loại trừ assertion nằm trong hàm con (inner helper) không được gọi trong test.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TestAnalysis:
    name: str
    is_valid: bool
    rejection_reason: str = ""
    rejection_code: str = ""
    calls_target: bool = False
    has_exception_check: bool = False
    has_value_assertion: bool = False
    lineno: int = 0
    raw_source: str = ""


@dataclass
class QualityCheckResult:
    is_valid: bool
    total_tests: int
    passed_count: int
    rejected_count: int
    valid_tests: list[TestAnalysis] = field(default_factory=list)
    rejected_tests: list[TestAnalysis] = field(default_factory=list)
    cleaned_code: str = ""
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_tests": self.total_tests,
            "passed_count": self.passed_count,
            "rejected_count": self.rejected_count,
            "valid_tests": [
                {
                    "name": t.name,
                    "lineno": t.lineno,
                    "calls_target": t.calls_target,
                    "has_value_assertion": t.has_value_assertion,
                    "has_exception_check": t.has_exception_check,
                }
                for t in self.valid_tests
            ],
            "rejected_tests": [
                {
                    "name": t.name,
                    "lineno": t.lineno,
                    "code": t.rejection_code,
                    "reason": t.rejection_reason,
                }
                for t in self.rejected_tests
            ],
            "summary": self.summary,
        }


def _is_docstring(node: ast.stmt) -> bool:
    if isinstance(node, ast.Expr):
        val = node.value
        if isinstance(val, ast.Constant) and isinstance(val.value, str):
            return True
    return False


def _is_ellipsis_or_pass(node: ast.stmt) -> bool:
    if isinstance(node, ast.Pass):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and node.value.value is Ellipsis:
        return True
    return False


def _is_trivial_assert(assert_node: ast.Assert) -> bool:
    """Kiểm tra xem câu lệnh assert có phải là assert hiển nhiên/vô nghĩa không.
    Ví dụ: assert True, assert 1, assert not False, assert 1 == 1, assert 'a' == 'a'.
    """
    test = assert_node.test

    # assert True / assert 1 / assert "truthy"
    if isinstance(test, ast.Constant) and bool(test.value) is True:
        return True

    # assert not False
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        if isinstance(test.operand, ast.Constant) and bool(test.operand.value) is False:
            return True

    # assert 1 == 1 / assert "a" == "a" (so sánh giữa hai hằng số giống nhau)
    if isinstance(test, ast.Compare):
        if len(test.ops) == 1 and isinstance(test.ops[0], (ast.Eq, ast.Is)):
            left = test.left
            right = test.comparators[0]
            if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                if left.value == right.value:
                    return True
            # `result == result` and `result is result` do not check the
            # target's contract, even though the expression mentions its result.
            if ast.dump(left, include_attributes=False) == ast.dump(
                right, include_attributes=False
            ):
                return True

    return False


def _is_exception_context_manager(with_item: ast.withitem) -> bool:
    """Kiểm tra with pytest.raises(...) hoặc with self.assertRaises(...)."""
    expr = with_item.context_expr
    if isinstance(expr, ast.Call):
        func = expr.func
        # pytest.raises
        if isinstance(func, ast.Attribute) and func.attr == "raises":
            if isinstance(func.value, ast.Name) and func.value.id == "pytest":
                return True
        # self.assertRaises
        if isinstance(func, ast.Attribute) and func.attr in ("assertRaises", "assertRaisesRegex"):
            return True
        # raises(...) trực tiếp nếu from pytest import raises
        if isinstance(func, ast.Name) and func.id in ("raises", "assertRaises"):
            return True
    return False


def _get_call_name(call: ast.Call) -> str:
    """Lấy tên hàm hoặc method được gọi."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _contains_target_call(node: ast.AST, target_names: set[str]) -> bool:
    return any(
        isinstance(child, ast.Call) and _get_call_name(child) in target_names
        for child in ast.walk(node)
    )


def _assigned_names(target: ast.expr) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_assigned_names(item) for item in target.elts))
    return set()


def _statement_assigned_names(stmt: ast.stmt) -> set[str]:
    if isinstance(stmt, ast.Assign):
        return set().union(*(_assigned_names(target) for target in stmt.targets))
    if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        return _assigned_names(stmt.target)
    return set()


def _behavior_assertions(
    statements: list[ast.stmt], target_names: set[str]
) -> tuple[list[ast.Assert], list[ast.Call]]:
    """Collect assertions that inspect a live value returned by the target.

    The scan follows statement order so a later reassignment cannot make an
    unrelated constant assertion appear to verify the earlier target result.
    Branches retain only values definitely assigned from the target.
    """
    value_assertions: list[ast.Assert] = []
    unittest_assertions: list[ast.Call] = []

    def inspect(stmt: ast.stmt, live: set[str]) -> set[str]:
        if isinstance(stmt, ast.Assert):
            if _assert_inspects_target(stmt, target_names, live):
                value_assertions.append(stmt)
            return live

        if isinstance(stmt, ast.Expr):
            for node in ast.walk(stmt.value):
                if isinstance(node, ast.Call):
                    func = node.func
                    if (
                        isinstance(func, ast.Attribute)
                        and func.attr.startswith("assert")
                        and _unittest_call_inspects_target(node, target_names, live)
                    ):
                        unittest_assertions.append(node)
            return live

        if isinstance(stmt, ast.Assign):
            live.difference_update(_statement_assigned_names(stmt))
            if _contains_target_call(stmt.value, target_names):
                live.update(_statement_assigned_names(stmt))
            return live

        if isinstance(stmt, ast.AnnAssign):
            live.difference_update(_statement_assigned_names(stmt))
            if stmt.value is not None and _contains_target_call(stmt.value, target_names):
                live.update(_statement_assigned_names(stmt))
            return live

        if isinstance(stmt, ast.AugAssign):
            live.difference_update(_statement_assigned_names(stmt))
            return live

        if isinstance(stmt, ast.If):
            body_live = inspect_block(stmt.body, set(live))
            else_live = inspect_block(stmt.orelse, set(live))
            return body_live & else_live

        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            body_live = inspect_block(stmt.body, set(live))
            else_live = inspect_block(stmt.orelse, set(live))
            return live & body_live & else_live

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            return inspect_block(stmt.body, live)

        if isinstance(stmt, ast.Try):
            branch_results = [inspect_block(stmt.body, set(live))]
            branch_results.extend(
                inspect_block(handler.body, set(live)) for handler in stmt.handlers
            )
            if stmt.orelse:
                branch_results.append(inspect_block(stmt.orelse, set(live)))
            merged = set.intersection(*branch_results) if branch_results else set(live)
            return inspect_block(stmt.finalbody, merged)

        # Do not let an unexecuted nested function/class body taint local names.
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return live

        return live

    def inspect_block(block: list[ast.stmt], live: set[str]) -> set[str]:
        for statement in block:
            live = inspect(statement, live)
        return live

    inspect_block(statements, set())
    return value_assertions, unittest_assertions


def _assert_inspects_target(
    assert_node: ast.Assert,
    target_names: set[str],
    target_assigned_vars: set[str],
) -> bool:
    """Kiểm tra xem câu lệnh assert có thực sự xác nhận kết quả/trạng thái của hàm đích hay không."""
    if _is_trivial_assert(assert_node):
        return False

    def references_target(node: ast.AST) -> bool:
        return any(
            (isinstance(child, ast.Call) and _get_call_name(child) in target_names)
            or (isinstance(child, ast.Name) and child.id in target_assigned_vars)
            for child in ast.walk(node)
        )

    if isinstance(assert_node.test, ast.Compare):
        operands = [assert_node.test.left, *assert_node.test.comparators]
        has_target_side = any(references_target(operand) for operand in operands)
        has_independent_expectation = any(
            not references_target(operand) for operand in operands
        )
        return has_target_side and has_independent_expectation

    # A direct target result tested for truthiness/state is still behavior;
    # equality with another expression derived only from the same result is not.
    return references_target(assert_node.test)


def _unittest_call_inspects_target(
    call: ast.Call,
    target_names: set[str],
    target_assigned_vars: set[str],
) -> bool:
    """Kiểm tra self.assertEqual(...) có kiểm tra hàm đích hay không."""
    def references_target(node: ast.AST) -> bool:
        return any(
            (isinstance(child, ast.Call) and _get_call_name(child) in target_names)
            or (isinstance(child, ast.Name) and child.id in target_assigned_vars)
            for child in ast.walk(node)
        )

    if not call.args:
        return False
    comparison_assertions = {
        "assertEqual", "assertNotEqual", "assertAlmostEqual", "assertNotAlmostEqual",
        "assertGreater", "assertGreaterEqual", "assertLess", "assertLessEqual",
        "assertIn", "assertNotIn", "assertIs", "assertIsNot",
    }
    if isinstance(call.func, ast.Attribute) and call.func.attr in comparison_assertions:
        operands = call.args[:2]
        return len(operands) == 2 and any(map(references_target, operands)) and any(
            not references_target(arg) for arg in operands
        )
    return references_target(call.args[0])


def _exception_with_contains_target(with_node: ast.With | ast.AsyncWith, target_names: set[str]) -> bool:
    """Kiểm tra xem bên trong khối with pytest.raises có thực sự gọi hàm đích hay không."""
    class ExecutedCallVisitor(ast.NodeVisitor):
        found = False

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            return None

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            return None

        def visit_Lambda(self, node: ast.Lambda) -> None:
            return None

        def visit_Call(self, node: ast.Call) -> None:
            if _get_call_name(node) in target_names:
                self.found = True
                return
            self.generic_visit(node)

    visitor = ExecutedCallVisitor()
    for stmt in with_node.body:
        visitor.visit(stmt)
        if visitor.found:
            return True
    return False


def analyze_test_function(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    target_names: set[str] | None = None,
) -> TestAnalysis:
    """Phân tích một hàm test: kiểm tra rỗng, assert trivial, gọi hàm đích, và assertion hành vi."""
    name = func_node.name
    lineno = func_node.lineno

    # 1. Lọc các câu lệnh thực sự (bỏ docstring)
    real_stmts = [s for s in func_node.body if not _is_docstring(s)]

    # 2. Kiểm tra test rỗng (chỉ có pass, ..., docstring hoặc không có lệnh)
    if not real_stmts or all(_is_ellipsis_or_pass(s) for s in real_stmts):
        return TestAnalysis(
            name=name,
            is_valid=False,
            rejection_code="EMPTY_TEST",
            rejection_reason="Test rỗng (chỉ chứa pass, docstring hoặc không có câu lệnh thực thi nào).",
            lineno=lineno,
        )

    targets = set(target_names) if target_names else set()

    # 3. Phân biệt active statements và inner uncalled functions
    called_inner_functions: set[str] = set()
    inner_func_defs: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    for s in func_node.body:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner_func_defs[s.name] = s
        else:
            for sub in ast.walk(s):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    called_inner_functions.add(sub.func.id)

    # Tập hợp các câu lệnh thực sự được thực thi trong test
    active_stmts: list[ast.stmt] = []
    has_uncalled_inner_assert = False

    for s in func_node.body:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if s.name in called_inner_functions:
                active_stmts.extend(s.body)
            else:
                # Hàm con không được gọi: kiểm tra xem bên trong có assert không
                for sub in ast.walk(s):
                    if isinstance(sub, ast.Assert):
                        has_uncalled_inner_assert = True
        else:
            active_stmts.append(s)

    # 4. Phân tích calls, asserts, và exception context managers trong active_stmts
    active_calls: list[ast.Call] = []
    assert_nodes: list[ast.Assert] = []
    exception_withs: list[ast.With | ast.AsyncWith] = []

    for stmt in active_stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                active_calls.append(node)
            elif isinstance(node, ast.Assert):
                assert_nodes.append(node)
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                for item in node.items:
                    if _is_exception_context_manager(item):
                        exception_withs.append(node)
                        break

    called_names = {_get_call_name(c) for c in active_calls if _get_call_name(c)}
    calls_target = bool(called_names & targets) if targets else True

    # 6. Kiểm tra trivial assert
    all_asserts_trivial = bool(assert_nodes) and all(_is_trivial_assert(a) for a in assert_nodes)

    # 6. Assertion phải dùng kết quả của target trước khi biến đó bị ghi đè.
    target_behavior_asserts, unittest_assert_calls = _behavior_assertions(active_stmts, targets)

    # 8. Kiểm tra exception check có ném từ chính hàm đích không
    target_exception_withs = [
        w for w in exception_withs if _exception_with_contains_target(w, targets)
    ]

    has_exception_check = len(target_exception_withs) > 0
    has_value_assertion = (len(target_behavior_asserts) > 0) or (len(unittest_assert_calls) > 0)

    # ----------------------------- Phân loại lỗi chất lượng
    # Trường hợp A: Toàn bộ assert là trivial (assert True)
    if all_asserts_trivial and not has_exception_check:
        return TestAnalysis(
            name=name,
            is_valid=False,
            rejection_code="TRIVIAL_ASSERTION",
            rejection_reason="Test chỉ chứa assertion vô nghĩa (ví dụ: assert True hoặc so sánh hằng số hiển nhiên).",
            calls_target=calls_target,
            has_exception_check=False,
            has_value_assertion=False,
            lineno=lineno,
        )

    # Trường hợp B: Không gọi hàm đích
    if targets and not calls_target:
        return TestAnalysis(
            name=name,
            is_valid=False,
            rejection_code="NO_TARGET_CALL",
            rejection_reason=f"Test không gọi bất kỳ hàm/đối tượng đích nào trong danh sách: {', '.join(sorted(targets))}.",
            calls_target=False,
            has_exception_check=False,
            has_value_assertion=False,
            lineno=lineno,
        )

    # Trường hợp C: Có with pytest.raises nhưng không gọi hàm đích bên trong (kiểm tra hàm khác)
    if exception_withs and not target_exception_withs and not has_value_assertion:
        return TestAnalysis(
            name=name,
            is_valid=False,
            rejection_code="EXCEPTION_NOT_FROM_TARGET",
            rejection_reason="Khối pytest.raises không bao bọc lời gọi hàm đích mà kiểm tra ngoại lệ của hàm khác.",
            calls_target=calls_target,
            has_exception_check=False,
            has_value_assertion=False,
            lineno=lineno,
        )

    # Trường hợp D: Có assert nhưng assertion lại kiểm tra biến/hàm khác, không kiểm tra kết quả hàm đích
    if assert_nodes and not target_behavior_asserts and not unittest_assert_calls and not has_exception_check:
        return TestAnalysis(
            name=name,
            is_valid=False,
            rejection_code="ASSERTION_NOT_ON_TARGET",
            rejection_reason="Assertion không kiểm tra kết quả trả về hoặc trạng thái của hàm đích mà kiểm tra hàm/biến khác.",
            calls_target=calls_target,
            has_exception_check=False,
            has_value_assertion=False,
            lineno=lineno,
        )

    # Trường hợp E: Assertion chỉ nằm trong hàm con (helper) chưa được gọi
    if not has_value_assertion and not has_exception_check and has_uncalled_inner_assert:
        return TestAnalysis(
            name=name,
            is_valid=False,
            rejection_code="ASSERT_IN_UNCALLED_HELPER",
            rejection_reason="Assertion nằm bên trong hàm con (inner helper function) không hề được gọi trong quá trình chạy test.",
            calls_target=calls_target,
            has_exception_check=False,
            has_value_assertion=False,
            lineno=lineno,
        )

    # Trường hợp F: Gọi hàm đích nhưng hoàn toàn không có assertion lẫn exception check
    if not has_value_assertion and not has_exception_check:
        return TestAnalysis(
            name=name,
            is_valid=False,
            rejection_code="NO_BEHAVIOR_ASSERTION",
            rejection_reason="Test gọi hàm đích nhưng không có assertion hoặc exception check nào để kiểm tra hành vi.",
            calls_target=calls_target,
            has_exception_check=False,
            has_value_assertion=False,
            lineno=lineno,
        )

    # Đạt chuẩn chất lượng
    return TestAnalysis(
        name=name,
        is_valid=True,
        calls_target=calls_target,
        has_exception_check=has_exception_check,
        has_value_assertion=has_value_assertion,
        lineno=lineno,
    )


def validate_and_filter_test_code(
    test_source: str,
    target_names: set[str] | list[str] | None = None,
) -> QualityCheckResult:
    """Phân tích toàn bộ file test mã nguồn bằng AST, phân loại và loại bỏ các test rỗng/kém chất lượng.

    Tạo ra mã nguồn sạch (cleaned_code) chỉ chứa các test case đạt chuẩn.
    """
    if isinstance(target_names, list):
        target_names = set(target_names)

    try:
        tree = ast.parse(test_source)
    except SyntaxError as e:
        return QualityCheckResult(
            is_valid=False,
            total_tests=0,
            passed_count=0,
            rejected_count=0,
            summary=f"Cú pháp test code không hợp lệ (SyntaxError): {e}",
        )

    valid_tests: list[TestAnalysis] = []
    rejected_tests: list[TestAnalysis] = []
    valid_func_names: set[str] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_") or node.name.endswith("_test"):
                analysis = analyze_test_function(node, target_names)
                if analysis.is_valid:
                    valid_tests.append(analysis)
                    valid_func_names.add(node.name)
                else:
                    rejected_tests.append(analysis)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name.startswith("test_") or item.name.endswith("_test"):
                        analysis = analyze_test_function(item, target_names)
                        if analysis.is_valid:
                            valid_tests.append(analysis)
                            valid_func_names.add(f"{node.name}.{item.name}")
                        else:
                            rejected_tests.append(analysis)

    total = len(valid_tests) + len(rejected_tests)

    # Sinh lại cleaned_code bằng cách lọc AST loại bỏ các test function bị reject
    class TestFilterTransformer(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
            if (node.name.startswith("test_") or node.name.endswith("_test")) and node.name not in valid_func_names:
                return None
            return node

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
            if (node.name.startswith("test_") or node.name.endswith("_test")) and node.name not in valid_func_names:
                return None
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> Any:
            new_body = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scoped_name = f"{node.name}.{item.name}"
                    if (item.name.startswith("test_") or item.name.endswith("_test")) and scoped_name not in valid_func_names:
                        continue
                new_body.append(item)
            node.body = new_body
            return node

    cleaned_tree = TestFilterTransformer().visit(tree)
    ast.fix_missing_locations(cleaned_tree)

    cleaned_code = ""
    if hasattr(ast, "unparse"):
        cleaned_code = ast.unparse(cleaned_tree)
    else:
        cleaned_code = test_source

    summary = (
        f"Kiểm tra AST hoàn tất: {len(valid_tests)}/{total} test đạt chuẩn, "
        f"{len(rejected_tests)} test bị loại bỏ."
    )

    return QualityCheckResult(
        is_valid=(len(valid_tests) > 0 and len(rejected_tests) == 0) if total > 0 else False,
        total_tests=total,
        passed_count=len(valid_tests),
        rejected_count=len(rejected_tests),
        valid_tests=valid_tests,
        rejected_tests=rejected_tests,
        cleaned_code=cleaned_code,
        summary=summary,
    )
