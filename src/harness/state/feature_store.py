"""Lớp lưu và đọc trạng thái FeatureTask bằng SQLite (UC-04 phase 1 - Thiện).

Đặc điểm:
- Dùng SQLite có sẵn trong stdlib Python (không thêm dependency mới).
- Database lưu tại `.data/feature_tasks.sqlite3` (có thể tuỳ chỉnh).
- Mỗi task có `task_id` riêng (UUID4), tìm lại được sau khi chương trình dừng.
- Ghi progress log và checkpoint sau mỗi bước (không chỉ khi workflow kết thúc).
- Thread-safe: dùng `check_same_thread=False` với connection riêng mỗi lần truy cập.
- Context manager hỗ trợ (`with FeatureStore(...) as store: ...`).

Tính toàn vẹn giao dịch:
- Mọi thao tác ghi (task + log) được thực hiện trong cùng 1 giao dịch SQLite.
- Nếu bất kỳ bước nào thất bại, toàn bộ giao dịch được rollback tự động.
- update_task kiểm tra chuyển trạng thái hợp lệ trước khi ghi, không cho phép
  bỏ qua quy tắc trạng thái (ví dụ: todo → done trực tiếp).

Schema SQLite:
  feature_tasks  — lưu toàn bộ FeatureTask dưới dạng JSON (1 row = 1 task).
  progress_log   — log tiến độ từng bước theo thứ tự thời gian.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from harness.schemas.feature import (
    FeatureTask,
    StepExecution,
    StepStatus,
    TaskStatus,
    validate_step_transition,
    validate_task_transition,
)

DEFAULT_DB_PATH = Path(".data/feature_tasks.sqlite3")

_DDL = """
CREATE TABLE IF NOT EXISTS feature_tasks (
    task_id     TEXT PRIMARY KEY,
    data        TEXT NOT NULL,           -- JSON của toàn bộ FeatureTask
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS progress_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     TEXT NOT NULL,
    step_index  INTEGER,                 -- NULL nếu log cho task chung
    message     TEXT NOT NULL,
    logged_at   TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES feature_tasks(task_id)
);
"""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class FeatureStoreError(Exception):
    """Lỗi gốc của FeatureStore."""


class TaskNotFoundError(FeatureStoreError):
    """task_id không tồn tại trong store."""


class InvalidTransitionError(FeatureStoreError):
    """Chuyển trạng thái không hợp lệ theo quy tắc schema."""


class FeatureStore:
    """Lưu trữ bền vững FeatureTask qua SQLite.

    Sử dụng:
        store = FeatureStore()                      # dùng path mặc định
        store = FeatureStore(".data/my.sqlite3")    # path tuỳ chỉnh
        with FeatureStore() as store:               # context manager
            task = store.create_task(...)
    """

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection = sqlite3.connect(
            str(self.db_path), check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")  # ghi an toàn hơn
        self._conn.execute("PRAGMA foreign_keys=ON")   # bật kiểm tra FK
        self._conn.executescript(_DDL)
        # Hook cho phép test inject lỗi trước khi thực thi SQL log (mặc định None).
        # Nếu được set, _run_sql() sẽ gọi hook(sql) trước mỗi câu lệnh DML.
        self._sql_hook: object = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> FeatureStore:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Đóng kết nối SQLite."""
        try:
            self._conn.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Giao dịch nội bộ
    # ------------------------------------------------------------------

    def _run_sql(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        """Thực thi SQL, gọi hook kiểm tra trước nếu có (dùng trong test để inject lỗi)."""
        if self._sql_hook is not None:
            self._sql_hook(sql)  # type: ignore[operator]
        return self._conn.execute(sql, params)

    @contextmanager
    def _transaction(self):
        """Context manager bao một giao dịch SQLite nguyên tử.

        Mọi câu lệnh DML bên trong đều được commit cùng lúc hoặc rollback
        toàn bộ nếu có lỗi. Dùng isolation_level=None (autocommit tắt) để
        tự quản lý BEGIN/COMMIT/ROLLBACK.
        """
        self._conn.execute("BEGIN")
        try:
            yield
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create_task(self, task: FeatureTask) -> FeatureTask:
        """Lưu task mới vào store trong một giao dịch nguyên tử.

        INSERT vào feature_tasks và ghi progress log tạo task trong cùng
        1 giao dịch — nếu log thất bại thì task cũng không được tạo.
        Raise FeatureStoreError nếu task_id đã tồn tại.
        """
        now = _now_iso()
        try:
            with self._transaction():
                self._run_sql(
                    "INSERT INTO feature_tasks "
                    "(task_id, data, created_at, updated_at) VALUES (?,?,?,?)",
                    (task.task_id, task.model_dump_json(), now, now),
                )
                self._run_sql(
                    "INSERT INTO progress_log "
                    "(task_id, step_index, message, logged_at) VALUES (?,?,?,?)",
                    (task.task_id, None, f"Task được tạo: {task.title!r}", _now_iso()),
                )
        except sqlite3.IntegrityError as exc:
            raise FeatureStoreError(
                f"task_id '{task.task_id}' đã tồn tại trong store."
            ) from exc
        return task

    def get_task(self, task_id: str) -> FeatureTask:
        """Đọc task theo task_id. Raise TaskNotFoundError nếu không tìm thấy."""
        row = self._conn.execute(
            "SELECT data FROM feature_tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        if row is None:
            raise TaskNotFoundError(f"Không tìm thấy task '{task_id}'.")
        return FeatureTask.model_validate_json(row["data"])

    def list_tasks(self) -> list[FeatureTask]:
        """Trả về danh sách tất cả task, sắp xếp theo thời gian tạo tăng dần."""
        rows = self._conn.execute(
            "SELECT data FROM feature_tasks ORDER BY created_at ASC"
        ).fetchall()
        return [FeatureTask.model_validate_json(r["data"]) for r in rows]

    def update_task(self, task: FeatureTask) -> FeatureTask:
        """Ghi đè task vào store sau khi kiểm tra chuyển trạng thái hợp lệ.

        Xác thực lại toàn bộ dữ liệu vì ``model_copy(update=...)`` của Pydantic
        không xác thực các giá trị cập nhật.
        [Sửa 1] Đọc trạng thái hiện tại từ DB và so sánh với trạng thái mới.
        Từ chối cập nhật nếu:
        - Trạng thái task chuyển không hợp lệ (ví dụ: todo → done).
        - Trạng thái bất kỳ bước nào chuyển không hợp lệ.
        Dữ liệu DB không bị thay đổi nếu từ chối.
        """
        # model_copy(update=...) không chạy validation; dựng lại model từ dữ liệu
        # để không lưu task hỏng khiến get_task/list_tasks lỗi ở lần đọc sau.
        task = FeatureTask.model_validate(task.model_dump())
        current = self.get_task(task.task_id)

        # Kiểm tra chuyển trạng thái task
        if current.status != task.status:
            if not validate_task_transition(current.status, task.status):
                raise InvalidTransitionError(
                    f"Chuyển trạng thái task không hợp lệ: "
                    f"{current.status!r} → {task.status!r}"
                )

        # Kiểm tra chuyển trạng thái từng bước
        initializing_plan = (
            not current.steps
            and current.status == task.status == TaskStatus.TODO
            and all(
                step.status == StepStatus.TODO and step.execution is None for step in task.steps
            )
        )
        if len(task.steps) != len(current.steps) and not initializing_plan:
            raise FeatureStoreError(
                f"Số bước không khớp: hiện có {len(current.steps)}, "
                f"truyền vào {len(task.steps)}."
            )
        for i, (cur_step, new_step) in enumerate(zip(current.steps, task.steps, strict=False)):
            if cur_step.status != new_step.status:
                if not validate_step_transition(cur_step.status, new_step.status):
                    raise InvalidTransitionError(
                        f"Chuyển trạng thái bước {i} không hợp lệ: "
                        f"{cur_step.status!r} → {new_step.status!r}"
                    )

        now = _now_iso()
        updated = task.model_copy(update={"updated_at": datetime.now(UTC)})
        rows_affected = self._conn.execute(
            "UPDATE feature_tasks SET data = ?, updated_at = ? WHERE task_id = ?",
            (updated.model_dump_json(), now, updated.task_id),
        ).rowcount
        if rows_affected == 0:
            raise TaskNotFoundError(
                f"Không tìm thấy task '{task.task_id}' để cập nhật."
            )
        return updated

    def delete_task(self, task_id: str) -> None:
        """Xoá task và toàn bộ progress log của task đó."""
        with self._transaction():
            self._conn.execute(
                "DELETE FROM progress_log WHERE task_id = ?", (task_id,)
            )
            rows = self._conn.execute(
                "DELETE FROM feature_tasks WHERE task_id = ?", (task_id,)
            ).rowcount
        if rows == 0:
            raise TaskNotFoundError(f"Không tìm thấy task '{task_id}' để xoá.")

    # ------------------------------------------------------------------
    # Cập nhật trạng thái bước và checkpoint
    # ------------------------------------------------------------------

    def advance_step(
        self, task_id: str, step_index: int, new_status: StepStatus, message: str = ""
    ) -> FeatureTask:
        """Cập nhật trạng thái bước và ghi progress log trong cùng 1 giao dịch.

        [Sửa 2] task update và log được commit cùng lúc. Nếu log thất bại,
        cập nhật trạng thái cũng bị rollback — không để DB ở trạng thái dở dang.
        """
        task = self.get_task(task_id)
        updated_task = task.with_step_status(step_index, new_status)
        log_msg = message or f"Bước {step_index} → {new_status}"
        now = _now_iso()

        with self._transaction():
            self._run_sql(
                "UPDATE feature_tasks SET data = ?, updated_at = ? WHERE task_id = ?",
                (updated_task.model_dump_json(), now, task_id),
            )
            self._run_sql(
                "INSERT INTO progress_log "
                "(task_id, step_index, message, logged_at) VALUES (?,?,?,?)",
                (task_id, step_index, log_msg, _now_iso()),
            )
        return updated_task

    def set_task_status(
        self, task_id: str, new_status: TaskStatus, message: str = ""
    ) -> FeatureTask:
        """Cập nhật trạng thái task và ghi log trong cùng 1 giao dịch.

        [Sửa 2] task update và log được commit cùng lúc. Nếu log thất bại,
        cập nhật trạng thái cũng bị rollback.
        """
        task = self.get_task(task_id)
        updated_task = task.with_status(new_status)
        log_msg = message or f"Task → {new_status}"
        now = _now_iso()

        with self._transaction():
            self._run_sql(
                "UPDATE feature_tasks SET data = ?, updated_at = ? WHERE task_id = ?",
                (updated_task.model_dump_json(), now, task_id),
            )
            self._run_sql(
                "INSERT INTO progress_log "
                "(task_id, step_index, message, logged_at) VALUES (?,?,?,?)",
                (task_id, None, log_msg, _now_iso()),
            )
        return updated_task

    # ------------------------------------------------------------------
    # Progress log
    # ------------------------------------------------------------------

    def save_step_execution(
        self, task_id: str, step_index: int, execution: StepExecution
    ) -> FeatureTask:
        """Persist the write-ahead proposal or verified result with its progress log."""
        with self._transaction():
            task = self.get_task(task_id)
            if not 0 <= step_index < len(task.steps):
                raise IndexError("step_index outside task plan")
            if task.steps[step_index].status != StepStatus.DOING:
                raise InvalidTransitionError("Only a doing step can save execution evidence")
            task.steps[step_index].execution = StepExecution.model_validate(execution.model_dump())
            task = self.update_task(task)
            self._run_sql(
                "INSERT INTO progress_log "
                "(task_id, step_index, message, logged_at) VALUES (?,?,?,?)",
                (task_id, step_index, "Step execution saved.", _now_iso()),
            )
        return task

    def complete_step(self, task_id: str, step_index: int) -> FeatureTask:
        """Commit done only after the result, passing checks and checkpoint are durable."""
        with self._transaction():
            task = self.get_task(task_id)
            if not 0 <= step_index < len(task.steps):
                raise IndexError("step_index outside task plan")
            execution = task.steps[step_index].execution
            if execution is None or not execution.tests_passed or not execution.checkpoint:
                raise FeatureStoreError(
                    "Save a verified result and workspace checkpoint before done"
                )
            updated = task.with_step_status(step_index, StepStatus.DONE)
            self._run_sql(
                "UPDATE feature_tasks SET data = ?, updated_at = ? WHERE task_id = ?",
                (updated.model_dump_json(), _now_iso(), task_id),
            )
            self._run_sql(
                "INSERT INTO progress_log "
                "(task_id, step_index, message, logged_at) VALUES (?,?,?,?)",
                (task_id, step_index, "Step done; result and checkpoint saved.", _now_iso()),
            )
        return updated

    def _log(self, task_id: str, step_index: int | None, message: str) -> None:
        """Ghi một dòng vào progress_log bên ngoài giao dịch (nội bộ, dùng cho checkpoint)."""
        with self._transaction():
            self._run_sql(
                "INSERT INTO progress_log "
                "(task_id, step_index, message, logged_at) VALUES (?,?,?,?)",
                (task_id, step_index, message, _now_iso()),
            )

    def log_progress(
        self, task_id: str, message: str, step_index: int | None = None
    ) -> None:
        """Ghi log tiến độ tuỳ ý cho task (công khai cho agent gọi trực tiếp)."""
        self.get_task(task_id)  # kiểm tra task tồn tại
        self._log(task_id, step_index, message)

    def get_progress_log(self, task_id: str) -> list[dict]:
        """Trả về toàn bộ progress log của task theo thứ tự thời gian."""
        rows = self._conn.execute(
            "SELECT step_index, message, logged_at FROM progress_log "
            "WHERE task_id = ? ORDER BY id ASC",
            (task_id,),
        ).fetchall()
        return [
            {
                "step_index": r["step_index"],
                "message": r["message"],
                "logged_at": r["logged_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------
    # Tiện ích
    # ------------------------------------------------------------------

    def checkpoint(self, task_id: str) -> dict:
        """Lưu checkpoint tại thời điểm hiện tại — trả về snapshot JSON của task."""
        task = self.get_task(task_id)
        snapshot = json.loads(task.model_dump_json())
        self._log(task_id, None, "Checkpoint lưu.")
        return snapshot

