"""Kiểm thử FeatureStore — lưu trữ bền vững task qua SQLite (UC-04 phase 1 - Thiện).

Bao gồm:
- Tạo task và đọc lại theo task_id.
- Cập nhật trạng thái task và trạng thái bước.
- Ghi progress log và đọc lại.
- Đóng store rồi mở lại — dữ liệu vẫn còn (persistence).
- Từ chối task_id trùng.
- Raise TaskNotFoundError khi task không tồn tại.
- checkpoint() trả về snapshot hợp lệ.
- list_tasks() trả về đúng thứ tự.
- [Hồi quy] update_task từ chối chuyển trạng thái không hợp lệ.
- [Hồi quy] DB không thay đổi nếu cập nhật bị từ chối.
- [Hồi quy] Giao dịch nguyên tử: rollback khi log thất bại.
- [Hồi quy] create_task không lưu dở dang nếu log thất bại.
"""

from __future__ import annotations

import sqlite3

import pytest
from pydantic import ValidationError

from harness.schemas.feature import FeatureTask, PlanStep, StepStatus, TaskStatus
from harness.state.feature_store import (
    FeatureStore,
    FeatureStoreError,
    InvalidTransitionError,
    TaskNotFoundError,
)


@pytest.fixture
def db_path(tmp_path):
    """Đường dẫn SQLite trong thư mục tạm — xoá sau mỗi test."""
    return tmp_path / "test_tasks.sqlite3"


@pytest.fixture
def store(db_path):
    """FeatureStore dùng SQLite tạm thời, tự đóng sau test."""
    with FeatureStore(db_path) as s:
        yield s


@pytest.fixture
def sample_task():
    return FeatureTask(
        title="Thêm tính năng tìm kiếm",
        objective="Cho phép người dùng tìm kiếm task theo tiêu đề.",
        constraints=["Không dùng thư viện bên ngoài"],
        acceptance_criteria=["Tìm đúng kết quả", "Trả về rỗng nếu không có"],
        steps=[
            PlanStep(name="Phân tích yêu cầu"),
            PlanStep(name="Thiết kế schema"),
            PlanStep(name="Triển khai"),
        ],
    )


# ==============================================================================
# 1. create_task và get_task
# ==============================================================================


def test_create_and_get_task(store, sample_task):
    created = store.create_task(sample_task)
    fetched = store.get_task(created.task_id)
    assert fetched.task_id == created.task_id
    assert fetched.title == created.title
    assert fetched.status == TaskStatus.TODO
    assert len(fetched.steps) == 3


def test_get_task_not_found(store):
    with pytest.raises(TaskNotFoundError):
        store.get_task("nonexistent-id")


def test_create_duplicate_task_id_raises(store, sample_task):
    store.create_task(sample_task)
    with pytest.raises(FeatureStoreError):
        store.create_task(sample_task)  # task_id trùng


# ==============================================================================
# 2. Cập nhật trạng thái task
# ==============================================================================


def test_set_task_status(store, sample_task):
    store.create_task(sample_task)
    updated = store.set_task_status(sample_task.task_id, TaskStatus.DOING)
    assert updated.status == TaskStatus.DOING

    # Đọc lại từ DB — phải khớp
    fetched = store.get_task(sample_task.task_id)
    assert fetched.status == TaskStatus.DOING


def test_set_task_status_invalid_transition(store, sample_task):
    store.create_task(sample_task)
    with pytest.raises(ValueError, match="không hợp lệ"):
        store.set_task_status(sample_task.task_id, TaskStatus.DONE)  # todo → done không được


def test_set_task_status_not_found(store):
    with pytest.raises(TaskNotFoundError):
        store.set_task_status("bad-id", TaskStatus.DOING)


# ==============================================================================
# 3. Cập nhật trạng thái bước (advance_step)
# ==============================================================================


def test_advance_step(store, sample_task):
    store.create_task(sample_task)
    updated = store.advance_step(sample_task.task_id, 0, StepStatus.DOING)
    assert updated.steps[0].status == StepStatus.DOING

    fetched = store.get_task(sample_task.task_id)
    assert fetched.steps[0].status == StepStatus.DOING
    assert fetched.steps[1].status == StepStatus.TODO  # bước khác không đổi


def test_advance_step_to_done(store, sample_task):
    store.create_task(sample_task)
    store.advance_step(sample_task.task_id, 1, StepStatus.DOING)
    store.advance_step(sample_task.task_id, 1, StepStatus.DONE)

    fetched = store.get_task(sample_task.task_id)
    assert fetched.steps[1].status == StepStatus.DONE


def test_advance_step_invalid_transition(store, sample_task):
    store.create_task(sample_task)
    with pytest.raises(ValueError, match="không hợp lệ"):
        store.advance_step(sample_task.task_id, 0, StepStatus.DONE)  # todo → done không được


def test_advance_step_out_of_range(store, sample_task):
    store.create_task(sample_task)
    with pytest.raises(IndexError):
        store.advance_step(sample_task.task_id, 99, StepStatus.DOING)


# ==============================================================================
# 4. Progress log
# ==============================================================================


def test_progress_log_written_on_create(store, sample_task):
    store.create_task(sample_task)
    logs = store.get_progress_log(sample_task.task_id)
    assert len(logs) >= 1
    assert any("tạo" in entry["message"].lower() for entry in logs)


def test_progress_log_written_on_advance_step(store, sample_task):
    store.create_task(sample_task)
    store.advance_step(sample_task.task_id, 0, StepStatus.DOING, message="Bắt đầu bước 0")
    logs = store.get_progress_log(sample_task.task_id)
    messages = [e["message"] for e in logs]
    assert any("Bắt đầu bước 0" in m for m in messages)


def test_progress_log_written_on_set_task_status(store, sample_task):
    store.create_task(sample_task)
    store.set_task_status(sample_task.task_id, TaskStatus.DOING, message="Bắt đầu task")
    logs = store.get_progress_log(sample_task.task_id)
    assert any("Bắt đầu task" in e["message"] for e in logs)


def test_log_progress_manual(store, sample_task):
    store.create_task(sample_task)
    store.log_progress(sample_task.task_id, "Ghi chú thủ công", step_index=1)
    logs = store.get_progress_log(sample_task.task_id)
    manual = [e for e in logs if "Ghi chú thủ công" in e["message"]]
    assert len(manual) == 1
    assert manual[0]["step_index"] == 1


def test_log_progress_task_not_found(store):
    with pytest.raises(TaskNotFoundError):
        store.log_progress("bad-id", "log")


# ==============================================================================
# 5. Persistence — đóng store rồi mở lại
# ==============================================================================


def test_persistence_after_reopen(db_path, sample_task):
    """Tạo task, đóng store, mở lại — dữ liệu vẫn còn và đúng."""
    # Lần 1: tạo và cập nhật
    with FeatureStore(db_path) as s:
        s.create_task(sample_task)
        s.advance_step(sample_task.task_id, 0, StepStatus.DOING)
        s.set_task_status(sample_task.task_id, TaskStatus.DOING)

    # Lần 2: mở lại và đọc
    with FeatureStore(db_path) as s:
        fetched = s.get_task(sample_task.task_id)
        assert fetched.title == sample_task.title
        assert fetched.status == TaskStatus.DOING
        assert fetched.steps[0].status == StepStatus.DOING
        logs = s.get_progress_log(sample_task.task_id)
        assert len(logs) >= 3  # create + advance_step + set_task_status


def test_data_not_lost_on_reopen(db_path):
    """Nhiều task — sau khi reopen vẫn còn tất cả."""
    tasks = [
        FeatureTask(title=f"Task {i}", objective=f"Objective {i}")
        for i in range(3)
    ]
    with FeatureStore(db_path) as s:
        for t in tasks:
            s.create_task(t)

    with FeatureStore(db_path) as s:
        all_tasks = s.list_tasks()
        assert len(all_tasks) == 3


# ==============================================================================
# 6. list_tasks và delete_task
# ==============================================================================


def test_list_tasks_empty(store):
    assert store.list_tasks() == []


def test_list_tasks_multiple(store):
    t1 = FeatureTask(title="Task A", objective="A")
    t2 = FeatureTask(title="Task B", objective="B")
    store.create_task(t1)
    store.create_task(t2)
    tasks = store.list_tasks()
    assert len(tasks) == 2
    assert tasks[0].title == "Task A"


def test_delete_task(store, sample_task):
    store.create_task(sample_task)
    store.delete_task(sample_task.task_id)
    with pytest.raises(TaskNotFoundError):
        store.get_task(sample_task.task_id)


def test_delete_task_not_found(store):
    with pytest.raises(TaskNotFoundError):
        store.delete_task("nonexistent")


# ==============================================================================
# 7. checkpoint()
# ==============================================================================


def test_checkpoint_returns_snapshot(store, sample_task):
    store.create_task(sample_task)
    snapshot = store.checkpoint(sample_task.task_id)
    assert snapshot["task_id"] == sample_task.task_id
    assert snapshot["title"] == sample_task.title
    assert "steps" in snapshot
    # checkpoint cũng ghi log
    logs = store.get_progress_log(sample_task.task_id)
    assert any("Checkpoint" in e["message"] for e in logs)


def test_checkpoint_not_found(store):
    with pytest.raises(TaskNotFoundError):
        store.checkpoint("bad-id")


# ==============================================================================
# 8. [Hồi quy] update_task kiểm tra chuyển trạng thái hợp lệ
# ==============================================================================


def test_update_task_rejects_invalid_task_status_transition(store, sample_task):
    """update_task không cho phép chuyển todo → done trực tiếp."""
    store.create_task(sample_task)
    # Tạo bản sao với status bị đổi trực tiếp sang DONE (bỏ qua quy tắc)
    tampered = sample_task.model_copy(update={"status": TaskStatus.DONE})
    with pytest.raises(InvalidTransitionError, match="không hợp lệ"):
        store.update_task(tampered)


def test_update_task_rejects_invalid_step_status_transition(store, sample_task):
    """update_task không cho phép bước chuyển todo → done trực tiếp."""
    store.create_task(sample_task)
    new_steps = list(sample_task.steps)
    new_steps[0] = new_steps[0].model_copy(update={"status": StepStatus.DONE})
    tampered = sample_task.model_copy(update={"steps": new_steps})
    with pytest.raises(InvalidTransitionError, match="không hợp lệ"):
        store.update_task(tampered)


def test_update_task_allows_valid_task_transition(store, sample_task):
    """update_task cho phép chuyển todo → doing hợp lệ."""
    store.create_task(sample_task)
    valid = sample_task.model_copy(update={"status": TaskStatus.DOING})
    result = store.update_task(valid)
    assert result.status == TaskStatus.DOING


def test_update_task_allows_same_status(store, sample_task):
    """update_task cho phép ghi lại khi trạng thái không thay đổi."""
    store.create_task(sample_task)
    result = store.update_task(sample_task)
    assert result.status == sample_task.status


# ==============================================================================
# 9. [Hồi quy] DB không thay đổi nếu update bị từ chối
# ==============================================================================


def test_db_unchanged_after_rejected_task_transition(store, sample_task):
    """Sau khi update_task bị từ chối, dữ liệu trong DB vẫn là trạng thái cũ."""
    store.create_task(sample_task)
    tampered = sample_task.model_copy(update={"status": TaskStatus.DONE})

    with pytest.raises(InvalidTransitionError):
        store.update_task(tampered)

    # Đọc lại — phải vẫn là TODO
    fetched = store.get_task(sample_task.task_id)
    assert fetched.status == TaskStatus.TODO


def test_db_unchanged_after_rejected_step_transition(store, sample_task):
    """Sau khi update_task bị từ chối (bước), dữ liệu bước trong DB không đổi."""
    store.create_task(sample_task)
    new_steps = list(sample_task.steps)
    new_steps[1] = new_steps[1].model_copy(update={"status": StepStatus.DONE})
    tampered = sample_task.model_copy(update={"steps": new_steps})

    with pytest.raises(InvalidTransitionError):
        store.update_task(tampered)

    fetched = store.get_task(sample_task.task_id)
    assert fetched.steps[1].status == StepStatus.TODO


def test_update_task_rejects_invalid_model_copy_without_corrupting_db(
    store, sample_task
):
    """update_task xác thực lại dữ liệu bypass validation qua model_copy."""
    store.create_task(sample_task)
    tampered = sample_task.model_copy(update={"objective": None})

    with pytest.raises(ValidationError):
        store.update_task(tampered)

    fetched = store.get_task(sample_task.task_id)
    assert fetched.objective == sample_task.objective


# ==============================================================================
# 10. [Hồi quy] Giao dịch nguyên tử — rollback khi log thất bại
# ==============================================================================


def test_advance_step_rollback_if_log_fails(db_path, sample_task):
    """Nếu ghi progress log thất bại, cập nhật trạng thái bước cũng bị rollback."""
    with FeatureStore(db_path) as store:
        store.create_task(sample_task)

        # Inject lỗi qua _sql_hook: raise khi gặp INSERT vào progress_log
        log_calls = {"n": 0}

        def hook(sql: str) -> None:
            if "progress_log" in sql and "INSERT" in sql:
                log_calls["n"] += 1
                if log_calls["n"] == 1:
                    raise sqlite3.OperationalError("Simulated log failure")

        store._sql_hook = hook
        with pytest.raises(sqlite3.OperationalError, match="Simulated log failure"):
            store.advance_step(sample_task.task_id, 0, StepStatus.DOING)

        store._sql_hook = None  # tắt hook trước khi đọc lại
        fetched = store.get_task(sample_task.task_id)
        # Trạng thái bước phải vẫn là TODO vì rollback
        assert fetched.steps[0].status == StepStatus.TODO


def test_set_task_status_rollback_if_log_fails(db_path, sample_task):
    """Nếu ghi log thất bại, cập nhật trạng thái task cũng bị rollback."""
    with FeatureStore(db_path) as store:
        store.create_task(sample_task)

        log_calls = {"n": 0}

        def hook(sql: str) -> None:
            if "progress_log" in sql and "INSERT" in sql:
                log_calls["n"] += 1
                if log_calls["n"] == 1:
                    raise sqlite3.OperationalError("Simulated log failure")

        store._sql_hook = hook
        with pytest.raises(sqlite3.OperationalError, match="Simulated log failure"):
            store.set_task_status(sample_task.task_id, TaskStatus.DOING)

        store._sql_hook = None
        fetched = store.get_task(sample_task.task_id)
        assert fetched.status == TaskStatus.TODO


# ==============================================================================
# 11. [Hồi quy] create_task không lưu dở dang nếu log thất bại
# ==============================================================================


def test_create_task_rollback_if_log_fails(db_path):
    """Nếu ghi log tạo task thất bại, INSERT task cũng bị rollback."""
    task = FeatureTask(title="Task test rollback", objective="Obj")

    with FeatureStore(db_path) as store:
        log_calls = {"n": 0}

        def hook(sql: str) -> None:
            if "progress_log" in sql and "INSERT" in sql:
                log_calls["n"] += 1
                if log_calls["n"] == 1:
                    raise sqlite3.OperationalError("Simulated log failure")

        store._sql_hook = hook
        with pytest.raises((sqlite3.OperationalError, FeatureStoreError)):
            store.create_task(task)

        # Tắt hook và kiểm tra task không được lưu (rollback thành công)
        store._sql_hook = None
        with pytest.raises(TaskNotFoundError):
            store.get_task(task.task_id)

