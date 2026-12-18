# harness

Coding agent theo kiến trúc phân lớp. Phụ thuộc đi một chiều, lớp trên dùng lớp dưới:

```
(phần mềm: Web/CLI/MCP)  apps/web, evals/run.py, harness.mcp; gọi workflows qua *Deps
   workflows         graph LangGraph cho từng UC
      agents         vòng lặp agent + khai báo từng agent
         llm · tools · safety · tracing · sandbox      dịch vụ nền, không biết agents/workflows
            schemas                                    kiểu dữ liệu dùng chung (Pydantic)
```

Đã làm:
- UC-01: `schemas`, `llm`, `tools`, `safety`, `tracing`, `agents`, `workflows/triage`
- UC-03 phase 1: `sandbox` (`workspace.py`, `runner.py`)
- UC-03 phase 2: `apply_patch`, `run_tests`, test guard và diff budget
- UC-03 phase 3: `skills.py`, skill `bug-fix`, schema và bốn agent trong `agents/bugfixer.py`
- UC-03 phase 4: `workflows/bugfix.py`, vòng lặp có ngân sách, rollback, regression và nối UC-01
- UC-04 phase 1/2: schema, SQLite task store, agent đề xuất patch, workflow và resume theo task_id
- UC-02, UC-05 tới UC-08, UC-11 và web: xem bảng UC trong README gốc và `docs/architecture.md`.
Đối chiếu với kiến trúc tham chiếu của đề tài: xem `docs/architecture.md`.

---

## Sandbox (UC-03 Phrase 1: Workspace & Safe Test Runner)

Thư mục `src/harness/sandbox/` cung cấp hạ tầng thực thi an toàn cho repository kiểm thử:

### 1. Workspace (`src/harness/sandbox/workspace.py`)
- Quản lý bản sao độc lập của repository nguồn tại `.workspaces/<run_id>/`.
- Từ chối đường dẫn workspace trùng với repo nguồn hoặc là thư mục cha chứa repo nguồn trước khi overwrite; không xoá repo gốc do cấu hình nhầm.
- **Lọc thông tin nhạy cảm khi sao chép**: Bỏ qua `.env`, `.env.*`, `.ssh/`, `.aws/`, các file private key/certificate (`*.key`, `*.pem`, `id_rsa`), nhưng vẫn giữ lại các tệp mẫu an toàn (`.env.example`, `.env.sample`, `.env.template`).
- **Bảo vệ Symlink**:
  - Không sao chép các symlink tuyệt đối từ repo nguồn để tránh nguy cơ trỏ ngược và ghi đè vào file gốc.
  - Từ chối sao chép các symlink trỏ ra ngoài repository nguồn (chống path traversal/exfiltration).
  - Chuẩn hoá các symlink tương đối an toàn nội bộ repo sang workspace đích.
- **Snapshot và Diff**:
  - `checkpoint(name)`: Lưu trạng thái hiện tại của workspace.
  - `restore(name)`: Khôi phục chính xác trạng thái tại checkpoint (tự dọn các file tạo mới sau checkpoint).
  - Checkpoint force-track file đã bị `.gitignore` bỏ qua để restore bảo toàn đầy đủ nội dung ban đầu.
  - `diff()`: Sinh diff git giữa trạng thái hiện tại và bản sao ban đầu.
  - `cleanup()`: Dọn dẹp an toàn thư mục workspace khi hoàn thành.
  - Tuyệt đối không thay đổi repository gốc.

### 2. Safe Test Runner (`src/harness/sandbox/runner.py`)
- **Cô lập mạng ở cấp hệ điều hành (Fail-closed)**:
  - Bắt buộc kiểm tra ranh giới cô lập mạng cấp HĐH trước khi chạy pytest. Tuyệt đối không tin cậy biến môi trường do caller cung cấp. Nếu môi trường không hỗ trợ, runner từ chối chạy (`NetworkIsolationUnavailableError`).
  - **Linux**: Sử dụng Linux network namespace qua `unshare -n` hoặc `unshare -n -r`.
  - **macOS**: Sử dụng Seatbelt sandbox qua `sandbox-exec` với profile `(deny network*)`.
  - **Windows / Container**: Sử dụng `DockerContainerProvider` với container chạy `--network none` và `--pull=never`.
  - **Phòng vệ theo chiều sâu**: Luôn nạp `sitecustomize.py` chặn socket API cấp Python và xoá toàn bộ biến môi trường proxy (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, ...).
- **Giới hạn thời gian (Timeout)**:
  - Cố định tối đa 120.0 giây (`MAX_TIMEOUT_SECONDS = 120.0`), không thể vô hiệu hoá hoặc nới lỏng.
  - Khi timeout, runner cưỡng bức dừng toàn bộ cây tiến trình con qua `psutil`, `taskkill` (Windows), hoặc `SIGKILL` (POSIX), đóng stream pipe bị nghẽn và dọn sạch container qua `docker rm -f`.
  - Sau cả lượt pytest thành công, runner dọn process group và các tiến trình con đã xác minh trên POSIX; trên Windows, Windows Job Object tự kết thúc toàn bộ tiến trình thuộc lượt chạy khi đóng job.
  - Không trao đổi PID qua file do mã test kiểm soát. Runner chỉ dừng process group/job đã gắn với tiến trình pytest của lượt hiện tại.
- **Làm sạch môi trường & kết quả**:
  - `HOME`, `USERPROFILE`, `TMP`, `TEMP`, `TMPDIR` trỏ vào thư mục tạm thời riêng biệt của lượt chạy.
  - Lọc sạch toàn bộ biến môi trường nhạy cảm (`*API_KEY*`, `*TOKEN*`, `*SECRET*`, `*PASSWORD*`, `*CREDENTIAL*`, ...).
  - Traceback lỗi và thông báo trong `TestReport` được lọc qua `redact_secret_values` và cắt gọn tối đa 800 ký tự.
- **Xác thực target**: Chỉ cho phép target nằm bên trong workspace, chặn path traversal (`..`) và file ngoài workspace (`InvalidTargetError`).
- **Import `src/`**: Thêm `<workspace>/src` lên đầu `PYTHONPATH` để test dùng đúng code trong bản sao, trước editable install trên host.

---

## Hướng dẫn thiết lập Docker Image cho Test Runner

Vì Docker container được cấu hình bắt buộc với cờ `--network none` và `--pull=never`:
- Container hoàn toàn **không có kết nối mạng Internet** trong suốt quá trình chạy test.
- Docker daemon **không tự động tải/pull** image từ registry khi thực thi lệnh `docker run`.
- **Không thể chạy `pip install`** bên trong container khi test đang diễn ra.

Do đó, toàn bộ dependencies của repository mục tiêu và công cụ kiểm thử `pytest` bắt buộc phải được cài đặt sẵn vào Docker image trên máy host trước khi chạy.

### 1. Chuẩn bị Dockerfile mẫu cho repo mục tiêu
Tạo file `Dockerfile` để đóng gói môi trường kiểm thử cho repo:

```dockerfile
FROM python:3.12-slim

# Cài đặt git, build tools nếu repository yêu cầu
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Cài đặt pytest và các dependencies của project
RUN pip install --no-cache-dir pytest==8.3.4 pytest-cov pytz
# Ví dụ: cài đặt dependencies của repo requests / flask / django
# COPY requirements.txt /tmp/requirements.txt
# RUN pip install --no-cache-dir -r /tmp/requirements.txt
```

### 2. Build Docker Image trên máy host
Chạy lệnh build và gắn tag cho image mặc định:

```bash
docker build -t harness-test-runner:py312-pytest8.3.4 .
```

### 3. Cấu hình Docker Image cho Test Runner
Hệ thống hỗ trợ 4 cơ chế cấu hình image theo thứ tự ưu tiên từ cao xuống thấp:

1. **Tham số trực tiếp qua API `run_pytest`**:
   ```python
   from harness.sandbox import run_pytest

   report = run_pytest(workspace.path, docker_image="my-custom-runner:1.0")
   ```
2. **Cấu hình cấp project qua hàm `set_default_docker_image`**:
   ```python
   from harness.sandbox import set_default_docker_image

   set_default_docker_image("my-custom-runner:1.0")
   ```
3. **Biến môi trường hệ thống**:
   ```bash
   export HARNESS_DOCKER_IMAGE="my-custom-runner:1.0"
   # Trên PowerShell:
   # $env:HARNESS_DOCKER_IMAGE = "my-custom-runner:1.0"
   ```
4. **Image mặc định dự phòng**:
   - `DEFAULT_DOCKER_IMAGE = "harness-test-runner:py312-pytest8.3.4"`.

### 4. Tiền kiểm tra (Pre-flight Checks)
Trước khi bắt đầu thực thi test, `DockerContainerProvider` tự động thực hiện hai bước tiền kiểm tra độc lập và nghiêm ngặt:
1. `docker image inspect <image>`: Kiểm tra image đã có sẵn trên host cục bộ hay chưa. Nếu chưa, ném `NetworkIsolationUnavailableError` kèm hướng dẫn build image.
2. `docker run --rm --network none --pull=never <image> python -m pytest --version`: Xác minh `pytest` có thể khởi chạy bình thường trong môi trường không mạng. Nếu thiếu pytest, ném `NetworkIsolationUnavailableError` với hướng dẫn cài đặt dependencies.

### 5. Quản lý Thời hạn Đơn vị (Single 120s Deadline) & Ngân sách Cleanup
- **Đồng hồ Timeout duy nhất (`TimeoutClock`)**: Khởi tạo ngay từ dòng đầu của `run_pytest`, bao trùm toàn bộ: chọn provider, kiểm tra daemon, tiền kiểm tra inspect/pytest, khởi chạy test, thu hồi cây tiến trình và dọn dẹp container.
- **Ngân sách Cleanup dự phòng (`_calculate_cleanup_reserve`)**: Trích trước một khoảng thời gian hữu hạn (tối đa `DEFAULT_CLEANUP_BUDGET = 5.0s`, tỷ lệ với tổng timeout) trong deadline để kết thúc test sớm hơn tương ứng.
- **Trừ thời gian Popen khỏi ngân sách thực thi**:
  - Sau khi `Popen()` trả về, runner tính lại thời gian thực thi còn được phép từ `TimeoutClock.remaining()` trừ đi teardown reserve.
  - Tuyệt đối không dùng timeout tương đối tính trước `Popen` nếu có thể làm vượt deadline còn lại.
  - Nếu sau `Popen()` không còn ngân sách thực thi dương, dừng process/container ngay, dọn dẹp trong ngân sách còn lại và trả `timed_out=True`.
- **Dừng tiến trình trên Windows khi `wait_timeout <= 0`**:
  - Trong fallback `taskkill` trên Windows (khi không có `psutil`), nếu `wait_timeout <= 0`, runner kích hoạt dừng ngay lập tức không chờ (non-waiting) qua `subprocess.Popen(["taskkill", "/F", "/T", "/PID", ...])` và `os.kill(pid, signal.SIGTERM)`, không bỏ qua việc dừng cây tiến trình và không làm nghẽn deadline.
- **Thu hồi container an toàn**:
  - Khi test timeout, container luôn được dừng/xoá bằng `docker rm -f` với thời gian trích trước.
  - Lệnh `docker rm -f` không bao giờ chạy vô hạn và có timeout hữu hạn lấy từ `TimeoutClock.remaining()`.
  - Tổng thời gian lượt chạy không vượt quá deadline 120 giây; báo cáo ghi nhận `timed_out=True` với `duration` phản ánh thời gian thực tế.

