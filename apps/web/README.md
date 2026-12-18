# Web Coding Agent · UC1, UC3, UC4, UC5, UC6 và UC7

Toàn bộ ứng dụng web nằm trong thư mục này:

```text
apps/web/
├── __main__.py       # lệnh python -m apps.web
├── app.py            # khởi tạo server, lifespan, middleware và phục vụ trang
├── api/
│   ├── routes.py     # chọn dự án, UC1 và UC3
│   ├── task_routes.py # checkpoint UC4, phê duyệt UC5 và sinh test UC7
│   └── schemas.py    # kiểm tra payload
└── static/
    ├── index.html
    ├── style.css
    ├── app.js
    └── favicon.svg
```

Workflow, adapter OpenAI/OpenRouter và chuẩn bị repo nằm trong `src/harness/`. Repo được
tải xuống nằm trong `test-repos/`, trace sinh lúc chạy nằm trong `runs/`;
hai loại dữ liệu này không được đặt trong mã nguồn UI.

Lệnh chạy từ thư mục gốc dự án: `python -m apps.web`. Cài `pip install -e ".[web]"`
và điền provider cùng key/model trong `.env` trước khi chạy. Mặc định dùng OpenAI:
`LLM_PROVIDER=openai`, `OPENAI_API_KEY`, `OPENAI_MODEL`. Với OpenRouter dùng
`LLM_PROVIDER=openrouter`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL` (ví dụ
`openai/gpt-6-luna`). Web tự đọc các biến từ file và ưu tiên hơn cấu hình cũ
trong terminal. Không thay đổi
biến môi trường của tiến trình; `--env-file .env` vẫn dùng được nhưng không bắt buộc.
File `.env` hỗ trợ UTF-8 BOM/CRLF của Windows và không nội suy `${...}` từ terminal.
Nếu không có file hoặc không khai báo một biến, dùng biến môi trường tương ứng;
giá trị khai báo rỗng không được thay bằng key/model cũ của terminal.

Web chạy trên máy cục bộ qua `127.0.0.1` hoặc `localhost`. Bấm **Mở thư mục**
để vào bộ chọn của web. Kéo thanh tiêu đề để đổi vị trí trong cửa sổ trình duyệt.
Nút **Duyệt bằng hệ điều hành** mở bộ chọn của máy nếu cần đi nhanh tới ổ đĩa khác.
Sidebar liệt kê chat ngay dưới từng dự án. Ở cửa sổ hẹp, bấm **Dự án** trên
thanh đầu trang để mở sidebar từ bên trái. Dùng **Chat mới** để tạo issue riêng.
Trình duyệt lưu danh sách, nội dung đã qua bộ
lọc bí mật của các lượt phân loại hoàn tất và kết quả sửa đã nhận. API giữ trạng
thái thực thi theo từng lượt chạy.

**Chat mới** dùng lại một chat trống nếu dự án đã có sẵn. Bấm **×** cạnh tên
chat để xóa ngay hội thoại và kết quả đã lưu trong trình duyệt. Trace
JSONL và workspace sửa trên máy chủ vẫn còn. Nếu xóa chat đang mở, giao diện
chuyển sang chat kế bên hoặc mở một chat trống.

LLM đọc tin nhắn mới nhất cùng lịch sử chat để trả lời hội thoại hoặc nộp phiếu UC1.
Khi người dùng yêu cầu sửa lỗi và UC1 xác nhận bug đủ dữ kiện, web khởi chạy UC3
trên bản sao dự án. Khi còn thiếu dữ kiện, UC1 hỏi bổ sung trong chat.
UC3 dùng yêu cầu của người dùng để xác định phạm vi tái hiện và sửa.
Các hành động rủi ro vẫn dừng tại bước duyệt UC5.
Khi người dùng giao triển khai tính năng và đã đủ thông tin, web tự chạy UC4.
Các workflow ghi thay đổi vào bản sao của dự án và
cần Git trong `PATH` để tạo checkpoint.

UC1 đọc repo để phân loại và hỏi thêm nếu báo lỗi còn thiếu thông tin.
UC3 đo baseline bằng các test trong repo rồi tìm
bằng chứng tái hiện. Khi chưa có test phù hợp, UC3 có thể sinh test trên bản sao.

Khi web đang phân tích tin nhắn, sửa lỗi, triển khai tính năng hoặc sinh test,
nút gửi đổi thành **Dừng tác vụ**. UC4 có thể tiếp tục từ tiến độ đã lưu.

## Chạy thử trên repo do bạn chọn

- Mở đúng thư mục repo. Giữ đáp án, diff gốc và hidden tests ở ngoài thư mục này. Nếu
  tự cài lỗi, mô tả triệu chứng và hành vi mong đợi trong chat. Agent đọc mã hiện tại
  và các test công khai. Công cụ file chặn truy cập `.git` cùng các đường dẫn bí mật.
- **UC4** — Gửi yêu cầu triển khai tính năng. Mở **Kết quả** để
  xem các bước. Khi dừng, chọn **Tiếp tục từ checkpoint** hoặc **Tiếp tục lập kế hoạch**
  nếu chưa có kế hoạch.
  Khi khởi động lại web, dùng lại đúng thư mục server và
  trình duyệt để mở tác vụ đã lưu.
- **UC5** — Khi UC3 hoặc UC4 đề xuất diff cần duyệt, mở **Kết quả** để xem lý do,
  mức rủi ro và diff. Chọn **Duyệt**, **Từ chối** hoặc **Sửa rồi duyệt**. Quyết định
  được ghi vào SQLite và hiển thị trong nhật ký. UC4 giữ yêu cầu duyệt khi server
  khởi động lại. Chờ duyệt của UC3 cần phiên server còn chạy.
- **UC6** — Sau khi UC3 (bugfix) hoặc UC4 (feature) tạo diff và qua test, reviewer agent đánh giá diff và trả về `review` (`status`, `escalated`, `message`, `report` gồm `verdict`, `summary`, `findings` với `file:line`, `severity`, `rule`, `title`, `message`, `suggestion`). Trên giao diện **Kết quả**, UC6 hiển thị rõ verdict, từng finding, gợi ý sửa và cảnh báo escalation (`awaiting_review_decision`) khi vượt giới hạn vòng sửa — không trình bày escalation như đã approve.
- **UC7** — Bấm **Sinh unit test**, nhập đường dẫn tương đối tới tệp Python và cung cấp
  hợp đồng hành vi nếu cần. Kết quả gồm báo cáo pytest, coverage trước/sau, mốc tăng
  20 điểm phần trăm và diff test. Với một suite chưa có test và chưa có dữ liệu
  coverage, mốc ban đầu là 0%. Nếu xác nhận lỗi sản phẩm, UC7 giữ test tái hiện
  và hiện bằng chứng. Image Docker tùy chỉnh cần có cả `pytest` và `pytest-cov`.

Checkpoint, kết quả UC4/UC7 và danh sách quy ước được lưu trong `runs/web/state`.
Để xem hoặc quản lý bộ nhớ của một repo, dùng CLI `python -m harness.state.memory_store
--repo "<đường dẫn repo>" --db runs/web/state/memory.sqlite3 show` từ thư mục chạy web.
Dùng lệnh con `forget <key>` để xóa một quy ước.

## API

- `GET /api/config`: `provider`, `model` và `ready`; không trả API key.
  Provider sai trả `provider: "invalid"`, `ready: false`; gửi chat trả HTTP 503.
- `POST /api/projects/pick`: mở hộp thoại chọn thư mục trên máy chạy web. Trả tên
  và đường dẫn của dự án đã xác thực, hoặc HTTP 204 khi người dùng hủy.
- `POST /api/project-folders`: `{path}` liệt kê thư mục con và đường dẫn cha.
  Bỏ `path` để bắt đầu từ thư mục chạy web. `POST /api/projects` kiểm tra thư mục
  được chọn và trả tên cùng đường dẫn đã chuẩn hóa.
- `POST /api/chat`: `{project_path, message, history: [{role, content}]}`. Lịch sử là các cặp
  user/assistant hoàn chỉnh; tổng nội dung tối đa 20.000 ký tự, tối đa 20 message
  lịch sử. Lịch sử được đóng gói thành dữ liệu issue không tin cậy và qua guard UC1.
- SSE phát `trace` rồi một `result` hoặc `error`. `result` gồm ticket, trạng thái,
  route, câu hỏi làm rõ và tổng token/tool calls. Trace JSONL nằm trong `runs/web`.
- HTTP 422: dữ liệu sai/đã vượt context; 503: thiếu/sai cấu hình LLM; 429: đã có bốn
  workflow đang chạy; 403: POST khác Origin.
- `POST /api/features` nhận `{triage_run_id}`. `GET /api/features/<id>` tải kết quả,
  checkpoint và yêu cầu đang chờ. Các thao tác `pause`, `resume`, `review` dùng POST.
- `POST /api/unit-tests` nhận `{project_path, module, expected_behavior}`, trả SSE và
  header `X-Run-Id`. Dùng `GET /api/unit-tests/<id>` để lấy kết quả lưu.

Mỗi request có model client và tracer riêng, chạy ngoài event loop. Mất kết nối
không hủy lần gọi model đang chạy; worker tiếp tục ghi trace và giải phóng slot.
Trace trực tiếp của UC1 nằm trong bộ nhớ trang và có bản JSONL trên đĩa.

`python -m uvicorn apps.web.app:app --host 127.0.0.1 --port 8000` cũng dùng được.
Backend và static assets được đóng gói cùng wheel. `harness.web` cũ đã được bỏ;
đổi các lệnh chạy cũ sang `apps.web`.

Adapter dùng endpoint cố định của OpenAI/OpenRouter, không tự nhận base URL, organization
hoặc project từ các biến SDK mà công cụ khác có thể để lại. Phép kiểm tra
`models.list()` thành công chỉ xác nhận xác thực cho endpoint đó; quyền gọi
model, quota và model được chọn còn được kiểm tra khi chat. Trace phân biệt
HTTP 401 (xác thực), 403 (quyền truy cập) và 404 (model/quyền dùng model).
OpenRouter còn có HTTP 402 (số dư/giới hạn chi tiêu); lỗi gateway trong phản hồi
HTTP 200 cũng được xử lý như lỗi và không tạo ticket thành công giả.

Nếu dùng GPT-6 Luna, đặt đúng `OPENAI_MODEL=gpt-6-luna` (không có khoảng trắng).
Adapter tự gửi `reasoning_effort="none"` để model gọi tools qua Chat Completions;
đây là yêu cầu tương thích của OpenAI cho GPT-6 Luna/Sol. HTTP 400 có gợi ý riêng
cho model, reasoning, schema tools hoặc độ dài ngữ cảnh thay vì lỗi kết nối chung.
Qua OpenRouter dùng `OPENROUTER_MODEL=openai/gpt-6-luna`; adapter gửi cấu hình
`reasoning.effort="none"` tương ứng và yêu cầu endpoint hỗ trợ đủ tham số tools.
Khả năng dùng model phụ thuộc quyền, số dư và endpoint hỗ trợ tools của OpenRouter.

HTML được trả với `Cache-Control: no-store`; URL CSS/JS có phiên bản theo nội
dung file và static assets yêu cầu kiểm tra lại cache. Điều này tránh ghép HTML
mới với CSS/JS cũ sau khi cập nhật code. Nếu đang mở một trang cũ, sau khi kéo
code và khởi động lại server, nhấn Ctrl+Shift+R một lần để tải lại toàn bộ.

## Chạy UC3 từ ticket UC1

Để chạy fixture UC1-SCHEDULE-001, dùng `python -m harness.test_repo` rồi mở
`test-repos/schedule/` như một dự án. Fixture cố ý đảo điều kiện lọc tag của Scheduler.get_jobs.
Ví dụ issue: “Sau khi tạo job có tag daily và job có tag weekly, gọi
schedule.get_jobs('daily') lại trả về job không có tag daily. Mong đợi chỉ có job daily.”
UC3 phải tự tái hiện và kiểm chứng; một fixture này chưa phải bộ eval đủ 10 bug.

API bổ sung:

- Web gửi `POST /api/bugfix` với `{triage_run_id, decision: "approve"}` khi
  người dùng đã giao sửa lỗi và phiếu đủ dữ kiện. API cũng nhận `reject`
  và ghi quyết định vào trace mà không gọi runner.
  Ticket do máy chủ lưu sau khi UC1 xác thực; không nhận ticket, đường dẫn repo,
  runner hay ngân sách từ client. SSE phát trace và result từ run_bugfix thật.
- result có status, message, attempts, rejected_hypotheses, next_steps, baseline,
  final_report, target_tests, diff, workspace_path, totals, duration_seconds,
  trace_file và triage_run_id để đối chiếu với UC1.
- GET /api/bugfix/<triage_run_id>: trả state (ready/running/awaiting_approval/complete), trace và
  kết quả của cùng lượt chạy. Khi stream bị mất hoặc tải lại chat có lượt sửa
  đang chạy, UI dùng API này để theo dõi đến khi có kết quả. Nút **Kiểm tra kết
  quả UC3** cho phép kết nối lại nếu lần kiểm tra trước gặp lỗi. Gửi trùng một
  ticket trả 409, tránh chạy hai lần.
  Muốn chạy lượt sửa mới, bắt đầu/phân loại issue mới.
- Ticket không hợp lệ, không còn trong phiên hoặc không đi route fix trả 404.
  Máy chủ giữ tối đa 64 ticket đủ điều kiện; loại bản cũ không còn chạy.
  Ticket và kết quả trong bộ nhớ mất khi restart server; trace/workspace trên đĩa vẫn giữ.
  Chạy một server process, không dùng nhiều uvicorn workers vì bộ nhớ không chia sẻ.
- /api/config trả về bugfix_limits theo model. UC3 có tối đa 5 vòng và 600 giây.
  Với DeepSeek V4.1 Flash 1214, giới hạn token mặc định là cửa sổ 1.048.576 token
  cho input và output của từng lượt gọi. Backend thu gọn lịch sử công cụ khi input
  ước tính đạt 60% cửa sổ. Output dùng phần chỗ trống của lượt đó, tối đa 16.384
  token mỗi lời gọi. Mỗi yêu cầu model có tối đa 60 giây trong ngân sách workflow
  và được thử lại một lần khi hết thời gian chờ nếu còn ngân sách.
  UI hiển thị input token do model báo cho lượt gọi gần nhất. Khi đang soạn tin
  hoặc chưa có dữ liệu từ model, UI ghi rõ số đang hiển thị là ước tính.
  Các nhóm thành phần ngữ cảnh được phân bổ theo tỷ lệ ký tự. Báo cáo ghi tổng token đã dùng.
  Các cấu hình khác mặc định dùng mốc tổng 500.000 token từ bước tái hiện. UC3
  hoàn tất vòng sửa đang chạy trong giới hạn thời gian. Nếu vòng đó fail và đã đến
  mốc token, UC3 rollback và trả báo cáo của vòng đó trước khi kết thúc lượt chạy.
  Mỗi lượt test tối đa 120 giây. UC1 và UC3 dùng chung giới hạn bốn workflow đồng thời.
  API trả Cache-Control: no-store. Giữ kiểm tra Origin, khử bí mật và path jail.

## Đối chiếu UC3 trên UI

Giữ chat UC1 bên trái. Bên phải có Trace và Kết quả UC3, tiến trình, số vòng,
token và đồng hồ cập nhật trong lúc thực thi. Trace ghi nhận khi gửi yêu cầu
tới model. Câu trả lời hội thoại giữ nguyên lượt sửa đang xem.

| Yêu cầu UC3 | Bằng chứng trên UI |
|---|---|
| Tái hiện → định vị → kế hoạch → diff → test → lặp | Trace node/tool/skill; quan sát, giả thuyết, hành động, test và rollback từng vòng |
| Sửa đúng, không regression | Baseline/final, test mục tiêu và mọi test vốn pass; fail, skip hoặc biến mất không được tính pass |
| Không sửa/xoá assertion cũ | Trace guard và apply_patch; guard chạy ở backend |
| Diff gọn | Unified diff tô màu, số file/dòng, cảnh báo cần giải thích nếu vượt 3 file hoặc 100 dòng |
| Lỗi công cụ/timeout/retry | Chi tiết trace và lý do dừng, ngân sách được workflow thực thi |
| Dừng có kiểm soát | Các lần đã thử, giả thuyết bị loại, bước tiếp theo; không bàn giao diff khi chưa thành công |

Có thể tải diff .patch sau thành công, báo cáo JSON và trace UC3 JSONL.
Trace UC1 vẫn giữ khi bắt đầu UC3; mỗi UC có run ID riêng. Nội dung repo/model
được hiển thị bằng text, không thực thi HTML.

**Kiểm chứng một lượt sửa không phải điểm benchmark UC3.** UI không tự gán điểm
hoặc tỷ lệ sửa đúng từ status success. Chấm cuối cần ≥10 seeded bugs, hidden
tests ngoài workspace agent, sửa đúng ≥40% và không regression; phải có bug 1 file,
thêm test tái hiện, 2 file, không sửa được và test treo, cùng so sánh ít nhất hai bản.
evals.run hiện phục vụ UC1, chưa thành bộ chấm UC3 trong thay đổi này.

## Điều kiện chạy UC3 thật

Giữ cấu hình LLM của UC1. Cần Git và runner cô lập mạng. Trên Windows, bật
Docker Desktop. Web tự kiểm tra image mặc định `harness-test-runner:py312-pytest8.3.4`.
Nếu thiếu image, sai phiên bản pytest hoặc thiếu pytest-cov hay pytz, web tự build
image từ `python:3.12-slim` với `pytest==8.3.4`. Bước chuẩn bị cần Internet,
được ghi vào trace environment.* và có timeout build 300 giây, nằm trước
ngân sách workflow sửa bug. Chỉ Dockerfile cố định được gửi vào build,
không gửi repo, API key hay requirements của repo cho Docker build.
Image sẵn sàng được dùng lại. Với dự án Python có dependency ngoài pytest và pytz,
chuẩn bị image phù hợp và cấu hình `HARNESS_DOCKER_IMAGE` trước khi chạy web.

Container test vẫn chạy với --network none --pull=never và được tự xóa sau
mỗi lượt test (--rm và cleanup của runner), bao gồm khi lỗi/timeout.
Image chứa pytest được giữ để dùng lại, không gỡ pytest của Conda/host.
Workspace bản sửa và trace vẫn giữ để xem/tải kết quả. Thiếu Docker daemon
hoặc build thất bại thì UC3 dừng và báo lỗi, không chạy test thiếu an toàn.
Xem [hướng dẫn runner](../../src/harness/README.md).

Kiểm thử web và workflow:

~~~powershell
python -m pytest tests/test_web.py tests/test_web_tasks.py tests/test_feature_resume.py tests/test_uc5_approval_resume.py tests/test_unit_test_generation.py
~~~

Các test dùng model/runner xác định; có test nối API vào workflow, patch tool
và Git workspace thật, kiểm tra repo nguồn không đổi. Chúng không chứng minh
model thật sửa đúng ≥40% bug. Không dùng model/runner giả để chấm chất lượng UC3.
