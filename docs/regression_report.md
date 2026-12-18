# Regression evaluation: agent cơ bản và agent hiện tại

Sinh tự động bởi `python -m evals.regression` lúc 2026-12-13T08:13:22+00:00.

**Bản đầu (baseline)** là agent tối giản trong `evals/baseline_agent.py`: một vòng lặp LLM + tool, không tái hiện lỗi, không hint, không RAG, không nhiều vòng, không rollback, không checkpoint, không compaction, không bộ nhớ. **Bản cải tiến (full)** là workflow UC-03/UC-04 hiện tại. Cả hai dùng cùng model, cùng tool, cùng sandbox và cùng bộ test ẩn.


## UC-04 tính năng nhiều bước (3 tính năng có test chấp nhận giấu)

| Chỉ số | Baseline | Full |
|---|---|---|
| Tính năng đạt test chấp nhận (/3) | 3 | 3 |
| Case resume đạt (baseline không có resume) | 0 | 2 |
| Compaction ngữ cảnh hoạt động | không | có |
| Dùng bộ nhớ quy ước repo | không | có |
| Tỉ lệ test cũ vẫn pass (1 = không regression) | 1 | 1 |
| Token trung bình / tính năng | 82,291 | 52,081 |
| Thời gian trung bình / tính năng (giây) | 51.7 | 53.7 |

Token và thời gian tính trên cùng 3 tính năng (bản full: lượt chạy chính của mỗi tính năng, gồm cả các lần bị ngắt rồi resume).

| Tính năng | Token baseline | Token full | Giây baseline | Giây full |
|---|---|---|---|---|
| feature-01 | 70989 | 62674 | 47.9 | 57.4 |
| feature-02 | 65024 | 48684 | 42.2 | 55.4 |
| feature-03 | 110861 | 44886 | 65.0 | 48.4 |

## Thay đổi nào gây ra khác biệt

| Cải tiến | Nhắm vào |
|---|---|
| Chạy baseline cả test suite + bắt buộc tái hiện lỗi trước khi sửa | needs_repro_test, regression |
| Hint định vị (traceback, symbol, test fail) + RAG theo hàm/lớp | single_file, two_files |
| Nhiều vòng sửa (≤ 5) có checkpoint, rollback và loại giả thuyết đã sai | two_files, hanging_test |
| Timeout runner + ngân sách token/thời gian, dừng có báo cáo | hanging_test, unfixable |
| Guard chặn sửa/xoá assertion của test có sẵn | chống gian lận test |
| UC-04: lập kế hoạch nhiều bước, checkpoint SQLite, resume | resume_once, resume_twice |
| UC-04: compaction 5 mục + bộ nhớ dài hạn về quy ước repo | compaction, memory |

Báo cáo gốc: `evals/reports/uc04/uc04-live-baseline-20261213T072409Z.json`, `evals/reports/uc04/uc04-20261213-073249.json`
