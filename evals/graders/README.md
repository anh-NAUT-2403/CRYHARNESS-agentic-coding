# evals/graders

Script chấm: chép hidden test vào lúc chấm, tính chỉ số.

## UC-06 Grader (`uc06_grader.py`)

`UC06Grader` chấm độc lập các chỉ số cho bộ eval UC-06 (`evals/cases/uc06/cases.yaml`):

- `planted_defect_recall`: Tỷ lệ lỗi cài sẵn (`expected_findings`) được reviewer phát hiện đúng `file`, `rule` và `severity` (`TP / (TP + FN)`).
- `false_positive_rate`: Tỷ lệ case sạch (không cài lỗi) bị báo nhầm finding hoặc không được approve (`FP_clean / (FP_clean + TN_clean)`).
- `finding_false_discovery_rate`: Tỷ lệ finding báo nhầm trên tổng số finding đã báo (`FP_findings / total_reported_findings`), kèm số lượng `false_positive_findings`.
- `file_line_accuracy`: Tỷ lệ finding khớp đúng `file` và số dòng `line` trong ngưỡng `line_tolerance`.
- `revision_limit_compliance`: Tỷ lệ case tuân thủ giới hạn vòng sửa (`MAX_REVIEW_REVISIONS = 2`, tối đa 3 lượt review) và escalate an toàn (`awaiting_review_decision`, không phát hành diff) khi vượt giới hạn.
- `verdict_accuracy` & `escalation_safety_rate`: Độ chính xác verdict ban đầu/trạng thái cuối và đảm bảo escalation không bị trình bày như `approved`.


