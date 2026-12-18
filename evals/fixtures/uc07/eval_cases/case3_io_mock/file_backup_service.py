"""Case 3: I/O Dependency requiring Mocks - Đọc ghi file và gọi dịch vụ ngoài."""

import json
import os
import shutil
from datetime import datetime


def backup_configuration_file(source_path: str, backup_dir: str, prefix: str = "backup_") -> dict:
    """Sao lưu file cấu hình sang thư mục dự phòng, tạo timestamp và ghi log audit."""
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"File nguồn '{source_path}' không tồn tại.")

    if not os.path.isdir(backup_dir):
        os.makedirs(backup_dir, exist_ok=True)

    filename = os.path.basename(source_path)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    target_filename = f"{prefix}{timestamp_str}_{filename}"
    target_path = os.path.join(backup_dir, target_filename)

    shutil.copy2(source_path, target_path)
    file_size = os.path.getsize(target_path)

    # Ghi audit log JSON
    audit_file = os.path.join(backup_dir, "backup_audit.jsonl")
    record = {
        "source": source_path,
        "destination": target_path,
        "size_bytes": file_size,
        "timestamp": timestamp_str,
        "status": "SUCCESS",
    }
    with open(audit_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    return record


def load_remote_api_token(secret_file_path: str, default_token: str = "") -> str:
    """Đọc token từ file bí mật được bảo vệ."""
    if not os.path.exists(secret_file_path):
        return default_token
    with open(secret_file_path, "r", encoding="utf-8") as f:
        token = f.read().strip()
    return token
