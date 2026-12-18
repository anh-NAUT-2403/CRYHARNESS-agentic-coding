"""Dedicated SQLite memory store for UC-08 past CI/test failure diagnoses (separate from UC-04)."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from harness.safety.redaction import redact_secret_values
from harness.schemas.log_triage import FailureCategory, LogTriageReport, PastIncidentMatch

DEFAULT_INCIDENT_DB_PATH = Path(".harness/incidents.sqlite3")


_JUNK_VALUES = {"x", "xx", "placeholder", "todo", "tbd", "n/a", "na", "none", "...", "-"}


def usable_incident(signature: str, root_cause: str, action: str) -> bool:
    """Bản ghi cũ có giá trị giữ chỗ/quá ngắn thì không được dẫn lại làm chẩn đoán."""
    checks = ((signature, 8), (root_cause, 30), (action, 20))
    return all(
        value.strip().casefold() not in _JUNK_VALUES and len(value.strip()) >= minimum
        for value, minimum in checks
    )


class IncidentStore:
    """Stores past failure diagnoses per repo and retrieves matches via signature + keyword overlap."""

    def __init__(
        self,
        repo_root: str | Path,
        db_path: str | Path = DEFAULT_INCIDENT_DB_PATH,
    ) -> None:
        repo = Path(repo_root).resolve(strict=True)
        if not repo.is_dir():
            raise ValueError("repo_root must be a directory")
        self.repo_id = hashlib.sha256(os.path.normcase(str(repo)).encode("utf-8")).hexdigest()
        self.db_path = Path(db_path).absolute()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_id TEXT NOT NULL,
                    error_signature TEXT NOT NULL,
                    keywords TEXT NOT NULL,
                    category TEXT NOT NULL,
                    root_cause TEXT NOT NULL,
                    affected_files TEXT NOT NULL,
                    recommended_action TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_incidents_repo_sig "
                "ON incidents (repo_id, error_signature)"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path)
        try:
            db.execute("PRAGMA secure_delete=ON")
            with db:
                yield db
        finally:
            db.close()

    def record(self, report: LogTriageReport, keywords: list[str]) -> int:
        sig = redact_secret_values(report.error_signature).strip()
        kw_json = json.dumps(sorted({k.casefold() for k in keywords if k.strip()}))
        files_json = json.dumps(list(report.affected_files))
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            cur = db.execute(
                """INSERT INTO incidents
                (repo_id, error_signature, keywords, category, root_cause, affected_files,
                 recommended_action, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    self.repo_id,
                    sig,
                    kw_json,
                    report.category.value,
                    redact_secret_values(report.root_cause),
                    files_json,
                    redact_secret_values(report.recommended_action),
                    now,
                ),
            )
            return int(cur.lastrowid or 0)

    def find_similar(
        self,
        error_signature: str,
        keywords: list[str],
        *,
        limit: int = 3,
    ) -> list[PastIncidentMatch]:
        sig_norm = error_signature.strip().casefold()
        query_kw = {k.casefold() for k in keywords if len(k.strip()) >= 3}
        with self._connect() as db:
            rows = db.execute(
                """SELECT id, error_signature, keywords, category, root_cause, recommended_action
                FROM incidents WHERE repo_id = ? ORDER BY id DESC LIMIT 200""",
                (self.repo_id,),
            ).fetchall()

        scored: list[tuple[float, PastIncidentMatch]] = []
        seen_sigs: set[str] = set()
        for row_id, sig, kw_raw, cat, root_cause, action in rows:
            sig_low = sig.strip().casefold()
            if sig_low in seen_sigs or not usable_incident(sig, root_cause, action):
                continue
            try:
                stored_kw = set(json.loads(kw_raw))
            except (ValueError, TypeError):
                stored_kw = set()
            score = 0.0
            reason = ""
            if sig_norm and sig_low == sig_norm:
                score = 10.0
                reason = "Khớp chính xác chữ ký lỗi (error_signature)."
            elif sig_norm and (sig_norm.split("@")[0].strip() == sig_low.split("@")[0].strip()):
                score = 6.0
                reason = "Khớp cùng loại ngoại lệ và thông điệp lỗi."
            else:
                overlap = query_kw & stored_kw
                if len(overlap) >= 2:
                    union = query_kw | stored_kw
                    score = len(overlap) / max(1, len(union)) * 5.0
                    reason = f"Trùng từ khoá lỗi: {', '.join(sorted(overlap)[:4])}."
            if score > 0.0:
                seen_sigs.add(sig_low)
                scored.append(
                    (
                        score,
                        PastIncidentMatch(
                            incident_id=row_id,
                            error_signature=sig,
                            category=FailureCategory(cat),
                            root_cause=root_cause,
                            recommended_action=action,
                            match_reason=reason,
                        ),
                    )
                )

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [match for _, match in scored[:limit]]

    def list(self, *, limit: int = 20) -> list[dict[str, object]]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT id, error_signature, category, root_cause, affected_files,
                recommended_action, created_at
                FROM incidents WHERE repo_id = ? ORDER BY id DESC LIMIT ?""",
                (self.repo_id, limit),
            ).fetchall()
        return [
            {
                "id": r[0],
                "error_signature": r[1],
                "category": r[2],
                "root_cause": r[3],
                "affected_files": json.loads(r[4]),
                "recommended_action": r[5],
                "created_at": r[6],
            }
            for r in rows
        ]

    def clear(self) -> int:
        with self._connect() as db:
            return db.execute("DELETE FROM incidents WHERE repo_id = ?", (self.repo_id,)).rowcount
