"""Persistent storage for explicitly supplied repository conventions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from harness.schemas.memory import MemoryEntry

DEFAULT_MEMORY_DB_PATH = Path(".harness/memory.sqlite3")


class RepoMemory:
    def __init__(self, repo_root: str | Path, db_path: str | Path = DEFAULT_MEMORY_DB_PATH) -> None:
        repo = Path(repo_root).resolve(strict=True)
        if not repo.is_dir():
            raise ValueError("repo_root must be a directory")
        self.repo_id = hashlib.sha256(os.path.normcase(str(repo)).encode("utf-8")).hexdigest()
        self.db_path = Path(db_path).absolute()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS conventions (
                repo_id TEXT NOT NULL, key TEXT NOT NULL, category TEXT NOT NULL,
                convention TEXT NOT NULL, PRIMARY KEY (repo_id, key))""")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db_path)
        try:
            db.execute("PRAGMA secure_delete=ON")
            with db:
                yield db
        finally:
            db.close()

    def remember(self, entry: MemoryEntry) -> None:
        entry = MemoryEntry.model_validate(entry.model_dump())
        with self._connect() as db:
            db.execute(
                """INSERT INTO conventions (repo_id, key, category, convention) VALUES (?, ?, ?, ?)
                ON CONFLICT(repo_id, key) DO UPDATE SET
                category=excluded.category, convention=excluded.convention""",
                (self.repo_id, entry.key, entry.category, entry.convention),
            )

    def list(self) -> list[MemoryEntry]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT key, category, convention FROM conventions WHERE repo_id=? ORDER BY key",
                (self.repo_id,),
            ).fetchall()
        entries = []
        for key, category, convention in rows:
            try:
                entries.append(MemoryEntry(key=key, category=category, convention=convention))
            except ValidationError:
                # Ignore unsafe or invalid data from a modified or older database.
                continue
        return entries

    def forget(self, key: str) -> bool:
        with self._connect() as db:
            return (
                db.execute(
                    "DELETE FROM conventions WHERE repo_id=? AND key=?", (self.repo_id, key)
                ).rowcount
                > 0
            )

    def clear(self) -> int:
        with self._connect() as db:
            return db.execute("DELETE FROM conventions WHERE repo_id=?", (self.repo_id,)).rowcount


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="View, save or delete repository conventions")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--db", default=DEFAULT_MEMORY_DB_PATH)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("show")
    remember = commands.add_parser("remember")
    remember.add_argument("key")
    remember.add_argument("category")
    remember.add_argument("convention")
    forget = commands.add_parser("forget")
    forget.add_argument("key")
    commands.add_parser("clear")
    args = parser.parse_args(argv)
    try:
        if args.command == "remember":
            entry = MemoryEntry(key=args.key, category=args.category, convention=args.convention)
            RepoMemory(args.repo, args.db).remember(entry)
            print("Convention saved")
            return 0
        memory = RepoMemory(args.repo, args.db)
        if args.command == "show":
            print(json.dumps([entry.model_dump() for entry in memory.list()], indent=2))
        elif args.command == "forget":
            print(json.dumps({"deleted": memory.forget(args.key)}))
        else:
            print(json.dumps({"deleted": memory.clear()}))
    except (ValueError, OSError, sqlite3.Error):
        parser.exit(2, "Memory operation failed: invalid, sensitive or unavailable data\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
