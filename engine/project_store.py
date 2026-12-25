"""SQLite WAL project store, zero-copy photo staging, single-page swap/reorder, and storage slimmer."""
from __future__ import annotations

from contextlib import contextmanager
import json
import shutil
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Iterator, Optional

from .paths import DEFAULT_PROJECTS_ROOT

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS project_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pages (
    id TEXT PRIMARY KEY,
    page_index INTEGER NOT NULL,
    source_path TEXT NOT NULL,
    staged_path TEXT NOT NULL,
    split_side TEXT NOT NULL DEFAULT 'single',
    binding_side TEXT NOT NULL DEFAULT 'auto',
    status TEXT NOT NULL DEFAULT 'pending',
    rendered_path TEXT,
    thumb_path TEXT,
    is_color INTEGER NOT NULL DEFAULT 0,
    dewarp_mode TEXT,
    curvature_score REAL DEFAULT 0.0,
    sharpness_score REAL DEFAULT 0.0,
    needs_review INTEGER NOT NULL DEFAULT 0,
    review_reasons_json TEXT NOT NULL DEFAULT '[]',
    six_points_json TEXT NOT NULL DEFAULT '[]',
    overrides_json TEXT NOT NULL DEFAULT '{}',
    ocr_json TEXT,
    rotation_deg INTEGER NOT NULL DEFAULT 0,
    oriented_source_path TEXT,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pages_order ON pages(page_index);
"""


class ProjectStore:
    def __init__(self, project_dir: Path):
        self.project_dir = Path(project_dir)
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.project_dir / "project.db"
        self.staged_dir = self.project_dir / "staged_inputs"
        self.oriented_dir = self.project_dir / "oriented"
        self.rendered_dir = self.project_dir / "rendered"
        self.thumbs_dir = self.project_dir / "previews"
        self.exports_dir = self.project_dir / "exports"
        for d in (self.staged_dir, self.oriented_dir, self.rendered_dir, self.thumbs_dir, self.exports_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            # Safe migration for existing project.db files created before rotation_deg / oriented_source_path
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(pages)").fetchall()
            }
            if "rotation_deg" not in existing_cols:
                conn.execute("ALTER TABLE pages ADD COLUMN rotation_deg INTEGER NOT NULL DEFAULT 0")
            if "oriented_source_path" not in existing_cols:
                conn.execute("ALTER TABLE pages ADD COLUMN oriented_source_path TEXT")

    def set_meta(self, **kwargs: Any) -> None:
        with self._connect() as conn:
            for k, v in kwargs.items():
                conn.execute(
                    "INSERT INTO project_meta(key, value) VALUES(?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (k, json.dumps(v, ensure_ascii=False)),
                )

    def get_meta(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM project_meta").fetchall()
        out: dict[str, Any] = {}
        for r in rows:
            try:
                out[r["key"]] = json.loads(r["value"])
            except Exception:
                out[r["key"]] = r["value"]
        return out

    def add_page(
        self,
        *,
        page_index: int,
        source_path: str,
        staged_path: str,
        split_side: str = "single",
        binding_side: str = "auto",
    ) -> str:
        pid = uuid.uuid4().hex[:12]
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pages(
                    id, page_index, source_path, staged_path, split_side, binding_side, status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (pid, page_index, source_path, staged_path, split_side, binding_side, now),
            )
        return pid

    def list_pages(self, only_needs_review: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM pages"
        if only_needs_review:
            sql += " WHERE needs_review = 1"
        sql += " ORDER BY page_index ASC"
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_page(self, page_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pages WHERE id = ?", (page_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def update_page(self, page_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = time.time()
        cols = []
        vals = []
        for k, v in fields.items():
            cols.append(f"{k} = ?")
            vals.append(v)
        vals.append(page_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE pages SET {', '.join(cols)} WHERE id = ?", vals)

    def reorder_pages(self, ordered_page_ids: list[str]) -> None:
        with self._connect() as conn:
            for idx, pid in enumerate(ordered_page_ids):
                conn.execute("UPDATE pages SET page_index = ?, updated_at = ? WHERE id = ?", (idx, time.time(), pid))

    def slim_project(self) -> dict[str, Any]:
        """Purge large intermediate rendered/oriented images and .agl blobs while retaining metadata, overrides, and OCR."""
        freed_bytes = 0
        for d in (self.rendered_dir, self.oriented_dir):
            for p in d.glob("*"):
                if p.is_file():
                    freed_bytes += p.stat().st_size
                    p.unlink(missing_ok=True)
        for agl in self.project_dir.glob("*.agl"):
            freed_bytes += agl.stat().st_size
            agl.unlink(missing_ok=True)
        with self._connect() as conn:
            conn.execute("UPDATE pages SET rendered_path = NULL, oriented_source_path = NULL")
        # VACUUM must run outside an implicit transaction
        vconn = sqlite3.connect(str(self.db_path), isolation_level=None, timeout=30.0)
        try:
            vconn.execute("VACUUM")
        finally:
            vconn.close()
        self.set_meta(slimmed=True, slimmed_at=time.time())
        return {"freed_bytes": freed_bytes, "freed_mb": round(freed_bytes / (1024 * 1024), 2)}

    @staticmethod
    def _row_to_dict(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["is_color"] = bool(d.get("is_color"))
        d["needs_review"] = bool(d.get("needs_review"))
        d["review_reasons"] = json.loads(d.pop("review_reasons_json", "[]") or "[]")
        d["six_points_norm"] = json.loads(d.pop("six_points_json", "[]") or "[]")
        d["overrides"] = json.loads(d.pop("overrides_json", "{}") or "{}")
        d["rotation_deg"] = int(d.get("rotation_deg") or 0) % 360
        d["oriented_source_path"] = d.get("oriented_source_path") or d.get("staged_path")
        ocr_raw = d.pop("ocr_json", None)
        d["has_ocr"] = bool(ocr_raw)
        d["ocr"] = json.loads(ocr_raw) if ocr_raw else None
        return d


def list_all_projects(root: Path = DEFAULT_PROJECTS_ROOT) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for d in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir() or not (d / "project.db").is_file():
            continue
        store = ProjectStore(d)
        meta = store.get_meta()
        pages = store.list_pages()
        items.append(
            {
                "project_id": d.name,
                "project_dir": str(d),
                "title": meta.get("title", d.name),
                "writing_mode": meta.get("writing_mode", "horizontal"),
                "binding_direction": meta.get("binding_direction", "l2r"),
                "layout": meta.get("layout", "single"),
                "page_size_preset": meta.get("page_size_preset", "auto"),
                "page_count": len(pages),
                "needs_review_count": sum(1 for p in pages if p["needs_review"]),
                "slimmed": bool(meta.get("slimmed", False)),
                "created_at": meta.get("created_at", d.stat().st_mtime),
            }
        )
    return items
