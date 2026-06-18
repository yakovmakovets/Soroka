from __future__ import annotations

import logging
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PurgeResult:
    dry_run: bool
    matched_notes: int
    deleted_notes: int = 0
    deleted_vectors: int = 0
    deleted_attachment_rows: int = 0
    deleted_files: int = 0
    missing_files: int = 0
    failed_files: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PurgeCandidate:
    id: int
    deleted_at: int
    kind: str
    title: str | None
    content: str
    source_url: str | None


class PurgeFileError(RuntimeError):
    """Файлы вложений не удалось удалить безопасно.

    Строки БД в этом случае намеренно остаются на месте, чтобы следующий
    запуск мог повторить удаление после исправления файловой ошибки. Файлы,
    которые уже удалились до сбоя, в следующем запуске будут считаться
    отсутствующими и не заблокируют физическое удаление.
    """


def purge_soft_deleted(
    conn: sqlite3.Connection, *,
    grace_seconds: int,
    dry_run: bool = True,
    now: Optional[int] = None,
    attachments_root: Optional[Path] = None,
) -> PurgeResult:
    """Физически удалить старые записи, помеченные на удаление.

    Порядок удаления:
      - файлы вложений для подходящих записей;
      - строки `notes_vec`;
      - строки `attachments`;
      - строки `notes`, чтобы существующие FTS-триггеры обновили индекс.

    `dry_run=True` только составляет список «к удалению». `attachments_root`
    необязателен: старые строки могут хранить абсолютные пути; если путь
    относительный, он считается относительно `attachments_root`.
    """
    if grace_seconds < 0:
        raise ValueError("grace_seconds должен быть неотрицательным")

    now = int(time.time()) if now is None else now
    cutoff = now - grace_seconds
    note_ids = _eligible_note_ids(conn, cutoff=cutoff)
    attachments = _attachments_for_notes(conn, note_ids)

    if dry_run:
        vector_count = _count_vectors(conn, note_ids)
        existing_files = sum(
            1 for _att_id, _note_id, raw in attachments
            if raw and _resolve_path(raw, attachments_root).exists()
        )
        missing = sum(
            1 for _att_id, _note_id, raw in attachments
            if raw and not _resolve_path(raw, attachments_root).exists()
        )
        return PurgeResult(
            dry_run=True,
            matched_notes=len(note_ids),
            deleted_notes=len(note_ids),
            deleted_vectors=vector_count,
            deleted_attachment_rows=len(attachments),
            deleted_files=existing_files,
            missing_files=missing,
        )

    deleted_files, missing_files, failed_files = _delete_attachment_files(
        attachments, attachments_root=attachments_root,
    )
    if failed_files:
        raise PurgeFileError(
            "не удалось удалить файлы вложений: " + ", ".join(failed_files)
        )

    deleted_vectors = 0
    deleted_attachment_rows = 0
    deleted_notes = 0
    with conn:
        for chunk in _chunks(note_ids):
            placeholders = ",".join("?" for _ in chunk)
            cur = conn.execute(
                f"DELETE FROM notes_vec WHERE note_id IN ({placeholders})",
                chunk,
            )
            deleted_vectors += cur.rowcount
            cur = conn.execute(
                f"DELETE FROM attachments WHERE note_id IN ({placeholders})",
                chunk,
            )
            deleted_attachment_rows += cur.rowcount
            cur = conn.execute(
                f"DELETE FROM notes WHERE id IN ({placeholders})",
                chunk,
            )
            deleted_notes += cur.rowcount

    result = PurgeResult(
        dry_run=False,
        matched_notes=len(note_ids),
        deleted_notes=deleted_notes,
        deleted_vectors=deleted_vectors,
        deleted_attachment_rows=deleted_attachment_rows,
        deleted_files=deleted_files,
        missing_files=missing_files,
    )
    logger.info(
        "физическое удаление завершено: найдено=%d заметок=%d "
        "векторов=%d строк_вложений=%d файлов=%d отсутствующих_файлов=%d",
        result.matched_notes, result.deleted_notes, result.deleted_vectors,
        result.deleted_attachment_rows, result.deleted_files,
        result.missing_files,
    )
    return result


def list_purge_candidates(
    conn: sqlite3.Connection, *,
    grace_seconds: int,
    now: Optional[int] = None,
) -> list[PurgeCandidate]:
    if grace_seconds < 0:
        raise ValueError("grace_seconds должен быть неотрицательным")
    now = int(time.time()) if now is None else now
    cutoff = now - grace_seconds
    rows = conn.execute(
        """SELECT id, deleted_at, kind, title, content, source_url
           FROM notes
           WHERE deleted_at IS NOT NULL AND deleted_at <= ?
           ORDER BY deleted_at, id""",
        (cutoff,),
    ).fetchall()
    return [
        PurgeCandidate(
            id=row[0], deleted_at=row[1], kind=row[2],
            title=row[3], content=row[4] or "", source_url=row[5],
        )
        for row in rows
    ]


def _eligible_note_ids(conn: sqlite3.Connection, *, cutoff: int) -> list[int]:
    return [
        row[0] for row in conn.execute(
            """SELECT id FROM notes
               WHERE deleted_at IS NOT NULL AND deleted_at <= ?
               ORDER BY id""",
            (cutoff,),
        ).fetchall()
    ]


def _attachments_for_notes(
    conn: sqlite3.Connection, note_ids: list[int],
) -> list[tuple[int, int, str]]:
    if not note_ids:
        return []
    out: list[tuple[int, int, str]] = []
    for chunk in _chunks(note_ids):
        placeholders = ",".join("?" for _ in chunk)
        out.extend(
            conn.execute(
                f"""SELECT id, note_id, file_path FROM attachments
                    WHERE note_id IN ({placeholders})
                    ORDER BY id""",
                chunk,
            ).fetchall()
        )
    return out


def _count_vectors(conn: sqlite3.Connection, note_ids: list[int]) -> int:
    if not note_ids:
        return 0
    total = 0
    for chunk in _chunks(note_ids):
        placeholders = ",".join("?" for _ in chunk)
        total += conn.execute(
            f"SELECT count(*) FROM notes_vec WHERE note_id IN ({placeholders})",
            chunk,
        ).fetchone()[0]
    return total


def _delete_attachment_files(
    attachments: Iterable[tuple[int, int, str]], *,
    attachments_root: Optional[Path],
) -> tuple[int, int, tuple[str, ...]]:
    deleted = 0
    missing = 0
    failed: list[str] = []
    for _att_id, _note_id, raw_path in attachments:
        if not raw_path:
            missing += 1
            continue
        path = _resolve_path(raw_path, attachments_root)
        try:
            path.unlink()
            deleted += 1
            _prune_empty_parents(path, stop_at=attachments_root)
        except FileNotFoundError:
            missing += 1
        except OSError as e:
            failed.append(f"{path}: {e}")
    return deleted, missing, tuple(failed)


def _resolve_path(raw_path: str, attachments_root: Optional[Path]) -> Path:
    path = Path(raw_path)
    if path.is_absolute() or attachments_root is None:
        return path
    return attachments_root / path


def _prune_empty_parents(path: Path, *, stop_at: Optional[Path]) -> None:
    if stop_at is None:
        return
    stop = stop_at.resolve()
    parent = path.parent
    while True:
        try:
            resolved = parent.resolve()
        except FileNotFoundError:
            break
        if resolved == stop or stop not in resolved.parents:
            break
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def _chunks(items: list[int], size: int = 500) -> Iterable[list[int]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]
