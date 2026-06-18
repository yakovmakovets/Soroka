import time

import pytest

from src.core.attachments import insert_attachment
from src.core.db import init_schema, open_db
from src.core.models import Attachment, Note
from src.core.notes import insert_note, soft_delete_note
from src.core.owners import create_or_get_owner
from src.core.purge_deleted import (
    PurgeFileError, list_purge_candidates, purge_soft_deleted,
)
from src.core.vec import upsert_embedding


def _setup(tmp_path):
    conn = open_db(str(tmp_path / "x.db"))
    init_schema(conn)
    create_or_get_owner(conn, telegram_id=1)
    return conn


def _note(conn, msg_id, *, created_at=1):
    return insert_note(conn, Note(
        owner_id=1, tg_message_id=msg_id, tg_chat_id=-1,
        kind="text", content=f"note {msg_id}", created_at=created_at,
    ))


def _soft_delete_at(conn, note_id, deleted_at):
    assert soft_delete_note(conn, note_id, reason="test")
    conn.execute("UPDATE notes SET deleted_at = ? WHERE id = ?", (deleted_at, note_id))
    conn.commit()


def _counts(conn, note_id):
    return {
        "notes": conn.execute(
            "SELECT count(*) FROM notes WHERE id = ?", (note_id,),
        ).fetchone()[0],
        "vectors": conn.execute(
            "SELECT count(*) FROM notes_vec WHERE note_id = ?", (note_id,),
        ).fetchone()[0],
        "attachments": conn.execute(
            "SELECT count(*) FROM attachments WHERE note_id = ?", (note_id,),
        ).fetchone()[0],
    }


def test_purge_soft_deleted_dry_run_does_not_delete(tmp_path):
    conn = _setup(tmp_path)
    note_id = _note(conn, 1)
    upsert_embedding(conn, note_id, [0.0] * 1024)
    path = tmp_path / "attachments" / "1" / "x.txt"
    path.parent.mkdir(parents=True)
    path.write_text("secret")
    insert_attachment(conn, Attachment(
        note_id=note_id, file_path=str(path), file_size=6,
    ))
    _soft_delete_at(conn, note_id, deleted_at=100)

    result = purge_soft_deleted(
        conn, grace_seconds=60, dry_run=True, now=200,
        attachments_root=tmp_path / "attachments",
    )

    assert result.dry_run is True
    assert result.matched_notes == 1
    assert result.deleted_notes == 1
    assert result.deleted_vectors == 1
    assert result.deleted_attachment_rows == 1
    assert result.deleted_files == 1
    assert path.exists()
    assert _counts(conn, note_id) == {
        "notes": 1, "vectors": 1, "attachments": 1,
    }


def test_purge_soft_deleted_empty_selection_is_noop(tmp_path):
    conn = _setup(tmp_path)
    active = _note(conn, 1)
    upsert_embedding(conn, active, [0.0] * 1024)

    result = purge_soft_deleted(
        conn, grace_seconds=30 * 86400, dry_run=False, now=200,
        attachments_root=tmp_path / "attachments",
    )

    assert result.matched_notes == 0
    assert result.deleted_notes == 0
    assert result.deleted_vectors == 0
    assert result.deleted_attachment_rows == 0
    assert result.deleted_files == 0
    assert result.missing_files == 0
    assert _counts(conn, active) == {"notes": 1, "vectors": 1, "attachments": 0}


def test_purge_soft_deleted_removes_old_note_vec_attachment_and_file(tmp_path):
    conn = _setup(tmp_path)
    old = _note(conn, 1)
    fresh = _note(conn, 2)
    active = _note(conn, 3)
    upsert_embedding(conn, old, [0.0] * 1024)
    upsert_embedding(conn, fresh, [0.0] * 1024)
    upsert_embedding(conn, active, [0.0] * 1024)

    root = tmp_path / "attachments"
    old_file = root / "1" / "old.txt"
    fresh_file = root / "2" / "fresh.txt"
    for path in (old_file, fresh_file):
        path.parent.mkdir(parents=True)
        path.write_text("secret")
    insert_attachment(conn, Attachment(
        note_id=old, file_path=str(old_file), file_size=6,
    ))
    insert_attachment(conn, Attachment(
        note_id=fresh, file_path=str(fresh_file), file_size=6,
    ))

    _soft_delete_at(conn, old, deleted_at=100)
    _soft_delete_at(conn, fresh, deleted_at=180)

    result = purge_soft_deleted(
        conn, grace_seconds=60, dry_run=False, now=200,
        attachments_root=root,
    )

    assert result.matched_notes == 1
    assert result.deleted_notes == 1
    assert result.deleted_vectors == 1
    assert result.deleted_attachment_rows == 1
    assert result.deleted_files == 1
    assert not old_file.exists()
    assert fresh_file.exists()
    assert _counts(conn, old) == {"notes": 0, "vectors": 0, "attachments": 0}
    assert _counts(conn, fresh) == {"notes": 1, "vectors": 1, "attachments": 1}
    assert _counts(conn, active) == {"notes": 1, "vectors": 1, "attachments": 0}


def test_purge_soft_deleted_resolves_relative_attachment_paths(tmp_path):
    conn = _setup(tmp_path)
    note_id = _note(conn, 1)
    upsert_embedding(conn, note_id, [0.0] * 1024)

    root = tmp_path / "attachments"
    relative_path = "1/nested/old.txt"
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True)
    file_path.write_text("secret")
    insert_attachment(conn, Attachment(
        note_id=note_id, file_path=relative_path, file_size=6,
    ))
    _soft_delete_at(conn, note_id, deleted_at=100)

    result = purge_soft_deleted(
        conn, grace_seconds=60, dry_run=False, now=200,
        attachments_root=root,
    )

    assert result.deleted_notes == 1
    assert result.deleted_vectors == 1
    assert result.deleted_attachment_rows == 1
    assert result.deleted_files == 1
    assert not file_path.exists()
    assert root.exists()
    assert _counts(conn, note_id) == {"notes": 0, "vectors": 0, "attachments": 0}


def test_purge_soft_deleted_tolerates_missing_files(tmp_path):
    conn = _setup(tmp_path)
    note_id = _note(conn, 1)
    upsert_embedding(conn, note_id, [0.0] * 1024)
    insert_attachment(conn, Attachment(
        note_id=note_id, file_path=str(tmp_path / "missing.txt"), file_size=6,
    ))
    _soft_delete_at(conn, note_id, deleted_at=100)

    result = purge_soft_deleted(
        conn, grace_seconds=0, dry_run=False, now=100,
        attachments_root=tmp_path / "attachments",
    )

    assert result.deleted_notes == 1
    assert result.missing_files == 1
    assert _counts(conn, note_id) == {"notes": 0, "vectors": 0, "attachments": 0}


def test_purge_soft_deleted_aborts_db_delete_on_file_error(tmp_path):
    conn = _setup(tmp_path)
    note_id = _note(conn, 1)
    upsert_embedding(conn, note_id, [0.0] * 1024)
    bad_path = tmp_path / "attachments" / "1" / "not-a-file"
    bad_path.mkdir(parents=True)
    insert_attachment(conn, Attachment(
        note_id=note_id, file_path=str(bad_path), file_size=6,
    ))
    _soft_delete_at(conn, note_id, deleted_at=100)

    with pytest.raises(PurgeFileError):
        purge_soft_deleted(
            conn, grace_seconds=0, dry_run=False, now=int(time.time()),
            attachments_root=tmp_path / "attachments",
        )

    assert _counts(conn, note_id) == {
        "notes": 1, "vectors": 1, "attachments": 1,
    }


def test_list_purge_candidates_returns_old_marked_notes(tmp_path):
    conn = _setup(tmp_path)
    old = _note(conn, 1)
    fresh = _note(conn, 2)
    active = _note(conn, 3)
    _soft_delete_at(conn, old, deleted_at=100)
    _soft_delete_at(conn, fresh, deleted_at=180)

    candidates = list_purge_candidates(conn, grace_seconds=60, now=200)

    assert [c.id for c in candidates] == [old]
    assert candidates[0].kind == "text"
    assert candidates[0].content == "note 1"
    assert active not in [c.id for c in candidates]
