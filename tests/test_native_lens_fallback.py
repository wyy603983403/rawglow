from __future__ import annotations

import sqlite3

import pytest

from rawglow.native_lens import remove_lens_from_library


def _library(path, operations):
    with sqlite3.connect(path) as db:
        db.execute("create table images (id integer, history_end integer)")
        db.execute("create table history (imgid integer, num integer, operation text)")
        db.execute("insert into images values (1, ?)", (len(operations),))
        db.executemany("insert into history values (1, ?, ?)", list(enumerate(operations)))
    return path


def test_trailing_lens_entry_is_removed_and_history_end_restored(tmp_path):
    library = _library(tmp_path / "library.db", ["exposure", "denoiseprofile", "lens"])
    remove_lens_from_library(library)
    with sqlite3.connect(library) as db:
        assert db.execute("select history_end from images").fetchone() == (2,)
        rows = db.execute("select operation from history order by num").fetchall()
    assert rows == [("exposure",), ("denoiseprofile",)]


def test_refuses_when_the_last_entry_is_not_lens(tmp_path):
    library = _library(tmp_path / "library.db", ["exposure", "lens", "denoiseprofile"])
    with pytest.raises(ValueError, match="trailing lens"):
        remove_lens_from_library(library)
