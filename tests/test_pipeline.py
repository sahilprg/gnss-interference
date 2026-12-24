import datetime as dt
import json

import pyarrow.dataset as ds
from conftest import REGIONS

from gnssguard.ingest.pipeline import ingest_day, is_done, manifest_path
from gnssguard.ingest.releases import parse_preferred
from gnssguard.ingest.stream import MultiPartStream

DAY = dt.date(2026, 10, 26)


def test_multipart_stream_concatenates(split_archive):
    expected = b"".join(open(p, "rb").read() for p in split_archive)
    s = MultiPartStream(split_archive)
    got = b""
    while chunk := s.read(7777):
        got += chunk
    assert got == expected and s.total_read == len(expected)


def test_ingest_day_end_to_end(tmp_path, split_archive):
    out = tmp_path / "processed"
    m = ingest_day(DAY, REGIONS, out, sources=split_archive, max_decode_error_share=0.5)
    assert m["trace_files"] == 4
    assert m["decode_errors"] == 1
    assert m["rows_per_region"] == {"north": 4, "overlap": 2}
    assert m["complete_day"] is True
    assert is_done(out, DAY)
    assert not list(out.glob(".tmp-*"))

    table = ds.dataset(out, format="parquet", partitioning="hive").to_table()
    assert table.num_rows == 6
    assert set(table.column("region").to_pylist()) == {"north", "overlap"}


def test_ingest_skips_finished_day(tmp_path, split_archive):
    out = tmp_path / "processed"
    ingest_day(DAY, REGIONS, out, sources=split_archive, max_decode_error_share=0.5)
    before = manifest_path(out, DAY).read_text(encoding="utf-8")
    ingest_day(DAY, REGIONS, out, sources=["/does/not/exist"])  # must not open sources
    assert manifest_path(out, DAY).read_text(encoding="utf-8") == before


def test_sample_run_is_not_marked_done(tmp_path, split_archive):
    out = tmp_path / "processed"
    m = ingest_day(DAY, REGIONS, out, sources=split_archive, max_traces=1)
    assert m["complete_day"] is False
    assert not is_done(out, DAY)
    assert json.loads(manifest_path(out, DAY).read_text(encoding="utf-8"))["trace_files"] == 1


def test_too_many_decode_errors_mark_the_day_incomplete(tmp_path, split_archive):
    out = tmp_path / "processed"
    m = ingest_day(DAY, REGIONS, out, sources=split_archive)  # 1 of 4 files unreadable
    assert m["decode_errors"] == 1 and m["complete_day"] is False
    assert not is_done(out, DAY)


def test_changed_region_box_needs_a_new_run(tmp_path, split_archive):
    import dataclasses

    out = tmp_path / "processed"
    ingest_day(DAY, REGIONS, out, sources=split_archive, max_decode_error_share=0.5)
    assert is_done(out, DAY, REGIONS) and is_done(out, DAY, REGIONS[:1])
    moved = [dataclasses.replace(REGIONS[0], lat_max=REGIONS[0].lat_max + 1)]
    assert not is_done(out, DAY, moved)


def test_parse_preferred():
    base = "https://github.com/adsblol/globe_history_2026/releases/download"
    text = (
        f"{base}/v2026.10.26-planes-readsb-prod-0/v2026.10.26-planes-readsb-prod-0.tar.ab,"
        f"{base}/v2026.10.26-planes-readsb-prod-0/v2026.10.26-planes-readsb-prod-0.tar.aa\n"
        f"{base}/v2025.12.17-planes-readsb-mlatonly-0/v2025.12.17-planes-readsb-mlatonly-0.tar\n"
    )
    got = parse_preferred(text)
    assert list(got) == [DAY]
    assert got[DAY][0].endswith(".tar.aa")  # parts sorted into order


def test_changed_point_format_needs_a_new_run(tmp_path, split_archive, monkeypatch):
    from gnssguard.ingest import pipeline

    out = tmp_path / "processed"
    ingest_day(DAY, REGIONS, out, sources=split_archive, max_decode_error_share=0.5)
    assert is_done(out, DAY, REGIONS)
    monkeypatch.setattr(pipeline, "POINTS_SCHEMA", "points/99")
    assert not pipeline.is_done(out, DAY, REGIONS)


def test_deleted_or_changed_files_mean_the_day_is_redone(tmp_path, split_archive):
    # review of 9 Nov 2026: `daily --cleanup` deletes the files but keeps the manifest,
    # and a rerun used to skip the day and publish from nothing
    import shutil

    out = tmp_path / "processed"
    ingest_day(DAY, REGIONS, out, sources=split_archive, max_decode_error_share=0.5)
    assert is_done(out, DAY, REGIONS)
    shutil.rmtree(out / "region=north" / f"date={DAY.isoformat()}")
    assert not is_done(out, DAY, REGIONS)  # files gone: redo
    ingest_day(DAY, REGIONS, out, sources=split_archive, max_decode_error_share=0.5)
    assert is_done(out, DAY, REGIONS)
    m = json.loads(manifest_path(out, DAY).read_text(encoding="utf-8"))
    m["rows_per_region"]["overlap"] += 1  # files that do not hold what the manifest says
    manifest_path(out, DAY).write_text(json.dumps(m), encoding="utf-8")
    assert not is_done(out, DAY, REGIONS)


def test_interrupted_ingest_leaves_no_manifest(tmp_path, split_archive, monkeypatch):
    import shutil

    from gnssguard.ingest import pipeline

    out = tmp_path / "processed"
    ingest_day(DAY, REGIONS, out, sources=split_archive, max_decode_error_share=0.5)
    calls = {"n": 0}
    real_move = shutil.move

    def move_then_die(src, dst):  # killed after moving the first region
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real_move(src, dst)
    monkeypatch.setattr(pipeline.shutil, "move", move_then_die)
    try:
        ingest_day(DAY, REGIONS, out, sources=split_archive, max_decode_error_share=0.5,
                   force=True)
    except KeyboardInterrupt:
        pass
    # half old, half new on disk: no manifest, so nothing treats the day as done
    assert not manifest_path(out, DAY).exists() and not is_done(out, DAY)


def _short_copy(tmp_path, sample_traces):
    """A copy like adsb.lol's preferred 2026-11-16: a valid archive holding part of the
    day, followed by bytes that are never part of it."""
    import gzip
    import io
    import tarfile

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        tr = sample_traces[0]
        icao = tr["icao"].lower()
        data = gzip.compress(json.dumps(tr).encode())
        ti = tarfile.TarInfo(f"./traces/{icao[-2:]}/trace_full_{icao}.json")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    p = tmp_path / "short.tar"
    p.write_bytes(buf.getvalue() + b"\x00" * 12_000_000)  # well past the 4 MB read buffer
    return [str(p)]


def test_a_copy_that_holds_only_part_of_the_day_is_skipped(tmp_path, split_archive,
                                                            sample_traces, monkeypatch):
    # review of 21 Dec 2026: adsb.lol's preferred copy of 16 Nov ends at 55% of its bytes;
    # ingest read it as a whole day and the published day was withheld three times
    from gnssguard.ingest import pipeline

    short = _short_copy(tmp_path, sample_traces)
    monkeypatch.setattr(pipeline, "candidates", lambda day: [short, split_archive])
    out = tmp_path / "processed"
    m = ingest_day(DAY, REGIONS, out, max_decode_error_share=0.5)
    assert m["sources"] == split_archive and m["complete_day"]
    assert [s["sources"] for s in m["short_copies_skipped"]] == [short]
    assert m["short_copies_skipped"][0]["bytes_read"] < 0.95 * m["short_copies_skipped"][0]["bytes"]
    assert is_done(out, DAY)


def test_when_every_copy_is_short_the_day_is_incomplete(tmp_path, sample_traces, monkeypatch):
    from gnssguard.ingest import pipeline

    short = _short_copy(tmp_path, sample_traces)
    monkeypatch.setattr(pipeline, "candidates", lambda day: [short])
    out = tmp_path / "processed"
    m = ingest_day(DAY, REGIONS, out)
    assert not m["complete_day"] and not is_done(out, DAY)  # withheld and retried, not published


def test_a_sample_run_is_not_mistaken_for_a_short_copy(tmp_path, split_archive, monkeypatch):
    from gnssguard.ingest import pipeline

    monkeypatch.setattr(pipeline, "candidates", lambda day: [split_archive])
    m = ingest_day(DAY, REGIONS, tmp_path / "p", max_traces=1)
    assert m["short_copies_skipped"] == []


def test_candidates_preferred_first_then_the_other_copies(monkeypatch):
    from gnssguard.ingest import releases

    pref = ["https://x/v2026.11.16-planes-readsb-staging-0/a.tar.aa"]
    prod = ["https://x/v2026.11.16-planes-readsb-prod-0/a.tar.aa"]
    monkeypatch.setattr(releases, "resolve_day", lambda day, s=None: pref)
    monkeypatch.setattr(releases, "_probe_all", lambda s, day: [prod, pref])
    assert releases.candidates(DAY) == [pref, prod]
    monkeypatch.setattr(releases, "resolve_day", lambda day, s=None: (_ for _ in ()).throw(
        LookupError("none")))
    monkeypatch.setattr(releases, "_probe_all", lambda s, day: [])
    import pytest
    with pytest.raises(LookupError):
        releases.candidates(DAY)
