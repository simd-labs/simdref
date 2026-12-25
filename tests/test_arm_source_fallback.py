"""The Arm intrinsics source when the Arm site does not answer.

``fetch_arm_acle_data`` takes the site, else the JSON files on disk, else the
cached zip. A source counts only when it parses and has intrinsics. The build
stops on zero Arm intrinsics.
"""

from __future__ import annotations

import json
import zipfile

import httpx
import pytest

from simdref import cli, ingest_catalog
from simdref import ingest_sources as src

NAMES = ("intrinsics.json", "operations.json", "examples.json")


class _Stop(Exception):
    pass


URLS = (
    src.ARM_INTRINSICS_JSON_URL,
    src.ARM_INTRINSICS_OPERATIONS_JSON_URL,
    src.ARM_INTRINSICS_EXAMPLES_JSON_URL,
)
GOOD = ('[{"name": "vaddq_s32", "SIMD_ISA": ["Neon"]}]', "[]", "[]")


@pytest.fixture
def site():
    """URL to body. A URL that is not here answers 404."""
    return {}


@pytest.fixture
def requested():
    """The URLs that the code asked for."""
    return []


@pytest.fixture
def arm_site_down(monkeypatch, tmp_path, site, requested):
    """Empty ``vendor/arm``, no cached zip, and a site that serves ``site`` only."""
    for const, name in zip(("INTRINSICS", "OPERATIONS", "EXAMPLES"), NAMES):
        monkeypatch.setattr(src, f"LOCAL_ARM_{const}_JSONS", [tmp_path / "arm" / name])
    archive = tmp_path / "arm-intrinsics.zip"
    # ``raising=False``: the control run on older sources has no such list.
    monkeypatch.setattr(src, "LOCAL_ARM_INTRINSICS_CACHE_ARCHIVES", [archive], raising=False)
    monkeypatch.setattr(src, "LOCAL_ARM_ACLE_ARCHIVES", [])
    monkeypatch.setattr(src, "LOCAL_ARM_ACLE_JSONS", [])

    def serve(request):
        url = str(request.url)
        requested.append(url)
        return httpx.Response(200 if url in site else 404, text=site.get(url, ""))

    client = httpx.Client
    monkeypatch.setattr(
        src.httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(serve))
    )
    return archive


def _write_zip(archive):
    with zipfile.ZipFile(archive, "w") as zf:
        for name, text in zip(NAMES, GOOD):
            zf.writestr(name, text)


def _write_local(tmp_path, texts):
    (tmp_path / "arm").mkdir()
    for name, text in zip(NAMES, texts):
        (tmp_path / "arm" / name).write_text(text)


@pytest.mark.parametrize("local", [None, "[]", "", "<html>"])
def test_unusable_local_files_give_the_zip_data(arm_site_down, tmp_path, local):
    if local is not None:
        _write_local(tmp_path, (local, "[]", "[]"))
    _write_zip(arm_site_down)
    payload, source = src.fetch_arm_acle_data()
    assert source.url == str(arm_site_down)
    assert json.loads(payload)["intrinsics_json"] == GOOD[0]
    # arm_instructions reads the file for the A64 summaries.
    assert tuple((tmp_path / "arm" / n).read_text() for n in NAMES) == GOOD


def test_files_on_disk_win_over_the_cached_zip(arm_site_down, tmp_path):
    _write_local(tmp_path, GOOD)
    arm_site_down.write_bytes(b"not a zip")
    assert src.fetch_arm_acle_data()[1].url == str(tmp_path / "arm")


def test_no_copy_stops_the_build(arm_site_down, requested):
    with pytest.raises(src.SourceUnavailableError):
        src.fetch_arm_acle_data()
    # The ACLE archive is not a source: it has no SVE or SME data.
    assert set(requested) <= set(URLS)


@pytest.mark.parametrize("second", [None, "<html>"])
def test_failed_download_leaves_the_local_files(arm_site_down, site, tmp_path, monkeypatch, second):
    old = ('[{"name": "old", "SIMD_ISA": ["Neon"]}]', "[]", "[]")
    _write_local(tmp_path, old)
    site[URLS[0]] = GOOD[0]
    if second is not None:
        site[URLS[1]] = second
    used = []

    def build_catalog(**kwargs):
        used.append(src.fetch_arm_acle_data()[1].url)
        raise _Stop

    monkeypatch.setattr(cli, "refresh_local_arm_a64_archive", lambda **kwargs: tmp_path)
    monkeypatch.setattr(cli, "build_catalog", build_catalog)
    with pytest.raises(_Stop):
        cli._build_runtime_locally(man_dir=tmp_path / "man")
    assert used == [str(tmp_path / "arm")]
    assert tuple((tmp_path / "arm" / n).read_text() for n in NAMES) == old


def test_download_is_saved(arm_site_down, site, tmp_path):
    site.update(zip(URLS, GOOD))
    assert src.fetch_arm_acle_data()[1].url == URLS[0]
    assert tuple((tmp_path / "arm" / n).read_text() for n in NAMES) == GOOD


def test_zero_arm_intrinsics_stops_the_build(monkeypatch):
    version = src.SourceVersion(source="s", version="v", fetched_at="t", url="the-source")
    for name in dir(ingest_catalog):
        if name.startswith("fetch_"):
            monkeypatch.setattr(ingest_catalog, name, lambda *a: ("", version))
    monkeypatch.setattr(ingest_catalog, "parse_intel_payload", lambda text: [])
    monkeypatch.setattr(ingest_catalog, "parse_arm_intrinsics_payload", lambda text: [])
    with pytest.raises(src.SourceUnavailableError, match="zero Arm intrinsics from the-source"):
        ingest_catalog.build_catalog()
