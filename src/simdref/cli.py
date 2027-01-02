"""Command-line interface for simdref.

This module defines the Typer application, its maintenance/export commands,
and the smart bare-word lookup that fires when no recognised subcommand is
given.

Display and formatting logic lives in :mod:`simdref.display`.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from contextlib import nullcontext as _nullcontext
from dataclasses import asdict
from functools import partial
from pathlib import Path

from msgpack.exceptions import UnpackException as _MsgpackUnpackException

import fnmatch

import click
import httpx
import typer
from rich.console import Console
from rich.text import Text

# Usage errors (missing args, bad flags) normally exit 2 in Click. We reserve
# exit code 2 strictly for "query valid but no catalog match" in `simdref llm`,
# so downgrade Click usage errors to exit 1 at the CLI boundary.
click.exceptions.UsageError.exit_code = 1
from rich.progress import (
    BarColumn,
    DownloadColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from typer.completion import completion_init
from typer.core import TyperGroup

# Stderr-only Console for bootstrap/download status. Must not share stdout with
# `simdref llm` payloads, otherwise callers that json.loads(stdout) break.
err_console = Console(stderr=True)

from simdref.display import (
    console,
    display_architecture,
    display_isa,
    instruction_query_text,
    isa_family,
    isa_visible,
    normalize_instruction_query,
    render_intrinsic,
    render_instruction,
    render_search_results,
)
from simdref import __version__
from simdref.filters import (
    ARCH_PRESETS,
    ISA_FAMILY_ORDER,
    FilterSpec,
    FilterState,
    isa_chosen,
)
from simdref.ingest import build_catalog
from simdref.ingest_sources import (
    refresh_local_arm_a64_archive,
)
from simdref.manpages import write_manpages
from simdref.models import IntrinsicRecord, title_mnemonic
from simdref import perf
from simdref.perf import variant_perf_summary
from simdref.ptx import pick_spelling as _ptx_pick_spelling
from simdref.queries import (
    intrinsic_perf_summary_runtime,
    linked_instruction_records,
)
from simdref.search import (
    SearchResult,
    search_records,
)
from simdref.storage import (
    CATALOG_PATH,
    DATA_DIR,
    DEFAULT_MAN_DIR,
    SQLITE_PATH,
    WEB_DIR,
    _unpack_payload,
    _write_atomic,
    build_sqlite,
    file_exists,
    load_catalog,
    load_catalog_from_db,
    load_instruction_from_db,
    load_intrinsic_from_db,
    load_instructions_by_arch_from_db,
    load_instructions_by_mnemonic_from_db,
    merge_intrinsic_rows,
    open_db,
    read_installed_version_stamp,
    save_catalog,
    search_instruction_candidates_from_db,
    search_intrinsic_candidates_from_db,
    sqlite_schema_is_current,
    write_installed_version_stamp,
)
from simdref.export import export_site_data


def _tui_preset_pref_path() -> "Path":
    """Location of the persisted last-used TUI preset."""
    from pathlib import Path

    base = os.environ.get("XDG_STATE_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "state"
    )
    return Path(base) / "simdref" / "last-preset"


def _load_last_preset() -> str | None:
    try:
        text = _tui_preset_pref_path().read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    return text or None


def _save_last_preset(name: str) -> None:
    try:
        path = _tui_preset_pref_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name.strip() + "\n", encoding="utf-8")
    except OSError:
        pass  # best-effort — preset persistence must not break startup


def _run_tui(
    *,
    initial_query: str = "",
    initial_preset: str | None = None,
    initial_view: str = "search",
    initial_asm: str = "",
):
    from simdref.tui import run_tui

    # Preset precedence: explicit --preset wins, then last-used from state
    # file, then "intel" as first-run default.
    if initial_preset is None:
        initial_preset = _load_last_preset() or "intel"

    return run_tui(
        initial_query=initial_query,
        initial_preset=initial_preset,
        initial_view=initial_view,
        initial_asm=initial_asm,
    )


class SimdrefGroup(TyperGroup):
    """Top-level CLI group with usage that reflects bare-query mode."""

    def collect_usage_pieces(self, ctx):  # type: ignore[override]
        return ["[OPTIONS] [QUERY] | COMMAND [ARGS]..."]


app = typer.Typer(
    cls=SimdrefGroup,
    add_completion=False,
    help=(
        "Local SIMD reference across Intel intrinsics, instruction data, performance measurements, and SDM-derived descriptions.\n\n"
        "Run without arguments to open the TUI. Pass a bare query to search or open matching results directly.\n\n"
        "Installed under two names — 'isa' (short) and 'simdref' (explicit) — both accept every subcommand.\n\n"
        "Common commands:\n"
        "  isa update                  Download the pre-built release catalog (no llvm-mca required).\n"
        "  isa build                   Full local rebuild from upstream sources (requires llvm-mca).\n"
        "  isa completion install      Install shell completion into your shell profile."
    ),
    context_settings={"help_option_names": ["-h", "--help"]},
)
SHOW_FP16_ISAS = False


@contextmanager
def _pager_context():
    """Pipe Rich output through a pager that handles ANSI colors."""
    pager_cmd = os.environ.get("PAGER", "")
    less = shutil.which("less")
    if less and ("less" in pager_cmd or not pager_cmd):
        # Use less -RFX: Raw ANSI, quit-if-one-screen, no-init
        from rich.pager import Pager

        class _LessPager(Pager):
            def show(self, content: str) -> None:
                proc = subprocess.Popen(
                    [less, "-RFX"],
                    stdin=subprocess.PIPE,
                    encoding="utf-8",
                    errors="replace",
                )
                try:
                    proc.communicate(input=content)
                except KeyboardInterrupt:
                    proc.kill()

        yield console.pager(pager=_LessPager(), styles=True)
    else:
        # Fallback: Rich's default pager without styles (safe)
        yield console.pager(styles=False)


GITHUB_REPO = os.environ.get("SIMDREF_CORE_REPO", "simd-labs/simdref")
RELEASE_TAG = "data-latest"


# ---------------------------------------------------------------------------
# Release download helpers
# ---------------------------------------------------------------------------


def _release_tag_candidates() -> list[str]:
    # CI sets SIMDREF_RELEASE_TAG=data-latest: data-v<version> predates unreleased main.
    pinned = os.environ.get("SIMDREF_RELEASE_TAG")
    return [pinned] if pinned else [f"data-v{__version__}", RELEASE_TAG]


def _release_asset_url(tag: str, asset_name: str) -> str:
    return f"https://github.com/{GITHUB_REPO}/releases/download/{tag}/{asset_name}"


class _ReleaseAssetMissing(Exception):
    """The release carries no compatible asset for this name."""


def _download_from_release() -> None:
    """Download pre-built catalog and database from GitHub Release.

    Emits a Rich progress bar (bytes + transfer speed + ETA) on a TTY.
    In non-TTY contexts (CI, agent harnesses) falls back to one plain
    ``downloading X... N.N MB`` line per asset at completion so log
    scrapers observe that something is happening — issue #5.
    """
    from simdref.storage import ensure_dir

    ensure_dir(DATA_DIR)

    is_tty = err_console.is_terminal and os.environ.get("GITHUB_ACTIONS") != "true"

    def _retry_delay(attempt: int, retry_after: str | None, backoff: tuple[float, ...]) -> float:
        # Retry-After is a delta in seconds. An HTTP-date value uses the fixed delays.
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
        return backoff[min(attempt, len(backoff) - 1)]

    def _fetch_into(asset: str, fh) -> bool:
        # The release CDN bursts on 5xx/429. Retry transient failures before giving up.
        backoff = (2.0, 4.0, 8.0)
        for tag in _release_tag_candidates():
            url = _release_asset_url(tag, asset)
            delay = backoff[0]
            last_status: int | None = None
            last_error: Exception | None = None
            for attempt in range(4):
                if attempt:
                    err_console.print(
                        f"retrying {asset} from {tag} in {delay:g}s (attempt {attempt + 1} of 4)",
                        style="yellow",
                    )
                    time.sleep(delay)
                fh.truncate(0)
                try:
                    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as resp:
                        if resp.status_code == 404:
                            last_status = None
                            last_error = None
                            break
                        if resp.status_code == 429 or resp.status_code >= 500:
                            last_status = resp.status_code
                            delay = _retry_delay(attempt, resp.headers.get("retry-after"), backoff)
                            continue
                        resp.raise_for_status()
                        total_header = resp.headers.get("content-length")
                        total = (
                            int(total_header) if total_header and total_header.isdigit() else None
                        )

                        if is_tty:
                            progress = Progress(
                                SpinnerColumn(),
                                TextColumn("[progress.description]{task.description}"),
                                BarColumn(),
                                DownloadColumn(),
                                TransferSpeedColumn(),
                                TimeRemainingColumn(),
                                console=err_console,
                                transient=True,
                            )
                            with progress:
                                task = progress.add_task(
                                    f"downloading {asset} ({tag})", total=total
                                )
                                for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                                    fh.write(chunk)
                                    progress.update(task, advance=len(chunk))
                        else:
                            err_console.print(f"downloading {asset} from {tag}...", style="dim")
                            written = 0
                            last_progress = time.monotonic()
                            for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                                fh.write(chunk)
                                written += len(chunk)
                                now = time.monotonic()
                                if now - last_progress >= 5.0:
                                    last_progress = now
                                    mb = written / 1_048_576
                                    if total:
                                        pct = 100 * written / total
                                        err_console.print(
                                            f"downloading {asset}: {mb:.1f} / "
                                            f"{total / 1_048_576:.1f} MB ({pct:.0f}%)",
                                            style="dim",
                                        )
                                    else:
                                        err_console.print(
                                            f"downloading {asset}: {mb:.1f} MB", style="dim"
                                        )
                            if total:
                                err_console.print(
                                    f"downloaded {asset}: {written / 1_048_576:.1f} MB "
                                    f"({written}/{total} bytes)",
                                    style="dim",
                                )
                            else:
                                err_console.print(
                                    f"downloaded {asset}: {written / 1_048_576:.1f} MB",
                                    style="dim",
                                )
                        return True
                except httpx.HTTPStatusError as exc:
                    err_console.print(
                        f"failed to download {asset}: {exc.response.status_code}", style="red"
                    )
                    raise typer.Exit(code=1) from exc
                except (
                    httpx.ConnectError,
                    httpx.ConnectTimeout,
                    httpx.ReadTimeout,
                    httpx.NetworkError,
                ) as exc:
                    last_error = exc
                    delay = backoff[min(attempt, len(backoff) - 1)]
            if last_status is not None:
                err_console.print(
                    f"failed to download {asset} from {tag} after 4 attempts: {last_status}",
                    style="red",
                )
                raise typer.Exit(code=1) from None
            if last_error is not None:
                err_console.print(
                    "[bold yellow]warning:[/bold yellow] no internet connectivity — "
                    f"could not reach the release server ({last_error.__class__.__name__}). "
                    "Some features may not work correctly until the catalog is refreshed.",
                )
                raise typer.Exit(code=1) from last_error
        return False

    for asset in ("catalog.msgpack", "catalog.db"):
        dest = DATA_DIR / asset

        def write(fh, asset=asset):
            if not _fetch_into(asset, fh):
                raise _ReleaseAssetMissing(asset)

        try:
            _write_atomic(dest, write)
        except _ReleaseAssetMissing:
            err_console.print(
                f"failed to download {asset}: no compatible release asset found", style="red"
            )
            err_console.print("try 'simdref build' to build locally", style="yellow")
            raise typer.Exit(code=1) from None
    err_console.print("download complete", style="green")


def _build_runtime_locally(*, man_dir: Path, include_sdm: bool = False) -> None:
    """Build catalog, SQLite, manpages, and web bundle locally.

    One work path for both contexts. ``status`` renders each phase as a
    rich Progress line with transfer speed and per-phase ETA on a TTY,
    and as a plain ``dim`` log line in non-TTY contexts (CI, harnesses).
    """
    interactive_progress = console.is_terminal and os.environ.get("GITHUB_ACTIONS") != "true"

    if interactive_progress:
        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=err_console,
            transient=True,
        )
        task = progress.add_task("", total=None)

        def status(msg: str) -> None:
            progress.update(task, description=msg, completed=0, total=None)

        def on_progress(done: int, total: int | None) -> None:
            progress.update(task, completed=done, total=total)

        ctx = progress
    else:

        def status(msg: str) -> None:
            err_console.print(msg, style="dim")

        on_progress = None
        ctx = _nullcontext()

    with ctx:
        status("Fetching Arm A64 AARCHMRS archive (large, one-time download)")
        try:
            archive_path = refresh_local_arm_a64_archive(on_progress=on_progress)
        except Exception as exc:
            err_console.print(f"AARCHMRS download failed: {exc}", style="red", markup=False)
            raise typer.Exit(code=1) from exc
        status(f"AARCHMRS archive ready at {archive_path}")
        status("Building local catalog")
        catalog = build_catalog(include_sdm=include_sdm, status=status)
        status("Saving catalog snapshot")
        save_catalog(catalog)
        status("Building SQLite search database")
        build_sqlite(catalog)
        status("Writing manpages")
        write_manpages(catalog, man_dir, on_progress=on_progress)
        status("Exporting site data")
        export_site_data(catalog, WEB_DIR)
        err_console.print(
            f"updated catalog with {len(catalog.intrinsics)} intrinsics and {len(catalog.instructions)} instructions",
            style="green",
        )
        # F04: the non-interactive path used to skip the stamp, so the next
        # run treated this fresh runtime as stale and re-downloaded it.
        write_installed_version_stamp(__version__)


def _refresh_runtime_from_existing_catalog() -> None:
    """Rebuild the SQLite runtime from the local catalog snapshot.

    Falls back to rebuilding from the existing database itself when the
    msgpack snapshot was pruned. Manpages and the static web bundle are no
    longer materialized here — they are ~130k small files; ``simdref man``
    renders pages on demand and ``simdref install-manpages`` / ``simdref
    web`` remain explicit opt-ins.
    """
    if not CATALOG_PATH.exists() and not SQLITE_PATH.exists():
        err_console.print(
            "no local catalog to rebuild from — run `simdref update` with network access",
            style="red",
        )
        raise typer.Exit(code=1)
    catalog = _load_local_catalog()
    build_sqlite(catalog)
    err_console.print(
        f"refreshed runtime from existing catalog with {len(catalog.intrinsics)} intrinsics and {len(catalog.instructions)} instructions",
        style="green",
    )
    # The snapshot is fully derivable now; drop the redundant 300MB+ copy.
    CATALOG_PATH.unlink(missing_ok=True)
    write_installed_version_stamp(__version__)


def _finalize_runtime_from_download() -> None:
    """Finish a release-download refresh.

    The runtime needs only ``catalog.db``; drop the legacy ``catalog.json``
    asset (no longer shipped or read) and the ``catalog.msgpack`` snapshot
    (rebuildable from the DB via ``load_catalog_from_db``) if present.
    """
    if not SQLITE_PATH.exists():
        raise typer.Exit(code=1)
    (DATA_DIR / "catalog.json").unlink(missing_ok=True)
    CATALOG_PATH.unlink(missing_ok=True)
    with open_db(SQLITE_PATH) as conn:
        n_intrinsics = conn.execute("SELECT COUNT(*) FROM intrinsics_data").fetchone()[0]
        n_instructions = conn.execute("SELECT COUNT(*) FROM instructions_data").fetchone()[0]
    err_console.print(
        f"refreshed runtime from downloaded catalog with {n_intrinsics} intrinsics and {n_instructions} instructions",
        style="green",
    )
    write_installed_version_stamp(__version__)


def _download_release_or_fallback() -> None:
    """Prefer pre-built assets. Fall back to the existing on-disk catalog.

    When the download fails and no catalog is cached, the caller must
    run ``simdref build`` — there is no longer a bundled-fixture
    fallback.
    """
    try:
        _download_from_release()
        if sqlite_schema_is_current():
            _finalize_runtime_from_download()
            return
        if CATALOG_PATH.exists():
            err_console.print(
                "downloaded catalog is usable but SQLite is stale; rebuilding runtime locally from the downloaded catalog",
                style="yellow",
            )
            _refresh_runtime_from_existing_catalog()
            return
        err_console.print(
            "[bold red]downloaded runtime schema is not current[/bold red] and no local catalog exists",
            style="yellow",
        )
        err_console.print("run `simdref build` to build from upstream sources (requires llvm-mca)")
        raise typer.Exit(code=1)
    except sqlite3.DatabaseError as exc:
        # A lock or I/O error must not fall through to the rebuild fallback below.
        err_console.print(f"cannot read the catalog database: {exc}", style="red", markup=False)
        raise typer.Exit(code=1) from exc
    except typer.Exit:
        if CATALOG_PATH.exists():
            err_console.print(
                "download failed; refreshing runtime from the existing local catalog",
                style="yellow",
            )
            _refresh_runtime_from_existing_catalog()
            return
        err_console.print(
            "[bold red]no pre-built catalog available and no local cache[/bold red]", style="yellow"
        )
        err_console.print("run `simdref build` to build from upstream sources (requires llvm-mca)")
        raise


# ---------------------------------------------------------------------------
# Catalog / runtime helpers
# ---------------------------------------------------------------------------


def _bootstrap_interactive() -> None:
    """Bootstrap runtime data with a lightweight default path.

    Emits an explicit banner on stderr (Rich) and stdout (plain) so
    harnesses that capture only one stream can still observe that
    simdref is doing a one-time catalog download — issue #5.
    """
    err_console.print(
        "\n[bold]No catalog found.[/bold] Running one-time bootstrap: "
        "downloading pre-built data (~minutes on first run)...\n"
    )
    err_console.print(f"  target: {DATA_DIR}", style="dim", markup=False)
    err_console.print(
        "  to pre-fetch explicitly next time, run [cyan]simdref update[/cyan].\n",
        style="dim",
    )
    non_tty_stdout = not sys.stdout.isatty()
    if non_tty_stdout:
        typer.echo(
            f"simdref: bootstrapping catalog (downloading release assets to {DATA_DIR}) ...",
            err=True,
        )
    _download_release_or_fallback()
    if non_tty_stdout:
        typer.echo("simdref: catalog bootstrap complete", err=True)


_CATALOG_READ_ERRORS = (sqlite3.DatabaseError, OSError, ValueError, _MsgpackUnpackException)


def _load_local_catalog():
    """The catalog from the msgpack snapshot, else from the database.

    The snapshot is pruned after install/update, and it can be damaged.
    """
    path = CATALOG_PATH if CATALOG_PATH.exists() else SQLITE_PATH
    try:
        try:
            if path == CATALOG_PATH:
                return load_catalog()
        except _CATALOG_READ_ERRORS:
            if not SQLITE_PATH.exists():
                raise
            path = SQLITE_PATH
        return load_catalog_from_db()
    except _CATALOG_READ_ERRORS as exc:
        err_console.print(
            f"cannot read the catalog ({path}): {exc} — run `isa update`",
            style="red",
            markup=False,
        )
        raise typer.Exit(code=1) from exc


def ensure_catalog():
    """Load (or bootstrap) the in-memory catalog."""
    if not CATALOG_PATH.exists() and not SQLITE_PATH.exists():
        _bootstrap_interactive()
    return _load_local_catalog()


def ensure_runtime() -> None:
    """Ensure catalog + SQLite are present and current.

    If the package version recorded in the data dir does not match the
    currently installed version, transparently re-run the release-download
    flow so users don't need to invoke ``simdref update`` manually after
    a ``pip``/``uv`` install or upgrade. Honors ``SIMDREF_SKIP_AUTOUPDATE``.
    """
    try:
        missing = not file_exists(CATALOG_PATH) and not file_exists(SQLITE_PATH)
        schema_current = None if missing else sqlite_schema_is_current()
    except (sqlite3.DatabaseError, OSError) as exc:
        # A lock or I/O error is not a missing schema: report it, do not rebuild.
        err_console.print(f"cannot read the catalog database: {exc}", style="red", markup=False)
        raise typer.Exit(code=1) from exc
    if missing:
        _bootstrap_interactive()
        _maybe_auto_update_for_version_change()
        return
    if not schema_current:
        err_console.print(
            "runtime schema is missing or out of date; rebuilding derived runtime artifacts from the local catalog",
            style="yellow",
        )
        _refresh_runtime_from_existing_catalog()
    _maybe_auto_update_for_version_change()


def _maybe_auto_update_for_version_change() -> None:
    """Refresh data when the package version differs from the stamped one."""
    if os.environ.get("SIMDREF_SKIP_AUTOUPDATE"):
        return
    stamped = read_installed_version_stamp()
    if stamped == __version__:
        return
    if stamped is None:
        # First run after install: stamp without re-downloading. The catalog
        # we just bootstrapped (or that already exists locally) is what the
        # user expects to see.
        write_installed_version_stamp(__version__)
        return
    err_console.print(
        f"simdref upgraded from {stamped} to {__version__}; refreshing catalog "
        "(set SIMDREF_SKIP_AUTOUPDATE=1 to disable)",
        style="yellow",
    )
    try:
        _download_release_or_fallback()
    except typer.Exit:
        err_console.print(
            "[bold yellow]warning:[/bold yellow] auto-update failed; continuing with the existing catalog. "
            "Some features may not work correctly until `simdref update` succeeds.",
        )
        # Keep the old stamp so the next invocation retries the download.


def _clean_query(text: str) -> str:
    """*text* without outer spaces and without bytes that are not UTF-8."""
    return text.encode("utf-8", "replace").decode().strip()


def _search_runtime(
    conn, query: str, limit: int = 20, *, families=None, keep=lambda record: True
) -> tuple[list[SearchResult], dict[str, object], dict[str, object]]:
    """Ranked results for *query*, and their records by name and by key.

    *families* and *keep* act before the cut to *limit*: more candidates are
    read until enough of them pass or the catalog has no more.
    """
    spec = FilterSpec()
    candidate_limit = max(limit * 6, 60)
    while True:
        found = [
            search(conn, query, limit=candidate_limit, filter_spec=spec, enabled_families=families)
            for search in (
                search_intrinsic_candidates_from_db,
                search_instruction_candidates_from_db,
            )
        ]
        intrinsics, instructions = ([r for r in rows if keep(r)] for rows in found)
        intrinsics = merge_intrinsic_rows(intrinsics)
        results = search_records(intrinsics, instructions, query, limit=limit)
        if len(results) >= limit or max(map(len, found)) < candidate_limit:
            break
        candidate_limit *= 4
    intrinsic_map = {item.name: item for item in intrinsics}
    instruction_map = {item.db_key: item for item in instructions}
    return results, intrinsic_map, instruction_map


# ---------------------------------------------------------------------------
# Instruction lookup helpers
# ---------------------------------------------------------------------------


# shortcut: the name lookup answers only when byte identity has no row
# (schema-13 catalogs or missing tools); remove it at the schema-14 data
# release with simdref-llvm-mc on PyPI as a required dependency
def _find_instructions_fast(query: str):
    from simdref.lsp import _lookup_mnemonic

    ensure_runtime()
    with open_db() as conn:
        exact = load_instruction_from_db(conn, query)
        # A bare-mnemonic exact hit falls through to the form candidates.
        if exact is not None and exact.mnemonic.casefold() != query.strip().casefold():
            return [exact]
        parts = query.split()
        mnemonic = title_mnemonic(query)
        if "." in mnemonic:
            # A concrete PTX spelling resolves through the shared matcher
            # first: the row and the section that documents it.
            hit = _ptx_pick_spelling(
                load_instructions_by_arch_from_db(conn, "ptx"),
                mnemonic,
                " ".join(parts[1:]),
            )
            if hit is not None:
                return [hit]
        candidates, _ = _lookup_mnemonic(conn, mnemonic)
        if not candidates:
            return []
        # A whole title names one form. Without its marks it can name two.
        if mnemonic.casefold() != query.casefold():
            titled = [item for item in candidates if item.title.casefold() == query.casefold()]
            if titled:
                return titled
        normalized_query = normalize_instruction_query(query)
        exact_candidates = [
            item
            for item in candidates
            if normalized_query
            in (normalize_instruction_query(item.key), normalize_instruction_query(item.title))
            or normalize_instruction_query(instruction_query_text(item)) == normalized_query
            or item.mnemonic.casefold() == query.casefold()
        ]
        if exact_candidates:
            return exact_candidates
        if mnemonic.casefold() == query.casefold():
            return candidates
        return []


# ---------------------------------------------------------------------------
# LLM / JSON payload builders
# ---------------------------------------------------------------------------


def _llm_payload(conn, record, cache: dict[str, object]) -> dict:
    if isinstance(record, IntrinsicRecord):
        return _llm_intrinsic_payload(conn, record, cache)
    return _llm_instruction_payload(record)


def _llm_intrinsic_payload(conn, intrinsic, cache: dict[str, object] | None = None) -> dict:
    instruction_map = {} if cache is None else cache
    lat, cpi = intrinsic_perf_summary_runtime(conn, intrinsic, instruction_map)
    timing = _intrinsic_timing(conn, intrinsic, cache=instruction_map)
    payload: dict = {
        "query": intrinsic.name,
        "intrinsic": intrinsic.name,
        "signature": intrinsic.signature,
        "url": intrinsic.url,
        "instructions": intrinsic.instructions,
        "instruction_refs": intrinsic.instruction_refs,
        "isa": intrinsic.isa,
        "lat": lat,
        "cpi": cpi,
        "summary": intrinsic.description,
        "timing": timing,
        "source_kinds": sorted({entry["source_kind"] for entry in timing.values()}),
    }
    operation = _operation_text(intrinsic.doc_sections)
    if operation:
        # Encodes algorithmic quirks (e.g. the bit-1 selector in
        # ``_mm_permutevar_pd``) that the one-line summary cannot convey.
        payload["operation"] = operation
    return payload


def _intrinsic_timing(conn, intrinsic, cache: dict[str, object] | None = None) -> dict[str, dict]:
    """Per-core timing for an intrinsic, merged over its linked instruction forms."""
    linked = linked_instruction_records(None, intrinsic, conn, cache=cache)
    return _merge_timing(
        [
            _llm_timing(record.arch_details, perf.record_iclass(record), record.operand_details)
            for record in linked
        ]
    )


def _operation_text(sections: dict[str, str]) -> str:
    """Return the pseudocode of an entry, or ``""``. The name of its section depends on the vendor."""
    names = ("Operation", "ACLE Operation", "Semantics")
    return next((sections[name].strip() for name in names if sections.get(name)), "")


def _llm_instruction_payload(item) -> dict:
    lat, cpi = variant_perf_summary(
        item.arch_details, perf.record_iclass(item), item.operand_details
    )
    notes = {core: perf.branch_note(item, [core]) for core in item.arch_details}
    payload = {
        "query": item.title,
        "intrinsic": item.linked_intrinsics,
        "isa": item.isa,
        "lat": lat,
        "cpi": cpi,
        "summary": item.summary,
        "source_kinds": _payload_source_kinds(item.arch_details),
        "timing": _llm_timing(
            item.arch_details, perf.record_iclass(item), item.operand_details, notes
        ),
    }
    if note := perf.branch_note(item, list(item.arch_details)):
        payload["branch_cost"] = note
    return payload


def _llm_timing(
    arch_details, iclass: str | None = None, operands=None, notes: dict[str, str] | None = None
) -> dict[str, dict]:
    """Return ``{core: {lat, cpi, cpi_min, ports, uops, source_kind}}`` for one instruction.

    Latency and CPI are microarchitecture properties, so the payload keys
    them by canonical core id instead of collapsing them to one scalar.
    Cores with neither value are dropped, unless *notes* has a branch label
    for them: it becomes ``branch_cost``. ``ports`` carries the upstream
    port-pressure string verbatim (e.g. ``1*p01``: one uop issuable on
    port 0 or port 1). No pipe count is derived from it: ``cpi`` already
    measures issue throughput. A call/ret loop harness row, named by
    *iclass*, loses its cpi, uops and ports together.
    """
    from simdref.annotate import _cpi_bounds, _latency_for, _per_arch_value, _ports_for
    from simdref.perf_sources.merge import borrowed_field_sources, slot_kind

    if not isinstance(arch_details, dict):
        return {}
    timing: dict[str, dict] = {}
    for core in sorted(arch_details):
        details = arch_details.get(core)
        if not isinstance(details, dict):
            continue
        lat = _per_arch_value(details, lambda d: _latency_for(d, operands))
        cpi_min, cpi = _cpi_bounds(details, iclass)
        note = (notes or {}).get(core)
        if lat is None and cpi is None and not note:
            continue
        ports = _ports_for(details, iclass)
        entry: dict = {
            "lat": lat,
            "cpi": cpi,
            "source_kind": slot_kind(details),
        }
        if cpi_min != cpi:
            entry["cpi_min"] = cpi_min
        if note:
            entry["branch_cost"] = note
        entry.update(borrowed_field_sources(details))
        if ports:
            entry["ports"] = ports
        uops = (details.get("measurement") or {}).get("uops")
        if uops and not perf._measurement_is_harness_contaminated(iclass):
            entry["uops"] = uops
        timing[core] = entry
    return timing


def _merge_timing(per_instruction: list[dict[str, dict]]) -> dict[str, dict]:
    """Merge per-instruction timing maps, keeping the lowest value per core.

    Mirrors the reduction the scalar ``lat``/``cpi`` fields already apply
    across an intrinsic's linked instruction forms.
    """
    merged: dict[str, dict] = {}
    kinds: dict[str, set[str]] = {}
    for timing in per_instruction:
        for core, entry in timing.items():
            kinds.setdefault(core, set()).add(entry.get("source_kind", "measured"))
            current = merged.get(core)
            if current is None:
                merged[core] = dict(entry)
                continue
            for field, *extra in (("lat", "latency_source"), ("cpi", "cpi_source", "cpi_min")):
                new_value, old_value = entry.get(field), current.get(field)
                if new_value is not None and (old_value is None or new_value < old_value):
                    current[field] = new_value
                    for key in extra:
                        if entry.get(key):
                            current[key] = entry[key]
                        else:
                            current.pop(key, None)
            for field, source_key in (("ports", "ports_source"), ("uops", "uops_source")):
                if field not in current and entry.get(field) is not None:
                    current[field] = entry[field]
                    if entry.get(source_key):
                        current[source_key] = entry[source_key]
    for core, current in merged.items():
        # The winning lat and cpi may come from differently-sourced forms, so a
        # single label would misattribute one of them. Same convention as `aggregate_perf`.
        if len(kinds[core]) > 1:
            current["source_kind"] = "mixed"
    return {core: merged[core] for core in sorted(merged)}


def _payload_source_kinds(arch_details) -> list[str]:
    """Return the distinct provenance kinds present in an instruction's arch_details."""
    from simdref.perf_sources.merge import slot_kind

    if not isinstance(arch_details, dict):
        return []
    kinds: list[str] = []
    for details in arch_details.values():
        if not isinstance(details, dict):
            continue
        kind = slot_kind(details)
        if kind not in kinds:
            kinds.append(kind)
    return kinds


# ---------------------------------------------------------------------------
# Search results
# ---------------------------------------------------------------------------


def _print_search_results_runtime(
    conn, query: str, limit: int = 20, as_json: bool = False, state=None
) -> int:
    """Render the ranked search table (or JSON) in the search's own
    relevance order. Returns the number of rows actually printed — callers
    use 0 to fall through to the no-match branch instead of printing an
    empty table. *state* hides rows the sm filter excludes."""
    results, intrinsic_map, instruction_map = _search_runtime(
        conn,
        query,
        limit=limit,
        keep=lambda record: (
            isa_visible(record.isa, show_fp16=SHOW_FP16_ISAS)
            and (state is None or state.matches(record))
        ),
    )
    prepared_rows = []
    for result in results:
        arch = "-"
        isa = "-"
        lat = "-"
        cpi = "-"
        if result.kind == "instruction":
            item = instruction_map.get(result.key)
            if item is not None:
                arch = display_architecture(item.architecture)
                isa = display_isa(item.isa)
                lat, cpi = variant_perf_summary(
                    item.arch_details, perf.record_iclass(item), item.operand_details
                )
        elif result.kind == "intrinsic":
            item = intrinsic_map.get(result.key)
            if item is not None:
                arch = display_architecture(item.architecture)
                isa = display_isa(item.isa)
                lat, cpi = intrinsic_perf_summary_runtime(conn, item, instruction_map)
        prepared_rows.append((result, arch, isa, lat, cpi))
    if not prepared_rows:
        return 0
    if as_json:
        typer.echo(
            json.dumps(
                {
                    "query": query,
                    "mode": "search",
                    "results": [
                        {
                            "kind": r.kind,
                            "key": r.key,
                            "title": r.title,
                            "subtitle": r.subtitle,
                            "arch": arch,
                            "isa": isa,
                            "latency_cycles": lat,
                            "tput_cpi": cpi,
                        }
                        for r, arch, isa, lat, cpi in prepared_rows
                    ],
                },
                indent=2,
                default=str,
            )
        )
        return len(prepared_rows)
    render_search_results(prepared_rows)
    return len(prepared_rows)


# ---------------------------------------------------------------------------
# Smart lookup (bare-word query)
# ---------------------------------------------------------------------------


def _smart_lookup(
    query: str,
    preset: str | None = None,
    arch: str | None = None,
    as_json: bool = False,
    sm: str | None = None,
) -> int:
    """Dispatch a bare query.

    Exact intrinsic match prints the intrinsic detail and exits 0. Exact
    instruction match prints a plain-text (or JSON) summary and exits 0;
    ``--arch`` applies to this branch only. A name that is both, such as
    ``fmax``, prints both; ``--json`` prints the intrinsic, or the
    instruction under ``--arch``. Fuzzy hits print the ranked
    search list (or JSON) and exit 0, on a TTY or not. ``--sm`` hides the
    records whose sm floor fails the chosen level. Nothing found opens
    the TUI on a TTY (never under ``--json``) or exits 2 non-interactively.
    """
    query = _clean_query(query)
    ensure_runtime()
    from simdref.filters import sm_number

    if sm:
        try:
            sm_number(sm)
        except ValueError:
            err_console.print(
                f"--sm {sm!r} is not an sm level (want sm_XX)", style="red", markup=False
            )
            return 1
    state = FilterState(min_sm=sm or "")
    with contextlib.closing(open_db()) as conn:
        intrinsic = load_intrinsic_from_db(conn, query)
        if intrinsic is not None and not state.matches(intrinsic):
            intrinsic = None
        # fmax is a CUDA intrinsic and an Arm instruction.
        records = [r for r in _find_instructions_fast(query) if state.matches(r)]
        if intrinsic is not None and arch is None:
            if as_json:
                typer.echo(json.dumps(asdict(intrinsic), indent=2, default=str))
            else:
                render_intrinsic(None, intrinsic, conn=conn)
            if as_json or not records:
                return 0
        if records:
            return _print_non_interactive_summary(
                query, records=records, arch=arch, as_json=as_json
            )
        if arch is not None:
            err_console.print("--arch applies to instruction queries only", style="red")
            return 2
        printed = _print_search_results_runtime(conn, query, as_json=as_json, state=state)
        if printed:
            if not as_json and sys.stdin.isatty() and sys.stdout.isatty():
                # A fuzzy match on a TTY opens the TUI (preset as passed, like
                # origin/main); non-TTY and --json keep printing the list.
                return _run_tui(initial_query=query, initial_preset=preset)
            return 0
        if as_json or not (sys.stdin.isatty() and sys.stdout.isatty()):
            err_console.print(
                f"no match for {query!r} (non-interactive; run in a TTY to search).",
                style="yellow",
                markup=False,
            )
            return 2
    return _run_tui(initial_query=query, initial_preset=preset)


def _print_unknown_arch(raw: str, *, bold: bool = False) -> None:
    """Error lines for an --arch value the core table does not know."""
    from simdref.perf_sources.cores import supported_core_ids

    if bold:
        from rich.markup import escape as _markup_escape

        err_console.print(
            f"[bold red]arch {_markup_escape(repr(raw))} is not in the local catalog.[/bold red]",
            style="red",
        )
    else:
        err_console.print(f"arch {raw!r} is not in the local catalog.", style="red", markup=False)
    err_console.print(f"supported cores: {', '.join(supported_core_ids())}", style="yellow")


def _print_non_interactive_summary(
    query: str,
    *,
    records=None,
    arch: str | None = None,
    as_json: bool = False,
) -> int:
    """Plain-text (or JSON) fallback for bare queries.

    Returns 0 on match, 2 on no match (mirrors `simdref llm` exit codes).
    When ``arch`` is set, emits per-arch lat/cpi pinned to that arch;
    otherwise reports the average across all archs with measured data.
    """
    from simdref.annotate import (
        aggregate_perf,
        arch_cpi_range,
        arch_perf,
        arch_perf_tag,
        collect_ports,
        fmt_arch_cpi,
        fmt_arch_latency,
        fmt_range,
    )
    from simdref.perf_sources.cores import canonical_core_id
    from simdref.perf_sources.merge import borrowed_field_sources, slot_kind

    canonical_arch = canonical_core_id(arch) if arch is not None else None
    if arch is not None and canonical_arch is None:
        _print_unknown_arch(arch)
        return 1

    if records is None:
        records = _find_instructions_fast(query)
    if not records:
        err_console.print(f"no instruction match for {query!r}", style="yellow", markup=False)
        return 2

    # uops.info records a core only for encodings it can execute, so an absent
    # arch_details key means this form does not run on the pinned core.
    skipped = 0
    if canonical_arch is not None:
        runnable = [rec for rec in records if canonical_arch in (rec.arch_details or {})]
        skipped = len(records) - len(runnable)
        records = runnable

    if as_json:
        import json as _json

        payload: dict = {
            "query": query,
            "arch": canonical_arch,
            "variants": [],
        }
        if canonical_arch is not None:
            payload["variants_not_runnable"] = skipped
        for rec in records:
            iter_archs = (
                [canonical_arch] if canonical_arch else sorted((rec.arch_details or {}).keys())
            )
            per_arch = []
            for core in iter_archs:
                if core is None:
                    continue
                lat, cpi, _ = arch_perf(rec, core)
                ports = collect_ports(rec, arch=core, archs_used=[core])
                details = (rec.arch_details or {}).get(core) or {}
                entry = {
                    "arch": core,
                    "latency_cycles": lat,
                    "tput_cpi": cpi,
                    "source_kind": slot_kind(details),
                    "ports": ports,
                }
                if cpi_range := arch_cpi_range(rec, core):
                    entry["tput_cpi_min"] = cpi_range[0]
                entry.update(borrowed_field_sources(details))
                per_arch.append(entry)
            summary = aggregate_perf(rec, mode="avg", include_modeled=False)
            variant = {
                "key": rec.title,
                "summary": (rec.summary or "").strip() or None,
                "aggregate": {
                    "latency_cycles": summary.latency,
                    "tput_cpi": summary.cpi,
                    "n_archs": summary.n_archs,
                    "source_kind": summary.source_kind,
                    "archs_used": summary.archs_used,
                },
                "per_arch": per_arch,
            }
            if summary.cpi_min is not None:
                variant["aggregate"]["tput_cpi_min"] = summary.cpi_min
            if note := perf.branch_note(rec, iter_archs):
                variant["branch_cost"] = note
            payload["variants"].append(variant)
        typer.echo(_json.dumps(payload, indent=2, default=str))
        return 0

    typer.echo(f"# {query}  ({len(records)} variant{'s' if len(records) != 1 else ''})")
    if canonical_arch is not None and skipped:
        typer.echo(f"# {skipped} further variant(s) omitted: {canonical_arch} cannot execute them.")
    for rec in records:
        typer.echo("")
        typer.echo(f"[{rec.title}]")
        if rec.summary:
            typer.echo(f"  {rec.summary.strip()}")
        if canonical_arch is not None:
            lat, cpi, kind = arch_perf(rec, canonical_arch)
            ports = collect_ports(rec, arch=canonical_arch, archs_used=[canonical_arch])
            ports_str = ",".join(ports) if ports else "-"
            note = perf.branch_note(rec, [canonical_arch])
            tag = arch_perf_tag(canonical_arch, lat, cpi, kind, note)
            lat_text = fmt_arch_latency(rec, canonical_arch, lat)
            cpi_text = fmt_arch_cpi(rec, canonical_arch, cpi)
            typer.echo(f"  {tag}: lat={lat_text} cpi={cpi_text} ports={ports_str}")
        else:
            summary = aggregate_perf(rec, mode="avg", include_modeled=False)
            note = perf.branch_note(rec, summary.archs_used)
            if summary.n_archs == 0:
                # The TUI wording (tui._NO_DATA): no arch holds perf data.
                typer.echo(f"  performance: {note or 'no data'}")
            else:
                ports = collect_ports(rec, arch=None, archs_used=summary.archs_used)
                ports_str = ",".join(ports) if ports else "-"
                suffix = f", {note}" if note else ""
                typer.echo(
                    f"  avg over {summary.n_archs} arch(s) [{summary.source_kind}{suffix}]: "
                    f"lat={fmt_range(summary.latency_min, summary.latency)}c "
                    f"cpi={fmt_range(summary.cpi_min, summary.cpi)} ports={ports_str}"
                )
                if summary.archs_used:
                    typer.echo(f"  archs: {', '.join(summary.archs_used)}")
    return 0


def _is_completion_invocation(env: dict[str, str] | None = None) -> bool:
    env = env or os.environ
    for key, value in env.items():
        if not key.endswith("_COMPLETE"):
            continue
        upper = key.upper()
        if "SIMDREF" not in upper and upper != "_ISA_COMPLETE":
            continue
        if value:
            return True
    return False


# ---------------------------------------------------------------------------
# Typer commands
# ---------------------------------------------------------------------------


@app.command(rich_help_panel="Commands")
def annotate(
    input_path: Path | None = typer.Argument(
        None, help="Input .s assembly file, or '-' for stdin. Omit to open the TUI annotate tab."
    ),
    output: Path = typer.Option(
        None, "-o", "--output", help="Output .sa path (default: <input>.sa, or '-' for stdout)."
    ),
    performance: bool = typer.Option(
        True, "--performance/--no-performance", help="Include latency/CPI annotations."
    ),
    docs: bool = typer.Option(
        True, "--docs/--no-docs", help="Include human-readable instruction summaries."
    ),
    arch: str | None = typer.Option(
        None, "--arch", help="Pin annotations to a specific microarch (e.g. skylake-x, zen4)."
    ),
    isa: str = typer.Option(
        "auto",
        "--isa",
        help="Instruction set for the lookup: x86|arm|riscv|auto (detected from the input).",
    ),
    agg: str = typer.Option(
        "avg",
        "--agg",
        help="Aggregation across archs when --arch is not set: avg|median|best|worst.",
    ),
    include_modeled: bool = typer.Option(
        False,
        "--include-modeled",
        help="Fall back to modeled perf data when no arch has measured data.",
    ),
    block: bool = typer.Option(
        False,
        "--block/--inline",
        help="Emit annotation as a comment block above each instruction (default: inline trailing).",
    ),
    unknown: str = typer.Option(
        "mark", "--unknown", help="Handling of unknown mnemonics: keep|drop|mark."
    ),
    fmt: str = typer.Option("sa", "--format", help="Output format: sa|json."),
    track_positions: bool = typer.Option(
        False,
        "--track-positions",
        help="Parse objdump-style input: thread VAs and source-file:line through the output.",
    ),
) -> None:
    """Annotate a ``.s`` assembly file with instruction summaries and perf data.

    With no positional argument, launches the TUI on the Annotate tab."""
    from simdref.annotate import AnnotateOptions, annotate_stream

    if input_path is None:
        ensure_runtime()
        raise typer.Exit(code=_run_tui(initial_view="annotate"))

    if agg not in {"avg", "median", "best", "worst"}:
        err_console.print(f"invalid --agg value: {agg}", style="red", markup=False)
        raise typer.Exit(code=1)
    if unknown not in {"keep", "drop", "mark"}:
        err_console.print(f"invalid --unknown value: {unknown}", style="red", markup=False)
        raise typer.Exit(code=1)
    if fmt not in {"sa", "md", "json"}:  # "md" is an old name of "sa"
        err_console.print(f"invalid --format value: {fmt}", style="red", markup=False)
        raise typer.Exit(code=1)
    if isa not in {"x86", "arm", "riscv", "auto"}:
        err_console.print(f"invalid --isa value: {isa}", style="red", markup=False)
        raise typer.Exit(code=1)

    ensure_runtime()

    if arch is not None:
        from simdref.perf_sources.cores import core_for, fallback_reason

        core = core_for(arch)
        if core is None:
            _print_unknown_arch(arch, bold=True)
            raise typer.Exit(code=1)
        requested = arch
        arch = core.canonical_id
        family = core.architecture
        family = {"aarch64": "arm"}.get(family, family)
        with open_db(SQLITE_PATH) as conn:
            rows = conn.execute(
                "SELECT payload FROM instructions_data WHERE architecture = ?", (family,)
            )
            has_perf_rows = any(
                arch in (_unpack_payload(row["payload"]).get("arch_details") or {}) for row in rows
            )
        if not has_perf_rows:
            err_console.print(
                f"[bold yellow]warning:[/bold yellow] no timing data for {arch} in this catalog",
                style="yellow",
            )
        else:
            reason = fallback_reason(requested)
            if reason:
                err_console.print(
                    f"note: {requested} has no own data; rows use {arch} timings where available ({reason})"
                )

    input_is_stdin = str(input_path) == "-"
    if input_is_stdin:
        sys.stdin.reconfigure(errors="surrogateescape")
        source_lines: list[str] = sys.stdin.readlines()
        default_out = Path("-")
    else:
        if not input_path.exists():
            err_console.print(f"input not found: {input_path}", style="red", markup=False)
            raise typer.Exit(code=1)
        if input_path.is_dir():
            err_console.print(f"input is a directory: {input_path}", style="red", markup=False)
            raise typer.Exit(code=1)
        # A Latin-1 comment goes through unchanged; str.splitlines also splits at U+2028.
        with input_path.open(encoding="utf-8", errors="surrogateescape") as source:
            source_lines = source.readlines()
        default_out = (
            input_path.with_suffix(input_path.suffix + "a")
            if input_path.suffix == ".s"
            else input_path.with_suffix(".sa")
        )

    out_path = output if output is not None else default_out
    if not input_is_stdin and str(out_path) != "-" and out_path.resolve() == input_path.resolve():
        err_console.print(
            f"output path is the same as input ({input_path}): annotate would overwrite the source",
            style="red",
            markup=False,
        )
        raise typer.Exit(code=1)
    opts = AnnotateOptions(
        performance=performance,
        docs=docs,
        arch=arch,
        isa=isa,
        agg=agg,
        include_modeled=include_modeled,
        block=block,
        unknown=unknown,
        fmt=fmt,
        track_positions=track_positions,
    )

    _warn_without_llvm_mc()

    stats: dict[str, int] = {}
    with open_db(SQLITE_PATH) as conn:
        rendered = "".join(annotate_stream(source_lines, opts=opts, conn=conn, stats=stats))

    parsed = stats.get("parsed", 0)
    recognized = stats.get("recognized", 0)
    content = stats.get("content", 0)
    if parsed == 0 and content > 0:
        err_console.print(
            f"[bold yellow]warning:[/bold yellow] no instruction lines were recognized "
            f"(0 of {content} content lines) — the input does not look like AT&T "
            f"assembly or `objdump -d` output; nothing was annotated.",
            style="yellow",
        )
    elif parsed > 0 and recognized == 0:
        err_console.print(
            f"[bold yellow]warning:[/bold yellow] 0 of {parsed} instruction lines matched "
            f"the catalog — annotations are missing (check --arch / mnemonic coverage).",
            style="yellow",
        )

    if str(out_path) == "-":
        sys.stdout.reconfigure(errors="surrogateescape")
        sys.stdout.write(rendered)
    else:
        try:
            out_path.write_text(rendered, encoding="utf-8", errors="surrogateescape")
        except OSError as exc:
            err_console.print(f"cannot write output: {exc}", style="red", markup=False)
            raise typer.Exit(code=1) from exc
        err_console.print(f"wrote {out_path}", style="green", markup=False)


@app.command(rich_help_panel="Commands")
def update(
    from_release: bool = typer.Option(
        False, "--from-release", help="Download pre-built data from GitHub Release."
    ),
) -> None:
    """Download the pre-built release catalog (no llvm-mca required).

    Installs just the catalog snapshot and SQLite database (~2 files).
    Manpages are opt-in via ``simdref install-manpages``; site data for the
    web repo via ``simdref export``.
    """
    if from_release:
        _download_from_release()
        _finalize_runtime_from_download()
        return

    _download_release_or_fallback()


@app.command(rich_help_panel="Dev commands")
def build(
    man_dir: Path = typer.Option(DEFAULT_MAN_DIR, help="Target man root directory."),
) -> None:
    """Full local rebuild from upstream sources, including Intel SDM parsing (requires llvm-mca on PATH)."""
    _require_llvm_mca_or_hint()
    _build_runtime_locally(man_dir=man_dir, include_sdm=True)


def _render_manpage(conn, name: str) -> str | None:
    """Render a single manpage from the SQLite catalog (no files on disk)."""
    from simdref.manpages import instruction_page, intrinsic_page

    intrinsic = load_intrinsic_from_db(conn, name)
    rows = load_instructions_by_mnemonic_from_db(conn, name)
    # The lookups ignore letter case: FABS is an instruction, fabs a CUDA function.
    if intrinsic is not None and (intrinsic.name == name or not rows):
        linked = linked_instruction_records(None, intrinsic, conn=conn)
        return intrinsic_page(intrinsic, linked_instructions=linked)
    if not rows and name != name.lower():
        rows = load_instructions_by_mnemonic_from_db(conn, name.lower())
    if not rows:
        return None
    x86 = next((r for r in rows if r.architecture == "x86"), None)
    return instruction_page(x86 or rows[0])


@app.command(rich_help_panel="Commands")
def man(
    name: str = typer.Argument(..., help="Intrinsic (e.g. _mm256_add_epi32) or mnemonic (vaddps)."),
) -> None:
    """Show the manpage for an intrinsic/instruction, rendered on demand.

    Pipes through ``man`` when available; otherwise prints the roff
    source so it can be piped manually. No pre-generated pages needed.
    """
    name = _clean_query(name)
    ensure_runtime()
    with open_db(SQLITE_PATH) as conn:
        page = _render_manpage(conn, name)
    if page is None:
        err_console.print(f"no manpage for: {name}", style="red", markup=False)
        raise typer.Exit(code=1)
    man_bin = shutil.which("man")
    if man_bin is None:
        sys.stdout.write(page)
        return
    import signal
    import tempfile

    fd, tmp = tempfile.mkstemp(suffix=".7", prefix="simdref-man-")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(page)
        prev = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            # NB: ``man <path>`` (renders a local file) works on both man-db
            # and BSD/macOS man, unlike the man-db-only ``man -l``.
            raise_code = subprocess.call([man_bin, tmp], stdin=subprocess.DEVNULL)
        finally:
            signal.signal(signal.SIGINT, prev)
        if raise_code != 0:
            raise typer.Exit(code=raise_code)
    finally:
        Path(tmp).unlink(missing_ok=True)


@app.command(rich_help_panel="Commands")
def install_manpages(
    man_dir: Path = typer.Option(DEFAULT_MAN_DIR, help="Target man root directory."),
) -> None:
    """Pre-generate man7 pages for every intrinsic/instruction (~130k files).

    The default target is the XDG data-root man dir (``~/.local/share/man``),
    which man-db auto-discovers on Linux — so plain ``man vpaddd`` works with
    no MANPATH edits. Use on-demand ``simdref man`` to avoid the files
    entirely.
    """
    catalog = ensure_catalog()
    write_manpages(catalog, man_dir)
    err_console.print(f"wrote manpages to {man_dir}/man7", style="green", markup=False)
    _integrate_manpath(man_dir)


def _integrate_manpath(man_dir: Path) -> None:
    """Best-effort post-install: rebuild the mandb index and confirm that
    plain ``man`` can discover the directory."""
    mandb = shutil.which("mandb")
    if mandb is not None:
        subprocess.run(
            [mandb, "-q", str(man_dir)],
            capture_output=True,
            check=False,
        )
    manpath = shutil.which("manpath")
    try:
        out = (
            subprocess.run([manpath, "-q"], capture_output=True, text=True, check=False).stdout
            if manpath
            else ""
        )
    except OSError:
        out = ""
    if str(man_dir) in out.split(":"):
        err_console.print("plain `man <name>` now works (dir is on your manpath)", style="green")
    else:
        probe = "could not probe manpath" if not out else "dir is not on your manpath"
        err_console.print(
            f"note: {probe} — if `man <name>` fails, set MANPATH={man_dir}:$MANPATH "
            "or keep using `simdref man <name>`",
            style="yellow",
            markup=False,
        )


def _require_llvm_mca_or_hint() -> None:
    """Abort with an install hint when ``llvm-mca`` is missing on PATH.

    ``simdref build`` needs it to generate modeled ARM/RISC-V perf rows.
    Users who only want pre-built data can run ``simdref update``.
    """
    from simdref.perf_sources.llvm_mca import LLVMMcaUnavailable, detect_llvm_mca_version

    try:
        detect_llvm_mca_version()
    except LLVMMcaUnavailable as exc:
        err_console.print(
            f"[bold red]llvm-mca is required for `simdref build`[/bold red]: {exc}",
        )
        err_console.print(LLVMMcaUnavailable.install_hint)
        raise typer.Exit(code=1) from exc


LLM_EXIT_MATCH = 0
LLM_EXIT_USAGE = 1
LLM_EXIT_NO_MATCH = 2
LLM_EXIT_AMBIGUOUS = 3
LLM_EXIT_INTERNAL = 10


def _record_has_source_kind(rec: dict, wanted: str) -> bool:
    """Check whether an llm payload dict carries at least one entry with *wanted* provenance.

    Each field counts under its own source: a slot with a borrowed latency
    holds both its owner's kind and its donor's (#65).
    """
    from simdref.perf_sources.merge import donor_source_kinds

    slim = rec.get("source_kinds")
    if isinstance(slim, list) and (wanted in slim or "mixed" in slim):
        return True
    arch_details = rec.get("arch_details") or {}
    if isinstance(arch_details, dict):
        for details in arch_details.values():
            if isinstance(details, dict) and wanted in donor_source_kinds(details):
                return True
    for nested_key in ("instruction", "instructions", "results"):
        nested = rec.get(nested_key)
        if isinstance(nested, dict):
            if _record_has_source_kind(nested, wanted):
                return True
        elif isinstance(nested, list):
            if any(_record_has_source_kind(n, wanted) for n in nested if isinstance(n, dict)):
                return True
    return False


def _llm_format_markdown(payload: dict) -> str:
    """Render an llm payload as prompt-friendly markdown."""
    mode = payload.get("mode", "search")
    query = payload.get("query", "")
    lines: list[str] = [f"# simdref: {query}", ""]
    if payload.get("detail"):
        lines += [payload["detail"], ""]
    if mode == "exact" and payload.get("match_kind") == "intrinsic":
        rec = payload.get("result", {})
        lines.append(f"**Intrinsic:** `{rec.get('intrinsic', '')}`")
        if rec.get("signature"):
            lines.append(f"**Signature:** `{rec['signature']}`")
        if rec.get("isa"):
            lines.append(f"**ISA:** {', '.join(rec['isa'])}")
        if rec.get("instructions"):
            lines.append(f"**Instruction:** `{rec['instructions'][0]}`")
        if rec.get("lat") and rec["lat"] != "-":
            lines.append(f"**Latency:** {rec['lat']}  •  **CPI:** {rec.get('cpi', '-')}")
        if rec.get("summary"):
            lines += ["", rec["summary"]]
        return "\n".join(lines)
    items = payload.get("results", [])
    if mode == "exact":
        lines.append(f"**{len(items)} instruction match(es)**")
    else:
        lines.append(f"**{len(items)} search result(s)**")
    lines.append("")
    for r in items:
        # A Markdown viewer hides `<Xn|SP>` of an Arm form outside code marks.
        line = f"- **`{r['query']}`** `{', '.join(r.get('isa') or [])}`"
        if summary := (r.get("summary") or "").strip():
            line += f" — {summary}"
        linked = r.get("intrinsic")
        if linked and isinstance(linked, list):
            line += f" Intrinsics: `{'`, `'.join(linked)}`"
        lines.append(line)
    return "\n".join(lines)


def _emit_llm_payload(payload: dict, fmt: str) -> None:
    if fmt == "ndjson":
        mode = payload.get("mode")
        if mode == "exact" and "result" in payload:
            typer.echo(json.dumps(payload["result"], sort_keys=True))
            return
        for item in payload.get("results") or []:
            typer.echo(json.dumps(item, sort_keys=True))
        return
    if fmt == "markdown":
        typer.echo(_llm_format_markdown(payload))
        return
    typer.echo(json.dumps(payload, sort_keys=True, indent=2))


def _llm_exit_code(payload: dict) -> int:
    mode = payload.get("mode")
    if mode == "exact":
        if "result" in payload:
            return LLM_EXIT_MATCH
        results = payload.get("results") or []
        if len(results) > 1 and payload.get("match_kind") == "instruction":
            exact_name_hits = sum(
                1
                for r in results
                if r.get("query", "").casefold() == payload.get("query", "").casefold()
            )
            if exact_name_hits > 1:
                return LLM_EXIT_AMBIGUOUS
        return LLM_EXIT_MATCH if results else LLM_EXIT_NO_MATCH
    return LLM_EXIT_MATCH if payload.get("results") else LLM_EXIT_NO_MATCH


def _llm_schema_payload() -> dict:
    """Approximate JSON Schema for llm payloads (stable for tool consumers)."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "simdref.llm",
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "mode": {"type": "string", "enum": ["exact", "search"]},
            "match_kind": {"type": ["string", "null"], "enum": ["intrinsic", "instruction", None]},
            "detail": {
                "type": "string",
                "description": "Why the results are empty, or what else has the name of the query.",
            },
            "generated_at": {
                "type": "string",
                "description": "ISO-8601 timestamp of the catalog build the answer was derived from.",
            },
            "source_versions": {
                "type": "array",
                "description": "Upstream source descriptors (name, version, url) pinned by this catalog.",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {"type": "string"},
                        "version": {"type": "string"},
                        "url": {"type": "string"},
                    },
                },
            },
            "result": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "intrinsic": {"type": ["string", "array"]},
                    "signature": {"type": "string"},
                    "instructions": {"type": "array", "items": {"type": "string"}},
                    "instruction_refs": {
                        "type": "array",
                        "description": "Resolved instruction references when known.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "key": {"type": "string"},
                                "name": {"type": "string"},
                                "form": {"type": "string"},
                                "architecture": {"type": "string"},
                                "xed": {"type": "string"},
                                "resolution": {"type": "string"},
                                "match_count": {"type": ["integer", "string"]},
                            },
                        },
                    },
                    "isa": {"type": "array", "items": {"type": "string"}},
                    "lat": {
                        "type": "string",
                        "description": (
                            "Best latency in cycles across every microarchitecture in the "
                            "catalog, or the pinned one under --arch. Use `timing` when the "
                            "target part matters."
                        ),
                    },
                    "cpi": {
                        "type": "string",
                        "description": (
                            "Best cycles-per-instruction across every microarchitecture in "
                            "the catalog, or the pinned one under --arch."
                        ),
                    },
                    "arch": {
                        "type": "string",
                        "description": "Canonical core id the record was pinned to by --arch.",
                    },
                    "branch_cost": {
                        "type": "string",
                        "description": (
                            "Only for a branch or a trap: what its cost depends on, or what "
                            "the numbers assume, such as `not taken to taken`."
                        ),
                    },
                    "timing": {
                        "type": "object",
                        "description": (
                            "Per-microarchitecture timing keyed by canonical core id (SKX, "
                            "ZEN4, neoverse-v2, ...). Latency and throughput are properties "
                            "of the part, not of the ISA, so they are reported per core. A "
                            "core absent from the map cannot execute the form, or carries no "
                            "measurement. On an intrinsic record the values are reduced "
                            "across the linked instruction forms, the same way `lat`/`cpi` are."
                        ),
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "lat": {
                                    "type": ["number", "null"],
                                    "description": (
                                        "Latency in cycles on this core. This field and cpi hold "
                                        "the slowest value of a form whose encodings differ."
                                    ),
                                },
                                "cpi": {
                                    "type": ["number", "null"],
                                    "description": (
                                        "Cycles per instruction on this core. "
                                        "ceil(lat / cpi) independent chains saturate the unit."
                                    ),
                                },
                                "cpi_min": {
                                    "type": "number",
                                    "description": (
                                        "The fastest value, when cpi is a range such as "
                                        "that of a conditional jump, not taken to taken."
                                    ),
                                },
                                "ports": {
                                    "type": "string",
                                    "description": (
                                        "Upstream port-pressure string, e.g. '1*p01': one uop "
                                        "issuable on port 0 or port 1."
                                    ),
                                },
                                "uops": {"type": "string"},
                                "source_kind": {
                                    "type": "string",
                                    "enum": ["measured", "modeled", "mixed"],
                                },
                            },
                        },
                    },
                    "source_kinds": {
                        "type": "array",
                        "description": "Distinct provenance kinds present in this record.",
                        "items": {"type": "string", "enum": ["measured", "modeled", "mixed"]},
                    },
                    "summary": {"type": "string"},
                    "url": {
                        "type": "string",
                        "description": "Vendor documentation URL (Intel Intrinsics Guide / ARM ACLE).",
                    },
                    "operation": {
                        "type": "string",
                        "description": "SDM-style pseudocode describing the intrinsic's behavior, when available.",
                    },
                },
            },
            "results": {"type": "array", "items": {"$ref": "#/properties/result"}},
        },
        "required": ["query", "mode"],
    }


llm_app = typer.Typer(
    help="Structured output for LLM/tool consumption.", invoke_without_command=False
)
_LLM_HELP_PANEL = "Commands"


def _llm_catalog_meta(conn) -> dict:
    """Catalog provenance for an llm payload: build stamp and pinned sources."""
    from simdref.storage import generated_at_from_db, load_sources_from_db

    return {
        "generated_at": generated_at_from_db(conn),
        "source_versions": [asdict(source) for source in load_sources_from_db(conn)],
    }


# Each x86 core of the catalog has these ISAs, also where no source has timed the form.
_ISAS_OF_EVERY_X86_CORE = frozenset(
    "I86 I186 I286PROTECTED I286REAL I386 I486 I486REAL PENTIUMREAL PENTIUMMMX PPRO X87 FCMOV"
    " FCOMI CMOV FAT_NOP PAUSE LONGMODE LAHF CMPXCHG16B FXSAVE FXSAVE64 CLFSH RDPMC SSE"
    " SSEMXCSR SSE_PREFETCH SSE2 SSE2MMX SSE3 SSE3X87 SSSE3 SSSE3MMX".split()
)


def _runs_untimed(isa: list[str], arch: str) -> bool:
    """True when *arch* certainly runs a form of *isa* that has no timing for it."""
    from simdref.perf_sources.cores import core_architecture

    return (
        bool(isa) and core_architecture(arch) == "x86" and _ISAS_OF_EVERY_X86_CORE.issuperset(isa)
    )


def _pin_arch(records: list[dict], arch: str) -> list[dict]:
    """Restrict every record's ``timing`` map to *arch* and re-key ``lat``/``cpi``.

    Records whose ``timing`` map has no entry for *arch* are dropped: the
    upstream perf sources list only the cores that can execute a form, so
    an absent core means that core cannot run it. A form of an ISA that each
    x86 core has stays, with no numbers.
    """
    pinned: list[dict] = []
    for rec in records:
        entry = (rec.get("timing") or {}).get(arch)
        if entry is None:
            if _runs_untimed(rec.get("isa") or [], arch):
                rec = {**rec, "timing": {}, "arch": arch, "lat": "-", "cpi": "-"}
                rec["source_kinds"] = []
                if rec.get("branch_cost") == perf.BRANCH_RANGE:
                    del rec["branch_cost"]  # it names the ends of a range of numbers
                pinned.append(rec)
            continue
        rec = dict(rec)
        rec["timing"] = {arch: entry}
        rec["arch"] = arch
        rec["lat"] = "-" if entry.get("lat") is None else _fmt_perf_scalar(entry["lat"])
        rec["cpi"] = "-" if entry.get("cpi") is None else f"{entry['cpi']:.2f}"
        if "cpi_min" in entry:
            rec["cpi"] = f"{entry['cpi_min']:.2f}-{rec['cpi']}"
        if "branch_cost" in entry:
            rec["branch_cost"] = entry["branch_cost"]
        rec["source_kinds"] = [entry["source_kind"]]
        pinned.append(rec)
    return pinned


def _fmt_perf_scalar(value: float) -> str:
    """Format a cycle count the way the unpinned ``lat`` field already does."""
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def _resolve_llm_arch_or_exit(arch: str | None) -> str | None:
    """Map an ``--arch`` alias to its canonical core id, or exit with a usage error."""
    if not arch:
        return None
    from simdref.perf_sources.cores import canonical_core_id, supported_core_ids

    canonical = canonical_core_id(arch)
    if canonical is None:
        typer.echo(
            f"error: unknown --arch '{arch}' (known: {', '.join(supported_core_ids())})", err=True
        )
        raise typer.Exit(code=LLM_EXIT_USAGE)
    return canonical


def _build_llm_payload(
    conn,
    query_str: str,
    limit: int,
    state: FilterState = FilterState(),
    source_kind: str = "",
    arch: str | None = None,
) -> dict:
    """Build the llm payload for *query_str* against an open DB connection.

    Kept free of I/O and exit logic so that ``simdref llm batch`` can call it
    in a loop without re-opening the catalog per query.
    """
    from simdref.perf_sources.merge import slot_kind

    query_str = _clean_query(query_str)
    meta = _llm_catalog_meta(conn)
    if arch:
        meta["arch"] = arch
    cache: dict[str, object] = {}

    def finish(records: list) -> list[dict]:
        payloads = [
            _llm_payload(conn, record, cache) for record in records if state.matches(record)
        ]
        if arch:
            payloads = _pin_arch(payloads, arch)
        if source_kind:
            payloads = [p for p in payloads if _record_has_source_kind(p, source_kind)]
        return payloads

    intrinsic = load_intrinsic_from_db(conn, query_str)
    named = load_instructions_by_mnemonic_from_db(conn, query_str)
    if intrinsic is not None:
        kept = finish([intrinsic])
        twins = finish(named)  # fmax is a CUDA intrinsic and an Arm instruction
        families = sorted({isa_family(isa) for twin in twins for isa in twin["isa"]})
        note = f"also an instruction, select it with --isa: {', '.join(families)}"
        return {
            "query": query_str,
            "mode": "exact",
            "match_kind": "intrinsic" if kept else "instruction" if twins else None,
            **({"result": kept[0]} if kept else {"results": twins}),
            **({"detail": note} if kept and twins else {}),
            **meta,
        }
    item = load_instruction_from_db(conn, query_str) if not named else None
    if item is None and not named:
        # Neither a name nor the key of one form. Byte identity wins over the
        # lookup below: an assembly line resolves to the one row its bytes name.
        from simdref.lsp import NO_CATALOG_ROW, identity_keys

        key = identity_keys([query_str], None, conn)[0]
        if key == NO_CATALOG_ROW:
            # Identified form the catalog lacks (issue #49): report the miss by
            # name, never join the line to a neighbour form's row.
            mnemonic = query_str.split(None, 1)[0]
            return {
                "query": query_str,
                "mode": "exact",
                "match_kind": "instruction",
                "detail": f"{mnemonic}: no measured row",
                "results": [],
                **meta,
            }
        item = load_instruction_from_db(conn, key) if key else None
    instructions = named or ([item] if item is not None else _find_instructions_fast(query_str))
    if instructions:
        return {
            "query": query_str,
            "mode": "exact",
            "match_kind": "instruction",
            "results": finish(instructions),
            **meta,
        }

    def keep(record) -> bool:
        if not state.matches(record):
            return False
        if not (arch or source_kind):
            return True
        linked = [record]
        if isinstance(record, IntrinsicRecord):
            linked = linked_instruction_records(None, record, conn, cache=cache)
        # The slots first: a payload is slow, and most candidates have no timing that passes.
        return any(
            (not arch or core == arch)
            and (not source_kind or slot_kind(details) in (source_kind, "mixed"))
            for item in linked
            for core, details in item.arch_details.items()
        ) and bool(finish([record]))

    search = partial(_search_runtime, conn, query_str, limit=limit, families=state.enabled_families)
    results, intrinsic_map, instruction_map = search(keep=keep)
    if arch and not results:
        # No row has a time for the core: give those that it runs all the same.
        results, intrinsic_map, instruction_map = search(
            keep=lambda record: _runs_untimed(record.isa, arch)
        )
    return {
        "query": query_str,
        "mode": "search",
        "match_kind": None,
        "results": finish([(intrinsic_map | instruction_map)[r.key] for r in results]),
        **meta,
    }


def _normalize_fmt(fmt: str, allowed: set[str]) -> str:
    fmt_lower = (fmt or "json").lower()
    if fmt_lower not in allowed:
        typer.echo(
            f"error: unknown --format '{fmt}' (expected {'|'.join(sorted(allowed))})",
            err=True,
        )
        raise typer.Exit(code=LLM_EXIT_USAGE)
    return fmt_lower


def _filters_or_exit(
    preset: str | None, isa: list[str] | None, source_kind: str | None = None
) -> tuple[FilterState, str]:
    """The filter state and the source kind of the llm options, or a usage error.

    A preset gives the ISA families (``--isa`` replaces them) and the Arm
    instruction set, not its sub-ISAs. The source kind "any" becomes "".
    """
    isa = [value.strip() for value in isa or [] if value.strip()]
    source_kind = (source_kind or "any").strip().lower()
    for option, values, known in (
        ("--preset", [preset] if preset else [], ARCH_PRESETS),
        ("--isa", isa, ISA_FAMILY_ORDER),
        ("--source-kind", [source_kind], ("any", "measured", "modeled")),
    ):
        for value in values:
            if value not in known:
                typer.echo(
                    f"error: unknown {option} '{value}' (known: {', '.join(known)})", err=True
                )
                raise typer.Exit(code=LLM_EXIT_USAGE)
    spec = ARCH_PRESETS[preset or "none"]
    state = FilterState(frozenset(isa) or spec.families, arm_arch=spec.arm_arch)
    return state, source_kind if source_kind != "any" else ""


def _llm_query_impl(
    query_tokens: list[str],
    limit: int,
    fmt: str,
    isa: list[str] | None,
    preset: str | None = None,
    source_kind: str | None = None,
    arch: str | None = None,
) -> None:
    fmt_lower = _normalize_fmt(fmt, {"json", "ndjson", "markdown"})
    state, source_kind = _filters_or_exit(preset, isa, source_kind)
    canonical_arch = _resolve_llm_arch_or_exit(arch)
    query_str = " ".join(query_tokens)
    if not query_str.strip():
        typer.echo(
            "error: query required (or use `simdref llm list` / `simdref llm schema`)", err=True
        )
        raise typer.Exit(code=LLM_EXIT_USAGE)
    ensure_runtime()
    try:
        with open_db() as conn:
            payload = _build_llm_payload(
                conn, query_str, limit, state, source_kind, arch=canonical_arch
            )
    except typer.Exit:
        raise
    except Exception as exc:  # pragma: no cover - internal error path
        typer.echo(f"internal error: {exc}", err=True)
        raise typer.Exit(code=LLM_EXIT_INTERNAL)
    _emit_llm_payload(payload, fmt_lower)
    raise typer.Exit(code=_llm_exit_code(payload))


@llm_app.command("query")
def llm_query(
    query: list[str] = typer.Argument(..., help="Search query (multiple tokens allowed)."),
    limit: int = typer.Option(8, help="Maximum number of search results in search mode."),
    fmt: str = typer.Option(
        "json", "--format", "-F", help="Output format: json, ndjson, or markdown."
    ),
    isa: list[str] = typer.Option(None, "--isa", help="Filter by ISA family (repeatable)."),
    preset: str = typer.Option(
        None,
        "--preset",
        help="Apply a named preset (default, intel, arm32, arm64, riscv, cuda, none, all).",
    ),
    source_kind: str = typer.Option(
        "any", "--source-kind", help="Filter perf rows by provenance: measured, modeled, or any."
    ),
    arch: str = typer.Option(
        None,
        "--arch",
        help=(
            "Pin lat/cpi/ports to one microarchitecture (e.g. znver4, skylake-x); "
            "drops forms the core cannot execute."
        ),
    ),
) -> None:
    """Resolve a query and emit an LLM-friendly payload.

    Exit codes: 0 match, 2 no-match (parser errors, e.g. a bad flag, also
    exit 2), 3 ambiguous, 1 usage error, 10 internal.
    """
    _llm_query_impl(query, limit, fmt, isa, preset=preset, source_kind=source_kind, arch=arch)


def _emit_filtered_names(
    conn,
    pattern: str,
    isa: list[str] | None,
) -> int:
    """Stream NDJSON records matching *pattern* filtered by ISA family.

    Iterates the SQLite catalog directly so the caller avoids loading the
    full msgpack payload for every candidate. Returns number of records
    emitted (caller uses this to decide the exit code).
    """
    glob_pat = pattern
    glob_fold = pattern.casefold()
    rows = [
        ("intrinsic", row["name"], None, row["isa"], row["category"])
        for row in conn.execute(
            "SELECT name, isa, category FROM intrinsics_data ORDER BY name"
        ).fetchall()
    ]
    rows += [
        ("instruction", row["key"], row["db_key"], row["isa"], row["category"])
        for row in conn.execute(
            "SELECT key, db_key, isa, category FROM instructions_data ORDER BY key"
        ).fetchall()
    ]
    emitted = 0
    for kind, name, alt, isa_str, category in rows:
        hit = fnmatch.fnmatchcase(name, glob_pat) or fnmatch.fnmatch(name.casefold(), glob_fold)
        if not hit and alt is not None:
            hit = fnmatch.fnmatchcase(alt, glob_pat)
        if not hit:
            continue
        isas = (isa_str or "").split()
        if not isa_chosen(isas, isa):
            continue
        typer.echo(
            json.dumps(
                {"name": name, "kind": kind, "isa": isas, "category": category or ""},
                sort_keys=True,
            )
        )
        emitted += 1
    return emitted


@llm_app.command("list")
def llm_list(
    fmt: str = typer.Option(
        "json",
        "--format",
        "-F",
        help="Output format: json or markdown (ignored when --pattern is given).",
    ),
    pattern: str = typer.Option(
        None,
        "--pattern",
        help="Glob filter over intrinsic/instruction names. When set, the command emits NDJSON {name, kind, isa, category} records instead of the FilterSpec.",
    ),
    isa: list[str] = typer.Option(
        None, "--isa", help="Restrict --pattern output to the given ISA family (repeatable)."
    ),
) -> None:
    """Emit the FilterSpec or stream matching catalog entries.

    Without ``--pattern`` this emits the full :class:`FilterSpec` describing
    ISA families, sub-ISAs, and categories. With ``--pattern GLOB`` it emits
    NDJSON records for each matching intrinsic/instruction — useful for a
    Claude skill that wants "all AVX-512 *gather* intrinsics" without
    calling ``query`` per name.
    """
    _filters_or_exit(None, isa)
    ensure_runtime()
    if pattern:
        with open_db() as conn:
            emitted = _emit_filtered_names(conn, pattern, isa)
        raise typer.Exit(code=LLM_EXIT_MATCH if emitted else LLM_EXIT_NO_MATCH)

    from simdref.filters import build_filter_spec

    with open_db() as conn:
        spec = build_filter_spec(conn)
    payload = spec.to_json()
    if (fmt or "json").lower() == "markdown":
        lines = ["# simdref filter spec", "", "## ISA families"]
        for fam in payload["default_enabled"]:
            lines.append(f"- **{fam}** (default)")
        for fam in payload["family_order"]:
            if fam not in payload["default_enabled"]:
                lines.append(f"- {fam}")
        lines += ["", "## Categories"]
        for cat in payload["categories"]:
            lines.append(f"- {cat['family']} / {cat['category']} ({cat['count']})")
        typer.echo("\n".join(lines))
        return
    typer.echo(json.dumps(payload, sort_keys=True, indent=2))


@llm_app.command("batch")
def llm_batch(
    limit: int = typer.Option(8, help="Maximum number of search results per query in search mode."),
    isa: list[str] = typer.Option(None, "--isa", help="Filter results by ISA family (repeatable)."),
    preset: str = typer.Option(
        None,
        "--preset",
        help="Apply a named preset (default, intel, arm32, arm64, riscv, cuda, none, all).",
    ),
    source_kind: str = typer.Option(
        "any", "--source-kind", help="Filter perf rows by provenance: measured, modeled, or any."
    ),
    arch: str = typer.Option(
        None,
        "--arch",
        help=(
            "Pin lat/cpi/ports to one microarchitecture (e.g. znver4, skylake-x); "
            "drops forms the core cannot execute."
        ),
    ),
) -> None:
    """Resolve queries from stdin (one per line); emit NDJSON records.

    Each output line is ``{"query": ..., "status": "match|no_match|ambiguous|error",
    "payload": {...}}``. Amortizes catalog load across hundreds of lookups — useful
    when a Claude skill resolves every mnemonic in a disassembly.
    """
    state, source_kind = _filters_or_exit(preset, isa, source_kind)
    canonical_arch = _resolve_llm_arch_or_exit(arch)
    ensure_runtime()
    sys.stdin.reconfigure(errors="replace")
    with open_db() as conn:
        for raw_line in sys.stdin:
            query = raw_line.strip()
            if not query or query.startswith("#"):
                continue
            try:
                payload = _build_llm_payload(
                    conn, query, limit, state, source_kind, arch=canonical_arch
                )
                exit_code = _llm_exit_code(payload)
                if exit_code == LLM_EXIT_MATCH:
                    status = "match"
                elif exit_code == LLM_EXIT_AMBIGUOUS:
                    status = "ambiguous"
                else:
                    status = "no_match"
                typer.echo(
                    json.dumps(
                        {"query": query, "status": status, "payload": payload},
                        sort_keys=True,
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive
                typer.echo(
                    json.dumps(
                        {"query": query, "status": "error", "error": str(exc)},
                        sort_keys=True,
                    )
                )


def _warn_without_llvm_mc() -> None:
    from simdref.asm_identity import _tool_path

    if _tool_path("SIMDREF_LLVM_MC", "llvm-mc") is None:
        err_console.print(
            "[bold yellow]warning:[/bold yellow] llvm-mc is missing, so a row can name "
            "another form of the instruction (set SIMDREF_LLVM_MC)",
            style="yellow",
        )


@llm_app.command("asm")
def llm_asm(
    source: typer.FileText = typer.Argument(
        ..., errors="replace", help="x86 code from `objdump -d` or `gcc -S`, or '-' for stdin."
    ),
    arch: str = typer.Option(..., "--arch", help="The x86 core, for example MTL-P, ICL or ZEN4."),
    runs: typer.FileText = typer.Option(
        None,
        "--runs",
        help="Lines of `ADDRESS COUNT` (hexadecimal, decimal): how often each instruction ran.",
    ),
    fmt: str = typer.Option("text", "--format", "-F", help="Output format: text or json."),
) -> None:
    """Show the cost of each instruction, and the least cycles of each innermost loop."""
    from simdref import loops
    from simdref.annotate import AnnotateOptions, annotate_stream
    from simdref.perf_sources.cores import ISSUE_WIDTH, core_architecture

    core = _resolve_llm_arch_or_exit(arch)
    if core_architecture(core) != "x86" or fmt not in ("text", "json"):
        typer.echo("error: --arch takes an x86 core, and --format takes text or json", err=True)
        raise typer.Exit(code=LLM_EXIT_USAGE)
    try:
        counts = {int(a, 16): float(n) for a, n in map(str.split, runs or ())}
    except ValueError as exc:
        typer.echo(f"error: --runs takes lines of `ADDRESS COUNT`: {exc}", err=True)
        raise typer.Exit(code=LLM_EXIT_USAGE) from exc
    ensure_runtime()
    _warn_without_llvm_mc()
    lines = source.readlines()
    opts = AnnotateOptions(arch=core, docs=False, fmt="json", flow=True)
    with open_db(SQLITE_PATH) as conn:
        code = json.loads("".join(annotate_stream(lines, opts=opts, conn=conn)))
    if not code:
        typer.echo("error: no instructions in the input", err=True)
        raise typer.Exit(code=LLM_EXIT_NO_MATCH)
    for f in code:
        f.setdefault("text", f["source"].split("\t")[-1].strip())
    loops.place(code, lines)
    if runs and not counts.keys() & {int(f["address"], 0) for f in code}:
        typer.echo("error: no address of --runs is in the input", err=True)
        raise typer.Exit(code=LLM_EXIT_USAGE)
    found = loops.loops(code, counts, ISSUE_WIDTH.get(core))
    if fmt == "json":
        typer.echo(json.dumps({"arch": core, "instructions": code, "loops": found}))
    else:
        typer.echo(loops.text(code, found, core))


def _operations(conn, name: str) -> dict[str, str]:
    """Return ``{pseudocode: title}`` for each different operation of *name*; the key ``""`` is an entry without one.

    Arm publishes the pseudocode of the intrinsics only, so an instruction
    without its own text gets the ones of its linked intrinsics, at the end.
    """
    intrinsic = load_intrinsic_from_db(conn, name)
    if intrinsic is None:
        instructions = _find_instructions_fast(name)
    else:
        instructions = load_instructions_by_mnemonic_from_db(conn, name)
    # An RVV intrinsic has no pseudocode of its own: its instruction has it.
    if intrinsic is not None and intrinsic.architecture == "riscv":
        instructions = linked_instruction_records(None, intrinsic, conn)
    linked = dict.fromkeys(
        other
        for item in instructions
        if not _operation_text(item.description)
        for other in item.linked_intrinsics
    )
    texts: dict[str, str] = {}
    if intrinsic is not None:
        texts[_operation_text(intrinsic.doc_sections)] = f"{name}: {intrinsic.description}"
    for item in instructions:
        title = f"{item.mnemonic} ({item.architecture}): {item.summary}"
        texts.setdefault(_operation_text(item.description), title)
    for other in linked:
        record = load_intrinsic_from_db(conn, other)
        if record is not None:
            texts.setdefault(_operation_text(record.doc_sections), f"{other}: {record.description}")
    return texts


@llm_app.command("op")
def llm_op(
    names: list[str] = typer.Argument(..., help="Names of instructions or intrinsics."),
) -> None:
    """Show what each instruction or intrinsic does: the pseudocode of its vendor."""
    ensure_runtime()
    failed = False
    with open_db() as conn:
        for name in names:
            texts = _operations(conn, _clean_query(name))
            untold = texts.pop("", f"{name}, which is not in the catalog")
            for text, title in list(texts.items())[:5]:  # an Arm name can have hundreds
                typer.echo(f"{title}\n{text}\n")
            if more := [title.split(":")[0] for title in list(texts.values())[5:]]:
                typer.echo(f"{len(more)} more operations of {name}: {' '.join(more[:40])}\n")
            if not texts:
                failed = True
                typer.echo(f"error: no operation for {untold}", err=True)
    raise typer.Exit(code=LLM_EXIT_NO_MATCH if failed else LLM_EXIT_MATCH)


@llm_app.command("schema")
def llm_schema() -> None:
    """Emit the JSON Schema for `simdref llm` payloads."""
    typer.echo(json.dumps(_llm_schema_payload(), sort_keys=True, indent=2))


app.add_typer(llm_app, name="llm", rich_help_panel=_LLM_HELP_PANEL)


# ---------------------------------------------------------------------------
# Shell completion (opt-in subcommand; replaces Typer's default
# --install-completion / --show-completion options)
# ---------------------------------------------------------------------------


completion_app = typer.Typer(help="Shell completion helpers.", no_args_is_help=True)

_COMPLETION_SHELLS = ("bash", "zsh", "fish", "powershell", "pwsh")


def _resolve_completion_shell(shell: str | None) -> str:
    if shell:
        shell = shell.strip().lower()
    else:
        shell_env = os.environ.get("SHELL", "")
        shell = Path(shell_env).name.lower() if shell_env else ""
    if shell not in _COMPLETION_SHELLS:
        err_console.print(
            f"error: unsupported or undetected shell '{shell}'; pass one of {', '.join(_COMPLETION_SHELLS)}",
            style="red",
            markup=False,
        )
        raise typer.Exit(code=1)
    return shell


def _completion_prog_name() -> str:
    prog = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "simdref"
    # Strip a stray ``__main__.py`` when invoked via ``python -m simdref``.
    if prog in {"", "__main__.py"}:
        prog = "simdref"
    return prog


@completion_app.command("show")
def completion_show(
    shell: str = typer.Argument(
        None, help="Shell: bash, zsh, fish, or powershell. Detected from $SHELL when omitted."
    ),
) -> None:
    """Print a shell completion script to stdout."""
    shell = _resolve_completion_shell(shell)
    from typer._completion_shared import get_completion_script

    prog_name = _completion_prog_name()
    complete_var = f"_{prog_name.upper().replace('-', '_')}_COMPLETE"
    typer.echo(get_completion_script(prog_name=prog_name, complete_var=complete_var, shell=shell))


@completion_app.command("install")
def completion_install(
    shell: str = typer.Argument(
        None, help="Shell: bash, zsh, fish, or powershell. Detected from $SHELL when omitted."
    ),
) -> None:
    """Install shell completion into the user's shell profile."""
    shell = _resolve_completion_shell(shell)
    from typer._completion_shared import install as _install_completion

    prog_name = _completion_prog_name()
    complete_var = f"_{prog_name.upper().replace('-', '_')}_COMPLETE"
    try:
        shell_detected, path = _install_completion(
            shell=shell, prog_name=prog_name, complete_var=complete_var
        )
    except Exception as exc:
        err_console.print(f"error: completion install failed: {exc}", style="red", markup=False)
        raise typer.Exit(code=1) from exc
    err_console.print(
        f"installed {shell_detected} completion for {prog_name} at {path}",
        style="green",
        markup=False,
    )


app.add_typer(completion_app, name="completion", rich_help_panel="Dev commands")


def _registered_command_names() -> set[str]:
    """Return the set of Typer commands + subcommand groups the dispatcher knows about.

    Kept as introspection so the bare-word dispatcher in ``main()`` never drifts
    from the real command surface.
    """
    names: set[str] = set()
    for info in getattr(app, "registered_commands", []):
        if info.name:
            names.add(info.name)
        elif info.callback is not None:
            names.add(info.callback.__name__.replace("_", "-"))
    for info in getattr(app, "registered_groups", []):
        if info.name:
            names.add(info.name)
    names.update({"--help", "-h"})
    return names


@app.command(rich_help_panel="Commands")
def doctor() -> None:
    """Check the installation and report pass/fail for each component.

    Exits with a non-zero status when any required check fails so this
    command is usable from scripts and CI.
    """
    from rich.table import Table

    ok_icon = "[green]✓[/]"
    fail_icon = "[red]✗[/]"
    warn_icon = "[yellow]![/]"
    failures = 0
    warnings = 0

    table = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    table.add_column("", width=2)
    table.add_column("check", style="cyan", no_wrap=True)
    table.add_column("status")
    table.add_column("detail", style="dim", overflow="fold")

    # SQLite runtime (the required artifact)
    if not file_exists(SQLITE_PATH):
        table.add_row(
            fail_icon,
            "sqlite index",
            "[red]missing[/]",
            Text(f"{SQLITE_PATH} — run `simdref update`"),
        )
        failures += 1
        console.print(table)
        console.print(f"\n[red]{failures} check failed.[/]")
        raise typer.Exit(1)
    try:
        schema_current = sqlite_schema_is_current()
        schema_error = None
    except (sqlite3.DatabaseError, OSError) as exc:
        schema_current = False
        schema_error = exc
    if schema_error is not None:
        table.add_row(fail_icon, "sqlite index", "[red]error[/]", Text(str(schema_error)))
        failures += 1
    elif not schema_current:
        table.add_row(
            warn_icon,
            "sqlite index",
            "[yellow]outdated schema[/]",
            "rebuild with `simdref build`",
        )
        warnings += 1
    else:
        table.add_row(ok_icon, "sqlite index", "[green]current[/]", Text(str(SQLITE_PATH)))

    # Catalog snapshot (optional cache; pruned after install/update)
    catalog = None
    if CATALOG_PATH.exists():
        try:
            catalog = load_catalog()
        except _CATALOG_READ_ERRORS as exc:
            table.add_row(
                warn_icon,
                "catalog snapshot",
                "[yellow]unreadable — using database[/]",
                Text(f"{CATALOG_PATH}: {exc}"),
            )
            warnings += 1
        else:
            table.add_row(ok_icon, "catalog snapshot", "[green]present[/]", Text(str(CATALOG_PATH)))
    else:
        table.add_row(
            ok_icon,
            "catalog snapshot",
            "[dim]pruned[/]",
            f"{CATALOG_PATH.name} removed to save space — rebuildable from database",
        )
    if catalog is None:
        try:
            catalog = load_catalog_from_db()
        except _CATALOG_READ_ERRORS as exc:
            table.add_row(
                fail_icon,
                "catalog data",
                "[red]unreadable[/]",
                Text(f"{SQLITE_PATH.name}: {exc} — run `isa update`"),
            )
            failures += 1
            console.print(table)
            console.print(f"\n[red]{failures} failed.[/]")
            raise typer.Exit(1)

    # Catalog counts
    n_intr = len(catalog.intrinsics)
    n_instr = len(catalog.instructions)
    if n_intr > 0 and n_instr > 0:
        table.add_row(
            ok_icon,
            "catalog data",
            "[green]populated[/]",
            f"{n_intr:,} intrinsics · {n_instr:,} instructions",
        )
    else:
        table.add_row(
            fail_icon,
            "catalog data",
            "[red]empty[/]",
            f"{n_intr} intrinsics · {n_instr} instructions",
        )
        failures += 1

    # Sources
    if catalog.sources:
        table.add_row(ok_icon, "sources", "[green]recorded[/]", f"{len(catalog.sources)} source(s)")
        for source in catalog.sources:
            table.add_row("", f"  {source.source}", "", f"version={source.version}")
    else:
        table.add_row(
            warn_icon, "sources", "[yellow]none recorded[/]", "catalog has no provenance entries"
        )
        warnings += 1

    # FTS smoke test
    if schema_current:
        try:
            from simdref.storage import open_db

            with open_db() as conn:
                row = conn.execute(
                    "SELECT count(*) AS c FROM intrinsics_fts WHERE intrinsics_fts MATCH ?",
                    ("add",),
                ).fetchone()
                hits = row["c"] if row else 0
            if hits > 0:
                table.add_row(
                    ok_icon, "fts search", "[green]working[/]", f"query 'add' -> {hits} hits"
                )
            else:
                table.add_row(
                    warn_icon, "fts search", "[yellow]no hits[/]", "query 'add' returned 0 hits"
                )
                warnings += 1
        except Exception as exc:
            table.add_row(fail_icon, "fts search", "[red]error[/]", Text(str(exc)))
            failures += 1

    # Man page directory (informational — missing is fine)
    man_present = DEFAULT_MAN_DIR.exists() and any(DEFAULT_MAN_DIR.rglob("*"))
    if man_present:
        table.add_row(ok_icon, "man pages", "[green]present[/]", str(DEFAULT_MAN_DIR))
    else:
        table.add_row(
            warn_icon,
            "man pages",
            "[dim]not installed[/]",
            f"{DEFAULT_MAN_DIR} — optional; install with `simdref install-manpages`",
        )

    console.print(table)

    if failures:
        console.print(
            f"\n[red]{failures} failed[/], [yellow]{warnings} warnings[/] — simdref is not ready."
        )
        raise typer.Exit(1)
    if warnings:
        console.print(
            f"\n[yellow]OK with {warnings} warning(s)[/] — simdref will run but consider the notes above."
        )
        return
    console.print("\n[bold green]All checks passed.[/] simdref is ready.")


@app.command("export", rich_help_panel="Dev commands")
def export_command(
    out_dir: Path = typer.Option(
        WEB_DIR, help="Output directory for the site-data JSON export (no HTML)."
    ),
) -> None:
    """Export site data (JSON only): the release contract for the web repo."""
    catalog = ensure_catalog()
    export_site_data(catalog, out_dir)
    console.print(f"exported site data to {out_dir}", style="green", markup=False)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    """CLI entry point.

    A closed output pipe (``isa ... | head``) and an output that cannot be
    written give exit status 1.
    """
    try:
        try:
            return _main()
        except typer.Exit as exc:  # from a bare query, which runs outside the Typer app
            return exc.exit_code
        finally:
            sys.stdout.flush()
    except OSError as exc:
        # The flush at interpreter exit must not fail again.
        # https://docs.python.org/3/library/signal.html#note-on-sigpipe
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        if not isinstance(exc, BrokenPipeError):
            err_console.print(f"error: {exc}", style="red", markup=False)
        sys.exit(1)


def _main() -> int:
    """Dispatch to a subcommand or to the smart lookup."""
    global SHOW_FP16_ISAS
    argv = sys.argv[1:]
    if any(arg in ("--version", "-V") for arg in argv):
        print(__version__)
        return 0
    if _is_completion_invocation():
        # `add_completion=False` leaves out the --install-completion options
        # and also the shell classes that answer this call.
        completion_init()
        app()
        return 0
    if "--fp16" in argv:
        SHOW_FP16_ISAS = True
        argv = [arg for arg in argv if arg != "--fp16"]
    # Dead flags kept for compatibility: scripts still pass them.
    if "--short" in argv or "-s" in argv:
        argv = [arg for arg in argv if arg not in ("--short", "-s")]
    if "--full" in argv or "-f" in argv:
        argv = [arg for arg in argv if arg not in ("--full", "-f")]
    # Pre-parse top-level --preset / --arch / --json for bare-query mode.
    # Subcommands (llm, annotate, etc.) handle their own flags via Typer,
    # so only strip these when they would otherwise reach the smart-lookup
    # dispatch.
    initial_preset: str | None = None
    bare_arch: str | None = None
    bare_sm: str | None = None
    bare_json = False
    _cleaned: list[str] = []
    _i = 0
    while _i < len(argv):
        arg = argv[_i]
        if arg == "--preset" and _i + 1 < len(argv):
            initial_preset = argv[_i + 1]
            _i += 2
            continue
        if arg.startswith("--preset="):
            initial_preset = arg.split("=", 1)[1]
            _i += 1
            continue
        if arg == "--arch" and _i + 1 < len(argv):
            bare_arch = argv[_i + 1]
            _i += 2
            continue
        if arg.startswith("--arch="):
            bare_arch = arg.split("=", 1)[1]
            _i += 1
            continue
        if arg == "--sm" and _i + 1 < len(argv):
            bare_sm = argv[_i + 1]
            _i += 2
            continue
        if arg.startswith("--sm="):
            bare_sm = arg.split("=", 1)[1]
            _i += 1
            continue
        if arg == "--json":
            bare_json = True
            _i += 1
            continue
        _cleaned.append(arg)
        _i += 1
    # Only consume --preset at the top level when the remainder is a bare
    # query or empty; otherwise leave it for the subcommand (e.g. `llm query`).
    subcommand_consumers = {"llm", "annotate"}
    if _cleaned and _cleaned[0] in subcommand_consumers:
        # Restore; let Typer subcommand parse it.
        pass
    else:
        argv = _cleaned
    # Rewrite `llm <bare-query>` to `llm query <bare-query>` so Typer's
    # subcommand dispatch (list/batch/schema/query) works without stealing
    # bare queries. Derived from Typer introspection so new subcommands
    # automatically become recognised.
    llm_subcommands = {
        info.name for info in getattr(llm_app, "registered_commands", []) if info.name
    }
    llm_subcommands |= {"--help", "-h"}
    if (
        argv
        and argv[0] == "llm"
        and len(argv) >= 2
        and argv[1] not in llm_subcommands
        and not argv[1].startswith("-")
    ):
        argv = ["llm", "query", *argv[1:]]
    sys.argv = [sys.argv[0], *argv]
    commands = _registered_command_names()
    if argv and argv[0] not in commands and not argv[0].startswith("-"):
        # Tolerate ``simdref show <mnemonic>`` / ``simdref lookup <mnemonic>``:
        # users reach for a verb, but there's no ``show`` subcommand — just
        # drop a recognised lookup verb so the remainder hits smart-lookup.
        if len(argv) > 1 and argv[0].lower() in {"show", "lookup", "info"}:
            argv = argv[1:]
        return _smart_lookup(
            " ".join(argv),
            preset=initial_preset,
            arch=bare_arch,
            as_json=bare_json,
            sm=bare_sm,
        )
    if not argv:
        ensure_runtime()
        # Pass initial_preset through verbatim — _run_tui handles the
        # (explicit --preset > last-used state > "intel") precedence.
        return _run_tui(initial_preset=initial_preset)
    app()
    return 0
