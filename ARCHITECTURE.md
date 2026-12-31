# Architecture

## Module layout

```
src/simdref/
  models.py        IntrinsicRecord, InstructionRecord, Catalog
  ingest.py        Public ingest entrypoints and compatibility wrappers
  ingest_sources.py  Source fetch for Intel and Arm bundles
  ingest_catalog.py  Parse, link, assemble Catalog records
  ingest_arm_forms.py  Match ACLE instruction references to catalog forms
  arm_instructions.py, riscv.py, ptx.py, cuda.py  Parsers for one architecture
  ingest_pdf.py    PDF enrichment cache/load/merge dispatch
  storage.py       msgpack and SQLite persistence, FTS5 search
  search.py        Fuzzy ranking with intent detection
  filters.py       ISA family, sub-ISA, category and preset filters for CLI/TUI/export
  annotate.py      Assembly annotation with summaries and perf
  loops.py         Dependency chain and port limits of x86 loops for `llm asm`
  asm_identity.py  Assembly line to catalog row through llvm-mc encodings
  asmline.py, catkey.py, operands.py  Text scanners for the operand matcher
  perf.py          Latency/throughput extraction helpers
  perf_sources/    Vendored perf tables, llvm-mca rows, merge order
  queries.py       Record-linking and lookup helpers
  display.py       Rich terminal formatting
  pdfrefs.py       PDF reference helpers shared by CLI/TUI/export
  cli.py           Typer commands and smart lookup dispatch
  lsp.py           JSON-RPC language server (hover, completion, inlay hints)
  tui.py           Textual-based interactive search
  manpages.py      Roff manpage generation
  export.py        Site-data JSON export for the simdref-web static app
  pdfparse/        Source-pluggable PDF enrichment + registry
```

## Data flow

```
Intel CDN / uops.info / Arm ACLE / Arm A64 docs / vendor archives / fixtures
        |
        v
ingest_sources.py     fetch + source versioning
        |
        v
ingest_catalog.py     parse + link + assemble
        |\
        | \ perf_sources/*.py  vendored perf JSON + llvm-mca pipeline
        |  \                  -> merge_perf_rows (source priority)
        v   v
optional ingest_pdf.py  cache + dispatch to pdfparse registry
        |
        v
     Catalog
        |
  +-----+-----+
  v           v
catalog.    catalog.db
msgpack     (SQLite + FTS5)
  |           |
  v           v
export.py   cli.py / lsp.py
```

## Perf merge priority

`perf_sources/merge.py` keeps one perf value per `arch_details[core]` slot. An incoming row replaces the existing entry only when its source ranks higher in `SOURCE_PRIORITY`:

`uops.info > instlatx64 > uops.info ICL > intel-guide > intel-optref > amd-swopt > arm-swopt > llvm-mca > llvm_scheduling`

`_ingest_perf_sources` in `ingest_catalog.py` merges the llvm-mca rows first, then each vendored source through its module's `load_vendored()`. Entries with no `source` key are uops.info rows and take the top rank. `fill_icelake_server` gives `ICX` the `ICL` rows as `uops.info ICL`, with port 5 added to the 512-bit forms that use it on the measured server cores.

## PDF enrichment

- `pdfparse.types.PdfSourceSpec` gives one source entry: id, display name, source URL, local candidates, cache metadata, parser callback.
- `pdfparse.registry` is the only registration point. New PDF sources add one parser module and one `PdfSourceSpec` registration.
- `ingest_pdf.load_or_parse_pdf_source()` owns cache invalidation. Cache keys are source id, parser signature, source URL, PDF SHA-256.
- `InstructionRecord.pdf_refs` is the normalized public shape for CLI, TUI, and web export: `source_id`, `label`, `url`, `page_start`, `page_end`.
- Legacy Intel metadata keys stay readable and writable during migration.

## Storage strategy

- `catalog.msgpack` holds the full catalog snapshot for portability and offline use. `_write_atomic` writes a random sibling temp file, copies the file mode to it, then replaces the published file with `os.replace`.
- `catalog.db` holds FTS5 search with BM25 ranking for CLI lookups and `llm`. simdref rebuilds the database when `schema_version` is stale. `build_sqlite` writes a sibling `.tmp` and replaces the published file atomically.

## Search algorithm

`search.py` scores candidates in this sequence:

1. Intent detection. `_mm`-prefixed queries bias to intrinsics. Mnemonic-like queries (`add`, `vmov`) bias to instructions.
1. Equal, prefix, substring hits add 220/175/135 points.
1. Normalized token overlap on splits of `_`, `,`, `{}`.
1. Fuzzy match uses rapidfuzz `token_set_ratio`, `partial_ratio`, `ratio`.
1. Width family bonus: +22 for the same SIMD width (`mm256`, `ymm`), −22 for a mismatch.
1. Results below 35 points drop out.

In the CLI path, FTS5 gives the candidate set (`max(limit * 6, 60)` rows per table) and the scoring pipeline re-ranks them.

## Multi-architecture ingest

- Architecture-specific bundles assemble the catalog.
- The x86 bundle is Intel intrinsics + uops.info.
- The Arm bundle is ACLE intrinsics + A64 instructions.
- The RISC-V bundle is RVV intrinsics + unified-db instructions. The NVIDIA bundle is CUDA intrinsics + PTX instructions.
- `IntrinsicRecord.architecture` is `x86`, `arm`, `riscv` or `cuda`. `InstructionRecord.architecture` is `x86`, `arm`, `riscv` or `ptx`.
- Instruction storage keys are architecture-aware where display mnemonics or forms collide.

## x86 support matrix

Status meanings:

- `complete`: the pytest path plus the upstream rebuild path cover it, with blocking validation.
- `strong`: good coverage, representative not complete for some subfamilies.
- `partial`: ingest or presentation support. Validation or semantic coverage is not full.

| Area          | Source authority                         | Status   | Validation gate                                                 |
| ------------- | ---------------------------------------- | -------- | --------------------------------------------------------------- |
| Ingestion     | Intel Intrinsics Guide + uops.info       | complete | `tools/validate_sources.py` + `tests/test_source_validation.py` |
| Linking       | Intrinsics Guide refs to uops.info forms | strong   | full link validation plus ambiguity tests                       |
| SDM semantics | Intel SDM PDF/cache                      | strong   | section/anchor validation in the validator path                 |
| Perf          | uops.info measurements                   | complete | parse validation and render checks                              |
| Search        | catalog search + web ranking             | strong   | intrinsic- and instruction-first regressions                    |
| Rendering     | CLI/TUI/web/manpage detail views         | strong   | description, equivalents, and perf-table checks                 |

### x86 family status

| Family                        | Status  |
| ----------------------------- | ------- |
| SSE / SSE2 / SSE4             | strong  |
| AVX / AVX2                    | strong  |
| AVX-512                       | strong  |
| AMX                           | partial |
| APX / ADX-style new GPR forms | partial |
| BMI / BMI2                    | strong  |
| AES / SHA / CRC               | strong  |
| REP / string / system-control | partial |

## ISA filtering

Instruction variants sort by ISA generation in a shared cross-architecture taxonomy. APX and FP16/BF16 variants hide by default. Use `--fp16` to show them.

- Top-level families are the x86 groupings plus `Arm`.
- Arm sub-ISAs shown in CLI, TUI, web: `NEON`, `SVE`, `SVE2`.
- `AArch64` is execution-state scope and source context, not the primary UI filter label.
