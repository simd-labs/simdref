# Upstream sources

simdref builds its catalog from upstream sources. Each entry gives URL, license, refresh cadence, and gaps measured by `tools/audit_coverage.py` against a local catalog build. `THIRD_PARTY_LICENSES.md` holds the licence texts that must go with the data.

Run `python tools/audit_coverage.py report` for live coverage. Snapshot at `docs/coverage/summary.json`.

## x86

### Intel Intrinsics Guide

- URL: <https://cdrdv2.intel.com/v1/dl/getContent/764289> (offline zip), <https://www.intel.com/content/www/us/en/docs/intrinsics-guide/> (index HTML).
- Format: XML in a JavaScript wrapper (`data.js`) in a versioned zip.
- License: no licence grant found in the zip or on the Intel site. Used under the removal-request policy in the README.
- Refresh: a few times per year with new extensions. Pin the local `vendor/intel/` copy, update on releases.
- Cache: the `upstream-cache` GitHub release asset `intel-intrinsics.zip`. The `upstream-cache.yml` workflow updates it each day. The build reads it when no live source answers.
- Gaps: none in the ~7k published intrinsics.

### Intel Software Developer's Manual (SDM)

- URL: <https://cdrdv2.intel.com/v1/dl/getContent/671200> (combined volumes, order number 325462).
- Format: PDF. `src/simdref/pdfparse/intel.py` reads the description, operation, flags and exceptions of each instruction in volume 2.
- License: no licence grant for a changed copy. Used under the removal-request policy in the README. Notice text: "No license (express or implied, by estoppel or otherwise) to any intellectual property rights is granted by this document, with the sole exception that a) you may publish an unmodified copy and b) code included in this document is licensed subject to the Zero-Clause BSD open source license (0BSD)". It also says: "No rights are granted to create modifications or derivatives of this document."
- Refresh: several times per year. The URL has no version number.
- Gaps: Intel describes APX and AVX10.2 in separate documents, which the build does not read.

### uops.info

- URL: <https://uops.info/instructions.xml>.
- Format: XML, one `<instruction>` per entry, timings per CPU generation.
- License: no licence text found on <https://uops.info/>. Cite uops.info when you use the data. Used under the removal-request policy in the README.
- Refresh: multiple times per year.
- Gaps: some new AVX-512 refinements can lag.

### Clang x86 headers

- URL: <https://github.com/llvm/llvm-project>, `clang/lib/Headers`, at the commit `CLANG_COMMIT` in `src/simdref/ingest_sources.py`.
- Format: Doxygen comments in C headers. `src/simdref/clang_docs.py` reads them. Only the instructions and intrinsics with no Intel text take them.
- License: Apache-2.0 WITH LLVM-exception.

### Wikipedia (x86)

- URL: <https://en.wikipedia.org/wiki/List_of_x86_instructions> and its articles on discontinued, cryptographic and virtualization instructions.
- Format: wiki tables. `tools/extract_wikipedia_x86.py` writes `src/simdref/wikipedia_x86.json`. Only the instructions with no vendor text and no Clang text take them, such as XOP, FMA4, TBM and 3DNow!. Each page names the article and its revision.
- License: CC-BY-SA-4.0.
- Limits: this is not vendor text. `INVLPGB` stays empty, because the article and the Linux kernel do not agree.

## Arm

### Arm ACLE intrinsics

- URL: <https://developer.arm.com/architectures/instruction-sets/intrinsics/data/intrinsics.json> plus the ACLE spec at <https://arm-software.github.io/acle/>.
- Format: JSON, the canonical compiler-consumed version.
- License: Arm Developer site terms for the JSON. The ACLE specification text is under CC-BY-SA-4.0 with a patent licence. Its data files in `tools/intrinsic_db` are under Apache-2.0.
- Refresh: follows ACLE releases.
- Outage: since 2026-12 the URL returns 404. The build then reads the JSON files in `vendor/arm/`, else the `upstream-cache` release asset `arm-intrinsics.zip`. A maintainer uploads that asset by hand from a good copy. No workflow refreshes it. The build log names the source.
- Gaps: the build skips the 2,471 Helium (MVE) entries and the 68 entries with no SIMD set, such as MTE and MOPS. All Neon, SVE and SME entries are in the catalog.

### Arm AARCHMRS (A64 instructions)

- URL: AARCHMRS tarball on the Arm developer site.
- Format: tar.gz of JSON machine-readable spec files.
- License: BSD 3-Clause, in `docs/notice.html` of the tarball. Arm also publishes a version of these files under a proprietary licence. The build does not use that version.
- Refresh: follows the Arm architecture revision (yearly).
- Gaps: none for A64. The build does not read the A32 and T32 instruction sets.

### Sail model of the Arm architecture

- URL: <https://github.com/rems-project/sail-arm>, `arm-v9.4-a`, at the commit that `src/simdref/ingest_sources.py` pins.
- Format: Sail source. `src/simdref/arm_docs.py` takes the operation of each A64 instruction from it.
- License: BSD 3-Clause Clear.
- Gaps: the model is at v9.4-A, so 804 of the 4,657 A64 rows have no operation.

### Arm A64 ISA XML briefs (Exploration Tools)

- URL: <https://developer.arm.com/-/cdn-downloads/permalink/Exploration-Tools-A64-ISA/ISA_A64/ISA_A64_xml_A_profile-2026-06.tar.gz>.
- Format: tar.gz with one XML file per instruction. The `<desc><brief>` paragraph is the one-line summary of each row whose `operation_id` names the file. A row with no file takes the ACLE line of its mnemonic.
- License: Arm Proprietary Notice in `notice.xml` (LES-PRE-20349). Same terms as the Arm Neoverse guides entry below: "No part of this document may be reproduced in any form by any means without the express prior written permission of Arm Limited (“Arm”). No license, express or implied, by estoppel or otherwise to any intellectual property rights is granted by this document unless specifically stated."
- Refresh: follows the Exploration Tools releases. The build pins size and sha256 in `src/simdref/ingest_sources.py`.
- Gaps: 19 placeholder rows keep generated text. The release does not name those 17 mnemonics. The briefs of the seven SM3 files repeat the instruction name, so these rows take the ACLE line.

## RISC-V

### RVV intrinsics

- URL: <https://github.com/riscv-non-isa/riscv-rvv-intrinsic-doc>, `auto-generated/intrinsics.json` and fallbacks.
- Format: JSON, 77,285 entries.
- License: CC BY 4.0 (`doc/preface.adoc`).
- Refresh: follows RVV spec revisions.
- Gaps: none against the vendored snapshot.

### RISC-V unified DB (instructions)

- URL: <https://github.com/riscv-software-src/riscv-unified-db>, `generated/instructions.json` and fallbacks.
- Format: JSON, 3,713 instruction records, plus HTML pages from <https://docs.riscv.org/>.
- License: BSD-3-Clause-Clear for the instruction files.
- Refresh: continuous.
- Gaps: none against the vendored snapshot.
- Corrections: `tools/vendor_riscv_sources.py` replaces the vector text that contradicts the RISC-V ISA manual.
- Pseudoinstructions: an intrinsic such as `__riscv_vneg_v_i32m1` links to the one instruction that the assembler emits.

## PTX

### NVIDIA PTX ISA reference

- URL: <https://docs.nvidia.com/cuda/parallel-thread-execution/> (HTML page, PTX ISA 9.5), <https://docs.nvidia.com/cuda/pdf/ptx_isa_9.5.pdf> (PDF).
- Format: one Sphinx HTML page. `tools/vendor_ptx_sources.py` downloads the page to `vendor/ptx/` and derives a JSON bundle from it. simdref reads the bundle, and then the HTML cache, and then the live page.
- License: no license grant. NVIDIA grants no license under its IP rights. Notice text (PDF chapter 14 Notices, and the page footer): "Reproduction of information in this document is permissible only if approved in advance by NVIDIA in writing, reproduced without alteration...".
- Refresh: follows PTX ISA releases. The fetch recipe lives in `src/simdref/ingest_sources.py`.
- Stored data: the repo holds the fetch recipe and no document text. The released catalog holds the text of each instruction section: syntax, description, semantics, notes and examples. The `.gitignore` rule `vendor/*` keeps the `vendor/ptx/` download cache out of the repo.
- Used under the removal-request policy in the README.
- Perf data: none. llvm-mca holds no scheduling model for the PTX target, and the document publishes no latency or throughput numbers.

## CUDA

### Clang CUDA headers

- URL: <https://github.com/llvm/llvm-project>, tag `llvmorg-23.1.4`, `clang/lib/Headers/__clang_cuda_*.h` and the NVPTX `.td` files.
- Format: C++ headers and TableGen files. `tools/vendor_cuda_sources.py` takes the function names, the signatures and the links to PTX instructions from them.
- License: Apache-2.0 WITH LLVM-exception.
- Refresh: the tool pins the LLVM tag.

### NVIDIA CUDA documentation

- URL: <https://docs.nvidia.com/cuda/cuda-math-api/>, <https://docs.nvidia.com/cuda/cuda-programming-guide/>, <https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html>, <https://docs.nvidia.com/cuda/libdevice-users-guide/>.
- Format: HTML pages. `src/simdref/cuda_docs.py` reads them for the function descriptions and the error bounds.
- License: no licence grant. Used under the removal-request policy in the README. Notice text (<https://docs.nvidia.com/cuda/cuda-programming-guide/notices.html>): "Reproduction of information in this document is permissible only if approved in advance by NVIDIA in writing, reproduced without alteration...".
- Refresh: follows CUDA releases.

## Microarchitectural perf data

Each perf row has a `source_kind` so users do not confuse modeled numbers with measurements.

### uops.info (x86, measured)

See above. All rows carry `source_kind="measured"`.

### Intel Intrinsics Guide perf tables (x86, modeled)

- URL: <https://cdrdv2.intel.com/v1/dl/getContent/764289?fileName=Intel-Intrinsics-Guide-Offline-3.6.9.zip> (the offline bundle is the only form that ships `perf2.js`).
- Format: `perf2.js` object literal plus `notes.json` in the bundle; derived per-core JSON under `vendor/intel_guide/`.
- Refresh: `python -m simdref.perf_sources.intel_guide refresh RAWDIR` with RAWDIR holding `perf2.js` and `notes.json`.
- License: no licence grant found in the zip or on the Intel site. Used under the removal-request policy in the README.

### Intel Optimization Reference Manual volume 2 (x86, measured)

- URL: <https://cdrdv2-public.intel.com/930022/356477-051-optimization-reference-manual-vol2.pdf>.
- Format: PDF latency and throughput tables (chapter 7 and table 6-19) parsed with `pdftotext -layout`; derived rows in `vendor/intel_optref/rows.json`.
- Refresh: `python -m simdref.perf_sources.intel_optref refresh RAWDIR` with RAWDIR holding the PDF.
- License: no licence grant found; used under the removal-request policy in the README. Notice text (Volume 1 Notices and Disclaimers, Volume 2 repeats it): "No license (express or implied, by estoppel or otherwise) to any intellectual property rights is granted by this document, with the sole exception that a) you may publish an unmodified copy and b) code included in this document is licensed subject to the Zero-Clause BSD open source license (0BSD), https://opensource.org/licenses/0BSD. You may create software implementations based on this document and in compliance with the foregoing that are intended to execute on the Intel product(s) referenced in this document. No rights are granted to create modifications or derivatives of this document."

### InstLatX64 dumps (x86, measured)

- URL: <https://github.com/InstLatx64/InstLatX64>; the per-dump file URL is recorded on each row.
- Format: fixed-column text dumps from AIDA64; derived per-core JSON under `vendor/instlatx64/`.
- Refresh: `python -m simdref.perf_sources.instlatx64 refresh RAWDIR` with RAWDIR holding the dump text files.
- License: no licence grant found; used under the removal-request policy in the README. The dumps carry a FinalWire copyright line and no licence text.

### AMD Software Optimization Guide latency workbooks (x86, modeled)

- URL: Zen 5 doc 58455 and Zen 4 doc 57647 on <https://docs.amd.com/v/u/en-US/58455_1.00> and <https://docs.amd.com/v/u/en-US/57647_1.00>. The Zen 1 to Zen 3 workbooks come from a GitHub mirror of AMD files, <https://github.com/bitRAKE/amd_zen_sogs>.
- Format: xlsx latency workbooks; derived per-core JSON under `vendor/amd_swopt/`.
- The latency leaves out the load, so a memory form takes only the CPI from this source.
- Refresh: `python -m simdref.perf_sources.amd_swopt refresh RAWDIR` with RAWDIR holding the xlsx files.
- License: no licence grant found; used under the removal-request policy in the README. Notice text: "Information in the spreadsheet is based on estimates and is subject to change."

### Arm Neoverse Software Optimization Guides (AArch64, modeled)

- URL: one guide PDF per CPU on `documentation-service.arm.com`; the per-CPU URL and issue number live in `src/simdref/perf_sources/arm_swopt.py`.
- Format: PDF instruction tables parsed from `pdftotext -layout` text; derived per-CPU JSON under `vendor/arm_swopt/`.
- Refresh: `python -m simdref.perf_sources.arm_swopt refresh RAWDIR` with RAWDIR holding the PDFs under the file names in the module's `CPUS` table.
- License: no licence grant found; used under the removal-request policy in the README. Notice text (Non-Confidential Proprietary Notice): "This document is protected by copyright and other related rights and the practice or implementation of the information contained in this document may be protected by one or more patents or pending patent applications. No part of this document may be reproduced in any form by any means without the express prior written permission of Arm. No license, express or implied, by estoppel or otherwise to any intellectual property rights is granted by this document unless specifically stated."

### LLVM scheduling models: llvm-mc, llvm-mca (AArch64, RISC-V, modeled)

- Binaries: `llvm-mc`, `llvm-mca`, LLVM 21+. Older versions reject `--instruction-tables=full`.
- Driver: `src/simdref/perf_sources/llvm_scheduling.py`, three steps per canonical core:
  1. Each catalog form gives encodings of itself: each vector length and element size, equal and distinct registers, and random operand bits.
  1. `llvm-mc --disassemble` turns the encodings into assembly for the core.
  1. `llvm-mca --instruction-tables=full --json` gives `Latency`, `RThroughput` per line. Join key: the catalog form.
- Ranges: when the encodings of an AArch64 form have different timings, the form shows `min-max`. `fdiv v0.2d` and `fdiv v0.2s` are one form, so Neoverse V2 shows `lat=10.0-15.0c`. JSON `latency` and `cpi` hold the slowest value. The row has no uops or ports that differ between encodings.
- Limits: RVV rows hold for LMUL 1 at SEW 64. A line can spell an alias by its base name, and it then shows the base row. `madd x0, x1, x2, xzr` shows the `madd` row, and `mul` is faster.
- Arm guide rows: a guide group attaches only to forms with its registers (scalar, FP, ASIMD or SVE). The guide timing wins when all groups that fit the form give one timing. The guides list one mnemonic in several groups, and a group does not name its forms.
- Disagreement: the form keeps the `llvm-mca` value when the guide leaves a doubt, and the label says `modeled (llvm-mca)`. The doubts are several timings, a range, a group for one variant of the instruction, and a group name that the PDF text joined with another row. On Neoverse V2, `fcvtnt z0.s, p0/m, z1.d` shows 3 cycles from LLVM, because the guide lists 4 only for F32 to F16. Where several timings fit and one equals the `llvm-mca` value, the form has that value and the guide label.
- Coverage: 17 AArch64 cores (Cortex-A72/76/78, Cortex-X1/X2, Neoverse-N1/N2/N3/E1/V1/V2/V3/V3AE, Apple M1/M2, A64FX, ThunderX2), 6 RISC-V cores (SiFive U74/X280/P400/P600, XiangShan Nanhu, SpacemiT X60).
- Shared models: LLVM 23 times some cores with the model of a related core. Cortex-A72 uses Cortex-A57, Cortex-A76 uses Neoverse N1, Cortex-A78 uses Neoverse N2, Cortex-X1 uses Neoverse V1, Cortex-X2 uses Neoverse V2, Neoverse E1 uses Cortex-A53, Apple M1 and M2 use Cyclone.
- No T-Head core: LLVM 23 has no scheduling model for C908, C910 or C920.
- SpacemiT X60: the RVV rows need LLVM 22 or later. LLVM 21 has only the scalar model.
- License: Apache-2.0 with LLVM exception.
- `simdref build` uses the `simdref[ingest]` extra. It aborts with an install hint when an LLVM binary is missing. `simdref update` fetches the pre-built release catalog, needs no LLVM.

### RISC-V measured per-instruction perf (not available)

No public upstream publishes per-mnemonic measured RVV latency or throughput. `camel-cdr/rvv-bench-results`, the only candidate examined, publishes kernel-level benchmarks (memcpy, chacha20, mandelbrot) with cycle counts per kernel variant, not per-mnemonic tables. RISC-V per-core rows come only from llvm-mca.

## How refresh works

1. Edit `src/simdref/ingest_sources.py` candidate-URL lists when upstreams move.
1. `python -m simdref update` downloads the pre-built release catalog.
1. `python -m simdref build` rebuilds from live sources. It uses the `simdref[ingest]` extra, and `llvm-mc`, `llvm-mca` on PATH.
1. `python tools/audit_coverage.py fetch` re-runs extraction, compares against the fresh catalog, rewrites `docs/coverage/summary.json`.
1. Commit the updated summary. `tests/test_coverage_parity.py` obeys the floors in `docs/coverage/thresholds.toml` on each CI run.
