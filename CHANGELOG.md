# Changelog

All notable changes to `simdref` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- The `simdref[ingest]` extra no longer needs `pdfplumber`, and seven more packages go with it. One of them is `pillow`, which has a crash without a fixed release (GHSA-rr9w-vmjp-9cg9). PyMuPDF alone reads the Intel manual and gives the same text for all instructions. `isa build` needs CPython now, also for the manual. `isa update` still works on PyPy.

## [0.0.28], 2027-01-01

### Added

- `isa llm asm` names the instructions of the longest path through one iteration (`path` in the JSON output), with the cycles of each.

### Fixed

- `isa llm asm` takes port 1 from the vector instructions among the 128 instructions after one with a 512-bit register, as Intel cores do. Before, the limit of a loop with 256-bit and 512-bit instructions was up to two times too low: five `vpaddd` with `ymm` and one with `zmm` need 3 cycles on a Xeon w5-3435X, and the limit was 2. Such instructions now have `p05` in place of `p015`.

## [0.0.27], 2027-01-01

### Added

- `isa llm op NAME...` gives what an instruction or an intrinsic does, as the pseudocode of its vendor. Arm instructions get the one of their intrinsics. Before, `isa llm query` gave the operation for intrinsics only.

## [0.0.26], 2026-12-31

### Added

- `isa llm asm` gives the least cycles from the first input to the last result of one iteration (`path_least_cycles` in the JSON output).

### Fixed

- `--arch ICX` gives a number and ports for the instructions that uops.info measured on Ice Lake client (`ICL`). Before, only the few forms of the Intel guide had numbers. The 512-bit forms that use the second multiplier of the server core have ports 0 and 5: `VFMADD231PD (ZMM, ZMM, ZMM)` gives `1*p05`, and `ICL` gives `1*p0`. The ports agree with the port counters of a Xeon Platinum 8362 for 41 of 41 instructions. The numbers have the label `modeled`. The change comes with the next catalog: run `isa update`.

## [0.0.25], 2026-12-31

### Added

- `isa llm asm` reads x86 code from `objdump -d` or `gcc -S` and gives the least cycles of each innermost loop: from the longest dependency chain, and from the busiest ports, the divider or the issue width. On 400 generated loops on Sapphire Rapids, the median difference from the measured cycles was 8.6 %, and 13.7 % for `llvm-mca` 23. Of these loops, 3 ran more than 5 % faster than the limit, by less than 1 cycle.

### Fixed

- `--arch` takes a core name with `-`, `_` or a space at each place: `meteor-lake` gives `MTL-P`.
- `isa annotate` gives `test $1,%bl` and `cmp $1,%bl` the row of a byte register. Before, they had the row of `AL`.
- `isa` and `isa llm query` find an x86 instruction by its AT&T name: `movzbl` gives `MOVZX` and `addq` gives `ADD`. Before, `isa movzbl` gave no result.

## [0.0.24], 2026-12-31

### Fixed

- `annotate` names the registers of an x86 line that wait less than the latency of the row: `vpsllq %xmm1, %ymm2, %ymm3` gives `lat=4.0c (ymm2 1.0c)` on `--arch ADL-P`. Before, the row showed only the largest latency. The JSON record has these values in `latency_operands`.
- The `annotate` row without `--arch` shows `(reg 3.12c)` or the register names on a memory form, and `(store forward)`, as the `--arch` row does. The JSON record has `latency_register` and `latency_store_forward`.
- `annotate` reads a line with a block comment, such as `xorl %eax, %eax /* clear */`, as the same line without it. Before, the row showed the latency of two different registers.
- `annotate` gives each x86 conditional jump a range, such as `cpi=0.50-4.92 [SKL, measured, not taken to taken]`. Before, `je` showed 0.50 and `jne` 4.92 on `skylake`, because uops.info took only the second jump. The ranges come with the next catalog: run `isa update`.
- Other branches, calls and returns say what their cost depends on: `[depends on the target]`, or `if predicted` next to a model or vendor number. `loop` and `jrcxz` keep their measured number. Traps such as `int3`, `syscall`, `svc` and `ecall` show `depends on the handler`.
- The `annotate` row without `--arch` shows latency and CPI ranges. The JSON record has them in `latency_min`, `latency_max`, `cpi_min` and `cpi_max`, and the branch label in `branch_cost`.
- `isa llm` and `--json` give the low end of a CPI range in `cpi_min` and `tput_cpi_min`, and the branch label in `branch_cost`. `isa llm query ret --arch skylake` gives this label. Before, that list was empty.
- `annotate` names the instructions of the RISC-V macros `call`, `tail`, `jump`, `la`, `la.tls.gd`, `la.tls.ie`, `lla` and of a wide `li`, such as `Macro: auipc, addi.` Before, it showed `??`, on 11 % of the lines of gcc output.
- `annotate` reads the Arm `movi v0.16b, 0xfffffffffffffffb` of gcc as `0xfb`. It also has a text for the x86 `ffreep`. Before, both showed `??`.
- 689 timings of the Neoverse cores show the value of the Arm guide where one guide group fits the form. Before, the LLVM model won: scalar `ssra` on `neoverse-n1` showed 2 cycles, and the guide has 4. Where the guide leaves a doubt, the LLVM value stays.
- 125 Neoverse timings had the label of a guide group for other registers, such as an `ASIMD` group on an SVE form. They have the same value and the label `llvm-mca` now.
- `isa llm query` finds an x86 conditional instruction by each of its names: `je`, `cmovae`, `setge`. The catalog has one name for each condition, such as `jz`, so the others gave no result.
- `isa llm query int3 --arch skylake` gives the row with `-` for the numbers. Before, a base instruction with no timing on the core gave an empty list, as if the core did not have it. A search by text also gives such rows, but only when no row has a time.
- The Arm `udf` shows `depends on the handler`, as `brk` and `svc` do.

## [0.0.23], 2026-12-30

### Fixed

- The summary of a PTX row quotes the sentence of the notes that names the instruction. Before, it could show the version or the GPU target of another form, such as `sm_90` for `add`.
- CUDA intrinsics such as `clock` have the GPU target of their own row.
- 435 SVE intrinsics have their C name, such as `svld1_gather_s32index_f32`. Before, the name had a stray `[`, and an exact query did not find it.
- The descriptions of 76 Arm intrinsics have no HTML tags.
- The `x60` core of RISC-V has the SpacemiT X60 timing of LLVM. Before, it had the timing of the SiFive X280. The Nanhu timing has the name `xiangshan-nanhu`. The `c908` and `c910` cores are gone, because LLVM has no model for them.
- Arm system instructions show no latency on `apple-m1` and `apple-m2` where LLVM has none. Before, they showed 4294967295 cycles.
- An Arm intrinsic links only to the forms that match its operands: `vld1q_f32` shows one `LD1` form, not 24. 468 intrinsics of SME, SVE 2 and FP8 show no timing now, because no core of the catalog has a timing for their form. Before, they showed the timing of another form.
- `vmull_high_s8` and 208 other Arm intrinsics, and 1636 RVV intrinsics such as `__riscv_vneg_v_i32m1`, link to their instruction.
- `__riscv_vcpop_m_b1` and 56 other unmasked RVV intrinsics link to the unmasked instruction. Before, they linked to a masked form such as `vcpop.m [masked]`.
- `vmla_f32` and 19 other Arm intrinsics do not show pseudocode as an instruction.
- The summaries and descriptions of RISC-V vector instructions agree with the ISA manual.
- PTX `vadd`, `vshl`, `vadd4` and the other video instructions, and `sust`, have their own rows. Before, a search did not find them. `mbarrier.init` links to its own section of the manual.
- The panel of a PTX instruction names the manual section, such as "Integer Arithmetic Instructions: add". Before, each one had the title "Introduction".
- The formulas of the CUDA functions are readable: `erf` shows `2/√π ∫₀^(x) e^(−t²) dt`, and `__fma_rd` shows `x × y + z`. Before, they showed TeX source such as `\frac2\sqrt π` and `\times`.
- The Intel intrinsics that take a rounding mode, an interval, a class mask or a string mode show the text of the Intel note. Before, 972 summaries ended with a mark such as `[getmant_note]`, and 196 of these intrinsics lacked a note.
- The operation text of 1655 Arm intrinsics has one line for each list item. Before, the items ran together, such as `op1[i]op2[i]` for `svadclb_u32`.
- The descriptions of 58 RISC-V instructions, such as `fence`, `fclass.s` and `cbo.inval`, show notes and tables as text. Before, they showed AsciiDoc marks such as `[NOTE]` and `latexmath:[$-\infty$]`.
- PTX and RISC-V descriptions show `<` and `>`, not HTML entities. PTX descriptions show an exponent as `2^126`, not `2126`. The SM3 instructions have a summary.
- `isa rdseed` and 13 other searches with a word as latency do not stop with an error.
- `annotate --arch` with an unknown core does not say that x86 timings are missing.
- The output of `annotate` for AArch64 assembles: each row stands in a `//` comment. Before, the assembler rejected the `#` rows after the operands.
- `annotate` gives each statement of `a; b` its row. It also finds the instruction after a label, a `/* */` comment, `{vex}` and `lock;`.
- `annotate` puts no row on the source lines of an `objdump -S` listing, nor on `;` comments of NASM and Apple files.
- A second run of `annotate --block` replaces the first rows. Before, the rows were added again.
- `annotate` reads files that are not UTF-8, and U+2028 or a form feed in a comment does not end the line.
- `annotate` picks the broadcast form for `BCST` operands of Intel-syntax GNU listings.
- `annotate` shows the loop throughput, as the timing table does. The best CPI in search results is a value of that table: before, 3260 of 24486 instruction forms showed a lower value, such as 0.17 for `ADC (AL, I8)`.
- The best latency in search results, hover and `isa llm` is a value of the timing table. Before, 6891 of 24213 instruction forms showed a lower value, such as 0 for `BSF (R64, R64)`.
- An x86 core shows a vendor timing only for the forms that the core runs, and only for the operands that the source names. Before, one row of a mnemonic reached all its forms: `ADD (R64, M64)` on `ZEN1` had the latency of the register form, and `ZEN3` had timings for AVX-512. 67,731 such timings are gone. 2168 forms, most of them APX, have no timing now.
- `SLM` shows the Silvermont column of the Intel optimization manual, and `GLM` and `GLP` show the Goldmont column. Before, the two columns were swapped.
- A memory form does not show the latency of the AMD guide, because the guide leaves out the load.
- `RDRAND` and 46 other forms do not show a CPI of 9223372036854775808, and no core shows a CPI of 0.
- `annotate` without `--arch` averages the latency that the timing table shows for each core. Before, it used one operand pair of each core, so `POPCNT (R64, R64)` showed 1.12 cycles, not 2.64.
- LSP: hover on `_rdrand32_step` and 13 other intrinsics with a word as latency does not stop with an error.
- `annotate` names the `B.CS` and `B.CC` rows for the GCC spellings `bcs` and `bcc`.
- The command line and the TUI show bracketed catalog text such as `[tu]` and `vs2[i]` as written.
- TUI: a query or a record that contains `[/x]` does not end the program.
- TUI: the Search tab keys do nothing on the Annotate tab, whose status line now counts Arm rows.
- TUI: results and details stay visible at 40x15. The help screen fits 80x24 and names each action. "Expand all" also applies to the next entry.
- The timing table is complete on an 80-column terminal, also in the TUI. Before, it cut core names, such as `neo…`, and the TUI showed no latency and no CPI for `vld1q_f32`. Where the columns do not fit, the table leaves out the ports, and a note says so.
- The list of results, the links in the panels and the paths of `isa doctor` wrap. Before, an 80-column terminal cut them. The list shows the summary from 100 columns.
- The panel "latency per operand pair" stands only at forms that have such a measurement. Before, each Arm and RISC-V form with a timing had one, with `(->)` as the pair.
- LSP: hover and hints show the rows that `annotate` shows, also in Intel-syntax `.s` files, in the output of `gcc -g -S` and for each statement of `a; b`.
- LSP: a form feed or U+2028 does not shift the hovered line, and hover near the end of a long file does not take seconds.
- LSP: completion inserts the mnemonic, not the catalog key, and offers only PTX in `.ptx` files and x86 in `.asm` files.
- LSP: a bad or out-of-order message gets a JSON-RPC error and does not end the server.
- The Arm instruction forms show the syntax of the Arm manual, such as `ADD (<Zdn>.<T>, <Zdn>.<T>, #<imm>{, <shift>})`. Before, 3644 of 4657 forms showed internal names, such as `ADD (Z0.4S, Z0.4S, <HASH>#0#0)`, and `CMPLE` showed the operand `P0.4S`, which does not exist. A search finds a form by the new text. The fields `query` and `key` of `isa llm` show it too.
- LSP: hover on an Arm intrinsic shows the operands in angle brackets. Before, Markdown hid them.
- The Arm and RISC-V filters keep the base instructions. Before, the `arm64` preset of the TUI showed no Arm instruction, and `--isa RISC-V` did not find `add`.
- `isa llm query` and `batch` apply `--isa`, `--preset` and `--source-kind` to the full catalog. Before, they filtered the first 8 results, so `isa llm query gather --isa RISC-V` found nothing. `--arch` applies before `--source-kind`.
- `isa llm` gives a usage error for an unknown `--isa` or `--source-kind`, and for an empty query.
- `isa llm query` with the key of a form gives that form. Before, `JP (Rel32)` gave `JP (Rel8)`.
- `_mm256_dpbusd_epi32` and 374 other intrinsics with more than one catalog row show the ISA of each row.
- TUI: a result that contains the query as a whole word ranks first.
- Shell completion works in `bash`, `zsh` and `fish`.
- `isa llm query --format markdown` names each instruction by its form and lists its intrinsics after the summary. Before, `VADDPS (XMM, K, XMM, XMM)` had the name `_mm_mask_add_ps`, and a Markdown viewer hid operands such as `<Xn|SP>`.
- `isa man` shows each section of the record, with its line breaks. Before, it left out sections such as the operation of an intrinsic, the opcode table, the exceptions of the protected mode and the syntax of a PTX row, and it joined the lines of the timing list. The page of an overloaded RVV intrinsic shows each prototype.
- `isa man FABS` shows the instruction, and `isa man fabs` the CUDA function. Before, both showed the function. The same applies to `FMAX`, `FMIN`, `UMAX` and `UMIN`.
- `apropos` shows the summary of each page of `isa install-manpages` that has one. Before, 3339 pages, such as `DIV` and `MUL`, had the text "(unknown subject)".
- `isa man` shows the lines that start with a period or an apostrophe. `isa install-manpages` gives the short name of a mnemonic to the form that `isa man` shows.
- `isa llm query fadd` gives each `fadd` of the catalog. It gave only the x87 `FADDP`, because the word alone assembles to that form. The same applies to `movsd`, `fmul`, `sb` and 16 other names.
- Ten names, such as `fmax` and `min`, are a CUDA intrinsic and an instruction. `isa fmax` prints both, and `--arch`, `--isa` and `--preset` reach the instruction.
- A damaged catalog gives one message that says to run `isa update`. A damaged `catalog.msgpack` does no harm when the database is good.
- `annotate` refuses to write on its input file. An output that cannot be written gives one message.
- A search shows an exact name first, in the command line and in the TUI. Before, longer names could push it out of the list: `FMAD` was behind the forms of `FMADD`, and `__vadd4` was behind `vadd4`.
- A search with 1000 repeated words takes 0.4 s, not 13 s.
- The messages of the first catalog download go to stderr, not into the JSON output.
- `install.sh` installs `isa` in addition to `simdref`.
- An x86 row shows the text of its own entry in the Intel manual. Before, `MOV` showed the entry of the debug registers, `CMP` the entry of `CMPccXADD`, and `MOVSD (XMM, XMM)` the entry of the string move. Rows without an entry, such as `VADDBF16` and the XOP `VPSHLD`, showed the text of a similar name and show none now.
- The Intel manual texts keep the pseudocode lines with a symbol such as `≠`, the lists, and the exception code before each reason. Before, these pseudocode lines were lost, and `CMPPD`, `FABS` and 17 other entries showed table cells as their description. The tables inside a description are still left out.
- The Intel manual texts show an exponent as `2^63`. Before, `FSIN` gave its operand range as `263`. A compound that the manual breaks at the end of a line keeps its hyphen, such as `double-word`.
- The Intel manual texts keep the lines that start with `64-bit mode`, the formulas of `VGETMANTPS`, and each sub-heading in its own paragraph. The far return shows the text of `RET`. The `XRSTOR` pseudocode shows its angle brackets.
- `annotate` shows the summary of `VPMADD52LUQ` and other x86 forms with a number in the text. Before, a number that is not the operand width hid the summary.
- `VLDDQU` has a summary, and the summary of `VPCMOV` does not say "Masked".

## [0.0.22], 2026-12-29

### Added

- `annotate` shows the register latency of a load form beside its largest latency, and names the store-forward time of a store. The JSON output has `latency_register`, `latency_store_forward`, `cpi_min` and `cpi_max`.
- `SIMDREF_DATA_DIR` moves the data directory. `SIMDREF_DB_IMMUTABLE=1` opens the catalog on a file system without working locks.

### Changed

- AArch64 and RISC-V rows have the timing of their own form. When the element sizes of one form differ, the row shows a range such as `lat=10.0-15.0c`. The new timing is in the next release catalog, after `isa update`.
- `annotate` is about 1.3 times as fast on x86 files of 1e5 lines.
- `isa build` needs LLVM 21 or later.
- The bundled assembler is LLVM 23.1.8, up from 23.1.4.

### Fixed

- `annotate` names the correct form of 512-bit register lines, unmasked compares, AArch64 aliases such as `lsl` and `mov`, and Intel lines in a file with a `$` in a symbol name.
- The latency of an x86 row is that of its register or memory result, not of the flags. `shl %cl, %rax` on Zen 4 shows 1 cycle, not 16, and `and`, `or` and `xor` on Alder Lake P-cores show 1 cycle, not 2.
- `annotate` uses the same-register timing for zero idioms such as `xor eax, eax`.
- `annotate` shows `??` for an AArch64 line that `llvm-mc` rejects, and prints a warning when `llvm-mc` is missing.
- x86 rows without a uops.info title have a summary that says what they do.
- `annotate` keeps the trailing comment of another tool, such as `objdump`, and adds the row after it.
- `annotate --arch sapphirerapids` prints a note that the timings are those of Emerald Rapids.
- LSP: a line with an x87 stack register, such as `fld %st(0)`, shows the x86 row.
- The `mma` forms with `kind::f8f6f4`, the tensor-copy forms and `tcgen05.wait` of PTX have rows. The rows are in the next release catalog, after `isa update`.
- A locked or unreadable catalog gives an error and does not start a rebuild.
- `isa` ends without a traceback when the reader closes the pipe, for example `isa VPERMD | head -3`.
- TUI: the footer keys work from the results list and the detail pane. The Annotate tab shows and copies operands such as `[rax]`.
- `simdref build` works while the Arm intrinsics site returns 404. It reads the Arm JSON files on disk, else the cached `arm-intrinsics.zip`, and logs the source. It stops when it extracts zero Arm intrinsics.

## [0.0.21], 2026-11-13

### Added

- GPU documentation rows carry their text as ordered `doc_sources` blocks: code with a language, lists, notes, tables, math and inline runs. The web detail pane, the TUI and the CLI render each block the same way.
- PTX code blocks have syntax coloring.
- Documentation for `atomicAdd`. It joins its CUDA programming guide entry. The rows appear in the next release catalog, after `isa update`.

### Changed

- The CUDA catalog has 627 rows, up from 585. The 42 new rows lose none of the old rows. Ingest normalizes the CUDA declarations. The rows appear in the next release catalog, after `isa update`.
- The web detail pane, the TUI and the CLI show the doc sections in the source order. The site export writes the sections as `[heading, text]` pairs.

### Known limits

- Some cells of the `__sinf` family accuracy tables show `\sin(x)` as TeX text.

## [0.0.20], 2026-11-12

### Added

- PTX instruction rows carry the full documentation of their PTX ISA section: each sub-section (Description, Semantics, Notes, PTX ISA Notes, Target ISA Notes, Examples) in page order, and the Syntax lines. The summary is the first sentence of the Description plus the ISA and sm facts. The content appears in the next release catalog, after `isa update`.
- CUDA intrinsic rows carry NVIDIA documentation: signature, description, parameters, return value and accuracy, with a Source link per name. The rows appear in the next release catalog, after `isa update`.
- PTX instruction links of the CUDA rows resolve through one spelling rule against the parsed PTX qualifier sets.
- `min_sm` and `min_ptx` floors per CUDA row, from the NVVM `.td` call graph, the header guards and the linked PTX rows.
- SM level filter for CUDA intrinsics and PTX instructions: `--sm sm_XX` on the CLI and an `SM:` chip in the TUI ISA bar. The web export carries `sm_levels` and each row's `min_sm`.
- The web intrinsic search shard carries an interned `sm` column: each row holds its SM floor or null, so the web filters rows by SM level.
- TUI parity with the web UI: the ISA label names the enabled families, and the active preset button shows an active style.
- An empty result list under the SM filter shows one line with the count of hidden rows.
- The Arm32 and Arm64 presets apply the `arm_arch` facet in the TUI, like the web app. The Arm32 list holds no A64 row, and one rule in `filters.py` decides the facet for the TUI and the CLI.
- The TUI kind bar adds a Category select, like the web app. It narrows category-carrying rows to one category, and rows without a category stay visible.
- The TUI kind bar adds perf kind toggles, like the web app. A toggle hides the perf panels of its source kind in the detail.
- Each TUI result row shows the web badges: arch, ISA and best LAT/CPI. The badges fit 100 columns, and the summary takes the rest of the line.
- The TUI intrinsic detail shows the web metadata rows: Supported, Section, Arg Prep, Result, and Instr Cat for the linked instruction.
- Every TUI detail lists its related entries like the web: linked instructions for an intrinsic, linked intrinsics for an instruction. Enter on an entry opens its detail.
- The TUI annotate toolbar adds the web Arch select: one microarch pins the perf values, and the default choice aggregates across archs.
- An empty query shows the web start page: the example queries and the catalog counts, not a blank list. Enter on an example runs it.

### Changed

- The Default preset and the default ISA families are x86 SIMD only (SSE, AVX, AVX-512). Use the Arm32, Arm64 or RISC-V preset for those rows.
- The CUDA preset selects the CUDA and PTX families, so PTX instruction rows show under it.
- CUDA and PTX are no longer family chips in the TUI. Reach them through the CUDA or All preset.
- `filter_spec.json` carries `chip_families`: the family names that render as chips. A family outside the list is reachable only through a preset.

### Fixed

- Source links of PTX rows and of x86 rows (uops.info, felixcloutier) are full URLs. A PTX row showed `https://www.#...` before. One shared url builder gives no url when the base is not a full URL. The fix appears in the next release catalog, after `isa update`.
- A preset applied at startup (`--preset`, last preset) syncs the ISA and kind chip highlights with the filter state. Before, the chips kept the bootstrap highlights and looked wrong next to the preset result list.

## [0.0.19], 2026-11-10

### Fixed

- LSP completion is offered only where an item fits: no items in comments, string literals or char literals; letters are no longer trigger characters; an empty prefix gives items only on manual invoke; asm, PTX and MSVC \_\_asm get items only at the mnemonic position (d975948).

## [0.0.18], 2026-11-10

### Added

- CUDA C++ device intrinsics from the four clang CUDA headers at llvmorg-23.1.4 (8a7baac).
- PTX links from parsed NVVM .td chains (8a7baac).
- Hover and completion in `.cu` and `.cuh` files (8a7baac).
- `isa <name>` lookup resolves CUDA names (8a7baac).
- The LSP hover shows the simdref web page link next to the source link in editor hovers (fd3b08c).

### Fixed

- Lines from unsupported architectures (PowerPC, MIPS, ARM32) answer unknown (#65 b06f494).
- objdump bare branch targets resolve (#65 e760586).
- Prefix words on plain asm lines are stripped (#65 4b7ec1e).
- SME ZA-tile lines resolve to their ZA rows (#65 b71f74e).
- Web links for Arm, RISC-V and PTX records open the record (#65 fd3b08c).
- CI builds the CUDA catalog and fails on an empty family (2aecd46).
- README PTX count corrected to catalog rows.

## [0.0.17], 2026-11-09

### Added

- The catalog includes PTX ISA rows, derived at build time from the NVIDIA PTX ISA reference. They appear with this release and then after `isa update`.
- `isa ld.global`-style dotted lookup resolves a PTX line to its documented op chain.
- The LSP gives hover, inlay hints, and completion for `.ptx` files and for PTX in CUDA inline asm.

### Changed

- `annotate.py` replaces its pattern regexes with character scans and table lookups.

### Fixed

- LSP C and C++ completion offers intrinsics in plain code and mnemonics inside inline `asm` strings and `__asm` blocks or lines; the operand and clobber lists get no suggestions.
- Asm identity derives the riscv feature set and aarch64 `+all` from llvm-mc, and resolves `endbr64`/`endbr32` by bytes (simdref-llvm-mc 23.1.4.post1).
- Catalog downloads retry 5xx, 429 and connection errors up to 4 attempts with 2/4/8 s backoff, honouring Retry-After when present.

## [0.0.16], 2026-11-06

### Added

- Five perf sources feed the catalog: Intel Intrinsics Guide perf tables, Intel Optimization Reference Manual volume 2, InstLatX64 dumps, AMD Software Optimization Guide latency workbooks and Arm Neoverse Software Optimization Guides. The merge keeps one value per core by source priority.
- New core ids: Silvermont (SLM), Ice Lake server (ICX), Neoverse E1 and Neoverse V3AE. The Intel guide "Icelake Xeon" rows now go to ICX.
- AMD rows carry CPI = 1 / ops-per-cycle next to the raw `amd_ops_per_cycle` value. Intel guide round and SAE note text lands on the intrinsics that cite it.
- The web export writes `cores.json` with llvm -mcpu names and aliases per simdref CPU key.
- SMSTART, SMSTOP, GCSPOPM, GCSSS1 and GCSSS2 have their own catalog rows with the target timing. The rows come with this release's data and then after `isa update`.

### Changed

- Python 3.11 or newer is necessary.
- `pdfplumber` and `PyMuPDF` moved to the `simdref[ingest]` extra. `simdref build` needs `pip install 'simdref[ingest]'`.
- All dependencies moved to their latest release.
- The first-run catalog download prints a progress line on stderr every 5 seconds when stderr is not a terminal.
- The validate-release job reads the pinned `data-latest` data tag.
- The TUI uses the search query classifier, so `mm` and `zv` queries order like the CLI.
- Non-registers such as `xmm99` show `?` instead of a register class.
- RISC-V rows carry `operation()` text, full descriptions and YAML extension names.
- The TUI splitter steps from the stored ratio.
- `simdref update` shows one progress bar.
- The Arm brief and RISC-V text changes reach users with this release's data and then after `isa update`.

### Fixed

- `isa annotate` recognizes objdump lines that carry no byte column when the mnemonic is only hex letters, for example `fadd` and `addb`.
- `isa annotate` reads an objdump address of only hex letters, for example `b:` and `c:`, as an address, not as a label.
- `isa annotate` reads Thumb-2 halfword pairs and long objdump byte columns.
- Latency shows the operand-path value and the stored range.
- Arm briefs join rows by `operation_id`, so each summary matches its instruction.
- `simdref build` writes the version stamp without a TTY.
- x86 IN/OUT DX-port forms resolve by register width.
- Intrinsic man pages show `PERFORMANCE` once.
- `pip install 'simdref[ingest]'` resolves on PyPy. PyMuPDF installs on CPython only, and pdfplumber covers PDF ingest on PyPy.
- `simdref build` makes the RISC-V intrinsics bundle from the upstream repos when the upstream `intrinsics.json` is missing.
- A missing latency or CPI comes from the best source that has it. SME ZA rows keep no borrowed timing. `simdref annotate --arch` shows a warning when the catalog holds no timing data for the pinned arch. The values come with this release's data and then after `isa update`.
- A RISC-V row with no synopsis shows an empty summary, not the `No synopsis available.` text. `TDPFP16PS` rows show the description of the `_tile_dpfp16ps` intrinsic.
- Byte identity resolves `stadd`, `pmull2`, GCS, `endbr64`, `endbr32` and the Zvbb, Zvkned and Zfh lines to their rows. A line that no assembler accepts shows no row, not an x86 row.
- RISC-V compressed rows such as `c.mv` and `c.li` show latency and CPI from `llvm-mca`. The values come with this release's data and then after `isa update`.

## [0.0.15], 2026-10-31

### Fixed

- `isa annotate` and the perf tables show the latency of rows whose source
  gives a min/max range, for example `VDIVSD` on MTL-P and ADL-P. These
  rows showed `lat=-` before.
- Byte identity can identify an instruction whose form has no catalog row,
  for example register-register `vmovapd`. `isa annotate`, LSP hover and
  inlay hints, and `simdref llm query` then report no measured row by name.
  They no longer join the line to a neighbour form. The operand matcher
  still answers where byte identity could not run.

## [0.0.14], 2026-10-31

### Added

- LSP hover and inlay hints resolve each assembly line to one catalog row by
  its encoded bytes: llvm-mc encodes the line, and XED decodes x86 bytes.
  Both tools come from the pinned `simdref-llvm-mc` dependency where its
  wheels ship. `SIMDREF_LLVM_MC` and `SIMDREF_XED` override the bundled
  tools. Platforms without wheels keep the operand matcher.
- Catalog schema 14 stores the encoding keys this lookup reads. These
  appear in the next release and then after `isa update`.

### Fixed

- `simdref export` writes gzip files with mtime 0. Two exports of the same
  catalog now give identical bytes.
- The catalog loaders skip record fields they do not know, such as
  `enc_id`. Before, a newer catalog raised a `TypeError` on load.
- LSP hover shows the instruction page as editors render Markdown. `Operation`
  and `Intrinsic Equivalents` are code blocks, and description lines keep their
  line breaks. The perf table shows `*` in port strings as text, not as
  emphasis. The `isa` row shows once, also in the terminal view. The footer
  keeps only the full-page link, because the rows above already give the
  source URLs.
- CI builds the catalog from a pinned `riscv-unified-db` commit. Upstream
  added `Zvdot4a8i` with no Operation text, and the RISC-V operation coverage
  gate fell from 0.606 to 0.598. The coverage audit still follows upstream
  HEAD.
- RISC-V vector instructions from extensions with no docs.riscv.org page
  (`Zvabd`, `Zvdot4a8i`, `Zvzip`, `Zvfofp4min`, `Zvfofp8min`, `Zvfbdota32f`)
  link to their `riscv-unified-db` YAML file. Before, they linked to the V
  spec page, which does not describe them.
- Hover and inlay hints now resolve AT&T zero extend and sign extend names such as `movzbl` and `movslq` to Intel MOVZX and MOVSX rows. `movzbl (%rax), %edx` picks the 8 to 32 bit zero extend form.
- AArch64 shift and extend suffixes now count as part of the last register operand. `add x0, x1, x2, lsl #2` picks the shifted register form instead of an SVE four operand row.
- AArch64 index mode and immediate forms now match correctly. `ldr s1, [x11], #4` picks the post index row and `mov w0, #0x10` hovers the MOVZ alias.
- Intel memory operands now read size keywords. `mov byte ptr [rax], 1` picks the 8 bit form.
- Shared register names no longer match the wrong architecture. A line such as `add s0, s1, s2` shows nothing when no architecture has an accepting form.
- AArch64 `#` immediates now survive the comment strip. `ldr s1, [x11], #4` keeps the `#4` and picks the post index form.
- The catalog now fills x86 MOVSD_XMM (XMM, XMM) and ADD (R16, R16) gaps and includes RISC-V scalar instructions. It also maps AArch64 FPFAR rules to scalar FP registers. These appear in the next release and then after `isa update`.

### Known limits

- Three SVE predicate lines pick a wrong row: `ptest p0, p1.b` picks x86 PTEST, `ptrue p0.b` picks predicate-counter PTRUE, and `rev p0.b, p0.b` picks GPR REV.

## [0.0.13], 2026-10-27

### Fixed

- A failed catalog auto-update (for example when offline) no longer stamps the
  new version. The next command retries the download instead of keeping the
  old catalog until the next release.
- Hover and inlay hints now resolve AT&T size-suffixed mnemonics such as
  `xorl`, `addq` and `cmpq` to the base instruction. They use the suffix and
  the line operands to pick the form, so `add $8, %rax` no longer shows the
  8-bit form.
- LSP hover and inlay hints decide the architecture of each line once and rank
  the operand forms with one key. The architectures are x86 AT&T, x86 Intel,
  AArch64, ARM32 and RISC-V. This fixes the 16-bit `sp`, `bp`, `si` and `di`
  forms (#40), the operand order of loads and stores (#41), the `I8` shift
  form instead of the fixed `1` form (#42) and x86 entries on RISC-V word
  instructions (#43). It also fixes the forms for `movsd`, `cmpsd`, `lea`,
  `vpermilps`, `pinsrw`, `vinsertf128`, `vpmovzxbw` and `vpsllq`, and for
  AArch64 vector and `fp` lines.
- Generated x86 summaries name the real integer width (16, 32 or 64 bits).
  Before, they always said 32-bit. The change shows after the next catalog
  update (`isa update`).

## [0.0.12], 2026-10-07

### Fixed

- Add tests for UTF-16 inlay hint columns.

## [0.0.11], 2026-10-07

### Fixed

- The LSP hover takes the mnemonic from the parsed assembler segment and
  converts the UTF-16 column to a code-point index. A second instruction in
  one `asm("...\n\t...")` literal and a mnemonic after an astral character now
  get their page.

## [0.0.10], 2026-10-07

### Fixed

- The LSP hover now parses the same assembler segment as the inlay hint. In
  C/C++ documents the hover reads the asm string literal under the cursor, and
  in .asm and .nasm documents the hover knows `;` starts a comment.

## [0.0.9], 2026-10-07

### Changed

- The LSP hover on an instruction now shows the full `isa` page for the
  operand-matched form: metadata, every description section, the intrinsic
  mapping and the per-microarchitecture performance table, plus the web deep
  link and the uops.info and felixcloutier.com reference URLs. The hover picks
  the same form the inlay hint names, so `vaddps ymm0, ymm1, ymm2` shows the
  YMM form instead of the first masked row.

## [0.0.6], 2026-09-29

Validation release for the 3-repo split (core/web/skill), cut on a temporary
test fork. Not for general use.

### Added

- **`simdref llm query` / `llm batch`** gained `--arch <core>`. It pins `lat`
  and `cpi` to one microarchitecture and drops the instruction forms that
  core cannot execute. Without it both scalars are the best value across
  every part in the catalog (issue #24).
- Every `llm` instruction and intrinsic record now carries `timing`, a map
  from canonical core id to `lat`, `cpi`, the upstream `ports` string and
  `uops`. Latency and throughput are properties of the part, not of the ISA,
  so a single scalar could not represent them (issue #24).
- `llm` payloads now carry `generated_at` and `source_versions`, so a
  consumer can tell which catalog build produced a number (issue #24).

### Fixed

- **`simdref show <mn> --arch <core>`** no longer stamps `[measured]` on rows
  that hold no measurement for that core; an empty row is tagged
  `[missing:<core>]`, matching `annotate`. Variants the core cannot execute
  are omitted with a count line instead of being listed with a blank perf
  row (issue #23).
- **`install.sh`** no longer passes `--no-build-isolation` to `uv pip install`. A fresh `uv venv` carries no setuptools, so the wheel build
  failed with `ModuleNotFoundError: No module named 'setuptools'` (issue
  #25).
- **`build_sqlite`** now checkpoints the WAL before the atomic publish rename.
  The rename moves only the main file, so on CPython 3.11 (which does not
  checkpoint on close while a cursor is alive) `catalog.db` was published as a
  bare 4096-byte header with all 16 tables orphaned in `catalog.db.tmp-wal`.
  Found by widening the CI matrix; 3.10, 3.12, 3.13 and 3.14 were unaffected.

### Changed

- **python support** now spans the whole non-EOL CPython range:
  `requires-python = ">=3.10"` (3.10 goes EOL 2026-10-31). CI runs the full
  test suite on every one of 3.10 through 3.14 instead of 3.12 alone.
  `datetime.UTC` is replaced by `timezone.utc`, and `tomllib` is imported with
  a `tomli` fallback in the five dev-only call sites that read a TOML file.
- **dependencies** upgraded to their latest releases and given explicit
  bounds: `click>=8.5`, `httpx>=0.28`, `msgpack>=1.2.1`, `pdfplumber>=0.11.10`,
  `PyMuPDF>=1.28`, `PyYAML>=6.0.3`, `rapidfuzz>=3.14`, `rich>=15`,
  `textual>=8.2`, `typer>=0.27`, each capped at the next major (next minor for
  0.x). The lower bound is the version CI resolves and tests; the `msgpack`
  floor sits above GHSA-6v7p-g79w-8964. This clears the 19 Dependabot
  advisories that were open against the lockfile.
- **ci:** Dependabot now opens one grouped weekly PR per ecosystem
  (`github-actions` and `uv`), and every workflow action is on its current
  major, so no job runs on the deprecated Node 20 runtime.

## [0.0.5], 2026-07-31

### Fixed

- **`simdref annotate`** now parses `objdump -d`-style lines (`addr: bytes mnemonic operands`) in its default pass-through mode instead of echoing
  them verbatim with exit 0; a warning is emitted on stderr when no
  instruction lines are recognized (issue #21).
- **`simdref profile run`** (issue #22):
  - Hot samples are no longer silently misattributed to `main` on C++
    binaries: `perf script` now runs with `--no-demangle` (demangled names
    contain spaces and could not match the sample regex) and duplicate
    local symbols from thin-LTO are disambiguated using `nm -S` sizes.
  - The pipeline annotates only the top-N hot loops (a `hot.disasm.s`
    excerpt) instead of the whole-binary disassembly, so it no longer
    appears to hang for tens of minutes on large binaries and no longer
    produces 100MB+ artifacts; stale `perf.data.old` backups are removed
    before recording.

### Changed

- **data footprint:** install/update now materializes only
  `catalog.db`; the ~120k-file manpage tree, the static web export, and
  the legacy `catalog.json` are no longer written by default (render on
  demand via `simdref man` / `simdref web`). Manpages are opt-in via
  `simdref install-manpages`, which targets the XDG data-root man dir
  (`~/.local/share/man`) so plain `man vpaddd` works out of the box on
  man-db systems.
- **storage:** SQLite payloads are msgpack+zlib compressed
  (schema v13; `catalog.db` ~487MB → ~233MB); `catalog.msgpack` is deleted
  after a successful install/update and transparently rebuilt from the
  database when needed.
- **ci:** `build-catalog` installs LLVM 22 (`llvm.sh 23` broke: trunk moved,
  apt finds no `clang-23`); the weekly RISC-V source-validation gate is
  deterministic again — upstream unified-db now ships `operation()` bodies
  empty for 847/1326 instructions (post-sail() removal) and the unversioned
  docs.riscv.org URLs serve 4xx-byte redirect stubs, so the fallback
  semantics source `vendor/riscv/docs_pages.json` is now committed
  (un-ignored) and guarded by a redirect-stub regression test.
- **perf:** the profile pipeline's speedup is algorithmic — annotate now runs
  on a hot-loops excerpt instead of the whole disassembly and caches mnemonic
  lookups; the string-method fast paths in the parsers add a further ~1.3×
  on a 935k-line objdump disassembly.

## [0.0.4], 2026-06-05

- **deps:** declare `click` as a direct dependency so a clean install can run
  the CLI without relying on it being pulled in transitively.
- **packaging:** derive `__version__` from installed package metadata, ending
  the drift between the module version and `pyproject.toml`.
- **release:** every release now publishes a versioned `data-v<version>` build
  automatically — the release workflow dispatches the data build on the freshly
  pushed tag, since release events created with `GITHUB_TOKEN` don't cascade.
- **asm-analysis skill:** added paired-interleaved benchmark, codegen-audit, and
  memory-traffic gates to the workflow; trimmed the skill description under the
  1024-char frontmatter cap without changing what triggers it.
- **web:** split the search index into three shards and load intrinsics lazily;
  extend kind/family buckets when intrinsics arrive in Phase 2.
- **catalog:** auto-update on version change; capture Intel Operation pseudocode
  and source URL.

## [0.0.3], 2026-04-29

- **`simdref annotate`** — annotate a `.s` assembly file with per-instruction
  summaries and latency/CPI figures, emitting a `.sa` file that still
  assembles. `--performance` and `--docs` are on by default; `--arch` pins
  output to a specific microarch, otherwise aggregates across measured
  archs (`--agg avg|median|best|worst`).
- **ci:** fix runtime-validation step that still checked for the removed
  monolithic `web/intrinsic-details.json`; it now validates the per-prefix
  chunks under `web/intrinsic-chunks/`.
- **TUI:** respect kind toggles inside `_fts_search`; show no-sub-family
  instructions and bias ranking by query kind.

## [0.0.1], 2026-04-28

- **`simdref profile`** documented alongside the bare-query CLI form in the
  README.
- **Codex plugin** marketplace and `asm-analysis` skill added, single-sourced
  from the canonical `skill/` tree via `scripts/build_skill_bundles.py`.
- **TUI:** ISA presets (`intel`/`arm32`/`arm64`/`riscv`) now include
  instructions, not just intrinsics.
- **CLI:** report progress during first-run catalog bootstrap; bare-query
  dispatch resolves `--arch` and skips the TUI on an exact match.
- **packaging:** drop the stray `simdref-build-skills` console script.

## [0.0.0], 2026-04-22 — initial public release

First tagged release. The baseline set of interfaces the project aims to
support is in place:

- **CLI** with smart bare-word lookup (`simdref _mm_add_ps`, `simdref VPADDD`,
  fuzzy multi-token queries), grouped `--help` output (Commands / Dev commands),
  and stable exit codes. Also installed under the `isa` alias — both
  executables accept every subcommand.
- **`simdref build`** — full local rebuild from upstream sources
  (including Intel SDM parsing); replaces the old `simdref update --build` flag.
- **`simdref completion install|show`** subcommands for shell completion,
  replacing Typer's auto-generated `--install-completion` / `--show-completion`
  top-level options.
- **TUI** (Textual-based) browser with ISA/kind filters, presets, detail
  pane, `/` `?` `j/k` `1-9` `c` keybindings, and a help modal.
- **LSP** (`simdref-lsp`) providing hover + completion over JSON-RPC/stdio.
- **Manpages** generated per intrinsic / instruction.
- **Static web app** (`simdref web` / `simdref serve`) — a gzip-aware,
  self-contained SPA publishable to GitHub Pages, with build-stamp
  metadata for staleness warnings.
- **`simdref llm` JSON interface** for LLM / tool consumption:
  `query`, `batch` (stdin-driven, amortized catalog load), `list` (with
  optional `--pattern GLOB --isa FAM`), `schema`. See `docs/LLM.md`.
- **Source coverage**: Intel Intrinsics Guide, uops.info, Arm ACLE
  intrinsics + AARCHMRS A64, RISC-V `riscv-rvv-intrinsic-doc` and
  `riscv-unified-db`, with `docs.riscv.org` HTML fallback. Every perf row
  is tagged `measured` or `modeled` so the two never mix.

[0.0.0]: https://github.com/simd-labs/simdref/releases/tag/v0.0.0
[0.0.1]: https://github.com/simd-labs/simdref/releases/tag/v0.0.1
[0.0.3]: https://github.com/simd-labs/simdref/releases/tag/v0.0.3
