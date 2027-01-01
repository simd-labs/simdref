# `simdref llm`: structured output for LLM and tool consumers

`isa llm` (also `simdref llm`) is the subcommand group for programmatic consumers: agents, skills, editor integrations, scripts.

The CLI ships as `isa` (short) and `simdref` (explicit). Same code. Examples use `isa`.

Each subcommand gives stable JSON or NDJSON on stdout (`op` gives text, and `asm` gives text unless `--format json`). Diagnostics go to stderr. Pipe stdout into `jq` or `json.loads`.

## Subcommands

### `isa llm query QUERY...`

Resolve one query (intrinsic name, mnemonic, free-form search) and give one payload.

| Flag                                   | Default | Description                                                                                                     |
| -------------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------- |
| `--format, -F json\|ndjson\|markdown`  | `json`  | Pretty JSON, one-record-per-line NDJSON, Markdown.                                                              |
| `--limit N`                            | `8`     | Search-results cap when the query falls through to search mode.                                                 |
| `--isa FAM` (repeatable)               | all     | Filter by ISA family (`x86`, `SSE`, `AVX`, `Arm`, `RISC-V`, …).                                                 |
| `--preset NAME`                        | none    | Preset of ISA families (`default`, `intel`, `arm32`, `arm64`, `riscv`, `cuda`, `none`, `all`).                  |
| `--source-kind measured\|modeled\|any` | `any`   | Perf-row provenance. `measured` = uops.info, InstLatX64, Intel OptRef. `modeled` = Intel guide, AMD, Arm, LLVM. |
| `--arch CORE`                          | none    | Pin lat/cpi/ports to one core (`znver4`, `skylake-x`).                                                          |

Payload shape (abridged):

```json
{
  "query": "_mm_add_epi32",
  "mode": "exact",
  "match_kind": "intrinsic",
  "result": {
    "intrinsic": "_mm_add_epi32",
    "signature": "__m128i _mm_add_epi32(__m128i a, __m128i b)",
    "instructions": ["PADDD (XMM, XMM)"],
    "instruction_refs": [{ "key": "...", "name": "...", "form": "...", "architecture": "...", "xed": "...", "resolution": "...", "match_count": "1" }],
    "isa": ["SSE2"],
    "lat": "1",
    "cpi": "0.25",
    "summary": "Add packed 32-bit integers in \"a\" and \"b\", and store the results in \"dst\"."
  }
}
```

`timing` maps each core to its `lat`, `cpi`, `uops` and `ports`. Where `cpi` is a range, `cpi_min` is its low end. A branch or a trap has `branch_cost`, such as `not taken to taken`.

Free-form search yields `{"mode": "search", "results": [...]}`. Each entry has the `result` shape. Exact instruction hits give `results` too, one entry for each form.

Some names are a CUDA intrinsic and an instruction, such as `fmax`. The answer is the intrinsic, and `detail` gives the `--isa` values that select the instruction.

### `isa llm batch`

Reads queries one per line from stdin, gives one NDJSON record per line. Loads the catalog one time. Skips empty lines, `#` comments.

```bash
echo -e "_mm_add_ps\nVPADDD\n_does_not_exist" | isa llm batch
```

Each output record: `{"query": ..., "status": ..., "payload": {...}}`. `status` is `match`, `no_match`, `ambiguous`, or `error`. On `error` the record has an `error` field.

Takes the same filter flags as `query` (no `--format`: output is always NDJSON).

### `isa llm op NAME...`

Gives what an instruction or an intrinsic does: one line of summary, then the pseudocode of its vendor. `query` gives the cost.

```bash
isa llm op movzbl
```

```
MOVZX (x86): Move With Zero-Extend.
DEST := ZeroExtend(SRC);
```

- A name with more than one operation, such as `add` on x86, Arm and RISC-V, gives each of them. After five, only the names follow.
- Arm publishes the pseudocode for the intrinsics. `isa llm op fmla` gives the operations of its intrinsics.
- A name without an operation in the catalog, such as the AVX10.2 instructions, gives an error and the exit code 2. The other names of the call still give their operation.

### `isa llm asm FILE`

Reads x86 code from `objdump -d` or `gcc -S` (`-` for stdin). Gives the cost of each instruction on one core, then the least cycles of each innermost loop.

```bash
gcc -O2 -c dot.c && objdump -d dot.o | isa llm asm - --arch ICL
```

The lines of the loop in a dot product:

```
    lat uops ports         code for ICL
      7    1 p23                20 movsd (%rdi,%rax,8),%xmm0
  11(4)    2 p01+p23            25 mulsd (%rsi,%rax,8),%xmm0
      1    1 p0156              2a add $0x1,%rax
      4    1 p01                2e addsd %xmm0,%xmm1
      1    1 p0156              32 cmp %rax,%rdx
      ?    1 p06                35 jne 20 <dot+0x20>
loop 20-35: 6 instructions, 7 micro-operations. One iteration takes at least 4 cycles for the longest dependency chain and 1 cycles for p23. From its first input to its last result it takes at least 14 cycles.
  chain: 2e addsd (4)
  path: 20 movsd (6) -> 25 mulsd (4) -> 2e addsd (4)
```

- `11(4)`: 11 cycles from the slowest operand (here the memory), 4 cycles from the fastest register. `?`: no data.
- The dependency chain has the instructions that wait for the iteration before. The other value is the busiest ports, the divider or the issue width. The larger value is the limit of the loop: here the chain, so two or more sums in parallel make the loop faster, and fewer instructions do not.
- The last value is the longest path through one iteration that runs alone. `path` names its instructions, with the cycles of each. When it is many times larger than the other two values, the core must work on many iterations at the same time, and the waiting instructions can fill its scheduler. Then put the same step of 4 to 8 elements side by side in the code.
- On an Intel core, a 512-bit instruction closes port 1 for the vector instructions among the next 128 instructions, also those of the next iterations. Their ports are shown without it.
- A loop can take longer. Cache misses, wrong branch predictions, stores to different cache lines and a load that waits for a narrower store are not in the two values. When a measured time is much larger, look for these with `perf stat`.
- `--runs FILE` has lines of `ADDRESS COUNT` (hexadecimal, decimal), for example the samples per address of `perf record -e instructions:u`. Code that runs less than half as often as the loop is then not in the chain, and counts for the ports with its share.
- `--format json` gives `{"arch", "instructions", "loops"}`. Each instruction has `flow`: `[source, result, cycles]` for each pair of operands. Each loop has `chain_least_cycles`, `path_least_cycles`, `throughput_least_cycles`, `throughput_part`, `chain`, `path` and `not_known`. `chain` and `path` are lists of `{"address", "text", "cycles"}`.
- `no data, so both values can be too low` names the instructions without data, for example `call` and x87.
- Give one function as input. A library of 20,000 instructions takes minutes.
- Compiler output has no addresses. The line numbers of the input take their place.

### `isa llm list`

No arguments: gives the full `FilterSpec` of ISA families, sub-ISAs, the category catalog:

```bash
isa llm list --format json
isa llm list --format markdown
```

With `--pattern GLOB [--isa FAM]`, streams NDJSON `{name, kind, isa, category}` for each entry name that agrees with the glob. `fnmatch` semantics (`*`, `?`, `[...]`), case-insensitive on the entry name, case-sensitive on `db_key`.

```bash
isa llm list --pattern "*gather*"
```

### `isa llm schema`

JSON Schema for the `query` and `batch` payload shape, with `generated_at`, `source_versions`, nested `instruction_refs`. Use it to make client-side types.

## Exit codes

| Code | Meaning                                                                                                                                                             |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0`  | Match (intrinsic, instruction, minimum one search result).                                                                                                          |
| `1`  | Usage error: unknown value of a filter flag, empty query. Also: no readable catalog.                                                                                |
| `2`  | Query correct, no catalog hit, no operation for a name of `op`, or no instruction in the input of `asm`. The parser also exits 2 on a bad flag or missing argument. |
| `3`  | Ambiguous: two or more entries have exactly the query as key, such as `nop` (Arm, x86).                                                                             |
| `10` | Internal error (exception in resolution).                                                                                                                           |

## Skill recipe

Agent loop on assembly or codegen:

1. Find the limit of the hot loop: `objdump -d --disassemble=FUNCTION prog | isa llm asm - --arch ICL`. The next steps look for a replacement of the instructions in its chain or on its busiest port.
1. Parse the assembly, pull mnemonics.
1. Pre-filter: `isa llm list --pattern "VPADD*" --isa "AVX"`.
1. Resolve in one batch, measured perf only: `printf '%s\n' "${mnemonics[@]}" | isa llm batch --source-kind measured`.
1. Consume NDJSON. Each record gives `lat`, `cpi`, linked intrinsic, `summary`, enough to propose a swap and cite latency.
1. Use `generated_at` and `source_versions` to flag stale catalogs.
