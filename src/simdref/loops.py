"""Loops of an x86 listing: the least cycles of one iteration, from the ports and from the dependencies."""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections import Counter
from typing import Any

from simdref import annotate, perf
from simdref.models import InstructionRecord

# The registers that an x86 form writes and does not name, in operand order.
_IMPLICIT_WRITES = {
    "MUL": "d",
    "IMUL": "d",
    "CWD": "d",
    "CDQ": "d",
    "CQO": "d",
    "CBW": "a",
    "CWDE": "a",
    "CDQE": "a",
}
_ROUNDS = 64


def _cycles(pair: dict[str, str], key: str) -> float | None:
    """The smallest cycles of *key*: the results are lower limits.

    uops.info measures the way to another register file, and an address, together with the way back.
    The value then has 1 cycle of the way back, and is marked as an upper bound. A load keeps this
    cycle, because :func:`flow` counts at most 1 cycle for the store before it.
    """
    back = key != "cycles_mem"
    found = [
        max(float(v) - (back and pair.get(f"{k}_is_upper_bound") == "1"), 0.0)
        for k in (key, f"min_{key}")
        if perf._is_numeric(v := pair.get(k) or "")
    ]
    return min(found, default=None)


def flow(
    record: InstructionRecord, operands: str, details: dict[str, Any]
) -> list[list[Any]] | None:
    """``[source, result, cycles]`` of each operand pair of the line, with one name for all widths of a register.

    A memory operand has the name of its text. Its address registers are sources of the result.
    A result without a source has the source "". None when the latencies are not known.
    """
    if record.mnemonic == "NOP":
        return []
    if (found_operands := annotate.line_operands(record, operands)) is None:
        return None
    registers, address, memory = found_operands
    names = {idx: {annotate._full_register(name)} for idx, name in registers.items()}
    reads = dict(names)
    for op in record.operand_details:
        if op.get("type") == "flags" and op["idx"] in names:
            # `inc` and `dec` keep the carry flag, so it has its own name.
            reads[op["idx"]], names[op["idx"]] = (
                {
                    "carry" if k == "flag_CF" else "flags"
                    for k, v in op.items()
                    if k[:5] == "flag_" and v in use
                }
                for use in (("r", "r/w"), ("w", "r/w", "undef"))
            )
    unnamed = [
        op["idx"]
        for op in record.operand_details
        if op.get("w") == "1" and op["idx"] not in {*names, *memory}
    ]
    if len(unnamed) == 1 and (register := _IMPLICIT_WRITES.get(record.mnemonic)):
        names[unnamed[0]] = {register}
    results = [op["idx"] for op in record.operand_details if op.get("w") == "1"]
    sources = address or [
        op
        for op in record.operand_details
        if op.get("r") == "1" and op.get("type") in ("reg", "flags", "mem")
    ]
    if results and sources and not details.get("latencies"):
        return None
    names |= {idx: {place} for idx, place in memory.items()}
    edges = [["", target, 0.0] for idx in results for target in names.get(idx, ())]
    only_written = {
        op["idx"] for op in record.operand_details if op.get("w") == "1" and op.get("r") != "1"
    }
    one_source = annotate._one_source_register(operands)
    # This gives all ones and reads nothing. uops.info has 0 cycles for the SSE form, and no time for the AVX form.
    ones = one_source and re.fullmatch(r"VPCMPEQ[BWDQ] \([XY]MM.*", record.form)
    for pair in details.get("latencies") or []:
        start, end = pair.get("start_op"), pair.get("target_op")
        found = []
        if start in memory:
            if start != end and (value := _cycles(pair, "cycles_addr")) is not None:
                found += [(register, value) for register in address]
            if (value := _cycles(pair, "cycles_mem")) is not None:
                found.append((memory[start], value))
        elif (value := _cycles(pair, "cycles")) is not None:
            if end in memory:
                value = min(value, 1.0)
            # 0 cycles from one register in both sources, or from the old value of the result: no dependency.
            if (value and not ones) or not (start in only_written or one_source):
                found += [(register, value) for register in reads.get(start, ())]
        edges += [
            [source, target, value] for source, value in found for target in names.get(end, ())
        ]
    return edges


def throughput_minimum(
    code: list[dict[str, Any]], runs: list[float], width: int | None = None
) -> tuple[float, str]:
    """The most cycles that one part of the core needs, with the name of this part.

    The parts are the busiest group of ports with the best distribution of the micro-operations,
    the divider, and the issue of *width* micro-operations in each cycle.
    """
    need: Counter[frozenset[str]] = Counter()
    divider = slots = 0.0
    for f, after, n in zip(code, [*code[1:], {}], runs):
        # A compare and the jump after it are one micro-operation. The first port group is the compare.
        fused = (
            "macro_fusible" in f
            and str(after.get("mnemonic", "")).startswith("j")
            and after["mnemonic"] != "jmp"
        )
        for part in "+".join(f.get("ports") or []).split("+")[1 if fused else 0 :]:
            if m := re.fullmatch(r"([\d.]+)\*(p|FP)(\w+)", part):
                need[frozenset(m[2] + port for port in m[3])] += float(m[1]) * n
        slots += 0 if fused else f.get("slots", 1) * n
        if f.get("divider"):
            divider += f["cpi"] * n
    groups = set(need)
    for _ in range(3):
        groups |= {a | b for a in groups for b in need}
    ports = max(
        ((sum(v for s, v in need.items() if s <= g) / len(g), _port_name(g)) for g in groups),
        default=(0.0, ""),
    )
    issue = (slots / width if width else 0.0, f"the issue of {slots:.3g} micro-operations")
    return max(ports, (divider, "divider"), issue, key=lambda part: part[0])


def _close_port_1(code: list[dict[str, Any]], runs: list[float]) -> None:
    """Take port 1 from the vector instructions that run soon after a 512-bit instruction.

    An Intel core does no vector work on port 1 while a 512-bit instruction waits, also a load or a store.
    Measured on Ice Lake and Sapphire Rapids servers: it stays closed for 128 instructions, then it opens in steps.
    Port 5 has a unit for each operation but the shift, so the limit can be too low for a shift.
    """
    top = max(runs)
    length = sum(runs) / top
    since = math.inf  # instructions since the last 512-bit one
    for f, n in [*zip(code, runs)] * 2:  # two times, because the pass before counts too
        since += n / top
        if n and "zmm" in f["text"]:
            since = min(since, length * (top / n - 1))
        if since <= 128 and re.search(r"[xyz]mm\d", f["text"]):
            p15 = "p05" if re.match(r"v?(add|sub)[sp]", f["mnemonic"]) else "p5"
            f["ports"] = [
                re.sub(r"p015?\b", "p05", re.sub(r"p15\b", p15, part))
                for part in f.get("ports") or []
            ]


def _port_name(ports: frozenset[str]) -> str:
    return (
        "FP" * ("F" in min(ports))
        + "p" * ("p" in min(ports))
        + "".join(sorted(port[-1] for port in ports))
    )


def chain(
    code: list[dict[str, Any]],
) -> tuple[float, list[tuple[dict[str, Any], float]], list[tuple[dict[str, Any], float]]]:
    """The least cycles of one iteration when only the dependencies count, the instructions of the longest chain,
    and the instructions of the longest path through one iteration that runs alone.

    The code runs *_ROUNDS* times on a machine without port limits. The growth per round is the answer.
    """
    ready: dict[str, float] = {}
    last: dict[str, Any] = {}  # result -> (record, cycles, link of the source)
    alone: list[tuple[dict[str, Any], float]] = []
    half = 0.0
    written = {target for f in code for _, target, _ in f.get("flow") or []}
    # A store and a load are linked only when the address does not change in the loop.
    linked = [
        (
            f,
            [
                edge
                for edge in f.get("flow") or []
                if not any(re.search(r"[(\[]", x) and written & _address(x) for x in edge[:2])
            ],
        )
        for f in code
    ]
    for step in range(_ROUNDS):
        for f, edges in linked:
            new: dict[str, tuple[float, Any]] = {}
            for source, target, cycles in edges:
                at = ready.get(source, 0.0) + cycles
                if target not in new or at > new[target][0]:
                    new[target] = at, (f, cycles, last.get(source))
            for target, (at, link) in new.items():
                ready[target], last[target] = at, link
        if step == 0:
            alone = _links(last.get(max(ready, key=ready.__getitem__, default="")))
        if step == _ROUNDS // 2 - 1:
            half = max(ready.values(), default=0.0)
    top = max(ready, key=ready.__getitem__, default="")
    least = (ready.get(top, 0.0) - half) / (_ROUNDS - _ROUNDS // 2)
    links = _links(last.get(top))
    if least <= 0 or not links:
        return 0.0, [], alone
    # One period of the chain: from an instruction in the middle to its next occurrence.
    middle = len(links) // 2
    first = links[middle][0]
    period = next((i for i in range(middle + 1, len(links)) if links[i][0] is first), len(links))
    return least, links[middle:period], alone


def _links(link: Any) -> list[tuple[dict[str, Any], float]]:
    """The instructions from the first one to *link*, with the cycles of each."""
    links = []
    while link:
        links.append(link[:2])
        link = link[2]
    return links[::-1]


def _address(text: str) -> set[str]:
    words = "".join(c if c.isalnum() else " " for c in text).split()
    return {annotate._full_register(w) for w in words if annotate._x86_reg_class(w)}


def place(code: list[dict[str, Any]], lines: list[str]) -> None:
    """Give each record its address, and each direct jump its target (-1 for a place that is not in *lines*).

    Compiler output has no addresses. The number of the line is the address then.
    """
    listing = any("address" in f for f in code)
    starts = [f["line"] for f in code]
    labels: dict[str, list[int]] = {}
    for number, line in enumerate(lines, 1):
        if not listing and (label := re.match(r"\s*([\w.$@?]+):", line)):
            labels.setdefault(label[1], []).extend(
                starts[(i := bisect_left(starts, number)) : i + 1]
            )
    for f in code:
        here = f["line"]
        f.setdefault("address", str(here))
        jump = re.match(r"j\w+\s+([\w.$@?]+)", f["text"])
        if not jump or "[" in f["text"] or annotate._x86_reg_class(name := jump[1]):
            continue
        if listing:
            f["target"] = int(name, 16) if re.fullmatch(r"(0x)?[0-9a-f]+", name) else -1
            continue
        # The assembler label `1` is used as `1b` (before) or `1f` (after), and can be there many times.
        places = labels.get(name) or [
            p for p in labels.get(name[:-1], []) if (p <= here) == (name[-1] == "b")
        ]
        f["target"] = min(places, key=lambda p: abs(p - here), default=-1)


def _loop_ends(code: list[dict[str, Any]], at: list[int]) -> dict[int, int]:
    """``{first: last}`` indexes of the instructions of each loop."""
    index: dict[
        int, int
    ] = {}  # An object file with many sections has an address many times. The last one counts.
    ends: dict[int, int] = {}
    for i, f in enumerate(code):
        index[at[i]] = i
        if not -1 < f.get("target", -1) <= at[i] or (first := index.get(f["target"])) is None:
            continue
        # A jump back from the cold code after a `ret` is no loop: the first instruction does not reach it.
        reached = {first}
        for k in range(first, i):
            if k not in reached:
                continue
            leaves = re.match(r"(\w+ )?(ret|jmp)", code[k]["text"])
            if not leaves:
                reached.add(k + 1)
            if "target" in code[k]:
                reached |= {n for n in range(k + 1, i + 1) if at[n] == code[k]["target"]}
            elif leaves and leaves[2] == "jmp" and not re.search(r"[%[]rip", code[k]["text"]):
                reached |= set(range(k + 1, i + 1))  # A jump table. A PLT entry uses `rip`.
        if i in reached:
            ends[first] = max(i, ends.get(first, 0))
    return ends


def loops(
    code: list[dict[str, Any]], runs: dict[int, float] | None = None, width: int | None = None
) -> list[dict[str, Any]]:
    """The innermost loops of *code* (records of one listing, in address order) with their two minimums.

    *runs* has the number of runs of each address. A block that runs less than half as often as the
    loop counts for the throughput with its share, and is not part of the chain.
    """
    at = [int(f["address"], 0) for f in code]
    ends = _loop_ends(code, at)
    found = []
    for first, end in sorted(ends.items()):
        if any(first <= a and b <= end and (a, b) != (first, end) for a, b in ends.items()):
            continue
        body = code[first : end + 1]
        count = [runs.get(a, 0.0) if runs else 1.0 for a in at[first : end + 1]]
        if not (top := max(count)):
            continue
        path = [f for f, n in zip(body, count) if n >= top / 2]
        _close_port_1(body, count)
        throughput, part = throughput_minimum(body, [n / top for n in count], width)
        least, links, alone = chain(path)
        found.append(
            {
                "first": body[0]["address"],
                "last": body[-1]["address"],
                "instructions": round(sum(count) / top, 2),
                "uops": round(sum((f.get("uops") or 0) * n for f, n in zip(body, count)) / top, 2),
                "throughput_least_cycles": round(throughput, 2),
                "throughput_part": part,
                "chain_least_cycles": round(least, 2),
                "path_least_cycles": round(sum(c for _, c in alone), 2),
                "chain": _steps(links),
                "path": _steps(alone),
                "not_known": [
                    f["address"]
                    for f in path
                    if f["mnemonic"] in ("call", "ret", "syscall")
                    or ("target" not in f and (f.get("uops") is None or f.get("flow") is None))
                ],
            }
        )
    return found


def _steps(links: list[tuple[dict[str, Any], float]]) -> list[dict[str, Any]]:
    return [{"address": f["address"], "text": f["text"], "cycles": c} for f, c in links]


def text(code: list[dict[str, Any]], found: list[dict[str, Any]], core: str) -> str:
    """The compact text of a listing: one line for each instruction, then the loops."""
    out = [f"    lat uops ports         code for {core}"]
    out += [f"{cost(f)}  {_plain(f['address']):>6} {f['text']}".rstrip() for f in code]
    if not found:
        out.append("no loop: no jump goes back to an instruction of this input")
    for loop in found:
        out.append(
            f"loop {_plain(loop['first'])}-{_plain(loop['last'])}: {loop['instructions']:g} instructions, {loop['uops']:g} micro-operations. "
            f"One iteration takes at least {loop['chain_least_cycles']:g} cycles for the longest dependency chain "
            f"and {loop['throughput_least_cycles']:g} cycles for {loop['throughput_part']}. "
            f"From its first input to its last result it takes at least {loop['path_least_cycles']:g} cycles."
        )
        for name in ("chain", "path"):
            if steps := [c for c in loop[name] if c["cycles"]]:
                out.append(
                    f"  {name}: "
                    + " -> ".join(
                        f"{_plain(c['address'])} {c['text'].split()[0]} ({c['cycles']:g})"
                        for c in steps
                    )
                )
        if loop["not_known"]:
            out.append(
                "  no data, so both values can be too low: "
                + " ".join(map(_plain, loop["not_known"]))
            )
    return "\n".join(out)


def _plain(address: str) -> str:
    """An address as `objdump` writes it, or the number of a line."""
    return address.removeprefix("0x")


def cost(f: dict[str, Any]) -> str:
    """Latency, micro-operations and ports. ``10(2)``: 10 cycles from the slowest operand, 2 from the fastest register."""
    values = [
        v
        for v in (f.get("latency_register"), *(f.get("latency_operands") or {}).values())
        if v is not None
    ]
    least = min(values, default=None)
    lat = "?" if f.get("latency") is None else f"{f['latency']:g}"
    if least is not None and f.get("latency") is not None and least < f["latency"]:
        lat += f"({least:g})"
    uops = "?" if f.get("uops") is None else f["uops"]
    return f"{lat:>7}{uops:>5} {'+'.join(f.get('ports') or []).replace('1*', ''):13}"
