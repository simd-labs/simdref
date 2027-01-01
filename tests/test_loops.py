"""The least cycles of a loop, on records with a known answer."""

import json
import unittest

from typer.testing import CliRunner

from simdref import cli, loops
from simdref.models import Catalog, InstructionRecord, SourceVersion
from simdref.storage import build_sqlite


def row(address, text, ports, flow, **more):
    return {
        "address": hex(address),
        "text": text,
        "mnemonic": text.split()[0],
        "ports": ports,
        "flow": flow,
        "uops": 1,
        "known": True,
        **more,
    }


def jump(address, first):
    return row(address, f"jne {first:x}", ["1*p06"], [["flags", "", 1.0]], target=first)


def record(mnemonic, form, *operands):
    """A record with the operand details `idx type access`, such as `1 reg w`."""
    fields = [text.split() for text in operands]
    details = [
        {"idx": i, "type": kind, "width": "256", **dict.fromkeys(access.replace("/", ""), "1")}
        for i, kind, access in fields
    ]
    return InstructionRecord(mnemonic=mnemonic, form=form, summary="", operand_details=details)


class LoopsTest(unittest.TestCase):
    def test_chain_is_the_longest_dependency_and_not_the_sum(self):
        # The load and the multiplication start again in each iteration. Only the addition goes to the next one.
        code = [
            row(
                0x10, "movsd (%rdi,%rax,8),%xmm1", ["1*p23A"], [["a", "v1", 5.0], ["di", "v1", 5.0]]
            ),
            row(0x14, "mulsd %xmm2,%xmm1", ["1*p01"], [["v1", "v1", 4.0], ["v2", "v1", 4.0]]),
            row(0x18, "addsd %xmm1,%xmm0", ["1*p15"], [["v0", "v0", 3.0], ["v1", "v0", 3.0]]),
            row(0x1C, "add $0x1,%rax", ["1*p0156B"], [["a", "a", 1.0]]),
            jump(0x20, 0x10),
        ]
        (loop,) = loops.loops(code)
        self.assertEqual(loop["chain_least_cycles"], 3)
        self.assertEqual(loop["path_least_cycles"], 5 + 4 + 3)
        self.assertEqual([c["text"].split()[0] for c in loop["chain"]], ["addsd"])
        self.assertEqual(
            [(c["text"].split()[0], c["cycles"]) for c in loop["path"]],
            [("movsd", 5), ("mulsd", 4), ("addsd", 3)],
        )
        self.assertIn(
            "path: 10 movsd (5) -> 14 mulsd (4) -> 18 addsd (3)", loops.text(code, [loop], "ICL")
        )

    def test_a_512_bit_instruction_closes_port_1_for_vectors(self):
        def limit(*rows):
            code = [row(4 * i, text, [ports], []) for i, (text, ports) in enumerate(rows)]
            (loop,) = loops.loops([*code, jump(0x80, 0)])
            return loop["throughput_least_cycles"], loop["throughput_part"]

        add = [("vpaddd %ymm9,%ymm1,%ymm1", "1*p015")] * 6
        shuffle = [("vpshufb %ymm9,%ymm1,%ymm1", "1*p15")] * 4
        # The measured cycles on a Xeon w5-3435X are 2.00, 3.00, 3.00, 5.00 and 3.00.
        self.assertEqual(limit(*add), (2, "p015"))
        self.assertEqual(limit(*add[:5], ("vpaddd %zmm9,%zmm1,%zmm1", "1*p05")), (3, "p05"))
        self.assertEqual(limit(*add, ("vmovdqu64 (%rsp),%zmm7", "1*p23A")), (3, "p05"))
        self.assertEqual(limit(*shuffle, ("vpermb %zmm9,%zmm1,%zmm1", "1*p5")), (5, "p5"))
        scalar = [("popcnt %r8,%r8", "1*p1")] * 3
        self.assertEqual(limit(*scalar, *add[:3], ("vpaddd %zmm9,%zmm1,%zmm1", "1*p05")), (3, "p1"))

    def test_port_1_opens_128_instructions_after_a_512_bit_instruction(self):
        # Cycles on a Xeon w5-3435X for n ymm additions and one zmm addition in every P-th pass.
        for n, every, measured, expected in (
            (12, 1, 6.51, 6.5),
            (12, 8, 6.05, 6.06),
            (12, 256, 4.07, 4.0),
            (48, 2, 24.24, 24.25),
            (48, 8, 18.82, 16.04),
            (96, 1, 48.51, 48.5),
            (96, 256, 32.18, 32.0),
        ):
            with self.subTest(n=n, every=every):
                text = ["vpaddd %ymm9,%ymm1,%ymm1"] * n + ["test %eax,%eax", "jne 0x1f8"]
                code = [row(4 * i, t, ["1*p015"] * ("ymm" in t), []) for i, t in enumerate(text)]
                code += [row(0x1F4, "vpaddd %zmm9,%zmm1,%zmm1", ["1*p05"], []), jump(0x1F8, 0)]
                runs = {int(f["address"], 0): 1.0 for f in code} | {0x1F4: 1 / every}
                (loop,) = loops.loops(code, runs)
                self.assertAlmostEqual(loop["throughput_least_cycles"], expected, delta=0.01)
                self.assertLess(expected, 1.005 * measured)

    def test_lea_takes_its_address_registers_into_the_chain(self):
        record = InstructionRecord(
            mnemonic="LEA",
            form="LEA_B_IS (R64)",
            summary="",
            operand_details=[
                {"idx": "1", "type": "reg", "w": "1", "width": "64"},
                {"idx": "2", "type": "agen", "r": "1"},
            ],
        )
        details = {
            "latencies": [
                {"start_op": "2", "target_op": "1", "cycles_addr": "1", "cycles_addr_index": "1"}
            ]
        }
        edges = loops.flow(record, "(%rax,%rdx,1),%r12", details)
        self.assertEqual(
            {(source, cycles) for source, _, cycles in edges}, {("", 0.0), ("a", 1.0), ("d", 1.0)}
        )
        self.assertEqual(len({target for _, target, _ in edges}), 1)

    def test_a_round_trip_through_memory_counts_one_time(self):
        # uops.info: "store + load - 1" in both records. Measured on Sapphire Rapids: 6.3 cycles for the pair.
        store = {"start_op": "2", "target_op": "1", "cycles": "4", "cycles_is_upper_bound": "1"}
        load = {
            "start_op": "2",
            "target_op": "1",
            "cycles_mem": "5",
            "cycles_mem_is_upper_bound": "1",
        }
        out = loops.flow(
            record("VMOVUPS", "VMOVUPS (M256, YMM)", "1 mem w", "2 reg r"),
            "%ymm3,(%rsi)",
            {"latencies": [store]},
        )
        back = loops.flow(
            record("VMOVUPS", "VMOVUPS (YMM, M256)", "1 reg w", "2 mem r"),
            "(%rsi),%ymm3",
            {"latencies": [load]},
        )
        self.assertIn(["v3", "(%rsi)", 1.0], out)
        self.assertIn(["(%rsi)", "v3", 5.0], back)

    def test_an_upper_bound_between_register_files_has_the_way_back(self):
        pair = {"start_op": "2", "target_op": "1", "cycles": "3", "cycles_is_upper_bound": "1"}
        edges = loops.flow(
            record("VMOVD", "VMOVD (R32, XMM)", "1 reg w", "2 reg r"),
            "%xmm1,%eax",
            {"latencies": [pair]},
        )
        self.assertIn(["v1", "a", 2.0], edges)

    def test_zero_cycles_from_a_result_that_is_only_written_is_no_dependency(self):
        pairs = [
            {"start_op": "1", "target_op": "1", "cycles": "0"},
            {"start_op": "2", "target_op": "1", "cycles": "3"},
        ]
        edges = loops.flow(
            record("POPCNT", "POPCNT (R64, R64)", "1 reg w", "2 reg r"),
            "%rcx,%rax",
            {"latencies": pairs},
        )
        self.assertEqual([source for source, _, _ in edges], ["", "c"])

    def test_a_name_with_the_immediate_has_its_edges(self):
        form = record(
            "VCMPPS", "VCMPPS (YMM, YMM, YMM, I8)", "1 reg w", "2 reg r", "3 reg r", "4 imm r"
        )
        pairs = [{"start_op": "3", "target_op": "1", "cycles": "4"}]
        for operands in ("%ymm1,%ymm2,%ymm3", "$0x1,%ymm1,%ymm2,%ymm3"):
            self.assertIn(["v1", "v3", 4.0], loops.flow(form, operands, {"latencies": pairs}))

    def test_a_compare_of_a_register_with_itself_gives_ones_and_reads_nothing(self):
        pairs = [{"start_op": i, "target_op": "1", "cycles": "1"} for i in "23"]

        def sources(form, operands):
            compare = record("VPCMPEQD", form, "1 reg w", "2 reg r", "3 reg r")
            return {edge[0] for edge in loops.flow(compare, operands, {"latencies": pairs})}

        self.assertEqual(sources("VPCMPEQD (YMM, YMM, YMM)", "%ymm3,%ymm3,%ymm3"), {""})
        self.assertEqual(sources("VPCMPEQD (YMM, YMM, YMM)", "%ymm3,%ymm1,%ymm3"), {"", "v3", "v1"})
        self.assertEqual(sources("VPCMPEQD (K, ZMM, ZMM)", "%zmm3,%zmm3,%k1"), {"", "v3"})

    def test_latencies_that_are_not_known_are_not_an_empty_list(self):
        add = record("ADD", "ADD (R64, R64)", "1 reg r/w", "2 reg r")
        pairs = {"latencies": [{"start_op": "2", "target_op": "1", "cycles": "1"}]}
        self.assertIsNone(loops.flow(add, "%rcx,%rax", {}))
        self.assertIsNone(loops.flow(add, "%xmm0,%rax", pairs))
        self.assertIsNone(loops.flow(add, "%rax", pairs))
        code = [row(0x10, "add %rcx,%rax", ["1*p0"], None), jump(0x13, 0x10)]
        self.assertEqual(loops.loops(code)[0]["not_known"], ["0x10"])
        # These read no register, so there is no latency to know.
        move = record("MOV", "MOV (R32, I32)", "1 reg w", "2 imm r")
        self.assertEqual(loops.flow(move, "$0x1,%eax", {}), [["", "a", 0.0]])
        self.assertEqual(loops.flow(record("NOP", "NOP"), "%ax,%ax", {}), [])

    def test_an_instruction_without_costs_is_named(self):
        code = [row(0x10, "add %rcx,%rax", [], [], uops=None), {**jump(0x13, 0x10), "uops": None}]
        (loop,) = loops.loops(code)
        self.assertEqual(loop["not_known"], ["0x10"])  # A direct jump needs no latency.
        self.assertIn("no data, so both values can be too low: 10", loops.text(code, [loop], "ICL"))

    def test_chain_through_memory_needs_an_address_that_does_not_change(self):
        for changes, least in ((False, 6.0), (True, 1.0)):
            index = "%rax" if changes else "%rdx"
            place = f"(%rdi,{index},4)"
            code = [
                row(0x10, f"add {place},%ecx", ["1*p23A"], [[place, "c", 5.0], ["", "c", 0.0]]),
                row(0x13, f"mov %ecx,{place}", ["1*p49"], [["c", place, 1.0]]),
                row(0x16, "add $0x1,%rax", ["1*p0156B"], [["a", "a", 1.0]]),
                jump(0x1A, 0x10),
            ]
            self.assertEqual(loops.loops(code)[0]["chain_least_cycles"], least)

    def test_ports_use_the_best_distribution(self):
        # 2 micro-operations can use only p5, and 1 can use p1 or p5: p5 needs 2 cycles, not 3.
        code = [row(0, "a", ["2*p5"], []), row(1, "b", ["1*p15"], [])]
        self.assertEqual(loops.throughput_minimum(code, [1, 1]), (2.0, "p5"))
        # 3 can use only p5 and p1 together.
        code = [row(0, "a", ["1*p5"], []), row(1, "b", ["3*p15"], [])]
        self.assertEqual(loops.throughput_minimum(code, [1, 1]), (2.0, "p15"))

    def test_compare_and_jump_are_one_micro_operation(self):
        code = [row(0, "cmp %eax,%ebx", ["1*p06"], [], macro_fusible=True), jump(2, 0)]
        self.assertEqual(loops.throughput_minimum(code, [1, 1]), (0.5, "p06"))

    def test_issue_width_is_a_limit_and_a_fused_pair_uses_one_slot(self):
        code = [row(i, "nop", [], []) for i in range(11)] + [
            row(11, "dec %edi", ["1*p06"], [], macro_fusible=True),
            jump(12, 0),
        ]
        self.assertEqual(
            loops.throughput_minimum(code, [1] * 13, 6), (2.0, "the issue of 12 micro-operations")
        )
        self.assertEqual(loops.throughput_minimum(code, [1] * 13), (0.5, "p06"))

    def test_vector_ports_of_amd_are_ports(self):
        code = [row(i, "vaddps %ymm1,%ymm2,%ymm2", ["1*FP23"], []) for i in range(4)]
        self.assertEqual(loops.throughput_minimum(code, [1] * 4), (2.0, "FP23"))

    def test_divider_is_a_limit(self):
        code = [row(0, "divsd %xmm1,%xmm0", ["1*p0"], [], divider=True, cpi=4.0)]
        self.assertEqual(loops.throughput_minimum(code, [2]), (8.0, "divider"))

    def test_runs_remove_a_rare_block_from_the_chain(self):
        code = [
            row(0x10, "imul %rcx,%rcx", ["1*p1"], [["c", "c", 3.0]]),
            row(0x14, "addsd %xmm0,%xmm0", ["1*p15"], [["v0", "v0", 30.0]]),
            jump(0x18, 0x10),
        ]
        self.assertEqual(loops.loops(code)[0]["chain_least_cycles"], 30)
        rare = loops.loops(code, {0x10: 100, 0x14: 1, 0x18: 100})[0]
        self.assertEqual(rare["chain_least_cycles"], 3)
        self.assertEqual(rare["instructions"], 2.01)

    def test_only_the_innermost_loop_is_given(self):
        code = [
            row(0x8, "xor %eax,%eax", [], [["", "a", 0.0]]),
            row(0x10, "inc %eax", ["1*p0156B"], [["a", "a", 1.0]]),
            jump(0x12, 0x10),
            jump(0x14, 0x8),
        ]
        self.assertEqual([(l["first"], l["last"]) for l in loops.loops(code)], [("0x10", "0x12")])

    def places(self, source):
        """The loops of *source*: one instruction or label on each line. `10: inc %eax` is a line of `objdump`."""
        lines = source.split("\n")
        code = []
        for number, line in enumerate(lines, 1):
            address, _, text = line.rpartition(":") if ": " in line else ("", "", line)
            if not line.endswith(":"):
                text = text.strip()
                code.append(
                    {
                        "line": number,
                        "text": text,
                        "mnemonic": text.split()[0],
                        "uops": 1,
                        "flow": [],
                        **({"address": f"0x{address}"} if address else {}),
                    }
                )
        loops.place(code, lines)
        return [(l["first"], l["last"]) for l in loops.loops(code)]

    def test_labels_of_compiler_output(self):
        self.assertEqual(
            self.places("f:\n.L3:\ninc %eax\nje .L5\njmp .L6\n.L5:\nnop\n.L6:\njne .L3\nret"),
            [("3", "9")],
        )
        self.assertEqual(
            self.places("1:\ninc %eax\njne 1b\n1:\ndec %eax\njne 1b\nje 1f\n1:\nret"),
            [("2", "3"), ("5", "6")],
        )
        self.assertEqual(self.places("f:\ninc %eax\njmp g"), [])

    def test_two_sections_with_the_same_addresses(self):
        self.assertEqual(
            self.places(
                "0: inc %eax\n2: jne 0\n4: call 0\n0: dec %eax\n1: jne 4 <f+0x4>\n2: jne 0\n4: ret"
            ),
            [("0x0", "0x2")] * 2,
        )

    def test_a_jump_back_from_cold_code_is_no_loop(self):
        self.assertEqual(self.places("0: inc %eax\n2: ret\n3: xor %eax,%eax\n5: jmp 0"), [])
        # A jump table reaches each place after it.
        self.assertEqual(
            self.places("0: inc %eax\n2: jmp *%rax\n4: nop\n5: jmp 0"), [("0x0", "0x5")]
        )
        self.assertEqual(self.places("0: inc %eax\n2: jmp rax\n4: nop\n5: jmp 0"), [("0x0", "0x5")])
        # An entry of the procedure linkage table jumps to another function.
        for place in ("*0x2fe2(%rip)", "QWORD PTR [rip+0x2fe2]"):
            self.assertEqual(self.places(f"0: push $0\n6: jmp {place}\nc: push $1\n11: jmp 0"), [])


def test_command(tmp_path, monkeypatch):
    add = record("ADD", "ADD (R64, R64)", "1 reg r/w", "2 reg r")
    add.form, add.architecture = "ADD (R64, R64)", "x86"
    for op in add.operand_details:
        op["width"] = "64"
    pairs = [
        {"start_op": "1", "target_op": "1", "cycles": "3"},
        {"start_op": "2", "target_op": "1", "cycles": "3"},
    ]
    add.arch_details = {
        "EMR": {
            "latencies": pairs,
            "measurement": {"uops": "1", "ports": "1*p0", "TP_loop": "1.00"},
        }
    }
    source = SourceVersion(source="t", version="t", fetched_at="2025-01-01", url="test://")
    build_sqlite(
        Catalog(intrinsics=[], instructions=[add], sources=[source], generated_at="2025-01-01"),
        tmp_path / "a.db",
    )
    monkeypatch.setattr("simdref.asm_identity._tool_path", lambda *args: None)
    monkeypatch.setattr(cli, "ensure_runtime", lambda: None)
    monkeypatch.setattr(cli, "SQLITE_PATH", tmp_path / "a.db")
    (tmp_path / "runs").write_text("10 5\n")
    (tmp_path / "bad").write_text("10\n")

    def run(*args, text=".L2:\n\taddq %rcx, %rax\n\tjne .L2\n"):
        return CliRunner().invoke(cli.app, ["llm", "asm", "-", *args], input=text)

    result = run("--arch", "sapphire-rapids")
    assert result.exit_code == 0, result.output
    assert (
        "loop 2-3: 2 instructions" in result.output
        and "at least 3 cycles for the longest dependency chain" in result.output
    )
    assert "code for EMR" in result.output
    (loop,) = json.loads(run("--arch", "EMR", "-F", "json").stdout)["loops"]
    assert (loop["first"], loop["chain_least_cycles"]) == ("2", 3)
    listing = "  10:\t48 01 c8\tadd %rcx,%rax\n  13:\t75 fb\tjne 10 <f>\n"
    assert (
        "loop 10-13" in run("--arch", "EMR", "--runs", str(tmp_path / "runs"), text=listing).output
    )
    for args, message in (
        (["--arch", "neoverse-n1"], "takes an x86 core"),
        (["--arch", "EMR", "-F", "xml"], "takes text or json"),
        (["--arch", "EMR", "--runs", str(tmp_path / "runs")], "no address of --runs"),
        (["--arch", "EMR", "--runs", str(tmp_path / "bad")], "lines of `ADDRESS COUNT`"),
    ):
        assert run(*args).exit_code == cli.LLM_EXIT_USAGE and message in run(*args).output
    assert run("--arch", "EMR", text="\n").exit_code == cli.LLM_EXIT_NO_MATCH
    assert "no loop" in run("--arch", "EMR", text="\taddq %rcx, %rax\n").output


if __name__ == "__main__":
    unittest.main()
