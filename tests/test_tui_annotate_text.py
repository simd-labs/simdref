"""The Annotate tab shows, pins and copies the text that the annotator made."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

pytest.importorskip("textual")

from textual.widgets import Label, Select, Static

from simdref.storage import SQLITE_PATH, sqlite_schema_is_current
from simdref.tui import SimdrefApp

pytestmark = pytest.mark.skipif(
    not (SQLITE_PATH.exists() and sqlite_schema_is_current()), reason="catalog required"
)


def test_memory_operands_stay_and_copy_returns_the_shown_text():
    asm = "mov eax, [rax]\nadd eax, 1 # [/rdi] [bold]note\n"

    async def scenario():
        app = SimdrefApp(initial_view="annotate", initial_asm=asm)
        copied: list[str] = []
        with patch.object(
            SimdrefApp, "_copy_to_clipboard", lambda _self, text: copied.append(text)
        ):
            async with app.run_test(size=(160, 40)) as pilot:
                await pilot.pause(0.6)
                shown = str(app.query_one("#ann-output", Static).visual)
                assert "mov eax, [rax]   # " in shown
                assert "# [/rdi] [bold]note" in shown
                app.query_one("#ann-output").focus()
                await pilot.press("ctrl+c")
                assert copied == [shown]

    asyncio.run(scenario())


def test_isa_select_pins_the_family():
    async def scenario():
        app = SimdrefApp(initial_view="annotate", initial_asm="vaddps ymm0, ymm1, ymm2\n")
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause(0.6)
            assert app._annotate_options()[0].isa == "x86"
            app.query_one("#ann-isa", Select).value = "arm"
            await pilot.pause(0.6)
            assert app._annotate_options()[0].isa == "arm"
            app.query_one("#ann-isa", Select).value = ""
            await pilot.pause(0.6)
            assert app._annotate_options()[0].isa == "auto"

    asyncio.run(scenario())


def test_status_counts_the_statements_of_an_arm_file():
    asm = "add x0, x1, x2; ret\nnotaninsn x0\n"

    async def scenario():
        app = SimdrefApp(initial_view="annotate", initial_asm=asm)
        async with app.run_test(size=(160, 40)) as pilot:
            app.query_one("#ann-isa", Select).value = "arm"
            await pilot.pause(0.6)
            status = str(app.query_one("#ann-status", Label).visual)
            assert status == "annotated 2 / 3  (1 unknown)"

    asyncio.run(scenario())
