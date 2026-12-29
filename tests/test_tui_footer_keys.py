"""The keys that the footer names work from the results list and the detail pane."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

pytest.importorskip("textual")

from textual.widgets import Collapsible, Input, ListView, Static

from simdref.storage import SQLITE_PATH, sqlite_schema_is_current
from simdref.tui import SimdrefApp

pytestmark = pytest.mark.skipif(
    not (SQLITE_PATH.exists() and sqlite_schema_is_current()), reason="catalog required"
)


@pytest.mark.parametrize("focus", ["#results-list", "#detail-scroll"])
def test_bound_keys_run_their_action_and_other_keys_refine_the_search(focus):
    async def scenario():
        app = SimdrefApp(initial_query="vpermd")
        copied: list[str] = []
        with patch.object(
            SimdrefApp, "_copy_to_clipboard", lambda _self, text: copied.append(text)
        ):
            async with app.run_test(size=(120, 40)) as pilot:
                await app.workers.wait_for_complete()
                await pilot.pause()
                query = app.query_one("#search-input", Input)
                results = app.query_one("#results-list", ListView)

                async def press(key):
                    app.query_one(focus).focus()
                    await pilot.pause()
                    await pilot.press(key)
                    await app.workers.wait_for_complete()
                    await pilot.pause()

                await press("2")
                assert (query.value, results.index) == ("vpermd", 1)
                await press("c")
                assert query.value == "vpermd" and len(copied) == 1
                await press("f")
                assert query.value == "vpermd" and app._all_expanded
                await press("slash")
                assert query.value == "vpermd" and app.focused is query
                await press("x")
                assert query.value == "vpermdx"
                query.value = "vpermd"
                await press("q")
                assert query.value == "vpermd" and app._exit

    asyncio.run(scenario())


async def _settle(app, pilot):
    await app.workers.wait_for_complete()
    await pilot.pause()


def test_search_tab_actions_do_nothing_on_the_annotate_tab():
    async def scenario():
        app = SimdrefApp(initial_query="vpermd")
        copied: list[str] = []
        with patch.object(
            SimdrefApp, "_copy_to_clipboard", lambda _self, text: copied.append(text)
        ):
            async with app.run_test(size=(120, 40)) as pilot:
                await _settle(app, pilot)
                await pilot.press("ctrl+t")
                await _settle(app, pilot)
                detail = app.query_one("#detail-scroll")
                sections = [s.collapsed for s in app.query(Collapsible)]
                for focus in ("#ann-output", "#ann-output-wrap"):
                    widget = app.query_one(focus)
                    widget.focus()
                    await pilot.press("c", "2", "f", "j", "escape", "x")
                    await _settle(app, pilot)
                    assert app.focused is widget, app.focused
                assert copied == [] and app.query_one("#search-input", Input).value == "vpermd"
                assert [s.collapsed for s in app.query(Collapsible)] == sections
                assert detail.children and app.query_one("#results-list", ListView).index == 0
                assert not {"c", "f", "1-9", "escape"} & set(app.screen.active_bindings)
                await pilot.press("slash")
                await _settle(app, pilot)
                app.query_one("#results-list").focus()
                await pilot.pause()
                assert {"c", "f", "escape"} <= set(app.screen.active_bindings)

    asyncio.run(scenario())


@pytest.mark.parametrize("size", [(40, 15), (80, 24)])
def test_results_and_detail_keep_a_row_on_a_short_terminal(size):
    async def scenario():
        app = SimdrefApp(initial_query="vaddps")
        async with app.run_test(size=size) as pilot:
            await _settle(app, pilot)
            for selector in ("#results-list", "#detail-scroll"):
                assert app.query_one(selector).content_region.height >= 1, selector

    asyncio.run(scenario())


def test_help_screen_fits_80x24_and_names_each_action():
    async def scenario():
        app = SimdrefApp(initial_view="annotate")
        async with app.run_test(size=(80, 24)) as pilot:
            await _settle(app, pilot)
            app.action_show_help()
            await pilot.pause()
            box = app.screen.query_one(Static)
            text = str(box.content)
            assert len(text.split("\n")) <= box.content_region.height, text
            assert "pick(" not in text and "_" not in text.replace("simdref", ""), text
            assert "1-9" in text and "to close" in text

    asyncio.run(scenario())


def test_expand_all_holds_for_the_next_entry():
    async def scenario():
        app = SimdrefApp(initial_query="vaddps")
        async with app.run_test(size=(120, 40)) as pilot:
            await _settle(app, pilot)

            def collapsed():
                return [s.collapsed for s in app.query("#detail-scroll Collapsible")]

            app.query_one("#detail-scroll").focus()
            await pilot.press("f")
            await pilot.press("2")
            await _settle(app, pilot)
            assert collapsed() and not any(collapsed())
            await pilot.press("f")
            assert all(collapsed())
            await pilot.press("1")
            await _settle(app, pilot)
            await pilot.press("f")
            assert not any(collapsed())

    asyncio.run(scenario())
