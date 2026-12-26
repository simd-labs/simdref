"""The keys that the footer names work from the results list and the detail pane."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

pytest.importorskip("textual")

from textual.widgets import Input, ListView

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
