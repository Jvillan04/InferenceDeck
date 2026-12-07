"""Drafts screen: deleting drafts and key handling."""

from inferencedeck.screens import ConfirmScreen, DraftsScreen

from .conftest import FakeBackend
from .test_app import make_app, wait_for


def footer_actions(screen):
    return {b.binding.action for b in screen.active_bindings.values() if b.binding.show and b.enabled}


async def test_delete_draft_from_list(store):
    keep = store.create("keep-me", "run", "docker run -d a\n")
    store.create("drop-me", "run", "docker run -d b\n")
    app = make_app(FakeBackend([]), store)
    async with app.run_test() as pilot:
        await pilot.press("d")
        assert await wait_for(pilot, lambda: isinstance(app.screen, DraftsScreen))
        screen = app.screen
        await pilot.pause(0.3)
        await screen.reload_list(select_id=store.get_by_name("drop-me").id)
        screen.query_one("#draft-list").focus()
        await pilot.pause(0.1)
        assert "delete" in footer_actions(screen)  # visible in the footer while the list has focus
        await pilot.press("x")
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("y")
        assert await wait_for(pilot, lambda: [d.name for d in store.list_drafts()] == ["keep-me"])
        assert store.revisions(keep.id)


async def test_x_and_delete_edit_text_in_draft_editor(store):
    draft = store.create("d1", "run", "docker run -d img\n")
    app = make_app(FakeBackend([]), store)
    async with app.run_test() as pilot:
        await pilot.press("d")
        assert await wait_for(pilot, lambda: isinstance(app.screen, DraftsScreen))
        screen = app.screen
        await pilot.pause(0.3)
        editor = screen.query_one("#editor")
        editor.focus()
        await pilot.pause(0.1)
        assert "delete" not in footer_actions(screen)
        await pilot.press("x", "x", "left", "delete")
        await pilot.pause(0.2)
        assert isinstance(app.screen, DraftsScreen)  # no confirm dialog
        assert editor.text.startswith("x") and store.get(draft.id) is not None


async def test_delete_draft_in_command_palette(store):
    app = make_app(FakeBackend([]), store)
    async with app.run_test() as pilot:
        await pilot.press("d")
        assert await wait_for(pilot, lambda: isinstance(app.screen, DraftsScreen))
        titles = [c.title for c in app.get_system_commands(app.screen)]
        assert "Delete draft" in titles
        assert "Delete draft" not in [c.title for c in app.get_system_commands(app.screen_stack[0])]
