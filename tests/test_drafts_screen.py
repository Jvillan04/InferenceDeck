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


# -- launches -------------------------------------------------------------------------

import time  # noqa: E402

import pytest  # noqa: E402

from inferencedeck import launcher  # noqa: E402
from inferencedeck.resources import RunSpec  # noqa: E402


@pytest.fixture
def fake_docker(monkeypatch):
    """Let plain shell scripts stand in for `docker run` drafts."""
    monkeypatch.setattr(launcher.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(launcher, "parse_docker_run", lambda text: RunSpec(name="qwen4", image="lmsysorg/sglang:qwen4"))


def slow_launch(marker, seconds=1.5, lines=3000):
    """Mimics a long image pull: lots of progress output, then the container gets 'created'."""
    return (f"for i in $(seq 1 {lines}); do echo \"layer$i: Downloading [=====>    ] 1.2GB/4GB\"; done; "
            f"echo pulled; sleep {seconds}; touch {marker}\n")


async def open_drafts_and_launch(app, pilot):
    await pilot.press("d")
    assert await wait_for(pilot, lambda: isinstance(app.screen, DraftsScreen))
    await pilot.pause(0.3)
    await pilot.press("ctrl+l")
    assert isinstance(app.screen, ConfirmScreen)
    await pilot.press("y")
    await pilot.pause(0.3)


async def test_launch_keeps_running_after_leaving_drafts(store, fake_docker, tmp_path):
    marker = tmp_path / "created"
    draft = store.create("Qwen4-35B", "run", slow_launch(marker, seconds=0.5))
    app = make_app(FakeBackend([]), store)
    async with app.run_test() as pilot:
        await open_drafts_and_launch(app, pilot)
        await pilot.press("escape")  # leave while it is still "pulling"
        assert await wait_for(pilot, lambda: not isinstance(app.screen, DraftsScreen))
        assert "launching Qwen4-35B" in str(app.query_one("#sidebar-status").render())
        assert await wait_for(pilot, lambda: marker.exists(), timeout=10)
        assert await wait_for(pilot, lambda: not app.launch.running)
        assert [l.exit_code for l in store.launches(draft.id)] == [0]
        assert "launched Qwen4-35B" in str(app.query_one("#sidebar-status").render())


async def test_reopening_drafts_shows_running_launch(store, fake_docker, tmp_path):
    store.create("Qwen4-35B", "run", slow_launch(tmp_path / "created", seconds=3))
    app = make_app(FakeBackend([]), store)
    async with app.run_test() as pilot:
        await open_drafts_and_launch(app, pilot)
        await pilot.press("escape")
        await wait_for(pilot, lambda: not isinstance(app.screen, DraftsScreen))
        await pilot.press("d")
        assert await wait_for(pilot, lambda: isinstance(app.screen, DraftsScreen))
        await pilot.pause(0.5)
        log_lines = app.screen.query_one("#launch-log").lines
        assert any("pulled" in line for line in log_lines)  # output from before we left
        assert "launching Qwen4-35B" in str(app.screen.query_one("#launch-status").render())
        await pilot.press("ctrl+l", "y")  # a second launch is refused while one runs
        await pilot.pause(0.3)
        assert sum(1 for line in app.screen.query_one("#launch-log").lines if line.startswith("▶")) == 1
        app.abort_launch()


async def test_quit_during_launch_asks_first(store, fake_docker, tmp_path):
    marker = tmp_path / "created"
    store.create("Qwen4-35B", "run", slow_launch(marker, seconds=1.5))
    app = make_app(FakeBackend([]), store)
    async with app.run_test() as pilot:
        await open_drafts_and_launch(app, pilot)
        await pilot.press("escape")
        await wait_for(pilot, lambda: not isinstance(app.screen, DraftsScreen))
        await pilot.press("q")
        assert isinstance(app.screen, ConfirmScreen)
        await pilot.press("n")  # keep going
        await pilot.pause(0.2)
        assert app.is_running and app.launch.running
        await pilot.press("q", "y")  # quit anyway: the launch is stopped
        await pilot.pause(0.3)
    time.sleep(2)
    assert not marker.exists()


def rendered_text(renderable) -> str:
    """Plain text of a Rich renderable, e.g. the Details table."""
    from rich.console import Console

    console = Console(width=120, record=True)
    console.print(renderable)
    return console.export_text()


def pull_then_create(marker, seconds=2.0):
    """docker-pull-like progress for three layers (two done), a pause, then the container 'exists'."""
    return ("echo \"Unable to find image 'lmsysorg/sglang:qwen4' locally\"; "
            "for l in aaaaaaaaaaa1 aaaaaaaaaaa2 aaaaaaaaaaa3; do echo \"$l: Pulling fs layer\"; done; "
            "echo 'aaaaaaaaaaa1: Pull complete'; echo 'aaaaaaaaaaa2: Already exists'; "
            f"sleep {seconds}; touch {marker}\n")


async def test_launching_container_shows_as_placeholder_row(store, fake_docker, tmp_path):
    from .conftest import make_attrs
    from inferencedeck.app import LAUNCH_ID, ContainerItem

    marker = tmp_path / "created"
    store.create("Qwen4-35B", "run", pull_then_create(marker))
    backend = FakeBackend([make_attrs("vllm-old", "vllm/vllm-openai", state="exited")])
    app = make_app(backend, store)
    rows = lambda: [(i.container_id, i.info.name, str(i.label.render())) for i in app.list_view.query(ContainerItem)]  # noqa: E731
    async with app.run_test() as pilot:
        await open_drafts_and_launch(app, pilot)
        await pilot.press("escape")
        assert await wait_for(pilot, lambda: rows() and rows()[0][0] == LAUNCH_ID)
        assert await wait_for(pilot, lambda: "pulling image · 2/3 layers" in rows()[0][2])
        assert rows()[0][1] == "qwen4"  # the --name from the draft
        app.list_view.index = 0
        await pilot.pause(0.3)
        assert "pulling image" in rendered_text(app.query_one("#details").content)
        await pilot.press("t", "x", "e")  # nothing to stop/remove/save yet
        await pilot.pause(0.2)
        assert type(app.screen).__name__ == "Screen" and backend.calls == []

        assert await wait_for(pilot, lambda: marker.exists(), timeout=10)
        backend.add(make_attrs("qwen4", "lmsysorg/sglang:qwen4"))  # docker created the container
        assert await wait_for(pilot, lambda: not app.launch.running and LAUNCH_ID not in [r[0] for r in rows()]
                              and not app._scan_running)
        assert app.highlighted_info().name == "qwen4"  # cursor moved from the placeholder to the container
