"""Launch drafts by shelling out to the docker CLI, so commands run exactly as written."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .drafts import Draft
from .compose import load_compose_services
from .resources import parse_docker_run, spec_from_compose_service, split_command


class LaunchError(RuntimeError):
    """A draft can't be launched (empty, unknown kind, docker CLI missing...)."""
    pass


@dataclass
class LaunchPlan:
    """The exact command to run for a draft, plus warnings and temp-file cleanup."""
    argv: list[str]
    cwd: str | None
    warnings: list[str]
    cleanup: Callable[[], None] = lambda: None

    @property
    def display(self) -> str:
        """Short form of the command for the launch log."""
        return " ".join(self.argv) if self.argv[:2] != ["/bin/sh", "-c"] else "sh -c <draft>"


def compose_command(docker_bin: str | None = None) -> list[str]:
    """``docker compose`` (v2 plugin) or the legacy ``docker-compose`` binary."""
    docker_bin = docker_bin or shutil.which("docker")
    if docker_bin:
        try:
            subprocess.run([docker_bin, "compose", "version"], capture_output=True, check=True, timeout=10)
            return [docker_bin, "compose"]
        except (OSError, subprocess.SubprocessError):
            pass
    legacy = shutil.which("docker-compose")
    if legacy:
        return [legacy]
    raise LaunchError("Neither 'docker compose' nor 'docker-compose' is available.")


def plan_launch(draft: Draft, *, compose_cmd: list[str] | None = None) -> LaunchPlan:
    """Turn a draft into a LaunchPlan: `sh -c <body>` for run drafts, `docker compose up -d` for compose."""
    warnings: list[str] = []
    cwd = draft.working_dir if draft.working_dir and os.path.isdir(draft.working_dir) else None
    if draft.working_dir and cwd is None:
        warnings.append(f"working dir {draft.working_dir} does not exist; relative paths may break.")

    if draft.kind == "run":
        if not draft.body.strip():
            raise LaunchError("Draft is empty.")
        if shutil.which("docker") is None:
            raise LaunchError("docker CLI not found on PATH.")
        if parse_docker_run(draft.body) is None:
            warnings.append("draft does not look like a 'docker run' command; running it anyway.")
        elif not any(t in ("-d", "--detach") or (t.startswith("-") and not t.startswith("--") and "d" in t)
                     for t in split_command(draft.body)):
            warnings.append("no -d/--detach: the command will block until the container exits.")
        return LaunchPlan(["/bin/sh", "-c", draft.body], cwd, warnings)

    if draft.kind == "compose":
        cmd = compose_cmd or compose_command()
        tmpdir = tempfile.mkdtemp(prefix="inferencedeck-")
        compose_file = Path(tmpdir) / "compose.yaml"
        compose_file.write_text(draft.body)
        project_dir = cwd or os.getcwd()
        if not draft.working_dir:
            warnings.append(f"no working dir set; relative paths resolve against {project_dir}.")
        return LaunchPlan(
            [*cmd, "-f", str(compose_file), "--project-directory", project_dir, "up", "-d"],
            project_dir,
            warnings,
            cleanup=lambda: shutil.rmtree(tmpdir, ignore_errors=True),
        )

    raise LaunchError(f"Unknown draft kind: {draft.kind}")


def run_plan(
    plan: LaunchPlan,
    on_line: Callable[[str], None],
    on_start: Callable[[subprocess.Popen], None] | None = None,
) -> int:
    """Run synchronously, streaming merged stdout/stderr lines to ``on_line``.

    ``on_start`` receives the process so the caller can terminate it.
    """
    try:
        proc = subprocess.Popen(
            plan.argv,
            cwd=plan.cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=os.environ.copy(),
        )
    except OSError as exc:
        on_line(f"failed to start: {exc}")
        plan.cleanup()
        return 127
    if on_start is not None:
        on_start(proc)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            on_line(line.rstrip("\n"))
        return proc.wait()
    finally:
        plan.cleanup()


def format_elapsed(seconds: float) -> str:
    """Short elapsed time: '45s', '3m 07s', '1h 02m'."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


# "a1b2c3d4e5f6: Pull complete" lines that docker prints while pulling an image without a TTY.
_LAYER_RE = re.compile(r"^([0-9a-f]{12}): (.+?)\s*$")
_CONTAINER_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_LAYER_DONE = {"Pull complete", "Already exists"}


def describe_draft(draft: Draft) -> tuple[str | None, str | None]:
    """Container name and image a draft will create, if they can be read from it."""
    try:
        if draft.kind == "run":
            spec = parse_docker_run(draft.body)
            return (spec.name, spec.image) if spec else (None, None)
        for name, svc in load_compose_services(draft.body).items():
            spec = spec_from_compose_service(name, svc)
            if spec.image or spec.name:
                return spec.name, spec.image
    except ValueError:
        pass
    return None, None


@dataclass
class LaunchState:
    """A draft launch in progress (or just finished), owned by the app so it outlives the drafts screen."""

    draft_id: int
    draft_name: str
    started: float = field(default_factory=time.monotonic)
    header: list[str] = field(default_factory=list)  # the command and warnings, always kept
    lines: deque = field(default_factory=lambda: deque(maxlen=1500))  # latest output (fits the 2000-line log)
    proc: Any = None
    exit_code: int | None = None
    finished: float | None = None
    container_name: str | None = None
    image: str | None = None
    phase: str = "starting"
    layers: dict[str, str] = field(default_factory=dict)  # layer id -> latest docker pull status

    def observe(self, line: str) -> None:
        """Track the launch's phase and image-pull progress from a line of docker output."""
        text = line.strip()
        layer = _LAYER_RE.match(text)
        if layer and not _CONTAINER_ID_RE.match(text):
            self.layers[layer.group(1)] = layer.group(2)
            self.phase = "pulling image"
        elif text.startswith("Unable to find image") or text.startswith("Pulling from"):
            self.phase = "pulling image"
        elif text.startswith("Status: Downloaded newer image") or text.startswith("Status: Image is up to date"):
            self.phase = "creating container"
        elif _CONTAINER_ID_RE.match(text) or re.search(r"Container \S+\s+(Created|Starting|Started)", text):
            self.phase = "container created"

    def progress(self) -> str:
        """Phase plus layer progress, e.g. 'pulling image · 12/31 layers'."""
        if self.phase == "pulling image" and self.layers:
            done = sum(1 for status in self.layers.values() if status in _LAYER_DONE)
            return f"pulling image · {done}/{len(self.layers)} layers"
        return self.phase

    def replay(self) -> list[str]:
        """Header plus the latest output, for a drafts screen opened mid-launch."""
        return [*self.header, *self.lines]

    @property
    def running(self) -> bool:
        return self.exit_code is None

    def elapsed(self) -> str:
        return format_elapsed((self.finished or time.monotonic()) - self.started)

    def short_status(self) -> str:
        """Compact status for the main screen's sidebar."""
        if self.running:
            return f"⏳ launching {self.draft_name}… {self.elapsed()}"
        return f"✔ launched {self.draft_name}" if self.exit_code == 0 else f"✖ launch of {self.draft_name} failed"

    def status(self) -> str:
        """One-line status for the drafts screen and the main status line."""
        if self.running:
            return f"⏳ launching {self.draft_name}… {self.progress()} · {self.elapsed()}"
        if self.exit_code == 0:
            return f"✔ launched {self.draft_name} in {self.elapsed()}"
        return f"✖ launch of {self.draft_name} failed (exit {self.exit_code}) after {self.elapsed()}"

