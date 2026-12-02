"""Check real Windows ConPTY output with a built CLI and app server."""

from collections import deque
import os
from pathlib import Path
from shutil import which
import sys
from threading import Thread
from time import monotonic, sleep

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="requires ConPTY")


def test_steady_composer_and_windows_program_status(tmp_path: Path) -> None:
    from winpty import Backend, PtyProcess

    root = Path(__file__).resolve().parent.parent
    exe = root / "vibe" / "cli-rust" / "target" / "release" / "vibe-rs.exe"
    server = os.environ.get("VIBE_APP_SERVER_BIN") or which("vibe-app-server")
    assert exe.is_file(), "build the release CLI first"
    assert server, "put the app server on PATH or set VIBE_APP_SERVER_BIN"
    home = tmp_path / "vibe-home"
    home.mkdir()
    home.joinpath("config.toml").write_text(
        'active_model = "mistral-medium-3.5"\n'
        "enable_telemetry = false\nenable_update_checks = false\nenable_connectors = false\n"
        "disable_welcome_banner_animation = true\ncursor_blink = false\n"
        '[[providers]]\nname = "mistral"\napi_base = "https://127.0.0.1:1/v1"\n'
        'api_key_env_var = "MISTRAL_API_KEY"\nbackend = "mistral"\n'
        '[[models]]\nname = "mistral-medium-3.5"\n'
        'provider = "mistral"\nalias = "mistral-medium-3.5"\n',
        encoding="utf-8",
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("VIBE_", "MISTRAL_", "OSC7577_"))
    }
    env.update(
        VIBE_HOME=str(home),
        VIBE_APP_SERVER_BIN=server,
        VIBE_TEST_DISABLE_KEYRING="1",
        MISTRAL_API_KEY="conpty-fixture",
    )

    tty = PtyProcess.spawn(
        [str(exe), "--trust"], cwd=str(tmp_path), env=env, dimensions=(40, 140), backend=Backend.ConPTY
    )
    output: deque[tuple[float, str]] = deque(maxlen=4096)

    def read() -> None:
        try:
            while data := tty.read(65536):
                output.append((monotonic(), data))
        except EOFError:
            return

    def data_since(start: float) -> str:
        return "".join(data for at, data in output.copy() if at >= start)

    def wait_for(marker: str, start: float) -> None:
        deadline = monotonic() + 30
        while monotonic() < deadline:
            if marker in data_since(start):
                return
            sleep(0.05)
        pytest.fail(f"missing ConPTY output {marker!r}")

    Thread(target=read, daemon=True).start()
    try:
        wait_for("\x1b]7501;state=idle:app=vibe\x1b\\", 0)
        idle_start = monotonic()
        while monotonic() - idle_start < 3 or data_since(monotonic() - 3):
            assert monotonic() < idle_start + 12, "steady composer never went quiet"
            sleep(0.1)

        start = monotonic()
        tty.write("/config")
        sleep(0.3)
        tty.write("\r")
        wait_for("Search settings", start)
        tty.write("/")
        sleep(0.8)
        start = monotonic()
        sleep(3)
        assert data_since(start).count("\x1b[?2026h") >= 4, "modal caret stopped blinking"
        assert "\x1b]7501;?" not in data_since(0), "Windows sent an OSC query"
    finally:
        tty.terminate(force=True)
