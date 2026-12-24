# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2024-2026 Metixel Photoframe Contributors
"""Tests for the libmpv embedded-player adapter (``LibMpvVideoPlayer``).

A fake ``mpv`` module stands in for python-mpv, so these tests need neither
libmpv nor a GL context.  They cover option setup, the fit/matte mapping,
the "first real frame" gate (mpv flags redraws before any video frame
exists), end-of-file and error reporting, and the factory's fallbacks.
"""

from __future__ import annotations

import sys
import types
from typing import Any
from unittest import mock

import pytest

from metixel.shared import adapters
from metixel.shared.adapters import LibMpvVideoPlayer, create_libmpv_player, libmpv_available
from metixel.shared.ports import EmbeddedVideoPlayer


class FakeMPV:
    instances: list[FakeMPV] = []
    reject_profile = False
    known_options: set[str] = {"background"}  # mpv 0.37 naming by default

    def __init__(self, **options: Any) -> None:
        if FakeMPV.reject_profile and "profile" in options:
            raise ValueError("unknown profile")
        self.options = options
        self.props: dict[str, Any] = {}
        self.commands: list[tuple[str, ...]] = []
        self.observers: dict[str, Any] = {}
        self.event_cbs: dict[str, Any] = {}
        self.time_pos: float | None = None
        self.terminated = False
        FakeMPV.instances.append(self)

    def __setitem__(self, name: str, value: Any) -> None:
        if name in ("background", "background-color") and name not in FakeMPV.known_options:
            raise AttributeError(name)
        self.props[name] = value

    def command(self, *args: str) -> None:
        self.commands.append(args)

    def observe_property(self, name: str, cb: Any) -> None:
        self.observers[name] = cb

    def event_callback(self, name: str):
        def register(fn):
            self.event_cbs[name] = fn
            return fn

        return register

    def terminate(self) -> None:
        self.terminated = True


class FakeRenderContext:
    def __init__(self, mpv: FakeMPV, api_type: str, **kwargs: Any) -> None:
        self.mpv = mpv
        self.api_type = api_type
        self.kwargs = kwargs
        self.updates: list[bool] = []
        self.renders: list[dict[str, Any]] = []
        self.freed = False

    def update(self) -> bool:
        return self.updates.pop(0) if self.updates else False

    def render(self, **kwargs: Any) -> None:
        self.renders.append(kwargs)

    def free(self) -> None:
        self.freed = True


@pytest.fixture
def fake_mpv(monkeypatch):
    module = types.ModuleType("mpv")
    module.MPV = FakeMPV  # type: ignore[attr-defined]
    module.MpvRenderContext = FakeRenderContext  # type: ignore[attr-defined]
    module.MpvGlGetProcAddressFn = lambda fn: fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mpv", module)
    FakeMPV.instances = []
    FakeMPV.reject_profile = False
    FakeMPV.known_options = {"background"}
    return module


def _player(**kwargs: Any) -> LibMpvVideoPlayer:
    return LibMpvVideoPlayer(lambda name: 0x1000, **kwargs)


def _ctx(player: LibMpvVideoPlayer) -> FakeRenderContext:
    ctx = player._ctx
    assert isinstance(ctx, FakeRenderContext)
    return ctx


class TestSetup:
    def test_satisfies_port(self, fake_mpv):
        assert isinstance(_player(), EmbeddedVideoPlayer)

    def test_options_match_vlc_behaviour(self, fake_mpv):
        _player(hwdec="drm", profile="fast")
        opts = FakeMPV.instances[0].options
        assert opts["vo"] == "libmpv"
        assert opts["audio"] == "no"  # silent, like VLC --no-audio
        assert opts["keep_open"] == "yes"  # hold the last frame
        assert opts["hwdec"] == "drm"
        assert opts["profile"] == "fast"

    def test_empty_hwdec_means_software(self, fake_mpv):
        _player(hwdec="")
        assert FakeMPV.instances[0].options["hwdec"] == "no"

    def test_unknown_profile_is_dropped_not_fatal(self, fake_mpv):
        FakeMPV.reject_profile = True
        _player(profile="fast")
        assert "profile" not in FakeMPV.instances[-1].options

    def test_render_context_gets_gl_resolver(self, fake_mpv):
        p = _player()
        resolver = _ctx(p).kwargs["opengl_init_params"]["get_proc_address"]
        assert resolver(None, b"glGetString") == 0x1000
        assert _ctx(p).api_type == "opengl"


class TestLoad:
    @pytest.mark.parametrize(
        ("fit", "panscan", "keepaspect"),
        [("contain", 0.0, True), ("cover", 1.0, True), ("fill", 0.0, False)],
    )
    def test_fit_mode_mapping(self, fake_mpv, fit, panscan, keepaspect):
        p = _player()
        p.load("/v.mp4", fit_mode=fit, background=(0, 0, 0))
        props = FakeMPV.instances[0].props
        assert props["panscan"] == panscan
        assert props["keepaspect"] is keepaspect

    def test_background_uses_old_option_name_on_mpv_037(self, fake_mpv):
        p = _player()
        p.load("/v.mp4", fit_mode="contain", background=(10, 20, 300))
        assert FakeMPV.instances[0].props["background"] == "#0A14FF"

    def test_background_prefers_new_option_name(self, fake_mpv):
        FakeMPV.known_options = {"background-color"}
        p = _player()
        p.load("/v.mp4", fit_mode="contain", background=(255, 0, 0))
        assert FakeMPV.instances[0].props["background-color"] == "#FF0000"

    def test_load_replaces_and_unpauses(self, fake_mpv):
        p = _player()
        p.load("/v.mp4", fit_mode="contain", background=(0, 0, 0))
        mpv = FakeMPV.instances[0]
        assert mpv.commands[-1] == ("loadfile", "/v.mp4", "replace")
        assert mpv.props["pause"] is False


class TestFirstFrameGate:
    def _loaded(self) -> LibMpvVideoPlayer:
        p = _player()
        p.load("/v.mp4", fit_mode="contain", background=(0, 0, 0))
        return p

    def test_nothing_drawn_before_load(self, fake_mpv):
        p = _player()
        _ctx(p).updates = [True]
        assert p.render(100, 50) is False

    def test_redraw_flag_without_playback_position_is_ignored(self, fake_mpv):
        """mpv paints only its background before the first video frame."""
        p = self._loaded()
        _ctx(p).updates = [True]
        assert p.render(100, 50) is False
        assert p.started is False
        assert _ctx(p).renders == []

    def test_pending_frame_drawn_once_position_known(self, fake_mpv):
        p = self._loaded()
        mpv = FakeMPV.instances[0]
        _ctx(p).updates = [True]
        assert p.render(100, 50) is False  # flag consumed, no position yet
        mpv.time_pos = 0.0
        assert p.render(100, 50) is True  # pending frame now drawn
        assert p.started is True

    def test_started_player_redraws_every_call(self, fake_mpv):
        """pi3d clears the buffer each frame, so the frame is re-rendered."""
        p = self._loaded()
        FakeMPV.instances[0].time_pos = 0.0
        _ctx(p).updates = [True]
        p.render(100, 50)
        assert p.render(100, 50) is True
        assert len(_ctx(p).renders) == 2

    def test_default_framebuffer_is_flipped(self, fake_mpv):
        p = self._loaded()
        FakeMPV.instances[0].time_pos = 1.0
        _ctx(p).updates = [True]
        p.render(640, 480, 0)
        assert _ctx(p).renders[-1] == {
            "opengl_fbo": {"fbo": 0, "w": 640, "h": 480},
            "flip_y": True,
        }

    def test_reload_resets_started(self, fake_mpv):
        p = self._loaded()
        FakeMPV.instances[0].time_pos = 1.0
        _ctx(p).updates = [True]
        p.render(10, 10)
        p.load("/w.mp4", fit_mode="contain", background=(0, 0, 0))
        assert p.started is False

    def test_stop_resets_and_stops_mpv(self, fake_mpv):
        p = self._loaded()
        p.stop()
        assert p.started is False
        assert FakeMPV.instances[0].commands[-1] == ("stop",)
        assert p.render(10, 10) is False


class TestEndOfFile:
    def test_eof_property_finishes(self, fake_mpv):
        p = _player()
        p.load("/v.mp4", fit_mode="contain", background=(0, 0, 0))
        FakeMPV.instances[0].observers["eof-reached"]("eof-reached", True)
        assert p.finished is True and p.failed is False

    def test_eof_cleared_by_next_load(self, fake_mpv):
        p = _player()
        FakeMPV.instances[0].observers["eof-reached"]("eof-reached", True)
        p.load("/v.mp4", fit_mode="contain", background=(0, 0, 0))
        assert p.finished is False

    @pytest.mark.parametrize("reason", [4, "ERROR", "error"])
    def test_end_file_error_fails(self, fake_mpv, reason):
        p = _player()
        event = types.SimpleNamespace(data=types.SimpleNamespace(reason=reason))
        FakeMPV.instances[0].event_cbs["end-file"](event)
        assert p.failed is True and p.finished is True

    def test_normal_end_file_is_not_failure(self, fake_mpv):
        p = _player()
        event = types.SimpleNamespace(data=types.SimpleNamespace(reason=0))
        FakeMPV.instances[0].event_cbs["end-file"](event)
        assert p.failed is False


class TestControls:
    def test_pause(self, fake_mpv):
        p = _player()
        p.set_paused(True)
        assert FakeMPV.instances[0].props["pause"] is True

    def test_close_frees_context_then_mpv(self, fake_mpv):
        p = _player()
        p.close()
        assert _ctx(p).freed is True
        assert FakeMPV.instances[0].terminated is True


class TestFactory:
    def test_returns_none_when_libmpv_missing(self, fake_mpv):
        with mock.patch.object(adapters, "libmpv_available", return_value=False):
            assert create_libmpv_player(lambda n: 1) is None

    def test_returns_none_when_construction_fails(self, fake_mpv):
        with (
            mock.patch.object(adapters, "libmpv_available", return_value=True),
            mock.patch.object(adapters, "LibMpvVideoPlayer", side_effect=OSError("no GL")),
        ):
            assert create_libmpv_player(lambda n: 1) is None

    def test_builds_player_when_available(self, fake_mpv):
        with mock.patch.object(adapters, "libmpv_available", return_value=True):
            player = create_libmpv_player(lambda n: 1, hwdec="no", profile="")
        assert isinstance(player, LibMpvVideoPlayer)
        assert "profile" not in FakeMPV.instances[-1].options

    def test_availability_requires_python_module_and_library(self):
        with mock.patch("importlib.util.find_spec", return_value=None):
            assert libmpv_available() is False
        with (
            mock.patch("importlib.util.find_spec", return_value=object()),
            mock.patch("ctypes.util.find_library", return_value=None),
        ):
            assert libmpv_available() is False
        with (
            mock.patch("importlib.util.find_spec", return_value=object()),
            mock.patch("ctypes.util.find_library", return_value="libmpv.so.2"),
        ):
            assert libmpv_available() is True
