# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2024-2026 Metixel Photoframe Contributors
"""Tests for drawing frames only when the picture changes.

A still slide does not need redrawing 30 times a second.  The renderer
draws and presents frames while something animates (transitions, embedded
video, boot screen, message slide-ins) or the still picture changed, and
otherwise keeps the last frame on screen while the slideshow logic keeps
running.  These tests cover:

- the per-frame decision (``FrontendRenderer._should_draw_frame``);
- the no-draw proxy used for logic-only ticks;
- the loop contract with the backend: idle iterations never call
  ``loop_running()`` (which in pi3d presents a cleared buffer);
- the engine and overlay hooks the decision is built from.
"""

from __future__ import annotations

import time
from pathlib import Path
from unittest import mock

import pytest
from PIL import Image

from metixel.frontend.overlay.layer import OverlayLayer
from metixel.frontend.overlay.manager import OverlayManager
from metixel.frontend.overlay.message_layer import SLIDE_IN_MS, SLIDE_OUT_MS, MessageLayer
from metixel.frontend.presentation.engine import PresentationEngine
from metixel.frontend.renderer import FrontendRenderer, _NoDrawBackend
from metixel.shared.config import Config
from metixel.shared.models import MediaItem, MediaType


@pytest.fixture
def renderer(tmp_path: Path, monkeypatch) -> FrontendRenderer:
    monkeypatch.setenv("METIXEL_RUN_DIR", str(tmp_path / "run"))
    config_path = tmp_path / "config.json"
    Config().save(config_path)
    r = FrontendRenderer(config_path=config_path)
    r._ipc_server = mock.MagicMock()
    backend = mock.MagicMock()
    backend.supports_idle_frames = True
    r._backend = backend
    presentation = mock.MagicMock()
    presentation.needs_continuous_redraw.return_value = False
    presentation.scene_signature.return_value = ("still",)
    r._presentation = presentation
    overlay = mock.MagicMock()
    overlay.needs_redraw.return_value = False
    r._overlay = overlay
    return r


def _settle(r: FrontendRenderer, now: float) -> None:
    """Pretend a frame of the current scene was just drawn at *now*."""
    r._note_frame_drawn(now)


# ---------------------------------------------------------------------------
# The decision
# ---------------------------------------------------------------------------


class TestShouldDrawFrame:
    def test_first_frame_is_always_drawn(self, renderer):
        assert renderer._should_draw_frame(time.monotonic()) is True

    def test_unchanged_scene_is_not_redrawn(self, renderer):
        now = time.monotonic()
        _settle(renderer, now)
        assert renderer._should_draw_frame(now + 0.1) is False

    def test_scene_change_is_drawn(self, renderer):
        now = time.monotonic()
        _settle(renderer, now)
        renderer._presentation.scene_signature.return_value = ("next slide",)
        assert renderer._should_draw_frame(now + 0.1) is True

    def test_transitions_and_video_draw_every_frame(self, renderer):
        now = time.monotonic()
        _settle(renderer, now)
        renderer._presentation.needs_continuous_redraw.return_value = True
        assert renderer._should_draw_frame(now + 0.01) is True

    def test_animating_overlay_draws_every_frame(self, renderer):
        now = time.monotonic()
        _settle(renderer, now)
        renderer._overlay.needs_redraw.return_value = True
        assert renderer._should_draw_frame(now + 0.01) is True

    def test_safety_refresh_after_idle_interval(self, renderer):
        renderer._config.update("display", {"idle_refresh_seconds": 2.0})
        now = time.monotonic()
        _settle(renderer, now)
        assert renderer._should_draw_frame(now + 1.9) is False
        assert renderer._should_draw_frame(now + 2.0) is True

    def test_zero_refresh_disables_safety_redraw(self, renderer):
        renderer._config.update("display", {"idle_refresh_seconds": 0})
        now = time.monotonic()
        _settle(renderer, now)
        assert renderer._should_draw_frame(now + 3600) is False

    def test_bad_refresh_value_uses_default(self, renderer):
        renderer._config.update("display", {"idle_refresh_seconds": "soon"})
        now = time.monotonic()
        _settle(renderer, now)
        assert renderer._should_draw_frame(now + 0.5) is False
        assert renderer._should_draw_frame(now + 1.0) is True

    def test_forced_redraw_after_config_reload(self, renderer):
        now = time.monotonic()
        _settle(renderer, now)
        renderer._force_redraw = True
        assert renderer._should_draw_frame(now + 0.1) is True

    def test_disabled_by_config_draws_every_frame(self, renderer):
        renderer._config.update("display", {"redraw_on_change": False})
        now = time.monotonic()
        _settle(renderer, now)
        assert renderer._should_draw_frame(now + 0.01) is True

    def test_backend_without_idle_support_draws_every_frame(self, renderer):
        renderer._backend.supports_idle_frames = False
        now = time.monotonic()
        _settle(renderer, now)
        assert renderer._should_draw_frame(now + 0.01) is True


# ---------------------------------------------------------------------------
# Logic-only ticks
# ---------------------------------------------------------------------------


class TestNoDrawBackend:
    def test_draw_calls_are_swallowed(self):
        real = mock.MagicMock()
        proxy = _NoDrawBackend(real)
        for name in ("draw_rect", "draw_image", "draw_crossfade", "draw_text", "clear_depth"):
            getattr(proxy, name)(1, 2, 3)
            getattr(real, name).assert_not_called()
        assert proxy.draw_embedded_video(object()) is False
        real.draw_embedded_video.assert_not_called()

    def test_never_presents(self):
        real = mock.MagicMock()
        assert _NoDrawBackend(real).loop_running() is True
        real.loop_running.assert_not_called()

    def test_texture_work_reaches_real_backend(self):
        real = mock.MagicMock()
        real.width = 1280
        proxy = _NoDrawBackend(real)
        proxy.load_texture("x.jpg")
        proxy.flush_gpu()
        real.load_texture.assert_called_once_with("x.jpg")
        real.flush_gpu.assert_called_once()
        assert proxy.width == 1280

    def test_tick_runs_logic_through_proxy_and_restores_backend(self, renderer):
        real = mock.MagicMock()
        renderer._presentation._backend = real
        seen: list[object] = []
        renderer._presentation.render.side_effect = lambda: seen.append(
            renderer._presentation._backend
        )

        renderer._tick_without_drawing()

        assert isinstance(seen[0], _NoDrawBackend)
        assert renderer._presentation._backend is real
        renderer._overlay.update.assert_called()  # message timers keep running
        renderer._overlay.draw.assert_not_called()

    def test_tick_restores_backend_when_render_raises(self, renderer):
        real = mock.MagicMock()
        renderer._presentation._backend = real
        renderer._presentation.render.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError):
            renderer._tick_without_drawing()
        assert renderer._presentation._backend is real


# ---------------------------------------------------------------------------
# Loop contract with the backend
# ---------------------------------------------------------------------------


class _RecordingBackend:
    """Backend fake that logs loop_running / draws / wait_idle in order."""

    supports_idle_frames = True
    width = 1920
    height = 1080

    def __init__(self, iterations: int) -> None:
        self.log: list[str] = []
        self._left = iterations

    def _tick(self) -> bool:
        self._left -= 1
        return self._left >= 0

    def loop_running(self) -> bool:
        self.log.append("present")
        return self._tick()

    def wait_idle(self, seconds: float) -> bool:
        self.log.append("idle")
        return self._tick()

    def swap_buffers(self) -> None:
        pass

    def clear_depth(self) -> None:
        pass

    def __getattr__(self, name: str):
        return mock.MagicMock()


class TestLoopContract:
    def _run(self, renderer: FrontendRenderer, backend: _RecordingBackend, draws: list[bool]):
        decisions = iter(draws)
        renderer._backend = backend  # type: ignore[assignment]
        renderer._running = True
        presentation = mock.MagicMock()
        presentation._queue_loaded = True
        presentation.render.side_effect = lambda: backend.log.append("draw")
        renderer._presentation = presentation
        renderer._overlay = None
        with (
            mock.patch.object(
                renderer, "_should_draw_frame", side_effect=lambda _n: next(decisions)
            ),
            mock.patch.object(renderer, "_tick_without_drawing"),
            mock.patch.object(renderer, "_load_backend_playlist", return_value=[]),
            mock.patch.object(renderer, "_check_config_changed"),
            mock.patch.object(renderer, "_process_ipc"),
        ):
            renderer._render_loop()
        return backend.log

    def test_idle_iterations_do_not_present(self, renderer):
        """draw → idle → idle → draw: the idle stretch must not call
        loop_running (pi3d would present its cleared back buffer)."""
        backend = _RecordingBackend(iterations=6)
        log = self._run(renderer, backend, [True, False, False, True, False, False])
        # The boot-screen frame is presented first, then the loop starts.
        assert log[:2] == ["present", "present"]
        assert log[2:] == ["draw", "present", "idle", "idle", "draw", "present", "idle"]

    def test_every_drawn_frame_is_presented_by_next_loop(self, renderer):
        backend = _RecordingBackend(iterations=4)
        log = self._run(renderer, backend, [True, True, True, True])
        loop = log[2:]
        assert loop == ["draw", "present", "draw", "present", "draw", "present"]


# ---------------------------------------------------------------------------
# Engine hooks
# ---------------------------------------------------------------------------


def _image(item_id: str, tmp_path: Path) -> MediaItem:
    path = tmp_path / f"{item_id}.jpg"
    Image.new("RGB", (16, 16)).save(path, "JPEG")
    return MediaItem(
        id=item_id,
        original_path=path,
        cached_path=path,
        media_type=MediaType.IMAGE,
        width=1920,
        height=1080,
    )


@pytest.fixture
def engine(tmp_path, monkeypatch) -> PresentationEngine:
    monkeypatch.setenv("METIXEL_RUN_DIR", str(tmp_path / "run"))
    backend = mock.MagicMock()
    backend.width, backend.height = 1920, 1080
    backend.gpu_memory_info.return_value = None
    cfg = Config()
    cfg.update("slideshow", {"shuffle": False, "image_duration_seconds": 10})
    eng = PresentationEngine(cfg, backend)
    eng._queue = [_image("a", tmp_path), _image("b", tmp_path)]
    eng._current_idx = 0
    eng._item_start_time = time.monotonic()
    return eng


class TestEngineHooks:
    def test_still_slide_needs_no_continuous_frames(self, engine):
        assert engine.needs_continuous_redraw() is False

    def test_transition_window_needs_frames(self, engine):
        engine._item_start_time = time.monotonic() - 10.0  # duration reached
        assert engine.needs_continuous_redraw() is True

    def test_frames_start_just_before_transition(self, engine):
        engine._item_start_time = time.monotonic() - 9.9
        assert engine.needs_continuous_redraw() is True

    def test_paused_slideshow_is_static(self, engine):
        engine._item_start_time = time.monotonic() - 60.0
        engine._paused = True
        assert engine.needs_continuous_redraw() is False

    def test_empty_queue_is_static(self, engine):
        engine._queue = []
        assert engine.needs_continuous_redraw() is False

    def test_signature_changes_with_slide_and_texture(self, engine):
        sig = engine.scene_signature()
        engine._tex[engine._active] = object()
        assert engine.scene_signature() != sig
        sig = engine.scene_signature()
        engine._current_idx = 1
        assert engine.scene_signature() != sig

    def test_signature_changes_with_matte_and_pause(self, engine):
        sig = engine.scene_signature()
        engine._config.update("slideshow", {"matte_color": [9, 9, 9]})
        assert engine.scene_signature() != sig
        sig = engine.scene_signature()
        engine._paused = True
        assert engine.scene_signature() != sig

    def test_signature_stable_when_nothing_changes(self, engine):
        assert engine.scene_signature() == engine.scene_signature()


# ---------------------------------------------------------------------------
# Overlay hooks
# ---------------------------------------------------------------------------


class _StaticLayer(OverlayLayer):
    def update(self, shared_state=None) -> None:
        pass

    def draw(self, backend) -> None:
        pass


class TestOverlayHooks:
    def test_legacy_layer_asks_for_frames_while_visible(self):
        layer = _StaticLayer("legacy", 0.5)
        assert layer.needs_redraw() is True
        layer.visible = False
        assert layer.needs_redraw() is False

    def test_manager_ignores_hidden_layers(self):
        mgr = OverlayManager()
        layer = _StaticLayer("legacy", 0.5)
        layer.visible = False
        mgr.add_layer(layer)
        assert mgr.needs_redraw() is False
        layer.visible = True
        assert mgr.needs_redraw() is True

    def test_manager_treats_failing_layer_as_animating(self):
        mgr = OverlayManager()
        layer = _StaticLayer("broken", 0.5)
        layer.needs_redraw = mock.MagicMock(side_effect=RuntimeError)  # type: ignore[method-assign]
        mgr.add_layer(layer)
        assert mgr.needs_redraw() is True

    def test_message_animates_only_while_sliding(self):
        layer = MessageLayer()
        assert layer.needs_redraw() is False  # no messages
        layer.show(title="Hi", duration=0.2)
        assert layer.needs_redraw() is True  # queued → slides in
        layer.update({})
        assert layer.needs_redraw() is True  # sliding in
        time.sleep(SLIDE_IN_MS / 1000.0 + 0.02)
        layer.update({})
        assert layer.needs_redraw() is False  # fully visible: static
        time.sleep(0.25)
        layer.update({})  # auto-dismiss timer elapsed → slides out
        assert layer.needs_redraw() is True
        time.sleep(SLIDE_OUT_MS / 1000.0 + 0.02)
        layer.update({})
        assert layer.needs_redraw() is False
