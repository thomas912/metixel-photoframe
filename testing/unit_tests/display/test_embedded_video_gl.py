# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2024-2026 Metixel Photoframe Contributors
"""Tests for the pi3d backend's embedded-video and idle-frame hooks.

pi3d sets most GL state once at start-up and caches the last bound
textures and shader.  An embedded player (libmpv) issues its own GL calls,
so ``Pi3dBackend.draw_embedded_video`` must fence them off: disable state
that would clip the player's quads, then restore everything pi3d relies on
and invalidate pi3d's caches.  A recording fake of ``pi3d.constants``
stands in for the GL library.
"""

from __future__ import annotations

import sys
import types
from typing import Any
from unittest import mock

import pytest

from metixel.display import dispmanx_backend as db
from metixel.display.dispmanx_backend import Pi3dBackend


class _RecordingGL:
    def __init__(self, log: list[tuple[Any, ...]]) -> None:
        self._log = log

    def __getattr__(self, name: str):
        def call(*args: Any) -> None:
            self._log.append((name, *args))

        return call


@pytest.fixture
def gl_log(monkeypatch) -> list[tuple[Any, ...]]:
    log: list[tuple[Any, ...]] = []
    constants = types.ModuleType("pi3d.constants")
    constants.opengles = _RecordingGL(log)  # type: ignore[attr-defined]
    egl = mock.MagicMock()
    egl.eglGetProcAddress.return_value = 0xBEEF
    constants.openegl = egl  # type: ignore[attr-defined]
    pkg = types.ModuleType("pi3d")
    pkg.constants = constants  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pi3d", pkg)
    monkeypatch.setitem(sys.modules, "pi3d.constants", constants)
    return log


@pytest.fixture
def backend() -> Pi3dBackend:
    b = Pi3dBackend()
    b._display = types.SimpleNamespace(
        width=1280, height=800, last_textures=["tex", "tex2", None], last_shader="shader"
    )
    b._pi3d = object()
    b._running = True
    return b


def _calls(log: list[tuple[Any, ...]], name: str) -> list[tuple[Any, ...]]:
    return [c for c in log if c[0] == name]


class TestDrawEmbeddedVideo:
    def test_state_is_fenced_around_player_render(self, backend, gl_log):
        player = mock.MagicMock()
        player.render.side_effect = lambda w, h, fbo: gl_log.append(("RENDER", w, h, fbo)) or True

        assert backend.draw_embedded_video(player) is True

        names = [c[0] for c in gl_log]
        render_at = names.index("RENDER")
        assert gl_log[render_at] == ("RENDER", 1280, 800, 0)
        before = {c[1] for c in gl_log[:render_at] if c[0] == "glDisable"}
        assert before == {db._GL_DEPTH_TEST, db._GL_CULL_FACE, db._GL_BLEND, db._GL_SCISSOR_TEST}
        after = [c[0] for c in gl_log[render_at + 1 :]]
        assert "glBindFramebuffer" in after and "glEnable" in after
        assert "glDisable" not in after

    def test_pi3d_state_restored_after_render(self, backend, gl_log):
        backend.draw_embedded_video(mock.MagicMock(render=mock.MagicMock(return_value=True)))

        assert ("glBindFramebuffer", db._GL_FRAMEBUFFER, 0) in gl_log
        assert ("glViewport", 0, 0, 1280, 800) in gl_log
        enabled = {c[1] for c in _calls(gl_log, "glEnable")}
        assert {db._GL_CULL_FACE, db._GL_DEPTH_TEST} <= enabled
        assert ("glDepthFunc", db._GL_LESS) in gl_log
        assert ("glCullFace", db._GL_BACK) in gl_log
        assert ("glFrontFace", db._GL_CW) in gl_log
        assert ("glActiveTexture", db._GL_TEXTURE0) in gl_log
        assert ("glPixelStorei", db._GL_UNPACK_ALIGNMENT, 4) in gl_log
        blend = _calls(gl_log, "glBlendFuncSeparate")
        assert blend == [
            (
                "glBlendFuncSeparate",
                db._GL_SRC_ALPHA,
                db._GL_ONE_MINUS_SRC_ALPHA,
                1,
                db._GL_ONE_MINUS_SRC_ALPHA,
            )
        ]

    def test_restore_happens_after_disable(self, backend, gl_log):
        backend.draw_embedded_video(mock.MagicMock(render=mock.MagicMock(return_value=True)))
        names = [c[0] for c in gl_log]
        assert max(i for i, n in enumerate(names) if n == "glDisable") < names.index(
            "glBindFramebuffer"
        )

    def test_pi3d_binding_caches_invalidated(self, backend, gl_log):
        backend.draw_embedded_video(mock.MagicMock(render=mock.MagicMock(return_value=True)))
        assert backend._display.last_textures == [None, None, None]
        assert backend._display.last_shader is None

    def test_no_frame_yet_returns_false_but_restores(self, backend, gl_log):
        assert (
            backend.draw_embedded_video(mock.MagicMock(render=mock.MagicMock(return_value=False)))
            is False
        )
        assert ("glViewport", 0, 0, 1280, 800) in gl_log

    def test_player_exception_is_contained_and_state_restored(self, backend, gl_log):
        player = mock.MagicMock()
        player.render.side_effect = RuntimeError("GL error")
        assert backend.draw_embedded_video(player) is False
        assert ("glBindFramebuffer", db._GL_FRAMEBUFFER, 0) in gl_log

    def test_without_display_does_nothing(self, gl_log):
        b = Pi3dBackend()
        player = mock.MagicMock()
        assert b.draw_embedded_video(player) is False
        player.render.assert_not_called()
        assert gl_log == []


class TestGlResolver:
    def test_resolves_through_egl(self, backend, gl_log):
        resolver = backend.gl_get_proc_address()
        assert resolver is not None
        assert resolver(b"glGetString") == 0xBEEF

    def test_null_address_becomes_zero(self, backend, gl_log):
        sys.modules["pi3d.constants"].openegl.eglGetProcAddress.return_value = None
        assert backend.gl_get_proc_address()(b"glNothing") == 0

    def test_none_without_display(self, gl_log):
        assert Pi3dBackend().gl_get_proc_address() is None


class TestIdleFrames:
    def test_supported_once_display_exists(self, backend):
        assert backend.supports_idle_frames is True
        assert Pi3dBackend().supports_idle_frames is False

    def test_wait_idle_sleeps_without_touching_pi3d(self, backend):
        backend._display = mock.MagicMock(width=1, height=1)
        with mock.patch.object(db.time, "sleep") as sleep:
            assert backend.wait_idle(0.1) is True
        sleep.assert_called_once_with(0.1)
        backend._display.loop_running.assert_not_called()
        backend._display.swap_buffers.assert_not_called()

    def test_wait_idle_reports_stopped(self, backend):
        backend._running = False
        with mock.patch.object(db.time, "sleep"):
            assert backend.wait_idle(0.1) is False
        assert Pi3dBackend().wait_idle(0.0) is False
