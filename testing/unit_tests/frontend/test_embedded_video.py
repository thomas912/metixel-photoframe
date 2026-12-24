# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2024-2026 Metixel Photoframe Contributors
"""Tests for in-scene (embedded) video playback in the presentation engine.

The embedded player (libmpv's render API) draws video into the frontend's
own GL context, so it works at every screen rotation and needs no window
hand-off.  These tests drive the engine with a Protocol fake of
``EmbeddedVideoPlayer`` and cover:

- player selection (``video.player_backend``), creation via the injected
  factory, and fallback to VLC when the backend or libmpv can't provide one;
- the rotation guard: videos stay in the queue at 90°/270° only when they
  will play embedded;
- the playback state machine (WAITING → PLAYING → SWAPPED → finish), the
  last-frame swap, failure handling, pause/resume and shutdown;
- drawing: the video is drawn over the still frame, and the renderer is
  asked for continuous frames while it plays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from PIL import Image

from metixel.frontend.presentation.engine import PresentationEngine
from metixel.frontend.presentation.video_state import (
    _VIDEO_IDLE,
    _VIDEO_PLAYING,
    _VIDEO_SWAPPED,
    _VIDEO_WAITING,
)
from metixel.shared.config import Config
from metixel.shared.models import MediaItem, MediaType, TranscodeStatus
from metixel.shared.ports import EmbeddedVideoPlayer

_GL_ADDRESS = 0x7F00DEAD


class FakePlayer:
    """Protocol fake for :class:`EmbeddedVideoPlayer`."""

    def __init__(self) -> None:
        self.loads: list[tuple[str, str, tuple[int, int, int]]] = []
        self.render_calls = 0
        self.paused: list[bool] = []
        self.stops = 0
        self.closed = False
        self.started_flag = False
        self.finished_flag = False
        self.failed_flag = False

    def load(self, path: str, *, fit_mode: str, background: tuple[int, int, int]) -> None:
        self.loads.append((path, fit_mode, background))
        self.started_flag = self.finished_flag = self.failed_flag = False

    def render(self, width: int, height: int, fbo: int = 0) -> bool:
        self.render_calls += 1
        return self.started_flag

    @property
    def started(self) -> bool:
        return self.started_flag

    @property
    def finished(self) -> bool:
        return self.finished_flag

    @property
    def failed(self) -> bool:
        return self.failed_flag

    def set_paused(self, paused: bool) -> None:
        self.paused.append(paused)

    def stop(self) -> None:
        self.stops += 1

    def close(self) -> None:
        self.closed = True


def _jpeg(path: Path) -> Path:
    Image.new("RGB", (16, 16), color=(0, 128, 255)).save(path, "JPEG")
    return path


def _image(item_id: str, tmp_path: Path) -> MediaItem:
    path = _jpeg(tmp_path / f"{item_id}.jpg")
    return MediaItem(
        id=item_id,
        original_path=path,
        cached_path=path,
        media_type=MediaType.IMAGE,
        width=1920,
        height=1080,
    )


def _video(item_id: str, tmp_path: Path, duration: float = 4.0) -> MediaItem:
    return MediaItem(
        id=item_id,
        original_path=tmp_path / f"{item_id}.mp4",
        cached_path=tmp_path / f"{item_id}.mp4",
        media_type=MediaType.VIDEO,
        width=1920,
        height=1080,
        duration_seconds=duration,
        transcode_status=TranscodeStatus.TRANSCODED,
        first_frame_path=_jpeg(tmp_path / f"{item_id}.1.frame.jpg"),
        last_frame_path=_jpeg(tmp_path / f"{item_id}.2.frame.jpg"),
    )


def _texture() -> Any:
    tex = mock.MagicMock()
    tex._tex = mock.MagicMock(value=7)
    return tex


@pytest.fixture
def backend() -> mock.MagicMock:
    b = mock.MagicMock()
    b.width = 1920
    b.height = 1080
    b.supports_video = True
    b.gpu_memory_info.return_value = None
    b.gl_get_proc_address.return_value = lambda _name: _GL_ADDRESS
    b.load_texture.side_effect = lambda *_a, **_k: _texture()
    return b


@pytest.fixture
def player() -> FakePlayer:
    return FakePlayer()


@pytest.fixture
def factory(player: FakePlayer) -> mock.MagicMock:
    return mock.MagicMock(return_value=player)


def _config(**video: Any) -> Config:
    cfg = Config()
    cfg.update("slideshow", {"shuffle": False, "matte_color": [10, 20, 30]})
    cfg.update("video", {"playback_enabled": True, **video})
    return cfg


@pytest.fixture
def engine(backend, factory, tmp_path, monkeypatch) -> PresentationEngine:
    monkeypatch.setenv("METIXEL_RUN_DIR", str(tmp_path / "run"))
    return PresentationEngine(_config(), backend, embedded_player_factory=factory)


def _start_video(engine: PresentationEngine, video: MediaItem) -> None:
    """Make *video* current with its first frame in the active slot, then launch."""
    assert video.first_frame_path is not None
    engine._queue = [video, _image("next", video.first_frame_path.parent)]
    engine._all_items = list(engine._queue)
    engine._current_idx = 0
    engine._tex[engine._active] = _texture()
    engine._tex_item[engine._active] = video
    engine._video_launch(video)


class TestFakeMatchesPort:
    def test_fake_player_satisfies_protocol(self, player):
        assert isinstance(player, EmbeddedVideoPlayer)


# ---------------------------------------------------------------------------
# Player selection
# ---------------------------------------------------------------------------


class TestPlayerSelection:
    def test_factory_receives_resolver_and_mpv_settings(self, backend, factory, tmp_path):
        cfg = _config(mpv_hwdec="drm", mpv_profile="")
        eng = PresentationEngine(cfg, backend, embedded_player_factory=factory)

        player = eng._get_embedded_player()

        assert player is factory.return_value
        resolver = factory.call_args.args[0]
        assert resolver(b"glGetString") == _GL_ADDRESS
        assert factory.call_args.kwargs == {"hwdec": "drm", "profile": ""}

    def test_player_is_created_once_and_reused(self, engine, factory):
        first = engine._get_embedded_player()
        second = engine._get_embedded_player()
        assert first is second
        factory.assert_called_once()

    def test_vlc_choice_never_creates_player(self, backend, factory):
        eng = PresentationEngine(
            _config(player_backend="vlc"), backend, embedded_player_factory=factory
        )
        assert eng._get_embedded_player() is None
        assert eng._embedded_video_available() is False
        factory.assert_not_called()

    def test_backend_without_gl_means_no_player(self, backend, factory):
        backend.gl_get_proc_address.return_value = None
        eng = PresentationEngine(_config(), backend, embedded_player_factory=factory)
        assert eng._get_embedded_player() is None
        factory.assert_not_called()

    @pytest.mark.parametrize("bogus", [0, None, "0x1", True, mock.MagicMock()])
    def test_resolver_that_does_not_resolve_is_rejected(self, backend, factory, bogus):
        """A stub/mocked resolver must never reach libmpv (it would crash)."""
        backend.gl_get_proc_address.return_value = lambda _name: bogus
        eng = PresentationEngine(_config(), backend, embedded_player_factory=factory)
        assert eng._get_embedded_player() is None
        factory.assert_not_called()

    def test_factory_returning_none_falls_back_once(self, backend, tmp_path):
        factory = mock.MagicMock(return_value=None)
        eng = PresentationEngine(_config(), backend, embedded_player_factory=factory)

        assert eng._get_embedded_player() is None
        assert eng._get_embedded_player() is None
        factory.assert_called_once()  # failure is remembered
        assert eng._embedded_video_available() is False

    def test_factory_exception_falls_back(self, backend):
        factory = mock.MagicMock(side_effect=OSError("libmpv.so.2: cannot open"))
        eng = PresentationEngine(_config(), backend, embedded_player_factory=factory)
        assert eng._get_embedded_player() is None
        assert eng._embedded_unavailable is True

    def test_availability_does_not_create_player(self, engine, factory):
        assert engine._embedded_video_available() is True
        factory.assert_not_called()


# ---------------------------------------------------------------------------
# Rotation guard
# ---------------------------------------------------------------------------


class TestRotationGuard:
    @pytest.mark.parametrize("rotation", [90, 270])
    def test_rotated_videos_kept_when_embedded_available(self, engine, tmp_path, rotation):
        engine._config.update("display", {"rotation": rotation})
        video = _video("v", tmp_path)
        engine.set_queue([_image("a", tmp_path), video])
        assert video in engine._queue

    @pytest.mark.parametrize("rotation", [90, 270])
    def test_rotated_videos_filtered_with_vlc(self, backend, factory, tmp_path, rotation):
        cfg = _config(player_backend="vlc")
        cfg.update("display", {"rotation": rotation})
        eng = PresentationEngine(cfg, backend, embedded_player_factory=factory)
        video = _video("v", tmp_path)
        eng.set_queue([_image("a", tmp_path), video])
        assert video not in eng._queue

    def test_switching_player_refilters_queue(self, backend, factory, tmp_path):
        cfg = _config(player_backend="vlc")
        cfg.update("display", {"rotation": 90})
        eng = PresentationEngine(cfg, backend, embedded_player_factory=factory)
        video = _video("v", tmp_path)
        eng.set_queue([_image("a", tmp_path), video])
        assert video not in eng._queue

        new_cfg = _config(player_backend="auto")
        new_cfg.update("display", {"rotation": 90})
        eng.reload_config(new_cfg)

        assert video in eng._queue

    def test_switching_player_retries_failed_embedded_player(self, backend, tmp_path):
        factory = mock.MagicMock(return_value=None)
        eng = PresentationEngine(_config(), backend, embedded_player_factory=factory)
        assert eng._get_embedded_player() is None
        eng.reload_config(_config(player_backend="mpv"))
        assert eng._embedded_unavailable is False
        eng._get_embedded_player()
        assert factory.call_count == 2

    def test_rotated_add_items_respects_embedded_availability(self, engine, tmp_path):
        engine._config.update("display", {"rotation": 90})
        engine.set_queue([_image("a", tmp_path)])
        video = _video("v", tmp_path)
        engine.add_items([video])
        assert video in engine._queue

    def test_rotated_video_skipped_if_embedded_player_fails_late(self, backend, tmp_path):
        """Queued while libmpv looked available, then creation failed: VLC must
        not be launched on a rotated output."""
        cfg = _config()
        cfg.update("display", {"rotation": 90})
        eng = PresentationEngine(cfg, backend, embedded_player_factory=lambda *a, **k: None)
        video = _video("v", tmp_path)
        with (
            mock.patch.object(eng, "_video_launch_vlc") as vlc,
            mock.patch.object(eng, "_advance") as advance,
        ):
            _start_video(eng, video)
        vlc.assert_not_called()
        advance.assert_called_once()


# ---------------------------------------------------------------------------
# Playback state machine
# ---------------------------------------------------------------------------


class TestEmbeddedPlayback:
    def test_launch_loads_file_with_fit_and_matte(self, engine, player, tmp_path):
        video = _video("v", tmp_path)
        with mock.patch.object(engine, "_video_launch_vlc") as vlc:
            _start_video(engine, video)

        vlc.assert_not_called()
        assert player.loads == [
            (str(video.cached_path), engine._resolve_fit_mode(video), (10, 20, 30))
        ]
        assert engine._video_state == _VIDEO_WAITING
        assert engine._video_embedded is True
        assert engine._video_proc is None
        assert engine._video_last_frame_tex is not None  # preloaded before playback

    def test_waiting_until_first_frame_then_playing(self, engine, player, tmp_path):
        _start_video(engine, _video("v", tmp_path, duration=4.0))

        engine._video_tick()
        assert engine._video_state == _VIDEO_WAITING

        player.started_flag = True
        engine._video_tick()
        assert engine._video_state == _VIDEO_PLAYING
        assert engine._video_swap_at > 0

    def test_last_frame_swapped_under_the_video(self, engine, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        last_frame = engine._video_last_frame_tex
        player.started_flag = True
        engine._video_tick()
        engine._video_swap_at = 0.0  # due now

        engine._video_tick()

        assert engine._video_state == _VIDEO_SWAPPED
        assert engine._tex[engine._active] is last_frame

    def test_end_of_file_finishes_and_releases_decoder(self, engine, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        last_frame = engine._video_last_frame_tex
        player.started_flag = True
        engine._video_tick()
        player.finished_flag = True

        engine._video_tick()

        assert engine._video_state == _VIDEO_IDLE
        assert engine._video_embedded is False
        assert player.stops == 1
        # Ended before the 50 % swap: the last frame is loaded on finish.
        assert engine._tex[engine._active] is last_frame
        # The player itself stays alive for the next video.
        assert engine._embedded_player is player and not player.closed

    def test_failed_file_is_skipped(self, engine, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        player.failed_flag = True
        with mock.patch.object(engine, "_advance") as advance:
            engine._video_tick()
        advance.assert_called_once()
        assert engine._video_state == _VIDEO_IDLE
        assert player.stops == 1

    def test_load_exception_skips_video(self, engine, player, tmp_path):
        player.load = mock.MagicMock(side_effect=RuntimeError("bad file"))  # type: ignore[method-assign]
        with mock.patch.object(engine, "_advance") as advance:
            _start_video(engine, _video("v", tmp_path))
        advance.assert_called_once()
        assert engine._video_state == _VIDEO_IDLE
        assert engine._video_last_frame_tex is None

    def test_start_timeout_skips_video(self, engine, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        engine._video_launch_at -= 3600  # never started
        with mock.patch.object(engine, "_advance") as advance:
            engine._video_tick()
        advance.assert_called_once()
        assert player.stops == 1

    def test_next_item_stops_embedded_playback(self, engine, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        engine.next_item()
        assert player.stops >= 1
        assert engine._video_embedded is False

    def test_pause_and_resume_reach_the_player(self, engine, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        engine.pause()
        assert player.paused == [True] and engine._video_paused is True
        engine.resume()
        assert player.paused == [True, False] and engine._video_paused is False

    def test_finish_is_held_while_paused(self, engine, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        player.started_flag = True
        engine._video_tick()
        engine.pause()
        player.finished_flag = True
        engine._video_tick()
        assert engine._video_state != _VIDEO_IDLE

    def test_shutdown_closes_player(self, engine, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        engine.shutdown_video()
        assert player.closed is True
        assert engine._embedded_player is None
        assert engine._video_state == _VIDEO_IDLE

    def test_vlc_choice_still_uses_vlc(self, backend, factory, tmp_path, monkeypatch):
        monkeypatch.setenv("METIXEL_RUN_DIR", str(tmp_path / "run"))
        eng = PresentationEngine(
            _config(player_backend="vlc"), backend, embedded_player_factory=factory
        )
        with mock.patch.object(eng, "_video_launch_vlc") as vlc:
            _start_video(eng, _video("v", tmp_path))
        vlc.assert_called_once()
        factory.assert_not_called()


# ---------------------------------------------------------------------------
# Drawing and redraw scheduling
# ---------------------------------------------------------------------------


class TestEmbeddedDrawing:
    def test_render_draws_video_over_still_frame(self, engine, backend, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        calls: list[str] = []
        backend.draw_image.side_effect = lambda *a, **k: calls.append("still")
        backend.draw_embedded_video.side_effect = lambda p: calls.append("video") or True

        engine.render()

        assert calls[-2:] == ["still", "video"]
        backend.draw_embedded_video.assert_called_with(player)

    def test_no_video_draw_after_finish(self, engine, backend, player, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        player.started_flag = True
        player.finished_flag = True
        backend.draw_embedded_video.reset_mock()

        engine.render()  # tick finishes playback, then draws the still only

        backend.draw_embedded_video.assert_not_called()

    def test_continuous_frames_while_playing(self, engine, tmp_path):
        _start_video(engine, _video("v", tmp_path))
        assert engine.needs_continuous_redraw() is True

    def test_vlc_playback_needs_no_continuous_frames(self, engine, tmp_path):
        """VLC's own window covers a static still frame."""
        engine._queue = [_video("v", tmp_path)]
        engine._current_idx = 0
        engine._video_state = _VIDEO_PLAYING
        engine._video_embedded = False
        assert engine.needs_continuous_redraw() is False
