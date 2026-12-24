# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2024-2026 Metixel Photoframe Contributors
"""Non-blocking video playback state machine for the presentation engine."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import time
from typing import Any

from metixel.frontend.presentation.base import BaseEngineState
from metixel.shared.models import MediaItem, MediaType

logger = logging.getLogger(__name__)

# SIGCONT is Unix-only — Windows builds fall back to no-op.
_SIGCONT: int | None = getattr(signal, "SIGCONT", None)


# ---------------------------------------------------------------------------
# Video playback state machine
# ---------------------------------------------------------------------------

#: No video is playing.
_VIDEO_IDLE = 0
#: VLC launched; waiting for first frame before starting swap timer.
_VIDEO_WAITING = 1
#: VLC is running; waiting for the last-frame swap time.
_VIDEO_PLAYING = 2
#: Last frame has been swapped under VLC; waiting for VLC to exit.
_VIDEO_SWAPPED = 3
#: Max seconds to wait for VLC to confirm it has started (CPU contention).
_VLC_START_TIMEOUT_DEFAULT = 30.0  # fallback if config.timeouts missing


class VideoStateMachineMixin(BaseEngineState):
    """Non-blocking video playback state machine for the presentation engine."""

    def _video_launch(self, item: MediaItem) -> None:
        """Launch the video player for a video item without blocking the render loop.

        The first frame should already be in the active texture slot
        (loaded via the normal preload → advance flow).  The player runs
        on top.  The state machine in :meth:`_video_tick` handles the
        last-frame under-swap and post-playback transition.

        Playback uses the VLC subprocess (borderless window overlay) —
        recommended for Pi, zero Python heap memory during playback.
        """
        # ── Resolve video-playback-enabled config ─────────────────────
        # Same helper as the queue filter, so the launch gate can never
        # disagree with what set_queue()/add_items() let through.
        if not self._video_playback_enabled(self._config):
            logger.debug("Video playback disabled — skipping %s", item.original_path)
            return

        video_path = str(item.cached_path or item.original_path)

        # --- Use metadata from backend (no ffprobe here) ---------------
        vw = item.width
        vh = item.height
        duration = item.duration_seconds

        if vw <= 0 or vh <= 0:
            logger.warning(
                "Video has invalid dimensions (%dx%d): %s — skipping",
                vw,
                vh,
                video_path,
            )
            self._advance()
            return

        screen_w = int(self._backend.width)
        screen_h = int(self._backend.height)

        # --- Ensure first frame in active slot --------------------------
        if self._tex[self._active] is None:
            if item.first_frame_path is not None and item.first_frame_path.exists():
                self._tex[self._active] = self._backend.load_texture(
                    item.first_frame_path,
                )
                self._tex_item[self._active] = item
            else:
                logger.warning(
                    "No first frame cached for %s — "
                    "backend should have pre-generated this. Skipping video.",
                    video_path,
                )
                self._advance()
                return

        # --- Compute layout (needed for both the pre-VLC draw and VLC) ---
        resolved_fit = self._resolve_fit_mode(item)

        # ── Launch player backend ──────────────────────────────────────
        # Prefer the embedded (in-scene) player: it draws into our own GL
        # context, so it works at every rotation and needs no window swap.
        player = self._get_embedded_player()
        if player is not None:
            self._video_launch_embedded(player, item, video_path, vw, vh, duration, resolved_fit)
            return

        # VLC's separate window cannot show video on a 90°/270° output (it
        # pops blank over the poster).  The queue normally filters these
        # out; this covers an embedded player that failed after queueing.
        rotation = int(self._config.display.get("rotation", 0) or 0) % 360
        if rotation in (90, 270):
            logger.warning(
                "Skipping video at %d° rotation — embedded player unavailable and "
                "VLC cannot display rotated video: %s",
                rotation,
                video_path,
            )
            self._advance()
            return

        self._video_launch_vlc(
            item,
            video_path,
            vw,
            vh,
            duration,
            screen_w,
            screen_h,
            resolved_fit,
        )

    def _video_launch_vlc(
        self,
        item: MediaItem,
        video_path: str,
        vw: int,
        vh: int,
        duration: float,
        screen_w: int,
        screen_h: int,
        resolved_fit: str,
    ) -> None:
        """Launch VLC as a subprocess for video playback.

        VLC creates its own borderless window on top of the pi3d display.
        The state machine in :meth:`_video_tick` polls the subprocess and
        handles the last-frame under-swap (scheduled at 50% of duration).

        First and last frame caches are generated by the backend during
        Phase 2 (OPTIMISE) — the frontend never runs ffmpeg/ffprobe.
        """

        if not self._preload_last_frame(item, video_path):
            return

        # --- Draw first frame to both buffers AFTER last-frame load ---
        # Must be done AFTER loading the last frame — load_opengl()
        # binds the texture and can momentarily affect pi3d's render
        # state.  Drawing the first frame to both buffers now overwrites
        # any side effects and ensures the correct frame is visible
        # when VLC's window appears.
        if self._tex[self._active] is not None:
            layout = self._layout.compute(item, fit_mode=resolved_fit)
            self._draw_frame_to_buffer(self._tex[self._active], layout)
            self._backend.loop_running()
            self._draw_frame_to_buffer(self._tex[self._active], layout)
        else:
            logger.warning(
                "No first-frame texture for %s — VLC will appear over black",
                video_path,
            )

        # --- Launch VLC -------------------------------------------------
        from metixel.frontend.presentation.video_player import VlcVideoPlayer

        vlc_player = VlcVideoPlayer()
        logger.debug(
            "Starting VLC: %s (duration=%.1fs, fit_mode=%s)",
            video_path,
            item.duration_seconds,
            resolved_fit,
        )
        vlc_proc = vlc_player.play(
            video_path,
            screen_w=screen_w,
            screen_h=screen_h,
            block=False,
            loop=False,
            fit_mode=resolved_fit,
        )
        if vlc_proc is None:
            logger.warning("VLC failed to start: %s", video_path)
            if self._video_last_frame_tex is not None:
                self._unload_texture(self._video_last_frame_tex)
                self._video_last_frame_tex = None
            self._advance()
            return

        if isinstance(vlc_proc, int):
            logger.warning("VLC exited early (code %d): %s", vlc_proc, video_path)
            self._advance()
            return

        # --- Enter state machine ----------------------------------------
        self._video_state = _VIDEO_WAITING
        self._video_proc = vlc_proc
        self._video_player = vlc_player
        self._video_launch_at = time.monotonic()
        self._video_item = item
        self._video_path = video_path
        self._video_vw = vw
        self._video_vh = vh
        self._video_duration = duration
        self._video_paused = False
        self._video_last_frame_loaded = False
        # Swap timer starts when VLC confirms it's rendering (see
        # _video_tick WAITING→PLAYING transition), not at launch.
        self._video_swap_at = 0.0
        logger.debug(
            "Video state machine: WAITING (duration=%.1f, last_frame_preloaded=%s)",
            duration,
            self._video_last_frame_tex is not None,
        )

    def _preload_last_frame(self, item: MediaItem, video_path: str) -> bool:
        """Load the video's last frame into a verified GL texture.

        Done before any player starts so the end of the video can never
        reveal a black frame.  Returns False (after advancing past the video)
        when the cached frame exists but cannot be uploaded.
        """
        # --- Load last frame into GPU texture BEFORE launching the player
        # Order: ① load from disk → ② force GL upload → ③ wait for DMA
        # → ④ verify GL texture is valid.  Only THEN continue.
        # Done BEFORE drawing the first frame to buffers — load_opengl()
        # binds the texture, which can momentarily affect pi3d's render
        # state.  Drawing the first frame afterwards overwrites it.
        self._video_last_frame_tex = None
        if item.last_frame_path is not None and item.last_frame_path.exists():
            try:
                tex = self._backend.load_texture(item.last_frame_path)
                if hasattr(tex, "load_opengl"):
                    tex.load_opengl()
                self._backend.flush_gpu()
                gl_id = getattr(tex, "_tex", None)
                if gl_id is None or (hasattr(gl_id, "value") and gl_id.value == 0):
                    logger.error(
                        "Last frame GL texture is invalid (gl_id=%s) — skipping video: %s",
                        gl_id,
                        video_path,
                    )
                    self._unload_texture(tex)
                    self._advance()
                    return False
                self._video_last_frame_tex = tex
                logger.debug(
                    "Last frame ready for %s: %s (gl_id=%s)",
                    video_path,
                    item.last_frame_path,
                    gl_id,
                )
            except Exception:
                logger.exception(
                    "Failed to load last frame for %s: %s — "
                    "skipping video to avoid black screen on VLC exit",
                    video_path,
                    item.last_frame_path,
                )
                self._advance()
                return False
        else:
            logger.warning(
                "Last frame not cached for %s — "
                "backend should have pre-generated this during OPTIMISE. "
                "First frame will persist after video ends.",
                video_path,
            )

        return True

    # ------------------------------------------------------------------
    # Embedded (in-scene) player — libmpv drawing into our GL context
    # ------------------------------------------------------------------

    def _player_choice(self) -> str:
        """Configured player: ``auto`` (embedded, else VLC), ``mpv`` or ``vlc``."""
        video_cfg = self._config.video if hasattr(self._config, "video") else {}
        return str(video_cfg.get("player_backend", "auto") or "auto").strip().lower()

    def _gl_resolver(self) -> Any:
        """The backend's GL resolver, if it really resolves GL functions.

        Probing ``glGetString`` proves a GL library is loaded and gives a
        real address; anything else (no GL, a stub) means no embedded video.
        """
        resolver = self._backend.gl_get_proc_address()
        if resolver is None or not callable(resolver):
            return None
        try:
            address = resolver(b"glGetString")
        except Exception:
            return None
        if not isinstance(address, int) or isinstance(address, bool) or address <= 0:
            return None
        return resolver

    def _embedded_video_available(self) -> bool:
        """Whether videos can play in-scene (used by the rotation guard).

        Cheap — never creates the player (that needs the GL context and
        happens on first playback).
        """
        if self._player_choice() == "vlc" or self._embedded_unavailable:
            return False
        if self._embedded_player is not None:
            return True
        if self._gl_resolver() is None:
            return False
        if self._embedded_player_factory is not None:
            return True
        from metixel.shared.adapters import libmpv_available

        return libmpv_available()

    def _get_embedded_player(self) -> Any:
        """Return the shared embedded player, creating it on first use.

        Returns None (and remembers it) when the backend has no GL context
        or libmpv is missing/broken — playback then falls back to VLC.
        """
        if self._player_choice() == "vlc":
            return None
        if self._embedded_player is not None:
            return self._embedded_player
        if self._embedded_unavailable:
            return None

        resolver = self._gl_resolver()
        player = None
        if resolver is not None:
            factory = self._embedded_player_factory
            if factory is None:
                from metixel.shared.adapters import create_libmpv_player

                factory = create_libmpv_player
            video_cfg = self._config.video if hasattr(self._config, "video") else {}
            try:
                player = factory(
                    resolver,
                    hwdec=str(video_cfg.get("mpv_hwdec", "auto-safe") or "auto-safe"),
                    profile=str(video_cfg.get("mpv_profile", "fast") or ""),
                )
            except Exception:
                logger.warning("Embedded video player failed to start", exc_info=True)
                player = None

        if player is None:
            self._embedded_unavailable = True
            logger.warning(
                "Embedded video player unavailable (player_backend=%s) — using VLC",
                self._player_choice(),
            )
            return None

        self._embedded_player = player
        return player

    def _video_launch_embedded(
        self,
        player: Any,
        item: MediaItem,
        video_path: str,
        vw: int,
        vh: int,
        duration: float,
        resolved_fit: str,
    ) -> None:
        """Start in-scene playback.

        The first frame is already in the active slot and stays on screen
        until the player has decoded its first frame (``player.started``);
        from then on the video is drawn over it every frame.  The last frame
        is swapped in underneath at 50 % (as with VLC), so when playback
        ends the identical still is revealed and crossfades out normally.
        """
        if not self._preload_last_frame(item, video_path):
            return

        matte = self._config.slideshow.get("matte_color", [0, 0, 0])
        try:
            background = (int(matte[0]), int(matte[1]), int(matte[2]))
        except (TypeError, ValueError, IndexError):
            background = (0, 0, 0)

        try:
            player.load(video_path, fit_mode=resolved_fit, background=background)
        except Exception:
            logger.exception("Embedded player could not load %s — skipping", video_path)
            if self._video_last_frame_tex is not None:
                self._unload_texture(self._video_last_frame_tex)
                self._video_last_frame_tex = None
            self._advance()
            return

        self._video_state = _VIDEO_WAITING
        self._video_embedded = True
        self._video_proc = None
        self._video_player = player
        self._video_launch_at = time.monotonic()
        self._video_item = item
        self._video_path = video_path
        self._video_vw = vw
        self._video_vh = vh
        self._video_duration = duration
        self._video_paused = False
        self._video_last_frame_loaded = False
        self._video_swap_at = 0.0
        logger.debug(
            "Video state machine: WAITING (embedded, duration=%.1f, fit=%s)",
            duration,
            resolved_fit,
        )

    def shutdown_video(self) -> None:
        """Stop playback and free the embedded player (GL context current)."""
        self._video_stop()
        player = self._embedded_player
        self._embedded_player = None
        if player is not None:
            try:
                player.close()
            except Exception:
                logger.warning("Failed to close the embedded player", exc_info=True)

    def _video_tick(self) -> None:
        """Drive the video playback state machine — called once per frame.

        This is the heart of the non-blocking video playback.  It
        replaces the old ``time.sleep()`` + ``vlc_proc.wait()`` pattern
        so the render loop stays responsive.
        """
        now = time.monotonic()

        # --- Embedded player: failure / end of file ---------------------
        if self._video_embedded:
            player = self._video_player
            if player is None or player.failed:
                logger.warning("Embedded player could not play %s — skipping", self._video_path)
                self._video_stop()
                self._advance()
                return
            if player.finished and not self._video_paused:
                logger.debug("Embedded playback finished: %s", self._video_path)
                self._video_finish()
                return

        # --- Check for VLC crash / early exit ---------------------------
        if self._video_proc is not None and not self._video_paused:
            rc = self._video_proc.poll()
            if rc is not None:
                # VLC exited (normally or crashed)
                logger.debug("VLC exited with code %s: %s", rc, self._video_path)
                self._video_finish()
                return

        if self._video_state == _VIDEO_WAITING:
            # --- Phase 0: Waiting for VLC to confirm playback started ---
            player = getattr(self, "_video_player", None)
            if player is None:
                started = False
            elif self._video_embedded:
                started = bool(player.started)
            else:
                started = bool(player.is_playing)
            waited = now - self._video_launch_at
            if started:
                # Swap the last frame at 50% of video playtime — early
                # enough that VLC is still running on slow hardware,
                # late enough that the viewer has seen most of the video.
                duration = self._video_duration
                swap_delay = duration * 0.50 if duration > 0 else 0.6
                self._video_swap_at = now + swap_delay
                self._video_state = _VIDEO_PLAYING
                logger.debug(
                    "Video state machine: PLAYING (swap_at=%.1f, duration=%.1f, vlc_startup=%.1fs)",
                    self._video_swap_at,
                    duration,
                    waited,
                )
            elif waited >= self._config.timeout("vlc_start", int(_VLC_START_TIMEOUT_DEFAULT)):
                # VLC never confirmed playback — skip the video.
                logger.warning(
                    "VLC start timeout (%.1fs/%ds) — skipping video: %s",
                    waited,
                    self._config.timeout("vlc_start", int(_VLC_START_TIMEOUT_DEFAULT)),
                    self._video_path,
                )
                self._video_stop()
                self._advance()

        elif self._video_state == _VIDEO_PLAYING:
            # --- Phase 1: VLC running, wait for swap time ---------------
            if now >= self._video_swap_at:
                self._video_do_last_frame_swap()

        elif self._video_state == _VIDEO_SWAPPED:
            # --- Phase 2: Last frame swapped, VLC still running ---------
            # Nothing to do — just wait for VLC to exit (polled above).
            pass

    def _load_last_frame_into_active(
        self,
        item: MediaItem,
        video_path: str,
        video_vw: int,
        video_vh: int,
        video_duration: float,
    ) -> bool:
        """Swap the preloaded last-frame texture into the active slot.

        The texture was fully loaded (disk → GL → DMA → verified) in
        :meth:`_video_launch_vlc` BEFORE VLC started.  This method
        only swaps it in — no I/O, no GL allocation, no failure modes.

        Returns ``True`` on success, ``False`` if the preloaded texture
        is missing (shouldn't happen — VLC wouldn't have started).
        """
        new_tex = self._video_last_frame_tex
        if new_tex is None:
            logger.warning(
                "No preloaded last frame for %s — "
                "backend should have pre-generated this during OPTIMISE. "
                "First frame will persist after video ends.",
                video_path,
            )
            return False

        # Swap: unload the old first-frame texture, install the last frame.
        self._unload_texture(self._tex[self._active])
        self._tex[self._active] = new_tex
        self._tex_item[self._active] = item
        self._video_last_frame_tex = None  # ownership transferred

        # Log the texture internals for black-screen diagnostics.
        tex_id = getattr(new_tex, "_tex", None) if new_tex is not None else None
        tex_size = getattr(new_tex, "size", None) if new_tex is not None else None
        logger.debug(
            "Last-frame texture: pi3d_id=%s gl_id=%s size=%s → slot %d",
            id(new_tex),
            tex_id,
            tex_size,
            self._active,
        )

        # Draw to front buffer, swap, then draw to back buffer
        # so both hold the last frame (avoids first-frame flash
        # on the next render-cycle loop_running swap).
        resolved = self._resolve_fit_mode(item)
        layout = self._layout.compute(item, fit_mode=resolved)
        self._draw_frame_to_buffer(self._tex[self._active], layout)
        self._backend.loop_running()
        self._draw_frame_to_buffer(self._tex[self._active], layout)
        logger.debug(
            "Last frame loaded into active slot %d: %s",
            self._active,
            video_path,
        )
        return True

    def _video_do_last_frame_swap(self) -> None:
        """Load the video's last frame into the active slot under VLC.

        The VLC window covers the display, so the swap is invisible.
        The last frame goes into the *active* slot — the inactive slot
        holds the preloaded next item and must NOT be overwritten.
        """
        if self._video_last_frame_loaded:
            return
        self._video_last_frame_loaded = True

        item = self._video_item
        if item is None:
            return

        self._load_last_frame_into_active(
            item,
            self._video_path,
            self._video_vw,
            self._video_vh,
            self._video_duration,
        )

        self._video_state = _VIDEO_SWAPPED
        logger.debug("Video state machine: SWAPPED (waiting for VLC exit)")

    def _video_finish(self) -> None:
        """Clean up after VLC exits and set up the post-video transition.

        The last frame is in the active slot; the next item is preloaded
        in the inactive slot.  We set ``_item_start_time`` so the render
        loop enters the transition phase on the next ``render()`` call.

        Two edge cases are handled here that the non-blocking state
        machine cannot guarantee on its own:

        1. **VLC exited before swap time** — If ``_video_swap_at`` has
           not been reached yet (e.g. ffprobe over-reported the
           duration), the last frame was never loaded.  We do it now
           synchronously.

        2. **No transition animation** — When ``transition_style`` is
           ``"none"``, ``elapsed >= duration + 0`` triggers an immediate
           ``_advance()``, skipping the last frame entirely.  We reserve
           a 0.5 s linger so the viewer sees the final frame.
        """
        item = self._video_item
        video_path = self._video_path

        # --- Emergency last-frame load (VLC exited before swap) --------
        if not self._video_last_frame_loaded and video_path and item is not None:
            logger.warning(
                "VLC exited before last-frame swap — loading now: %s",
                video_path,
            )
            try:
                self._load_last_frame_into_active(
                    item,
                    video_path,
                    self._video_vw,
                    self._video_vh,
                    self._video_duration,
                )
            except Exception:
                logger.exception(
                    "Emergency last-frame swap failed for %s",
                    video_path,
                )

        # --- Clear video state -----------------------------------------
        # If the last-frame texture was preloaded but never consumed
        # (e.g. VLC crashed before the swap), unload it now.
        if self._video_last_frame_tex is not None:
            self._unload_texture(self._video_last_frame_tex)
            self._video_last_frame_tex = None

        if self._video_embedded and self._video_player is not None:
            # The last frame is already in the active slot; release the
            # decoder now that the identical still is on screen.
            try:
                self._video_player.stop()
            except Exception:
                logger.debug("Embedded player stop failed", exc_info=True)
            self._video_player = None
        self._video_embedded = False

        self._video_state = _VIDEO_IDLE
        self._video_proc = None
        self._video_item = None
        self._video_path = ""
        self._video_paused = False
        self._video_last_frame_loaded = False

        if item is not None:
            item_duration = self._get_item_duration(item)

            # --- Handle transition_style = "none" ------------------
            # Without a transition animation the _item_start_time
            # trick would cause _advance() to fire immediately,
            # never showing the last frame.  Reserve a brief linger.
            transition_style = self._config.slideshow.get(
                "transition_style",
                "crossfade",
            )
            if transition_style == "none":
                linger = 0.5
                self._item_start_time = time.monotonic() - item_duration + linger
                logger.debug(
                    "Post-VLC (no transition): lingering %.1fs "
                    "on last frame (active=%d, inactive=%d)",
                    linger,
                    self._active,
                    self._inactive,
                )
            else:
                self._item_start_time = time.monotonic() - item_duration
                logger.debug(
                    "Post-VLC: item_start_time set for transition (active=%d, inactive=%d)",
                    self._active,
                    self._inactive,
                )

    def _video_stop(self) -> None:
        """Force-stop video playback (used by next/prev controls).

        Kills the VLC subprocess, cleans up state, and ensures the
        slideshow can continue from the current position.
        """
        if self._video_proc is not None:
            pid = self._video_proc.pid
            try:
                # Resume if paused, then terminate
                if self._video_paused and _SIGCONT is not None:
                    with contextlib.suppress(OSError):
                        os.kill(pid, _SIGCONT)
                self._video_proc.terminate()
                try:
                    self._video_proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._video_proc.kill()
                    self._video_proc.wait(timeout=1.0)
            except (OSError, subprocess.SubprocessError):
                # The post-kill wait() can itself raise TimeoutExpired (a
                # SubprocessError) when VLC is stuck in the kernel; the
                # render loop must survive that, not unwind.
                logger.warning("VLC did not exit cleanly (pid=%d)", pid, exc_info=True)
            logger.info("VLC stopped (pid=%d)", pid)

        if self._video_embedded and self._video_player is not None:
            try:
                self._video_player.stop()
            except Exception:
                logger.debug("Embedded player stop failed", exc_info=True)
            self._video_player = None
        self._video_embedded = False

        self._video_state = _VIDEO_IDLE
        self._video_proc = None
        self._video_item = None
        self._video_path = ""
        self._video_paused = False
        self._video_last_frame_loaded = False
        if self._video_last_frame_tex is not None:
            self._unload_texture(self._video_last_frame_tex)
            self._video_last_frame_tex = None

    def _get_item_duration(self, item: MediaItem) -> float:
        if item.media_type == MediaType.VIDEO:
            if item.duration_seconds > 0:
                duration = item.duration_seconds
            else:
                duration = self._config.slideshow.get("image_duration_seconds", 30)
            # Read max duration from new video section, fall back to legacy slideshow key
            video_cfg = self._config.video if hasattr(self._config, "video") else {}
            max_video = video_cfg.get(
                "max_duration_seconds",
                self._config.slideshow.get("video_max_duration_seconds", 0),
            )
            if max_video > 0 and duration > max_video:
                duration = float(max_video)
            return duration
        return float(self._config.slideshow.get("image_duration_seconds", 30))
