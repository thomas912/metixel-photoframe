# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2024-2026 Metixel Photoframe Contributors
"""Concrete *adapters* implementing the ports in :mod:`metixel.shared.ports`.

These are infrastructure adapters that wrap third-party libraries
(``requests``, ``paho-mqtt``, ``libcec``, Unix sockets) behind the port
interfaces.  The third-party imports are deferred so a missing library
degrades gracefully at runtime, and the adapters are wired in at the
composition root via dependency injection — the core never imports them
directly.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from collections.abc import Callable, Mapping
from typing import Any

from metixel.shared.ddcutil_adapter import DdcutilAdapter
from metixel.shared.ports import (
    CecController,
    EmbeddedVideoPlayer,
    HttpGateway,
    HttpResponse,
    IrSocket,
    MqttGateway,
)

__all__ = [
    "RequestsHttpGateway",
    "PahoMqttGateway",
    "LibCecAdapter",
    "LircSocketAdapter",
    "DdcutilAdapter",
    "LibMpvVideoPlayer",
    "create_libmpv_player",
    "libmpv_available",
]

logger = logging.getLogger(__name__)


class RequestsHttpGateway(HttpGateway):
    """Adapts the :mod:`requests` library to :class:`HttpGateway`."""

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        stream: bool = False,
        timeout: Any = None,
    ) -> HttpResponse:
        import requests  # type: ignore[import-not-found, import-untyped]

        return requests.get(  # type: ignore[no-any-return]
            url, headers=headers, params=params, stream=stream, timeout=timeout
        )

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any = None,
        timeout: Any = None,
    ) -> HttpResponse:
        import requests  # type: ignore[import-not-found, import-untyped]

        return requests.post(  # type: ignore[no-any-return]
            url, headers=headers, json=json, timeout=timeout
        )


class PahoMqttGateway(MqttGateway):
    """Adapts the :mod:`paho.mqtt` client to :class:`MqttGateway`."""

    def __init__(self) -> None:
        import paho.mqtt.client as mqtt  # type: ignore[import-not-found, import-untyped]

        # Use the current VERSION2 callback API so paho-mqtt 2.x doesn't
        # emit a DeprecationWarning (VERSION1 is deprecated in 2.x). Falls
        # back gracefully on paho-mqtt 1.x, where CallbackAPIVersion does
        # not exist and VERSION1 is the only (non-deprecated) option.
        kwargs: dict[str, Any] = {"client_id": f"metixel-{id(self)}"}
        if hasattr(mqtt, "CallbackAPIVersion"):
            kwargs["callback_api_version"] = mqtt.CallbackAPIVersion.VERSION2
        self._client = mqtt.Client(**kwargs)

    def connect(self, host: str, port: int, *, keepalive: int = 60) -> None:
        self._client.connect(host, port, keepalive=keepalive)

    def disconnect(self) -> None:
        self._client.disconnect()

    def loop_start(self) -> None:
        self._client.loop_start()

    def loop_stop(self) -> None:
        self._client.loop_stop()

    def publish(self, topic: str, payload: str, *, retain: bool = False) -> None:
        self._client.publish(topic, payload, retain=retain)

    def subscribe(self, topic: str) -> None:
        self._client.subscribe(topic)

    def set_credentials(self, username: str, password: str) -> None:
        self._client.username_pw_set(username, password)

    def set_will(self, topic: str, payload: str, *, retain: bool = False) -> None:
        self._client.will_set(topic, payload, retain=retain)

    def set_handlers(self, on_connect: Any, on_message: Any) -> None:
        self._client.on_connect = on_connect
        self._client.on_message = on_message


class LibCecAdapter(CecController):
    """Adapts the :mod:`cec` (libcec) module to :class:`CecController`."""

    def __init__(self) -> None:
        import cec  # type: ignore[import-not-found, import-untyped]

        self._cec = cec
        self._config: Any = None
        self._client: Any = None
        self._log_callback: Any = None
        self._key_callback: Any = None

    def set_log_callback(self, fn: Any) -> None:
        self._log_callback = fn

    def set_keypress_callback(self, fn: Any) -> None:
        self._key_callback = fn

    def initialize(self, device_name: str = "Metixel Frame") -> None:
        cec = self._cec
        config = cec.libcec_configuration()
        config.strDeviceName = device_name
        config.bActivateSource = 0
        config.deviceTypes.Add(cec.CEC_DEVICE_TYPE_PLAYBACK_DEVICE)
        config.clientVersion = cec.LIBCEC_VERSION_CURRENT
        config.SetLogCallback(self._log_callback)
        config.SetKeyPressCallback(self._key_callback)
        self._config = config
        self._client = cec.ICECAdapter.Create(config)

    def detect_and_open(self) -> str | None:
        if self._client is None:
            return None
        adapters = self._client.DetectAdapters()
        if not adapters:
            return None
        self._client.Open(adapters[0].strComName)
        return adapters[0].strComName  # type: ignore[no-any-return]

    def close(self) -> None:
        if self._client is not None:
            self._client.Close()


class LircSocketAdapter(IrSocket):
    """Adapts a Unix ``AF_UNIX`` stream socket to :class:`IrSocket` (LIRC)."""

    def __init__(self) -> None:
        import socket

        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # type: ignore[attr-defined]

    def connect(self, path: str) -> None:
        self._sock.connect(path)

    def settimeout(self, timeout: float) -> None:
        self._sock.settimeout(timeout)

    def recv(self, bufsize: int) -> bytes:
        return self._sock.recv(bufsize)

    def close(self) -> None:
        self._sock.close()


# ── Embedded video: libmpv render API ───────────────────────────────────────


def _hex_color(rgb: tuple[int, int, int]) -> str:
    r, g, b = (max(0, min(255, int(c))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def libmpv_available() -> bool:
    """Cheap check that python-mpv and libmpv are installed.

    Does not create a player (that needs a current GL context); used to
    decide up front whether rotated-screen video can be offered at all.
    """
    if importlib.util.find_spec("mpv") is None:
        return False
    import ctypes.util

    return ctypes.util.find_library("mpv") is not None


class LibMpvVideoPlayer(EmbeddedVideoPlayer):
    """Adapts libmpv's render API to :class:`EmbeddedVideoPlayer`.

    mpv decodes (using the Pi's hardware decoders where its ``hwdec``
    setting allows) and draws each frame into the frontend's framebuffer.
    One instance is created per frontend and reused for every video.
    Audio is disabled, matching the VLC player.
    """

    def __init__(
        self,
        get_proc_address: Callable[[bytes], int],
        *,
        hwdec: str = "auto-safe",
        profile: str = "fast",
    ) -> None:
        import mpv  # deferred: python-mpv loads libmpv on import

        options: dict[str, Any] = {
            "vo": "libmpv",
            "audio": "no",
            "keep_open": "yes",  # hold the last frame at end of file
            "idle": "yes",
            "osc": "no",
            "input_default_bindings": False,
            "input_vo_keyboard": False,
            "hwdec": hwdec or "no",
        }
        if profile:
            options["profile"] = profile
        try:
            self._mpv = mpv.MPV(**options)
        except Exception:
            # An unknown profile name (older mpv) must not cost us video.
            options.pop("profile", None)
            self._mpv = mpv.MPV(**options)

        self._lock = threading.Lock()
        self._eof = False
        self._failed = False
        self._frame_ready = False
        self._frame_pending = False
        self._loaded = False
        self._mpv.observe_property("eof-reached", self._on_eof)

        @self._mpv.event_callback("end-file")
        def _on_end_file(event: Any) -> None:
            reason = getattr(getattr(event, "data", None), "reason", None)
            # MPV_END_FILE_REASON_ERROR == 4
            if reason == 4 or str(reason).lower().endswith("error"):
                with self._lock:
                    self._failed = True
                    self._eof = True

        self._end_file_cb = _on_end_file
        # Keep a reference: mpv calls back into this ctypes thunk.
        self._proc_fn = mpv.MpvGlGetProcAddressFn(lambda _ctx, name: get_proc_address(name))
        self._ctx = mpv.MpvRenderContext(
            self._mpv,
            "opengl",
            opengl_init_params={"get_proc_address": self._proc_fn},
        )
        logger.info(
            "libmpv embedded player ready (mpv %s, hwdec=%s, profile=%s)",
            getattr(self._mpv, "mpv_version", "?"),
            options["hwdec"],
            options.get("profile", "default"),
        )

    def _on_eof(self, _name: str, value: Any) -> None:
        if value:
            with self._lock:
                self._eof = True

    def _set_option(self, names: tuple[str, ...], value: Any) -> None:
        """Set the first option name this mpv version knows."""
        for name in names:
            try:
                self._mpv[name] = value
                return
            except Exception:
                continue

    def load(self, path: str, *, fit_mode: str, background: tuple[int, int, int]) -> None:
        # "cover" crops to fill (panscan), "fill" stretches, "contain" letterboxes.
        self._mpv["panscan"] = 1.0 if fit_mode == "cover" else 0.0
        self._mpv["keepaspect"] = fit_mode != "fill"
        # mpv >= 0.38 calls the colour option background-color.
        self._set_option(("background-color", "background"), _hex_color(background))
        with self._lock:
            self._eof = False
            self._failed = False
            self._frame_ready = False
            self._frame_pending = False
        self._mpv["pause"] = False
        self._mpv.command("loadfile", path, "replace")
        self._loaded = True

    def render(self, width: int, height: int, fbo: int = 0) -> bool:
        if not self._loaded:
            return False
        if self._ctx.update():
            self._frame_pending = True
        if not self._frame_ready:
            # mpv also flags redraws before any video frame exists (it would
            # paint only the background colour).  Wait until a frame is
            # pending AND playback has a position, so the still frame stays
            # up until real video replaces it.
            if not self._frame_pending:
                return False
            try:
                position = self._mpv.time_pos
            except Exception:
                position = None
            if position is None:
                return False
            self._frame_ready = True
        self._frame_pending = False
        self._ctx.render(
            opengl_fbo={"fbo": fbo, "w": width, "h": height},
            flip_y=(fbo == 0),
        )
        return True

    @property
    def started(self) -> bool:
        return self._frame_ready

    @property
    def finished(self) -> bool:
        with self._lock:
            return self._eof

    @property
    def failed(self) -> bool:
        with self._lock:
            return self._failed

    def set_paused(self, paused: bool) -> None:
        self._mpv["pause"] = bool(paused)

    def stop(self) -> None:
        self._loaded = False
        self._frame_ready = False
        self._frame_pending = False
        try:
            self._mpv.command("stop")
        except Exception:
            logger.debug("mpv stop failed", exc_info=True)

    def close(self) -> None:
        self._loaded = False
        try:
            self._ctx.free()
        finally:
            self._mpv.terminate()


def create_libmpv_player(
    get_proc_address: Callable[[bytes], int],
    *,
    hwdec: str = "auto-safe",
    profile: str = "fast",
) -> EmbeddedVideoPlayer | None:
    """Create a :class:`LibMpvVideoPlayer`, or None if libmpv is unusable."""
    if not libmpv_available():
        logger.info("libmpv not installed — embedded video unavailable")
        return None
    try:
        return LibMpvVideoPlayer(get_proc_address, hwdec=hwdec, profile=profile)
    except Exception:
        logger.warning("Could not create the libmpv player", exc_info=True)
        return None
