# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2024-2026 Metixel Photoframe Contributors
"""Tests for capping board transcode profiles to the panel size.

The Pi 4/5 profiles allow 4K, so a 4K source on a small panel was kept (or
re-encoded) at 4K and decoded at 4K on every playback.  ``_resolve_profile``
now caps both dimensions to the panel's long side — enough for every fit
mode and orientation — unless ``video.transcode_cap_to_screen`` is off.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from metixel.backend.processing import video as video_mod
from metixel.backend.processing.video import VideoProcessor


def _proc(tmp_path: Path, w: int, h: int, **cfg) -> VideoProcessor:
    return VideoProcessor(
        cache_dir=tmp_path / "cache",
        screen_width=w,
        screen_height=h,
        video_config={"transcoding_enabled": True, **cfg},
    )


@pytest.fixture(autouse=True)
def _pi4():
    with mock.patch.object(video_mod, "_detect_pi_model", return_value="pi4"):
        yield


class TestCapToScreen:
    def test_pi4_profile_capped_to_panel_long_side(self, tmp_path):
        prof = _proc(tmp_path, 1280, 800)._resolve_profile()
        assert prof["max_width"] == 1280
        assert prof["max_height"] == 1280
        assert prof["codec"] == "h265"  # codec choice untouched

    def test_rotated_panel_uses_same_long_side(self, tmp_path):
        landscape = _proc(tmp_path, 1280, 800)._resolve_profile()
        portrait = _proc(tmp_path, 800, 1280)._resolve_profile()
        assert (landscape["max_width"], landscape["max_height"]) == (
            portrait["max_width"],
            portrait["max_height"],
        )

    def test_profile_smaller_than_panel_is_kept(self, tmp_path):
        prof = _proc(tmp_path, 3840, 2160, transcoding_profile="pi3")._resolve_profile()
        assert (prof["max_width"], prof["max_height"]) == (1920, 1080)

    def test_opt_out_keeps_board_limits(self, tmp_path):
        prof = _proc(tmp_path, 1280, 800, transcode_cap_to_screen=False)._resolve_profile()
        assert (prof["max_width"], prof["max_height"]) == (3840, 2160)

    def test_unknown_screen_size_keeps_board_limits(self, tmp_path):
        prof = _proc(tmp_path, 0, 0)._resolve_profile()
        assert (prof["max_width"], prof["max_height"]) == (3840, 2160)

    def test_custom_profile_is_not_capped(self, tmp_path):
        prof = _proc(
            tmp_path,
            1280,
            800,
            transcoding_profile="custom",
            transcode_max_width=3840,
            transcode_max_height=2160,
        )._resolve_profile()
        assert (prof["max_width"], prof["max_height"]) == (3840, 2160)

    def test_class_profile_table_is_not_mutated(self, tmp_path):
        _proc(tmp_path, 1280, 800)._resolve_profile()
        assert VideoProcessor.PROFILES["pi4"]["max_width"] == 3840

    def test_screen_size_update_applies_to_next_resolve(self, tmp_path):
        proc = _proc(tmp_path, 1920, 1080)
        proc.update_screen_size(720, 1280)
        assert proc._resolve_profile()["max_width"] == 1280

    def test_4k_source_now_needs_transcode_on_small_panel(self, tmp_path):
        prof = _proc(tmp_path, 1280, 800)._resolve_profile()
        info = {"width": 3840, "height": 2160, "codec_name": "hevc", "fps": 30, "bitrate": 20}
        assert VideoProcessor.needs_optimisation(info, prof) is True

    def test_panel_sized_hevc_source_is_left_alone(self, tmp_path):
        prof = _proc(tmp_path, 1280, 800)._resolve_profile()
        info = {"width": 1280, "height": 720, "codec_name": "hevc", "fps": 30, "bitrate": 4}
        assert VideoProcessor.needs_optimisation(info, prof) is False
