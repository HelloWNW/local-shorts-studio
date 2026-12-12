"""Fetch defaults from config.yaml and the environment, shared by `lss fetch` and the fetch service."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

from lss.config import Config
from lss.fetch.comments import CommentOptions
from lss.fetch.fetcher import FetchLimits


@dataclass(frozen=True)
class FetchDefaults:
    limits: FetchLimits = FetchLimits()
    cookies_file: str | None = None
    comments: CommentOptions = CommentOptions()
    subtitle_langs: tuple[str, ...] = ("ja", "en")


def defaults_from_config(cfg: Config | None, env: Mapping[str, str] = os.environ) -> FetchDefaults:
    """config.yaml `limits`, `input.cookies_file` and `fetch`; $COOKIES_FILE wins over input.cookies_file."""
    if cfg is None:
        return FetchDefaults(cookies_file=env.get("COOKIES_FILE") or None)
    lim, fc = cfg.limits, cfg.fetch.comments
    return FetchDefaults(
        limits=FetchLimits(lim.max_source_duration_sec, lim.max_filesize_mb, lim.disk_reserve_mb),
        cookies_file=env.get("COOKIES_FILE") or cfg.input.cookies_file,
        comments=CommentOptions(
            top=fc.top,
            depth=fc.depth,
            max_replies=fc.max_replies,
            pool_factor=fc.pool_factor,
            max_pool=fc.max_pool,
        ),
        subtitle_langs=tuple(cfg.fetch.subtitle_langs),
    )
