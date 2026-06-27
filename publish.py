import os
import logging
from pathlib import Path
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class PublishResult:
    platform: str
    status: str  # "dry_run" | "published" | "failed"
    asset_path: str = ""
    caption: str = ""
    post_url: str | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def publish_video(video_path: Path, platform: str, caption: str,
                  dry_run: bool = True) -> PublishResult:
    """Publish (or dry-run) a video to a platform.

    Guardrail: publishing is side-effectful — gated behind dry_run=True by default.
    For the hackathon, always dry-run: write asset + intended caption and stop.
    """
    if not video_path.exists():
        return PublishResult(platform=platform, status="failed",
                            error=f"Video not found: {video_path}")

    if dry_run:
        logger.info(f"[DRY RUN] Would publish to {platform}: {video_path}")
        logger.info(f"[DRY RUN] Caption: {caption}")
        return PublishResult(
            platform=platform,
            status="dry_run",
            asset_path=str(video_path),
            caption=caption,
        )

    # Real publish (not implemented for hackathon safety)
    # Would use YouTube Data API for YouTube, etc.
    logger.warning(f"Real publish not implemented for {platform}")
    return PublishResult(platform=platform, status="dry_run",
                        asset_path=str(video_path), caption=caption)


def pull_engagement(post_url: str, platform: str) -> dict:
    """Pull post-publication engagement metrics.

    For the hackathon, this returns engagement from reference videos
    as stand-in labels (seeded in mining).
    """
    metrics = {}

    if platform == "youtube":
        api_key = os.environ.get("YOUTUBE_API_KEY")
        if api_key:
            try:
                from googleapiclient.discovery import build
                yt = build("youtube", "v3", developerKey=api_key)
                # Extract video ID from URL
                video_id = post_url.split("v=")[-1].split("&")[0]
                resp = yt.videos().list(
                    part="statistics", id=video_id
                ).execute()
                if resp.get("items"):
                    stats = resp["items"][0].get("statistics", {})
                    metrics = {
                        "views": int(stats.get("viewCount", 0)),
                        "likes": int(stats.get("likeCount", 0)),
                        "comments": int(stats.get("commentCount", 0)),
                    }
            except Exception as e:
                logger.error(f"YouTube engagement pull failed: {e}")

    return metrics
