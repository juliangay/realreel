"""Reference mining: discover and rank content the ICP engages with.

Uses Exa for semantic discovery and YouTube Data API for video
statistics / engagement signals.  Every blocking call is synchronous
so callers can wrap the public entry-point with
``await asyncio.to_thread(mine_references, icp)``.
"""

import os
import re
import logging
from typing import List

from icp import ICP, ReferenceItem

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def mine_references(icp: ICP, max_results: int = 20) -> List[ReferenceItem]:
    """Return a ranked list of ReferenceItems.  Synchronous — caller wraps
    in ``asyncio.to_thread``."""
    results: List[ReferenceItem] = []
    results.extend(_exa_discover(icp, max_results))
    results.extend(_youtube_engagement(icp))

    # dedupe by URL
    seen: set[str] = set()
    deduped: List[ReferenceItem] = []
    for r in results:
        if r.url not in seen:
            seen.add(r.url)
            deduped.append(r)

    # sort by total engagement descending (items without metrics sink)
    deduped.sort(key=lambda r: sum(r.engagement.values()), reverse=True)
    return deduped[:max_results]


# ---------------------------------------------------------------------------
# Exa semantic discovery
# ---------------------------------------------------------------------------

def _exa_discover(icp: ICP, max_results: int) -> List[ReferenceItem]:
    """Use Exa (exa-py) for find_similar + neural keyword search.

    Exa's x.com coverage is patchy, so we wrap every call individually
    and return whatever we manage to collect.
    """
    api_key = os.environ.get("EXA_API_KEY")
    if not api_key:
        logger.warning("EXA_API_KEY not set — skipping Exa discovery")
        return []

    try:
        from exa_py import Exa  # noqa: F811
    except ImportError:
        logger.warning("exa-py not installed — skipping Exa discovery")
        return []

    items: List[ReferenceItem] = []
    exa = Exa(api_key=api_key)

    # --- 1. find_similar on seed reference URLs -------------------------
    for seed_url in icp.seed_reference_urls:
        try:
            similar = exa.find_similar(
                url=seed_url,
                num_results=min(max_results, 10),
            )
            for r in similar.results:
                items.append(_exa_result_to_item(r))
        except Exception:
            logger.warning("Exa find_similar failed for %s", seed_url, exc_info=True)

    # --- 2. Neural search on ICP keywords / pains ----------------------
    queries = icp.keywords + icp.pains
    per_query = max(3, max_results // max(len(queries), 1))
    for query in queries:
        try:
            search_results = exa.search(
                query=query,
                num_results=per_query,
                type="neural",
                use_autoprompt=True,
            )
            for r in search_results.results:
                items.append(_exa_result_to_item(r))
        except Exception:
            logger.warning("Exa search failed for query '%s'", query, exc_info=True)

    # --- 3. Fetch contents/transcripts for collected URLs ---------------
    urls_to_fetch = [item.url for item in items if item.url]
    if urls_to_fetch:
        try:
            contents = exa.get_contents(
                ids=urls_to_fetch,
                text=True,
            )
            url_to_text = {r.url: getattr(r, "text", "") for r in contents.results}
            for item in items:
                text = url_to_text.get(item.url, "")
                if text:
                    item.transcript = text
        except Exception:
            logger.warning("Exa get_contents failed — continuing without transcripts", exc_info=True)

    return items


def _exa_result_to_item(result) -> ReferenceItem:
    """Convert an Exa search result into a ReferenceItem."""
    url = getattr(result, "url", "")
    title = getattr(result, "title", "") or ""
    platform = _platform_from_url(url)
    return ReferenceItem(
        url=url,
        platform=platform,
        title=title,
    )


# ---------------------------------------------------------------------------
# YouTube Data API
# ---------------------------------------------------------------------------

def _youtube_engagement(icp: ICP) -> List[ReferenceItem]:
    """Search YouTube for videos matching ICP keywords and retrieve
    statistics (views, likes, comments)."""
    api_key = os.environ.get("YOUTUBE_API_KEY")
    if not api_key:
        logger.warning("YOUTUBE_API_KEY not set — skipping YouTube mining")
        return []

    try:
        from googleapiclient.discovery import build as build_youtube  # noqa: F811
    except ImportError:
        logger.warning("google-api-python-client not installed — skipping YouTube mining")
        return []

    items: List[ReferenceItem] = []

    try:
        youtube = build_youtube("youtube", "v3", developerKey=api_key)
    except Exception:
        logger.warning("Failed to build YouTube client", exc_info=True)
        return []

    queries = icp.keywords[:5] if icp.keywords else icp.pains[:5]
    if not queries:
        logger.info("No keywords or pains on ICP — skipping YouTube search")
        return []

    for keyword in queries:
        try:
            search_resp = (
                youtube.search()
                .list(part="snippet", q=keyword, type="video", maxResults=5, order="viewCount")
                .execute()
            )
            video_ids = [item["id"]["videoId"] for item in search_resp.get("items", [])]
            if not video_ids:
                continue

            # Fetch statistics in a single batch call
            stats_resp = (
                youtube.videos()
                .list(part="snippet,statistics", id=",".join(video_ids))
                .execute()
            )
            for vid in stats_resp.get("items", []):
                stats = vid.get("statistics", {})
                snippet = vid.get("snippet", {})
                engagement = {
                    "views": int(stats.get("viewCount", 0)),
                    "likes": int(stats.get("likeCount", 0)),
                    "comments": int(stats.get("commentCount", 0)),
                }
                url = f"https://www.youtube.com/watch?v={vid['id']}"
                items.append(ReferenceItem(
                    url=url,
                    platform="youtube",
                    title=snippet.get("title", ""),
                    engagement=engagement,
                ))
        except Exception:
            logger.warning("YouTube search failed for keyword '%s'", keyword, exc_info=True)

    return items


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PLATFORM_PATTERNS = [
    (re.compile(r"youtube\.com|youtu\.be"), "youtube"),
    (re.compile(r"tiktok\.com"), "tiktok"),
    (re.compile(r"linkedin\.com"), "linkedin"),
]


def _platform_from_url(url: str) -> str:
    """Infer the platform slug from a URL, defaulting to 'web'."""
    for pattern, name in _PLATFORM_PATTERNS:
        if pattern.search(url):
            return name
    return "web"
