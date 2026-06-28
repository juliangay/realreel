import uuid
import asyncio
import datetime
import json
import logging
from pathlib import Path
from fastmcp import FastMCP

from loop import run_loop

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# --- Job state [durability: later] ---
JOBS: dict[str, dict] = {}
AUTH_SESSIONS: dict[str, dict] = {}
_BG_TASKS: set[asyncio.Task] = set()
_SEM = asyncio.Semaphore(1)

AUTH_DIR = Path("output/auth_sessions")
AUTH_DIR.mkdir(parents=True, exist_ok=True)

mcp = FastMCP("product-video-factory")


@mcp.tool()
async def create_auth_session(
    login_url: str,
    email: str,
    password: str,
    email_selector: str = 'input[type="email"], input[name="email"], input[name="username"], #email, #username',
    password_selector: str = 'input[type="password"], input[name="password"], #password',
    submit_selector: str = 'button[type="submit"], input[type="submit"], button:has-text("Log in"), button:has-text("Sign in")',
    post_login_wait_ms: int = 5000,
) -> dict:
    """Create an authenticated browser session for recording internal product walkthroughs.

    Launches a browser, navigates to the login page, fills credentials, submits,
    and saves the authenticated session state. Returns a session_id to pass to
    launch_video_generation.

    Args:
        login_url: URL of the login page
        email: Email or username to log in with
        password: Password to log in with
        email_selector: CSS selector for the email/username input (default covers common patterns)
        password_selector: CSS selector for the password input (default covers common patterns)
        submit_selector: CSS selector for the submit button (default covers common patterns)
        post_login_wait_ms: Time to wait after login for redirects/loading (default 5000ms)

    Returns:
        Dict with session_id and status
    """
    from playwright.async_api import async_playwright

    session_id = uuid.uuid4().hex[:8]
    state_path = AUTH_DIR / f"{session_id}.json"

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1280, "height": 720},
        )
        page = await context.new_page()

        try:
            await page.goto(login_url, wait_until="networkidle", timeout=30000)
        except Exception:
            await page.goto(login_url, wait_until="load", timeout=30000)

        await page.wait_for_timeout(2000)

        # Fill email — try each selector in the comma-separated list
        email_filled = False
        for sel in email_selector.split(", "):
            try:
                el = page.locator(sel.strip()).first
                if await el.is_visible(timeout=2000):
                    await el.fill(email)
                    email_filled = True
                    break
            except Exception:
                continue

        if not email_filled:
            await browser.close()
            return {"session_id": session_id, "status": "failed", "error": "Could not find email/username input"}

        # Fill password
        password_filled = False
        for sel in password_selector.split(", "):
            try:
                el = page.locator(sel.strip()).first
                if await el.is_visible(timeout=2000):
                    await el.fill(password)
                    password_filled = True
                    break
            except Exception:
                continue

        if not password_filled:
            await browser.close()
            return {"session_id": session_id, "status": "failed", "error": "Could not find password input"}

        # Submit
        submitted = False
        for sel in submit_selector.split(", "):
            try:
                el = page.locator(sel.strip()).first
                if await el.is_visible(timeout=2000):
                    await el.click()
                    submitted = True
                    break
            except Exception:
                continue

        if not submitted:
            # Fallback: press Enter
            await page.keyboard.press("Enter")

        # Wait for login to complete
        await page.wait_for_timeout(post_login_wait_ms)

        # Check if we landed somewhere new (basic success heuristic)
        final_url = page.url

        # Save storage state
        state = await context.storage_state()
        state_path.write_text(json.dumps(state))

        await browser.close()

    AUTH_SESSIONS[session_id] = {
        "session_id": session_id,
        "login_url": login_url,
        "final_url": final_url,
        "state_path": str(state_path),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    logger.info(f"Auth session {session_id} created: {login_url} -> {final_url}")
    return {
        "session_id": session_id,
        "status": "success",
        "login_url": login_url,
        "landed_on": final_url,
    }


@mcp.tool()
async def launch_video_generation(
    url: str,
    video_prompt: str,
    icp: dict,
    profiles: list[str] | None = None,
    max_iterations: int = 3,
    auth_session: str | None = None,
    reuse_capture_from: str | None = None,
) -> str:
    """Launch an ICP-optimizing video generation job.

    Args:
        url: Product URL to capture
        video_prompt: Description of what to show in the product walkthrough
        icp: ICP specification dict with keys: name, persona, pains, desired_outcomes,
             platforms, seed_accounts, seed_reference_urls, keywords, tone, banned_styles
        profiles: Render profiles to generate (default: social_vertical + landscape).
                  Options: social_vertical, feed_portrait, square, landscape, youtube
        max_iterations: Max self-critique iterations (default 3)
        auth_session: Session ID from create_auth_session for authenticated walkthroughs
        reuse_capture_from: Job ID to reuse the screen capture from (skips re-recording)

    Returns:
        job_id for monitoring
    """
    if profiles is None:
        profiles = ["social_vertical", "landscape"]

    # Resolve auth storage state path
    auth_state_path = None
    if auth_session:
        if auth_session not in AUTH_SESSIONS:
            return f"Error: auth session '{auth_session}' not found"
        auth_state_path = AUTH_SESSIONS[auth_session]["state_path"]

    job_id = uuid.uuid4().hex[:8]

    JOBS[job_id] = {
        "job_id": job_id,
        "url": url,
        "prompt": video_prompt,
        "icp": icp,
        "profiles": profiles,
        "max_iterations": max_iterations,
        "auth_state_path": auth_state_path,
        "reuse_capture_from": reuse_capture_from,
        "status": "Queued",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "logs": [],
        "iterations": [],
        "best": None,
    }

    async def _run():
        async with _SEM:
            await run_loop(job_id, JOBS)

    task = asyncio.create_task(_run())
    _BG_TASKS.add(task)
    task.add_done_callback(_BG_TASKS.discard)

    logger.info(f"Launched job {job_id} for {url}")
    return job_id


@mcp.tool()
async def regenerate_video(
    source_job_id: str,
    feedback: str | None = None,
    profiles: list[str] | None = None,
    max_iterations: int = 3,
) -> str:
    """Generate a new variation of a previous video, reusing the same screen
    capture, ICP, and prompt. Regenerates B-roll, cards, music, and recomposes.

    Args:
        source_job_id: Job ID to base the new variation on
        feedback: Human feedback to guide the regeneration (e.g. "make the hook
                  punchier", "use warmer colors in the B-roll", "faster pacing")
        profiles: Override render profiles (default: same as source job)
        max_iterations: Max self-critique iterations (default 3)

    Returns:
        New job_id for monitoring
    """
    if source_job_id not in JOBS:
        return f"Error: job '{source_job_id}' not found"

    source = JOBS[source_job_id]

    # Append feedback to the prompt so generators and critic account for it
    prompt = source["prompt"]
    if feedback:
        prompt = f"{prompt}\n\nHuman feedback on previous version: {feedback}"

    return await launch_video_generation(
        url=source["url"],
        video_prompt=prompt,
        icp=source["icp"],
        profiles=profiles or source["profiles"],
        max_iterations=max_iterations,
        reuse_capture_from=source.get("reuse_capture_from") or source_job_id,
    )


@mcp.tool()
async def monitor_job_status(job_id: str) -> dict:
    """Get full status of a video generation job.

    Returns job record including status, logs, per-iteration scores, and outputs.
    """
    if job_id not in JOBS:
        return {"error": f"Job {job_id} not found"}
    return JOBS[job_id]


@mcp.resource("factory://dashboard")
async def dashboard() -> str:
    """Markdown summary of all jobs, status, iteration scores, outputs."""
    if not JOBS:
        return "# Video Factory Dashboard\n\nNo jobs yet."

    lines = ["# Video Factory Dashboard\n"]

    for job_id, job in JOBS.items():
        lines.append(f"## Job `{job_id}`")
        lines.append(f"- **URL:** {job['url']}")
        lines.append(f"- **Status:** {job['status']}")
        lines.append(f"- **Created:** {job['created_at']}")
        lines.append(f"- **Profiles:** {', '.join(job['profiles'])}")

        if job.get("iterations"):
            lines.append("\n### Iterations")
            for it in job["iterations"]:
                lines.append(
                    f"- v{it['version']} ({it.get('profile', '?')}): "
                    f"weighted={it.get('weighted_score', '?'):.1f} "
                    f"scores={it.get('scores', {})}"
                )

        if job.get("best"):
            lines.append("\n### Best Outputs")
            for profile, path in job["best"].items():
                lines.append(f"- **{profile}:** `{path}`")

        if job.get("logs"):
            lines.append("\n### Recent Logs")
            for log in job["logs"][-5:]:
                lines.append(f"- {log}")

        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8000))
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
