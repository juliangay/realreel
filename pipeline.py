import os
import asyncio
import logging
import json
import time
from pathlib import Path
from google import genai
from icp import ICP, ResonanceProfile

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output")


async def capture_product(url: str, prompt: str, job_id: str, auth_state_path: str | None = None) -> Path:
    """Drive browser to capture product walkthrough.
    Uses Playwright for capture. Gemini Computer Use for driving is optional.
    Returns path to the recorded .webm file.

    Args:
        auth_state_path: Path to Playwright storage state JSON for authenticated sessions.
    """
    from playwright.async_api import async_playwright

    video_dir = OUTPUT_DIR / "raw_screencasts" / job_id
    video_dir.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1280, "height": 720},
            record_video_dir=str(video_dir),
            record_video_size={"width": 1280, "height": 720},
            storage_state=auth_state_path,
        )
        page = await context.new_page()

        # Inject synthetic cursor CSS
        await page.add_init_script("""
            const cursor = document.createElement('div');
            cursor.id = 'synthetic-cursor';
            cursor.style.cssText = 'width:20px;height:20px;border-radius:50%;background:rgba(255,255,255,0.9);border:2px solid #333;position:fixed;pointer-events:none;z-index:999999;transition:all 0.15s ease;box-shadow:0 2px 8px rgba(0,0,0,0.3);';
            document.addEventListener('DOMContentLoaded', () => document.body.appendChild(cursor));
            document.addEventListener('mousemove', e => {
                cursor.style.left = e.clientX - 10 + 'px';
                cursor.style.top = e.clientY - 10 + 'px';
            });
        """)

        try:
            await page.goto(url, wait_until="networkidle", timeout=30000)
        except Exception:
            await page.goto(url, wait_until="load", timeout=30000)

        # Wait for page to settle
        await page.wait_for_timeout(2000)

        # Take a hero screenshot for Veo seed / fallback still
        screenshot_path = OUTPUT_DIR / "assets" / job_id / "hero.png"
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(screenshot_path), full_page=False)

        # Automated walkthrough: scroll through the page with human-paced timing
        # Try to interact with visible interactive elements
        try:
            # Scroll down in steps to show content
            viewport_height = 720
            scroll_steps = 4
            for i in range(scroll_steps):
                await page.mouse.move(640, 360)  # center
                await page.wait_for_timeout(1500)
                await page.evaluate(f"window.scrollBy(0, {viewport_height // 2})")
                await page.wait_for_timeout(2000)

            # Scroll back to top
            await page.evaluate("window.scrollTo(0, 0)")
            await page.wait_for_timeout(1500)

            # Try clicking a prominent button/link if present
            buttons = await page.query_selector_all('button, a[href], [role="button"]')
            if buttons and len(buttons) > 0:
                try:
                    btn = buttons[0]
                    box = await btn.bounding_box()
                    if box:
                        await page.mouse.move(
                            box["x"] + box["width"] / 2,
                            box["y"] + box["height"] / 2,
                        )
                        await page.wait_for_timeout(1000)
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"Walkthrough interaction error: {e}")

        await page.wait_for_timeout(2000)

        # Close context to flush video
        await context.close()
        await browser.close()

    # Find the recorded video file
    videos = list(video_dir.glob("*.webm"))
    if not videos:
        raise FileNotFoundError(f"No video recorded in {video_dir}")
    return videos[0]


def generate_cards(
    icp: ICP,
    profile: "RenderProfile",
    resonance: ResonanceProfile,
    job_id: str,
    video_prompt: str,
) -> dict[str, Path]:
    """Generate title/hook and CTA cards via Gemini image generation.
    Returns dict of card_type -> file_path.
    """
    from profiles import RenderProfile  # avoid circular

    client = genai.Client()
    cards = {}
    asset_dir = OUTPUT_DIR / "assets" / job_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    # Determine aspect ratio string
    w, h = profile.width, profile.height
    if w > h:
        aspect = "landscape"
    elif h > w:
        aspect = "portrait"
    else:
        aspect = "square"

    hook_archetype = (
        resonance.hook_archetypes[0] if resonance.hook_archetypes else "result-first"
    )

    # Hook/title card
    hook_prompt = (
        f"Create a bold, modern marketing title card for a product video. "
        f"Style: {aspect}, dark background (#0B0F14), clean sans-serif typography. "
        f"Hook style: {hook_archetype}. "
        f"Text: A short punchy hook about '{video_prompt}'. "
        f"Tone: {icp.tone or 'professional and direct'}. "
        f"No stock photography. Minimal design. Bold white/accent text."
    )

    try:
        response = client.models.generate_images(
            model="imagen-4.0-generate-001",
            prompt=hook_prompt,
            config={"number_of_images": 1},
        )
        if response.generated_images:
            hook_path = asset_dir / f"hook_{profile.name}.png"
            hook_path.write_bytes(response.generated_images[0].image.image_bytes)
            cards["hook"] = hook_path
    except Exception as e:
        logger.warning(f"Hook card generation failed: {e}")

    # CTA end card
    cta_pattern = (
        resonance.cta_patterns[0] if resonance.cta_patterns else "Try it free"
    )
    cta_prompt = (
        f"Create a clean CTA (call-to-action) end card for a product video. "
        f"Style: {aspect}, dark background (#0B0F14). "
        f"CTA text: '{cta_pattern}'. "
        f"Tone: {icp.tone or 'professional'}. "
        f"Minimal, modern design with one clear action."
    )

    try:
        response = client.models.generate_images(
            model="imagen-4.0-generate-001",
            prompt=cta_prompt,
            config={"number_of_images": 1},
        )
        if response.generated_images:
            cta_path = asset_dir / f"cta_{profile.name}.png"
            cta_path.write_bytes(response.generated_images[0].image.image_bytes)
            cards["cta"] = cta_path
    except Exception as e:
        logger.warning(f"CTA card generation failed: {e}")

    return cards


def generate_broll(
    icp: ICP,
    resonance: ResonanceProfile,
    job_id: str,
    video_prompt: str,
    aspect_ratio: str = "16:9",
) -> Path | None:
    """Generate B-roll clip via Veo 3.1.
    Returns path to the downloaded video or None on failure.
    """
    client = genai.Client()
    asset_dir = OUTPUT_DIR / "assets" / job_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    motifs = (
        ", ".join(resonance.visual_motifs[:3])
        if resonance.visual_motifs
        else "modern tech"
    )

    prompt = (
        f"Short cinematic B-roll for a product video. "
        f"Visual style: {motifs}. "
        f"Theme: {video_prompt}. "
        f"Tone: {icp.tone or 'professional'}. "
        f"Modern, high-energy, clean transitions."
    )

    try:
        op = client.models.generate_videos(
            model="veo-3.1-generate-preview",
            prompt=prompt,
            config={"aspect_ratio": aspect_ratio},
        )

        # Poll with max attempts and jitter
        max_attempts = 60
        for attempt in range(max_attempts):
            if op.done:
                break
            time.sleep(10 + (attempt % 3))  # jitter
            try:
                op = client.operations.get(op)
            except Exception as e:
                logger.warning(f"Veo poll error (attempt {attempt}): {e}")

        if not op.done:
            logger.error("Veo generation timed out")
            return None

        if op.response and op.response.generated_videos:
            video_data = client.files.download(
                file=op.response.generated_videos[0].video
            )
            broll_path = asset_dir / f"broll_{aspect_ratio.replace(':', 'x')}.mp4"
            broll_path.write_bytes(video_data)
            return broll_path
    except Exception as e:
        logger.error(f"Veo B-roll generation failed: {e}")

    return None


def generate_music(
    resonance: ResonanceProfile, duration_s: int, job_id: str
) -> Path | None:
    """Generate soundtrack via Lyria.
    Returns path to the audio file or None on failure.
    """
    client = genai.Client()
    asset_dir = OUTPUT_DIR / "assets" / job_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    try:
        response = client.models.generate_content(
            model="lyria-3-clip-preview",
            contents=(
                f"Generate a {min(duration_s, 30)}-second {resonance.audio_style} music track "
                f"for a product demo video. Modern, clean, not overpowering. "
                f"Suitable as background music."
            ),
        )
        if response.candidates and response.candidates[0].content.parts:
            for part in response.candidates[0].content.parts:
                if hasattr(part, "inline_data") and part.inline_data:
                    music_path = asset_dir / "music.mp3"
                    music_path.write_bytes(part.inline_data.data)
                    return music_path
    except Exception as e:
        logger.warning(
            f"Lyria music generation failed (expected if not available): {e}"
        )

    return None
