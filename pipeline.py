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


async def _ai_walkthrough(page, prompt: str, job_id: str, max_steps: int = 12) -> list[dict]:
    """Drive the browser and capture key screenshots at each step.

    Instead of recording video, takes a screenshot before and after each
    action. Returns a list of shots with their screenshots, descriptions,
    and focus coordinates for Veo animation.
    """
    import base64

    client = genai.Client()
    history = []
    shots = []
    repeat_count = 0
    last_desc = ""

    shots_dir = OUTPUT_DIR / "assets" / job_id / "shots"
    shots_dir.mkdir(parents=True, exist_ok=True)

    # Capture the initial state
    screenshot = await page.screenshot()
    init_path = shots_dir / "shot_000.png"
    init_path.write_bytes(screenshot)
    shots.append({
        "path": str(init_path),
        "description": "Initial view — starting state",
        "action": "initial",
    })

    for step in range(max_steps):
        screenshot = await page.screenshot()
        b64 = base64.b64encode(screenshot).decode()

        stuck_hint = ""
        if repeat_count >= 2:
            stuck_hint = (
                "\nIMPORTANT: You have tried the same action multiple times and it "
                "is not working. Try a COMPLETELY DIFFERENT approach — click somewhere "
                "else, scroll, look for alternative navigation, or try a different "
                "part of the UI. Do NOT repeat the same action."
            )

        action_prompt = (
            f"You are driving a browser to capture key screens for a product demo video. "
            f"The goal: {prompt}\n\n"
            f"Step {step + 1}/{max_steps}. "
            f"{'Done so far: ' + '; '.join(history) + '. ' if history else ''}"
            f"Look at the current screenshot and decide the SINGLE next action.{stuck_hint}\n\n"
            f"Respond with EXACTLY one JSON object (no markdown, no explanation):\n"
            f'{{"action": "click", "x": 640, "y": 360, "description": "what you are clicking"}}\n'
            f'{{"action": "type", "text": "text to type", "description": "what field"}}\n'
            f'{{"action": "scroll", "direction": "down", "description": "why"}}\n'
            f'{{"action": "wait", "seconds": 2, "description": "waiting for..."}}\n'
            f'{{"action": "done", "description": "walkthrough complete"}}\n'
        )

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    {"text": action_prompt},
                    {"inline_data": {"mime_type": "image/png", "data": b64}},
                ],
            )

            import re
            text = response.text.strip()
            json_match = re.search(r'\{[^}]+\}', text)
            if not json_match:
                logger.warning(f"AI walkthrough step {step}: no JSON in response")
                continue

            action = json.loads(json_match.group())
        except Exception as e:
            logger.warning(f"AI walkthrough step {step} failed: {e}")
            continue

        act = action.get("action", "done")
        desc = action.get("description", "")

        # Detect repeated actions
        if desc == last_desc:
            repeat_count += 1
        else:
            repeat_count = 0
        last_desc = desc

        history.append(desc)
        logger.info(f"AI walkthrough step {step + 1}: {act} — {desc}")

        if act == "done":
            break
        elif act == "click":
            x, y = action.get("x", 640), action.get("y", 360)
            await page.mouse.move(x, y)
            await page.wait_for_timeout(500)
            await page.mouse.click(x, y)
            await page.wait_for_timeout(2000)
        elif act == "type":
            txt = action.get("text", "")
            await page.keyboard.type(txt, delay=80)
            await page.wait_for_timeout(1500)
        elif act == "scroll":
            direction = action.get("direction", "down")
            delta = 400 if direction == "down" else -400
            await page.evaluate(f"window.scrollBy(0, {delta})")
            await page.wait_for_timeout(1500)
        elif act == "wait":
            seconds = min(action.get("seconds", 2), 5)
            await page.wait_for_timeout(int(seconds * 1000))

        # Capture the result of this action
        post_screenshot = await page.screenshot()
        shot_path = shots_dir / f"shot_{step + 1:03d}.png"
        shot_path.write_bytes(post_screenshot)

        shot = {"path": str(shot_path), "description": desc, "action": act}
        if act == "click":
            shot["focus_x"] = action.get("x", 640)
            shot["focus_y"] = action.get("y", 360)

            # Create a zoomed crop around the click area for visual interest
            try:
                from PIL import Image as PILImage
                full_img = PILImage.open(shot_path)
                fw, fh = full_img.size
                cx, cy = shot["focus_x"], shot["focus_y"]
                # Crop a 2x zoomed region centered on the click
                crop_w, crop_h = fw // 2, fh // 2
                left = max(0, min(cx - crop_w // 2, fw - crop_w))
                top = max(0, min(cy - crop_h // 2, fh - crop_h))
                cropped = full_img.crop((left, top, left + crop_w, top + crop_h))
                cropped = cropped.resize((fw, fh), PILImage.LANCZOS)
                zoom_path = shots_dir / f"shot_{step + 1:03d}_zoom.png"
                cropped.save(zoom_path, "PNG")
                shots.append({
                    "path": str(zoom_path),
                    "description": f"Zoomed into: {desc}",
                    "action": "zoom",
                    "focus_x": fw // 2,
                    "focus_y": fh // 2,
                })
            except Exception as e:
                logger.warning(f"Zoom crop failed: {e}")

        shots.append(shot)

    # Ensure minimum 3 shots — if we have fewer, take additional screenshots
    # scrolling to show more of the page
    if len(shots) < 3:
        logger.info(f"Only {len(shots)} shots, adding more via scrolling")
        # Re-open browser to grab more screenshots if needed
        # (page is already closed, so use existing shots and duplicate with zooms)
        from PIL import Image as PILImage
        for i, existing in enumerate(list(shots)):
            if len(shots) >= 5:
                break
            try:
                img = PILImage.open(existing["path"])
                fw, fh = img.size
                # Create a zoom into center of each existing shot
                crop_w, crop_h = fw // 2, fh // 2
                cropped = img.crop((fw // 4, fh // 4, fw // 4 + crop_w, fh // 4 + crop_h))
                cropped = cropped.resize((fw, fh), PILImage.LANCZOS)
                zoom_path = shots_dir / f"shot_extra_zoom_{i:03d}.png"
                cropped.save(zoom_path, "PNG")
                shots.append({
                    "path": str(zoom_path),
                    "description": f"Detail view: {existing['description']}",
                    "action": "zoom",
                })
            except Exception:
                pass

    logger.info(f"Total shots for animation: {len(shots)}")
    return shots


def _select_best_shots(shots: list[dict], max_shots: int = 5) -> list[dict]:
    """Select the most visually distinct and interesting shots to animate.

    Deduplicates near-identical screenshots and picks a good mix of
    full views and zoomed details. Always includes the first and last shot.
    """
    if len(shots) <= max_shots:
        return shots

    from PIL import Image
    import hashlib

    # Score each shot for visual uniqueness by comparing file sizes
    # (crude but fast proxy for visual difference)
    selected = []
    seen_hashes = set()

    # Always include the first shot (initial view)
    selected.append(shots[0])

    for shot in shots[1:]:
        path = Path(shot["path"])
        if not path.exists():
            continue

        # Quick hash of downsampled image to detect near-duplicates
        try:
            img = Image.open(path).resize((64, 36))
            pixel_hash = hashlib.md5(img.tobytes()).hexdigest()[:8]
            if pixel_hash in seen_hashes:
                continue
            seen_hashes.add(pixel_hash)
        except Exception:
            pass

        selected.append(shot)

    # If still too many, prioritize: initial, zooms, clicks, then others
    if len(selected) > max_shots:
        prioritized = [selected[0]]  # initial
        zooms = [s for s in selected[1:] if s.get("action") == "zoom"]
        clicks = [s for s in selected[1:] if s.get("action") == "click"]
        others = [s for s in selected[1:] if s.get("action") not in ("zoom", "click")]

        # Interleave: click → zoom → click → zoom...
        remaining = max_shots - 1
        for group in [clicks, zooms, others]:
            for s in group:
                if remaining <= 0:
                    break
                if s not in prioritized:
                    prioritized.append(s)
                    remaining -= 1
        selected = prioritized

    logger.info(f"Selected {len(selected)} shots from {len(shots)} for animation")
    return selected


def _animate_screenshots(
    shots: list[dict],
    job_id: str,
    aspect_ratio: str = "16:9",
) -> list[Path]:
    """Animate the best screenshots using Veo 3 image-to-video.

    Selects 4-6 key shots, animates each with Veo, returns clip paths.
    """
    from google.genai import types

    # Select only the best shots to animate
    shots = _select_best_shots(shots, max_shots=5)

    client = genai.Client()
    clips_dir = OUTPUT_DIR / "assets" / job_id / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    clips = []

    for i, shot in enumerate(shots):
        shot_path = Path(shot["path"])
        if not shot_path.exists():
            continue

        desc = shot.get("description", "UI interaction")
        act = shot.get("action", "")

        # Vary the animation style based on shot type
        if act == "zoom":
            motion = "Slow, smooth push-in to highlight the key UI element."
        elif act == "click":
            motion = "Smooth zoom into the clicked area."
        elif act == "initial":
            motion = "Dramatic zoom-in from wide view to focus on the main UI. Cinematic reveal."
        else:
            motion = "Gentle parallax motion or slow pan across the screen."

        prompt = (
            f"Animate this screenshot with subtle camera motion only. "
            f"Motion: {motion} "
            f"CRITICAL: Do NOT add, change, or hallucinate any text. "
            f"Do NOT add watermarks, labels, or overlays. "
            f"Preserve the UI EXACTLY as shown — only add camera motion. "
            f"No speech, no sound. Duration: 3-5 seconds."
        )

        image_ref = types.Image(
            image_bytes=shot_path.read_bytes(),
            mime_type="image/png",
        )

        try:
            op = client.models.generate_videos(
                model="veo-3.0-generate-001",
                prompt=prompt,
                image=image_ref,
                config={"aspect_ratio": aspect_ratio},
            )

            # Poll for completion
            for attempt in range(60):
                if op.done:
                    break
                time.sleep(10 + (attempt % 3))
                try:
                    op = client.operations.get(op)
                except Exception as e:
                    logger.warning(f"Veo poll error (shot {i}, attempt {attempt}): {e}")

            if op.done and op.response and op.response.generated_videos:
                video_data = client.files.download(
                    file=op.response.generated_videos[0].video
                )
                clip_path = clips_dir / f"clip_{i:03d}.mp4"
                clip_path.write_bytes(video_data)
                clips.append(clip_path)
                logger.info(f"Animated shot {i}: {desc}")
            else:
                logger.warning(f"Veo animation timed out for shot {i}")
        except Exception as e:
            logger.warning(f"Veo animation failed for shot {i}: {e}")

        # Rate limit between requests
        if i < len(shots) - 1:
            time.sleep(5)

    return clips


def _stitch_clips(
    clips: list[Path],
    job_id: str,
) -> Path:
    """Concatenate animated clips into a single capture video using FFmpeg."""
    import subprocess

    stitch_dir = OUTPUT_DIR / "assets" / job_id
    stitch_dir.mkdir(parents=True, exist_ok=True)

    if len(clips) == 1:
        return clips[0]

    concat_list = stitch_dir / "clips_concat.txt"
    concat_list.write_text("\n".join(f"file '{c.resolve()}'" for c in clips))

    stitched = stitch_dir / "capture_stitched.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-an",
        str(stitched),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"Clip stitch failed: {result.stderr[:200]}")
        return clips[0]

    logger.info(f"Stitched {len(clips)} clips into {stitched}")
    return stitched


async def capture_product(url: str, prompt: str, job_id: str, auth_state_path: str | None = None) -> Path:
    """Drive browser and capture key screenshots, then animate with Veo.

    Instead of recording a live video, takes screenshots at key workflow
    moments and uses Veo image-to-video to create smooth animated clips.
    Returns path to the stitched capture video.

    Args:
        auth_state_path: Path to Playwright storage state JSON for authenticated sessions.
    """
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1280, "height": 720},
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
        asset_dir = OUTPUT_DIR / "assets" / job_id
        asset_dir.mkdir(parents=True, exist_ok=True)
        screenshot_path = asset_dir / "hero.png"
        await page.screenshot(path=str(screenshot_path), full_page=False)

        # Extract brand signals from the page
        brand_signals = await page.evaluate("""() => {
            const colors = new Map();
            const fonts = new Set();

            // Sample computed styles from visible elements
            const els = document.querySelectorAll('h1, h2, h3, a, button, [class*="brand"], [class*="logo"], nav, header, .btn, .cta');
            for (const el of els) {
                const style = getComputedStyle(el);
                const bg = style.backgroundColor;
                const fg = style.color;
                if (bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent') {
                    colors.set(bg, (colors.get(bg) || 0) + 1);
                }
                if (fg) {
                    colors.set(fg, (colors.get(fg) || 0) + 1);
                }
                if (style.fontFamily) {
                    fonts.add(style.fontFamily.split(',')[0].trim().replace(/['"]/g, ''));
                }
            }

            // Also check body and main background
            const bodyBg = getComputedStyle(document.body).backgroundColor;
            if (bodyBg && bodyBg !== 'rgba(0, 0, 0, 0)') {
                colors.set(bodyBg, (colors.get(bodyBg) || 0) + 5);
            }

            // Sort by frequency, take top colors
            const sorted = [...colors.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6);

            return {
                colors: sorted.map(([c]) => c),
                fonts: [...fonts].slice(0, 3),
            };
        }""")

        # Extract logo from the page
        logo_path = None
        try:
            logo_info = await page.evaluate("""() => {
                // Look for logo in common locations
                const selectors = [
                    'img[alt*="logo" i]',
                    'header img[alt*="logo" i]', 'nav img[alt*="logo" i]',
                    '[class*="logo" i] img', '[id*="logo" i] img',
                    'img[src*="logo" i]',
                    'header a img:first-of-type', 'nav a img:first-of-type',
                    'header svg[class*="logo" i]', 'nav svg[class*="logo" i]',
                    '[class*="logo" i] svg',
                    'svg[class*="logo" i]', 'svg[id*="logo" i]',
                ];
                for (const sel of selectors) {
                    const el = document.querySelector(sel);
                    if (!el) continue;
                    if (el.tagName === 'IMG' && el.src) {
                        return { type: 'img', src: el.src };
                    }
                    if (el.tagName === 'svg') {
                        return { type: 'svg', src: new XMLSerializer().serializeToString(el) };
                    }
                }
                // Fallback: first image in header/nav
                const fallback = document.querySelector('header img, nav img');
                if (fallback && fallback.src) {
                    return { type: 'img', src: fallback.src };
                }
                return null;
            }""")

            if logo_info:
                if logo_info["type"] == "img":
                    # Download the logo image
                    import urllib.request
                    logo_ext = logo_info["src"].split("?")[0].split(".")[-1][:4] or "png"
                    logo_path = asset_dir / f"logo.{logo_ext}"
                    response = await page.evaluate("""async (src) => {
                        const res = await fetch(src);
                        const buf = await res.arrayBuffer();
                        return Array.from(new Uint8Array(buf));
                    }""", logo_info["src"])
                    logo_path.write_bytes(bytes(response))
                elif logo_info["type"] == "svg":
                    logo_path = asset_dir / "logo.svg"
                    logo_path.write_text(logo_info["src"])
        except Exception as e:
            logger.warning(f"Logo extraction failed: {e}")

        # Extract web font files from stylesheets
        font_file_path = None
        try:
            font_urls = await page.evaluate("""() => {
                const urls = [];
                for (const sheet of document.styleSheets) {
                    try {
                        for (const rule of sheet.cssRules) {
                            if (rule instanceof CSSFontFaceRule) {
                                const src = rule.style.getPropertyValue('src');
                                const family = rule.style.getPropertyValue('font-family').replace(/['"]/g, '');
                                const weight = rule.style.getPropertyValue('font-weight') || '400';
                                // Extract url() values
                                const urlMatch = src.match(/url\\(['"]?([^'"\\)]+)['"]?\\)/);
                                if (urlMatch) {
                                    urls.push({ family, weight, url: urlMatch[1] });
                                }
                            }
                        }
                    } catch(e) {} // CORS blocks cross-origin sheets
                }
                return urls;
            }""")

            if font_urls:
                font_dir = asset_dir / "fonts"
                font_dir.mkdir(exist_ok=True)
                # Download fonts, prefer bold/700 weight, then regular/400
                sorted_fonts = sorted(font_urls, key=lambda f: (
                    0 if f["weight"] in ("700", "bold") else
                    1 if f["weight"] in ("400", "normal", "regular") else 2
                ))
                for font_info in sorted_fonts[:3]:
                    try:
                        font_url = font_info["url"]
                        # Make relative URLs absolute
                        if font_url.startswith("//"):
                            font_url = "https:" + font_url
                        elif font_url.startswith("/"):
                            from urllib.parse import urlparse
                            parsed = urlparse(url)
                            font_url = f"{parsed.scheme}://{parsed.netloc}{font_url}"

                        font_data = await page.evaluate("""async (src) => {
                            const res = await fetch(src);
                            const buf = await res.arrayBuffer();
                            return Array.from(new Uint8Array(buf));
                        }""", font_url)

                        ext = font_url.split("?")[0].split(".")[-1][:5] or "woff2"
                        safe_name = font_info["family"].replace(" ", "_")
                        dest = font_dir / f"{safe_name}_{font_info['weight']}.{ext}"
                        dest.write_bytes(bytes(font_data))

                        if font_file_path is None:
                            font_file_path = str(dest)
                    except Exception as e:
                        logger.warning(f"Font download failed for {font_info.get('family')}: {e}")
        except Exception as e:
            logger.warning(f"Font extraction failed: {e}")

        brand_signals["logo_path"] = str(logo_path) if logo_path and logo_path.exists() else None
        brand_signals["font_path"] = font_file_path

        # Save brand signals for downstream use
        brand_path = asset_dir / "brand.json"
        brand_path.write_text(json.dumps(brand_signals))

        # AI-driven walkthrough: capture key screenshots at each step
        shots = []
        try:
            shots = await _ai_walkthrough(page, prompt, job_id)
        except Exception as e:
            logger.warning(f"AI walkthrough failed, capturing fallback screenshots: {e}")
            # Fallback: take a few screenshots while scrolling
            shots_dir = asset_dir / "shots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            for i in range(4):
                ss = await page.screenshot()
                sp = shots_dir / f"shot_fallback_{i:03d}.png"
                sp.write_bytes(ss)
                shots.append({"path": str(sp), "description": f"Page scroll {i+1}", "action": "scroll"})
                await page.evaluate("window.scrollBy(0, 360)")
                await page.wait_for_timeout(1500)

        await context.close()
        await browser.close()

    # Save shots metadata
    shots_meta_path = asset_dir / "shots.json"
    shots_meta_path.write_text(json.dumps(shots))
    logger.info(f"Captured {len(shots)} screenshots")

    # Animate screenshots with Veo → short animated clips
    if shots:
        clips = await asyncio.to_thread(
            _animate_screenshots, shots, job_id,
        )
        if clips:
            capture_path = await asyncio.to_thread(_stitch_clips, clips, job_id)
            logger.info(f"Animated capture: {len(clips)} clips → {capture_path}")
        else:
            # Fallback: convert first screenshot to a still video
            capture_path = asset_dir / "capture_still.mp4"
            import subprocess
            first_shot = Path(shots[0]["path"])
            subprocess.run([
                "ffmpeg", "-y", "-loop", "1", "-i", str(first_shot),
                "-t", "5", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-vf", "fps=30", str(capture_path),
            ], capture_output=True)
    else:
        raise FileNotFoundError("No screenshots captured")

    return capture_path, brand_signals


def _parse_rgb(css_color: str) -> tuple[int, int, int]:
    """Parse 'rgb(r, g, b)' or 'rgba(r, g, b, a)' to (r, g, b)."""
    import re
    m = re.match(r'rgba?\((\d+),\s*(\d+),\s*(\d+)', css_color)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    # Try hex
    if css_color.startswith('#') and len(css_color) == 7:
        return int(css_color[1:3], 16), int(css_color[3:5], 16), int(css_color[5:7], 16)
    return (11, 15, 20)  # default dark


def _load_logo(logo_path: str | None, max_height: int) -> "Image.Image | None":
    """Load and resize logo, handling PNG/SVG/etc."""
    if not logo_path or not Path(logo_path).exists():
        return None
    from PIL import Image

    try:
        if logo_path.endswith(".svg"):
            # Convert SVG to PNG via cairosvg if available, else skip
            try:
                import cairosvg
                png_data = cairosvg.svg2png(url=logo_path, output_height=max_height)
                import io
                return Image.open(io.BytesIO(png_data)).convert("RGBA")
            except ImportError:
                logger.warning("cairosvg not available, skipping SVG logo")
                return None
        else:
            logo = Image.open(logo_path).convert("RGBA")
            # Scale to max_height preserving aspect ratio
            ratio = max_height / logo.height
            logo = logo.resize(
                (int(logo.width * ratio), max_height),
                Image.LANCZOS,
            )
            return logo
    except Exception as e:
        logger.warning(f"Logo load failed: {e}")
        return None


def _render_card(
    text: str,
    width: int,
    height: int,
    bg_color: tuple[int, int, int],
    text_color: tuple[int, int, int],
    accent_color: tuple[int, int, int] | None,
    out_path: Path,
    subtitle: str | None = None,
    font_path: str | None = None,
    logo_path: str | None = None,
) -> Path:
    """Render a clean title/CTA card with Pillow using the product's own font and logo."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    font_size = width // 14
    subtitle_size = width // 28

    # Try brand font first, then system fallbacks
    font = None
    subtitle_font = None
    font_sources = []
    if font_path:
        font_sources.append(font_path)
    font_sources.extend([
        "/usr/share/fonts/truetype/inter/Inter-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ])
    for font_name in font_sources:
        try:
            font = ImageFont.truetype(font_name, font_size)
            # For subtitle, try a lighter weight of the same font family
            try:
                subtitle_font = ImageFont.truetype(font_name, subtitle_size)
            except (OSError, IOError):
                subtitle_font = font
            break
        except (OSError, IOError):
            continue
    if font is None:
        font = ImageFont.load_default()
        subtitle_font = font

    # Safe margin: 10% on each side
    margin = int(width * 0.1)
    max_text_w = width - margin * 2

    # Load logo — cap both height and width within safe area
    logo_height = height // 10
    logo_img = _load_logo(logo_path, logo_height)
    if logo_img and logo_img.width > max_text_w:
        ratio = max_text_w / logo_img.width
        logo_img = logo_img.resize(
            (int(logo_img.width * ratio), int(logo_img.height * ratio)),
            Image.LANCZOS,
        )
        logo_height = logo_img.height

    # Word-wrap helper
    def _wrap(txt, fnt):
        words = txt.split()
        lines = []
        current = ""
        for word in words:
            test = f"{current} {word}".strip()
            bbox = draw.textbbox((0, 0), test, font=fnt)
            if bbox[2] - bbox[0] > max_text_w:
                if current:
                    lines.append(current)
                current = word
            else:
                current = test
        if current:
            lines.append(current)
        return lines

    # Word-wrap the main text
    lines = _wrap(text, font)

    # Word-wrap the subtitle
    sub_lines = _wrap(subtitle, subtitle_font) if subtitle else []

    # Calculate vertical layout
    line_height = font_size * 1.3
    sub_line_height = subtitle_size * 1.4
    total_height = line_height * len(lines)
    if sub_lines:
        total_height += subtitle_size * 0.5 + sub_line_height * len(sub_lines)
    if logo_img:
        total_height += logo_height + height // 20

    y_start = (height - total_height) / 2

    # Draw logo centered at top of content block
    if logo_img:
        logo_x = (width - logo_img.width) // 2
        img.paste(logo_img, (logo_x, int(y_start)), logo_img)
        y_start += logo_height + height // 20

    # Draw main text centered
    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        x = (width - (bbox[2] - bbox[0])) / 2
        draw.text((x, y_start + i * line_height), line, fill=text_color, font=font)

    # Draw subtitle lines centered
    if sub_lines:
        sub_y = y_start + len(lines) * line_height + subtitle_size * 0.5
        for i, line in enumerate(sub_lines):
            bbox = draw.textbbox((0, 0), line, font=subtitle_font)
            x = (width - (bbox[2] - bbox[0])) / 2
            draw.text(
                (x, sub_y + i * sub_line_height), line,
                fill=accent_color or text_color, font=subtitle_font,
            )

    # Add a subtle accent bar at top
    if accent_color:
        draw.rectangle([(0, 0), (width, 4)], fill=accent_color)

    img.save(out_path, "PNG")
    return out_path


def generate_cards(
    icp: ICP,
    profile: "RenderProfile",
    resonance: ResonanceProfile,
    job_id: str,
    video_prompt: str,
    brand_signals: dict | None = None,
) -> dict[str, Path]:
    """Generate title/hook and CTA cards.

    Uses Gemini to write the hook/CTA copy, then renders with Pillow
    using the product's brand colors.
    """
    from profiles import RenderProfile  # avoid circular

    client = genai.Client()
    cards = {}
    asset_dir = OUTPUT_DIR / "assets" / job_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    # Resolve brand colors
    bg_color = (11, 15, 20)  # dark default
    text_color = (255, 255, 255)
    accent_color = (66, 133, 244)  # blue default
    brand_font_path = None
    brand_logo_path = None
    if brand_signals:
        if brand_signals.get("colors"):
            colors = brand_signals["colors"]
            # Darkest color for background, lightest for text
            parsed = [_parse_rgb(c) for c in colors]
            by_brightness = sorted(parsed, key=lambda c: sum(c))
            bg_color = by_brightness[0]
            text_color = by_brightness[-1]
            if len(by_brightness) > 2:
                accent_color = by_brightness[len(by_brightness) // 2]
        brand_font_path = brand_signals.get("font_path")
        brand_logo_path = brand_signals.get("logo_path")

    hook_archetype = (
        resonance.hook_archetypes[0] if resonance.hook_archetypes else "result-first"
    )

    # Use Gemini to write the hook copy — lead with pain/outcome, not product
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                f"Write a single short punchy hook headline (max 8 words) for a social media product video. "
                f"Hook style: {hook_archetype}. "
                f"Topic: {video_prompt}. "
                f"Target audience: {icp.persona}. "
                f"Their pain points: {', '.join(icp.pains[:2]) if icp.pains else 'manual work'}. "
                f"Tone: {icp.tone or 'professional and direct'}. "
                f"\nRULES:\n"
                f"- Lead with the viewer's PAIN or DESIRED OUTCOME, not the product name.\n"
                f"- Bad: 'Introducing ShipStar's new blog feature'\n"
                f"- Good: 'Stop writing blogs manually.'\n"
                f"- Good: 'Blog posts in 20 seconds. No marketer needed.'\n"
                f"- Good: 'We turned a 3-hour task into 30 seconds.'\n"
                f"- Make the viewer understand WHY they should watch in under 2 seconds.\n"
                f"Return ONLY the headline text, nothing else."
            ),
        )
        hook_text = response.text.strip().strip('"')
    except Exception as e:
        logger.warning(f"Hook copy generation failed: {e}")
        hook_text = "Stop doing this manually."

    hook_path = asset_dir / f"hook_{profile.name}.png"
    _render_card(
        text=hook_text,
        width=profile.width,
        height=profile.height,
        bg_color=bg_color,
        text_color=text_color,
        accent_color=accent_color,
        out_path=hook_path,
        subtitle=icp.name or None,
        font_path=brand_font_path,
        logo_path=brand_logo_path,
    )
    cards["hook"] = hook_path

    # CTA end card — use Gemini to write actual CTA copy from the pattern
    cta_pattern = (
        resonance.cta_patterns[0] if resonance.cta_patterns else "Try it free"
    )
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                f"Write a single short call-to-action (max 8 words) for a social media product video end card. "
                f"CTA style: {cta_pattern}. "
                f"Product: {video_prompt}. "
                f"Target audience: {icp.persona}. "
                f"Tone: {icp.tone or 'professional and direct'}. "
                f"\nRULES:\n"
                f"- Use engagement-based CTAs that invite conversation, NOT generic 'Learn more'.\n"
                f"- Good: 'Comment \"demo\" and I'll send it.'\n"
                f"- Good: 'Want the template? Reply below.'\n"
                f"- Good: 'Try it on your own data.'\n"
                f"- Good: 'DM me for early access.'\n"
                f"- Bad: 'Learn more' / 'Visit our website' / just a URL.\n"
                f"Return ONLY the CTA text, nothing else. No quotes, no explanation."
            ),
        )
        cta_text = response.text.strip().strip('"')
    except Exception as e:
        logger.warning(f"CTA copy generation failed: {e}")
        cta_text = "Try it free"

    cta_path = asset_dir / f"cta_{profile.name}.png"
    _render_card(
        text=cta_text,
        width=profile.width,
        height=profile.height,
        bg_color=bg_color,
        text_color=text_color,
        accent_color=accent_color,
        out_path=cta_path,
        subtitle=icp.desired_outcomes[0] if icp.desired_outcomes else None,
        font_path=brand_font_path,
        logo_path=brand_logo_path,
    )
    cards["cta"] = cta_path

    return cards


def generate_broll(
    icp: ICP,
    resonance: ResonanceProfile,
    job_id: str,
    video_prompt: str,
    aspect_ratio: str = "16:9",
    brand_signals: dict | None = None,
) -> Path | None:
    """Generate B-roll clip via Veo 3.1 using the hero screenshot as a
    reference image and brand colors/fonts extracted from the product page.
    Returns path to the downloaded video or None on failure.
    """
    from google.genai import types

    client = genai.Client()
    asset_dir = OUTPUT_DIR / "assets" / job_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    motifs = (
        ", ".join(resonance.visual_motifs[:3])
        if resonance.visual_motifs
        else "modern tech"
    )

    # Build brand-aware prompt
    brand_desc = ""
    if brand_signals:
        colors = brand_signals.get("colors", [])
        fonts = brand_signals.get("fonts", [])
        if colors:
            brand_desc += f"Use the product's brand color palette: {', '.join(colors[:4])}. "
        if fonts:
            brand_desc += f"Typography style inspired by: {', '.join(fonts[:2])}. "

    prompt = (
        f"Short cinematic B-roll transition for a product demo video. "
        f"Visual style: {motifs}. "
        f"{brand_desc}"
        f"Theme: {video_prompt}. "
        f"Tone: {icp.tone or 'professional'}. "
        f"The B-roll should feel like a natural extension of the product's UI and brand identity. "
        f"Modern, high-energy, clean transitions. "
        f"Visuals only — NO speech, NO voiceover, NO narration, NO sound effects."
    )

    # Use hero screenshot as reference image if available
    hero_path = asset_dir / "hero.png"
    image_ref = None
    if hero_path.exists():
        image_ref = types.Image(image_bytes=hero_path.read_bytes(), mime_type="image/png")

    try:
        op = client.models.generate_videos(
            model="veo-3.0-generate-001",
            prompt=prompt,
            image=image_ref,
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
                f"Generate a {min(duration_s, 30)}-second {resonance.audio_style} instrumental music track "
                f"for a product demo video. Modern, clean, not overpowering. "
                f"Suitable as background music under a voiceover. "
                f"INSTRUMENTAL ONLY — absolutely NO vocals, NO singing, NO speech, NO humming."
            ),
        )
        if (response.candidates
                and response.candidates[0].content
                and response.candidates[0].content.parts):
            for part in response.candidates[0].content.parts:
                if hasattr(part, "inline_data") and part.inline_data:
                    music_path = asset_dir / "music.mp3"
                    music_path.write_bytes(part.inline_data.data)
                    return music_path
        logger.warning("Lyria returned no audio content")
    except Exception as e:
        logger.warning(
            f"Lyria music generation failed (expected if not available): {e}"
        )

    return None


def generate_voiceover(
    icp: ICP,
    resonance: ResonanceProfile,
    job_id: str,
    video_prompt: str,
    duration_s: int = 25,
) -> Path | None:
    """Generate a voiceover for the product demo.

    1. Uses Gemini to write a short narration script
    2. Uses Gemini TTS to generate speech audio

    Returns path to the voiceover audio file or None on failure.
    """
    from google.genai import types
    import wave

    client = genai.Client()
    asset_dir = OUTPUT_DIR / "assets" / job_id
    asset_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Write the voiceover script
    try:
        script_response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                f"Write a short voiceover script (~{duration_s} seconds when spoken) "
                f"for a social media product demo video.\n\n"
                f"Product demo: {video_prompt}\n"
                f"Target audience: {icp.persona}\n"
                f"Their pain points: {', '.join(icp.pains[:2]) if icp.pains else 'manual work'}\n"
                f"Tone: {icp.tone or 'professional and direct'}\n\n"
                f"RULES:\n"
                f"- Open with the pain or outcome, NOT the product name.\n"
                f"- Follow: pain (2-3s) → show what the product does (10-15s) → proof/outcome (3-5s) → CTA (2-3s).\n"
                f"- Keep it conversational, builder-to-builder.\n"
                f"- Use short, punchy sentences.\n"
                f"- Do NOT use marketing jargon.\n"
                f"- Do NOT include stage directions, timestamps, or labels — just the spoken words.\n"
                f"- About 60-80 words total.\n\n"
                f"Return ONLY the script text, nothing else."
            ),
        )
        script = script_response.text.strip().strip('"')
        logger.info(f"Voiceover script: {script[:100]}...")
    except Exception as e:
        logger.warning(f"Voiceover script generation failed: {e}")
        return None

    # Step 2: Generate speech with Gemini TTS
    try:
        tts_response = client.models.generate_content(
            model="gemini-2.5-flash-preview-tts",
            contents=script,
            config=types.GenerateContentConfig(
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name="Kore"
                        )
                    )
                ),
                response_modalities=["AUDIO"],
            ),
        )

        if tts_response.candidates and tts_response.candidates[0].content.parts:
            part = tts_response.candidates[0].content.parts[0]
            if hasattr(part, "inline_data") and part.inline_data:
                pcm_data = part.inline_data.data

                # Convert raw PCM (L16, 24kHz, mono) to WAV
                wav_path = asset_dir / "voiceover.wav"
                with wave.open(str(wav_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)  # 16-bit
                    wf.setframerate(24000)
                    wf.writeframes(pcm_data)

                logger.info(f"Voiceover generated: {wav_path}")
                return wav_path
    except Exception as e:
        logger.warning(f"Voiceover TTS generation failed: {e}")

    return None
