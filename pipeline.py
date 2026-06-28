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


async def _ai_walkthrough(page, prompt: str, max_steps: int = 12) -> list[dict]:
    """Use Gemini to visually navigate the product based on the video prompt.

    Takes screenshots, asks Gemini what to do next, executes the action.
    Returns a timeline of actions with timestamps and coordinates for editing.
    """
    import base64

    client = genai.Client()
    history = []
    timeline = []
    repeat_count = 0
    last_desc = ""
    start_time = time.time()

    for step in range(max_steps):
        # Take screenshot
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
            f"You are driving a browser to record a product demo video. "
            f"The goal: {prompt}\n\n"
            f"Step {step + 1}/{max_steps}. "
            f"{'Here is what you have done so far: ' + '; '.join(history) + '. ' if history else ''}"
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

            # Parse the action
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
        ts = time.time() - start_time
        logger.info(f"AI walkthrough step {step + 1}: {act} — {desc}")

        if act == "done":
            timeline.append({"t": ts, "action": "done", "description": desc})
            break
        elif act == "click":
            x, y = action.get("x", 640), action.get("y", 360)
            timeline.append({"t": ts, "action": "click", "x": x, "y": y, "description": desc})
            await page.mouse.move(x, y)
            await page.wait_for_timeout(500)
            await page.mouse.click(x, y)
            await page.wait_for_timeout(2000)
        elif act == "type":
            txt = action.get("text", "")
            timeline.append({"t": ts, "action": "type", "text": txt, "description": desc})
            await page.keyboard.type(txt, delay=80)
            await page.wait_for_timeout(1500)
        elif act == "scroll":
            direction = action.get("direction", "down")
            timeline.append({"t": ts, "action": "scroll", "direction": direction, "description": desc})
            delta = 400 if direction == "down" else -400
            await page.evaluate(f"window.scrollBy(0, {delta})")
            await page.wait_for_timeout(1500)
        elif act == "wait":
            seconds = min(action.get("seconds", 2), 5)
            timeline.append({"t": ts, "action": "wait", "seconds": seconds, "description": desc})
            await page.wait_for_timeout(int(seconds * 1000))

    return timeline


async def _edit_screencast(
    raw_path: Path,
    timeline: list[dict],
    job_id: str,
    viewport_w: int = 1280,
    viewport_h: int = 720,
) -> Path:
    """Edit a raw screencast using the action timeline.

    - Cuts out dead time between actions (keeps 0.5s before, 2s after each action)
    - Adds smooth zoom into click/type coordinates
    - Concatenates segments in order

    Returns path to the edited video.
    """
    import subprocess

    if not timeline:
        return raw_path

    edit_dir = OUTPUT_DIR / "edited" / job_id
    edit_dir.mkdir(parents=True, exist_ok=True)

    # Get video duration
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(raw_path)],
        capture_output=True, text=True,
    )
    try:
        total_duration = float(probe.stdout.strip())
    except (ValueError, AttributeError):
        logger.warning("Could not probe video duration, skipping edit")
        return raw_path

    # Build segments: for each action, keep a window around it
    PRE_ACTION = 0.5   # seconds before action to include
    POST_ACTION = 2.5  # seconds after action to include
    ZOOM_SCALE = 1.6   # zoom factor for click regions

    segments = []
    for i, event in enumerate(timeline):
        if event["action"] == "done":
            continue

        start = max(0, event["t"] - PRE_ACTION)
        end = min(total_duration, event["t"] + POST_ACTION)

        # Merge with next event if they're close together
        if i + 1 < len(timeline) and timeline[i + 1]["t"] - event["t"] < POST_ACTION + 1:
            end = min(total_duration, timeline[i + 1]["t"] + POST_ACTION)

        # Skip if this overlaps with previous segment
        if segments and start < segments[-1]["end"]:
            segments[-1]["end"] = max(segments[-1]["end"], end)
            # Keep zoom info from the more interesting action
            if event["action"] == "click":
                segments[-1]["zoom_x"] = event.get("x")
                segments[-1]["zoom_y"] = event.get("y")
            continue

        seg = {"start": start, "end": end, "action": event["action"]}
        if event["action"] == "click":
            seg["zoom_x"] = event.get("x")
            seg["zoom_y"] = event.get("y")
        elif event["action"] == "type":
            seg["zoom_x"] = viewport_w // 2
            seg["zoom_y"] = viewport_h // 2
        segments.append(seg)

    if not segments:
        return raw_path

    # Generate each segment with FFmpeg
    seg_files = []
    for i, seg in enumerate(segments):
        seg_path = edit_dir / f"seg_{i:03d}.mp4"
        duration = seg["end"] - seg["start"]

        if seg.get("zoom_x") is not None:
            # Zoom into the action point
            zx = seg["zoom_x"] / viewport_w
            zy = seg["zoom_y"] / viewport_h
            # Calculate crop region centered on the action point
            crop_w = viewport_w / ZOOM_SCALE
            crop_h = viewport_h / ZOOM_SCALE
            # Clamp crop origin so it stays in bounds
            cx = max(0, min(zx * viewport_w - crop_w / 2, viewport_w - crop_w))
            cy = max(0, min(zy * viewport_h - crop_h / 2, viewport_h - crop_h))

            # First half: zoom in, second half: zoomed
            filter_str = (
                f"crop={int(crop_w)}:{int(crop_h)}:{int(cx)}:{int(cy)},"
                f"scale={viewport_w}:{viewport_h}:flags=lanczos"
            )
        else:
            filter_str = f"scale={viewport_w}:{viewport_h}:flags=lanczos"

        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{seg['start']:.2f}",
            "-t", f"{duration:.2f}",
            "-i", str(raw_path),
            "-vf", filter_str,
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-an",
            str(seg_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and seg_path.exists():
            seg_files.append(seg_path)
        else:
            logger.warning(f"Segment {i} failed: {result.stderr[:200]}")

    if not seg_files:
        return raw_path

    # Concatenate segments
    concat_list = edit_dir / "concat.txt"
    concat_list.write_text("\n".join(f"file '{f.name}'" for f in seg_files))

    edited_path = edit_dir / "edited.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_list),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        str(edited_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        logger.warning(f"Concat failed: {result.stderr[:200]}")
        return raw_path

    logger.info(f"Edited screencast: {len(seg_files)} segments, {edited_path}")
    return edited_path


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

        # AI-driven walkthrough: Gemini looks at screenshots and decides actions
        timeline = []
        try:
            timeline = await _ai_walkthrough(page, prompt)
        except Exception as e:
            logger.warning(f"AI walkthrough failed, falling back to scroll: {e}")
            for i in range(3):
                await page.evaluate(f"window.scrollBy(0, 360)")
                await page.wait_for_timeout(2000)

        await page.wait_for_timeout(2000)

        # Close context to flush video
        await context.close()
        await browser.close()

    # Find the recorded video file
    videos = list(video_dir.glob("*.webm"))
    if not videos:
        raise FileNotFoundError(f"No video recorded in {video_dir}")
    raw_path = videos[0]

    # Save timeline for reuse
    timeline_path = asset_dir / "timeline.json"
    timeline_path.write_text(json.dumps(timeline))

    # Edit the screencast: cut dead time, add zooms
    if timeline:
        edited_path = await _edit_screencast(raw_path, timeline, job_id)
        logger.info(f"Edited screencast: {edited_path}")
    else:
        edited_path = raw_path

    return edited_path, brand_signals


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
            model="veo-3.1-generate-preview",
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
