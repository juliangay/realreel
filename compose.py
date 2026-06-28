import asyncio
import logging
from pathlib import Path
from profiles import RenderProfile

logger = logging.getLogger(__name__)

BG_COLOR = "#0B0F14"


async def normalize_segment(input_path: Path, output_path: Path, profile: RenderProfile) -> Path:
    """Normalize a single segment to profile canvas dimensions."""
    w, h, fps = profile.width, profile.height, profile.fps

    # Check if input has audio
    probe_cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a",
        "-show_entries", "stream=codec_type", "-of", "csv=p=0",
        str(input_path)
    ]
    proc = await asyncio.create_subprocess_exec(
        *probe_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stdout, _ = await proc.communicate()
    has_audio = b"audio" in stdout

    filter_parts = [
        f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={BG_COLOR},"
        f"setsar=1,fps={fps}[v]"
    ]

    cmd = ["ffmpeg", "-y", "-i", str(input_path)]

    if has_audio:
        cmd += ["-filter_complex", filter_parts[0], "-map", "[v]", "-map", "0:a",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k",
                "-pix_fmt", "yuv420p", str(output_path)]
    else:
        # Add silent audio track
        filter_complex = (
            f"{filter_parts[0]};"
            f"anullsrc=r=44100:cl=stereo[a]"
        )
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                "-filter_complex", filter_parts[0],
                "-map", "[v]", "-map", "1:a",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest", "-pix_fmt", "yuv420p", str(output_path)]

    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        logger.error(f"FFmpeg normalize failed: {stderr.decode()[-500:]}")
        raise RuntimeError(f"FFmpeg normalize failed for {input_path}")
    return output_path


async def image_to_video(image_path: Path, output_path: Path, profile: RenderProfile,
                         duration_s: float = 3.0) -> Path:
    """Convert a still image to a video segment with the profile dimensions."""
    w, h, fps = profile.width, profile.height, profile.fps
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1", "-i", str(image_path),
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
        "-filter_complex",
        f"[0:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
        f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color={BG_COLOR},"
        f"setsar=1,fps={fps}[v]",
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-t", str(duration_s), "-shortest",
        "-pix_fmt", "yuv420p", str(output_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        logger.error(f"FFmpeg image_to_video failed: {stderr.decode()[-500:]}")
        raise RuntimeError(f"image_to_video failed for {image_path}")
    return output_path


async def overlay_device_frame(capture_path: Path, output_path: Path,
                                profile: RenderProfile) -> Path:
    """Overlay capture into a device frame template using the known cutout rect."""
    if not profile.frame_template or not profile.frame_cutout:
        # No frame template - just normalize
        return await normalize_segment(capture_path, output_path, profile)

    template = Path(profile.frame_template)
    if not template.exists():
        logger.warning(f"Frame template not found: {template}, skipping overlay")
        return await normalize_segment(capture_path, output_path, profile)

    cx, cy, cw, ch = profile.frame_cutout
    w, h, fps = profile.width, profile.height, profile.fps

    filter_complex = (
        f"[0:v]scale={cw}:{ch},setsar=1[cap];"
        f"color=c={BG_COLOR}:s={w}x{h}:r={fps}[bg];"
        f"[bg][cap]overlay={cx}:{cy}[withcap];"
        f"[withcap][1:v]overlay=0:0,fps={fps}[v]"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", str(capture_path),
        "-i", str(template),
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
        "-filter_complex", filter_complex,
        "-map", "[v]", "-map", "2:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-pix_fmt", "yuv420p", str(output_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        logger.error(f"FFmpeg overlay failed: {stderr.decode()[-500:]}")
        return await normalize_segment(capture_path, output_path, profile)
    return output_path


async def concat_segments(segments: list[Path], output_path: Path, profile: RenderProfile) -> Path:
    """Concatenate normalized segments into final video."""
    if not segments:
        raise ValueError("No segments to concatenate")

    if len(segments) == 1:
        # Just copy/normalize the single segment
        return await normalize_segment(segments[0], output_path, profile)

    # Build concat file
    concat_file = output_path.parent / f"{output_path.stem}_concat.txt"
    with open(concat_file, "w") as f:
        for seg in segments:
            f.write(f"file '{seg.resolve()}'\n")

    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(concat_file),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        "-pix_fmt", "yuv420p", str(output_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    _, stderr = await proc.communicate()

    # Cleanup concat file
    concat_file.unlink(missing_ok=True)

    if proc.returncode != 0:
        logger.error(f"FFmpeg concat failed: {stderr.decode()[-500:]}")
        raise RuntimeError("FFmpeg concat failed")
    return output_path


async def mix_audio(video_path: Path, music_path: Path, output_path: Path,
                    music_volume: float = 0.3) -> Path:
    """Mix background music under the video's existing audio."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path), "-i", str(music_path),
        "-filter_complex",
        f"[1:a]volume={music_volume}[music];"
        f"[0:a][music]amix=inputs=2:duration=first[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
        str(output_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        logger.warning(f"Audio mix failed: {stderr.decode()[-300:]}")
        return video_path  # fallback to original
    return output_path


async def compose_final(capture_path: Path, cards: dict[str, Path],
                        broll_path: Path | None, music_path: Path | None,
                        profile: RenderProfile, job_id: str,
                        voiceover_path: Path | None = None) -> Path:
    """Full composition pipeline for one profile: cards + capture + CTA, with optional B-roll, voiceover, and music."""
    work_dir = Path("output/assets") / job_id / profile.name
    work_dir.mkdir(parents=True, exist_ok=True)

    final_dir = Path("output/final") / profile.name
    final_dir.mkdir(parents=True, exist_ok=True)

    segments = []
    seg_idx = 0

    # Structure follows social demo best practices:
    # Hook (0-2s) → Product capture (by second 3) → B-roll transition → CTA
    # Product must be visible by second 3 — no long intros.

    # 1. Hook card — 2s max (pain/outcome, not logo intro)
    if "hook" in cards:
        hook_seg = work_dir / f"seg_{seg_idx:02d}_hook.mp4"
        await image_to_video(cards["hook"], hook_seg, profile, duration_s=2.0)
        segments.append(hook_seg)
        seg_idx += 1

    # 2. Product capture (main content) — show the product immediately after hook
    capture_seg = work_dir / f"seg_{seg_idx:02d}_capture.mp4"
    await overlay_device_frame(capture_path, capture_seg, profile)
    segments.append(capture_seg)
    seg_idx += 1

    # 3. B-roll transition (if available) — after the product demo, strip its audio
    if broll_path and broll_path.exists():
        broll_seg = work_dir / f"seg_{seg_idx:02d}_broll.mp4"
        await normalize_segment(broll_path, broll_seg, profile)
        # Trim to 3s and strip audio (we use our own voiceover + music)
        trimmed = work_dir / f"seg_{seg_idx:02d}_broll_trim.mp4"
        trim_cmd = [
            "ffmpeg", "-y", "-i", str(broll_seg), "-t", "3",
            "-an", "-c:v", "copy", str(trimmed)
        ]
        proc = await asyncio.create_subprocess_exec(
            *trim_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        await proc.communicate()
        # Re-add silent audio so concat works
        if proc.returncode == 0:
            silent = work_dir / f"seg_{seg_idx:02d}_broll_silent.mp4"
            silent_cmd = [
                "ffmpeg", "-y", "-i", str(trimmed),
                "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                "-shortest", str(silent)
            ]
            proc2 = await asyncio.create_subprocess_exec(
                *silent_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            await proc2.communicate()
            segments.append(silent if proc2.returncode == 0 else trimmed)
        else:
            segments.append(broll_seg)
        seg_idx += 1

    # 4. CTA end card — 5s (engagement-based, gives voiceover room to finish)
    if "cta" in cards:
        cta_seg = work_dir / f"seg_{seg_idx:02d}_cta.mp4"
        await image_to_video(cards["cta"], cta_seg, profile, duration_s=5.0)
        segments.append(cta_seg)

    # Concat all segments
    composed = final_dir / f"{job_id}.mp4"
    await concat_segments(segments, composed, profile)

    # Mix audio: voiceover (primary) + music (background)
    # Pad voiceover with 1.5s silence at the end so it doesn't get cut off
    if voiceover_path and voiceover_path.exists():
        if music_path and music_path.exists():
            # Mix voiceover + music together, then overlay on video
            with_audio = final_dir / f"{job_id}_audio.mp4"
            mix_cmd = [
                "ffmpeg", "-y",
                "-i", str(composed),
                "-i", str(voiceover_path),
                "-i", str(music_path),
                "-filter_complex",
                # Pad voiceover with silence so it doesn't cut short,
                # loop music to fill the full video duration,
                # use video duration (longest) as the master
                "[1:a]aresample=44100,apad=whole_dur=0[vo];"
                "[2:a]volume=0.2,aresample=44100,aloop=loop=-1:size=2e+09[mu];"
                "[vo][mu]amix=inputs=2:duration=longest:normalize=0[a]",
                "-map", "0:v", "-map", "[a]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                str(with_audio),
            ]
            proc = await asyncio.create_subprocess_exec(
                *mix_cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
            )
            _, stderr = await proc.communicate()
            if proc.returncode == 0:
                composed.unlink(missing_ok=True)
                with_audio.rename(composed)
            else:
                logger.warning(f"Voiceover+music mix failed: {stderr.decode()[-300:]}")
                # Fall back to voiceover only
                result = await mix_audio(composed, voiceover_path,
                                         final_dir / f"{job_id}_vo.mp4", music_volume=1.0)
                if result != composed:
                    composed.unlink(missing_ok=True)
                    result.rename(composed)
        else:
            # Voiceover only, no music
            with_vo = final_dir / f"{job_id}_vo.mp4"
            result = await mix_audio(composed, voiceover_path, with_vo, music_volume=1.0)
            if result != composed:
                composed.unlink(missing_ok=True)
                result.rename(composed)
    elif music_path and music_path.exists():
        # Music only, no voiceover
        with_music = final_dir / f"{job_id}_music.mp4"
        result = await mix_audio(composed, music_path, with_music)
        if result != composed:
            composed.unlink(missing_ok=True)
            result.rename(composed)

    return composed
