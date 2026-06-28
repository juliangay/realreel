import asyncio
import json
import logging
import time
from pathlib import Path
from icp import ICP, ResonanceProfile, ReferenceItem
from mining import mine_references
from resonance import extract_resonance_profile
from pipeline import capture_product, generate_cards, generate_broll, generate_music, generate_voiceover
from profiles import get_profiles, RenderProfile
from compose import compose_final
from critic import critique_video, CritiqueResult
from memory import MemoryStore

OUTPUT_DIR = Path("output")

logger = logging.getLogger(__name__)

THRESHOLD = 7.0  # weighted score threshold to pass


async def run_loop(job_id: str, jobs: dict) -> None:
    """Main improvement loop. Updates jobs[job_id] in place."""
    job = jobs[job_id]

    try:
        url = job["url"]
        prompt = job["prompt"]
        icp = ICP.from_dict(job["icp"])
        profile_names = job["profiles"]
        max_iterations = job.get("max_iterations", 3)
        auth_state_path = job.get("auth_state_path")
        reuse_from = job.get("reuse_capture_from")
        profiles = get_profiles(profile_names)

        memory = MemoryStore()

        if reuse_from:
            # === Reuse capture, resonance from a previous job ===
            _log(job, f"Reusing capture from job {reuse_from}")

            # Find the capture video — check for stitched clips first, then raw screencasts
            reuse_assets = OUTPUT_DIR / "assets" / reuse_from
            stitched = reuse_assets / "capture_stitched.mp4"
            if stitched.exists():
                capture_path = stitched
            else:
                reuse_video_dir = OUTPUT_DIR / "raw_screencasts" / reuse_from
                videos = list(reuse_video_dir.glob("*.webm")) + list(reuse_video_dir.glob("*.mp4"))
                if not videos:
                    # Check edited dir
                    edited = OUTPUT_DIR / "edited" / reuse_from / "edited.mp4"
                    if edited.exists():
                        capture_path = edited
                    else:
                        raise FileNotFoundError(f"No capture found for job {reuse_from}")
                else:
                    capture_path = videos[0]
            _log(job, f"Reusing capture: {capture_path}")

            # Load brand signals if available
            brand_path = OUTPUT_DIR / "assets" / reuse_from / "brand.json"
            if brand_path.exists():
                brand_signals = json.loads(brand_path.read_text())
                _log(job, f"Reusing brand signals: colors={brand_signals.get('colors', [])[:4]}")
            else:
                brand_signals = {}
                _log(job, "No brand signals found from previous job")

            # Copy hero screenshot for Veo reference
            src_hero = OUTPUT_DIR / "assets" / reuse_from / "hero.png"
            dst_hero = OUTPUT_DIR / "assets" / job_id / "hero.png"
            dst_hero.parent.mkdir(parents=True, exist_ok=True)
            if src_hero.exists():
                import shutil
                shutil.copy2(src_hero, dst_hero)

            # Still need resonance — run mining + extraction
            job["status"] = "Mining"
            _log(job, "Starting reference mining...")
            references = await asyncio.to_thread(mine_references, icp)
            _log(job, f"Mined {len(references)} references")
            await asyncio.to_thread(memory.store_references, icp.name, references)

            _log(job, "Extracting resonance profile...")
            resonance = await asyncio.to_thread(extract_resonance_profile, icp, references)
            _log(job, f"Resonance profile: hooks={resonance.hook_archetypes}, "
                       f"length={resonance.median_length_s}s, cadence={resonance.cut_cadence_s}s")
            await asyncio.to_thread(memory.store_resonance, icp.name, resonance)
        else:
            # === Full pipeline: mine, extract, capture ===

            # === Phase 1: Reference Mining ===
            job["status"] = "Mining"
            _log(job, "Starting reference mining...")

            references = await asyncio.to_thread(mine_references, icp)
            _log(job, f"Mined {len(references)} references")

            # Store references in memory
            await asyncio.to_thread(memory.store_references, icp.name, references)

            # === Phase 2: Pattern Extraction ===
            _log(job, "Extracting resonance profile...")

            # Check memory for existing profile
            existing_profile = await asyncio.to_thread(memory.get_latest_resonance, icp.name)
            if existing_profile:
                _log(job, "Found existing resonance profile in memory, merging...")

            resonance = await asyncio.to_thread(extract_resonance_profile, icp, references)
            _log(job, f"Resonance profile: hooks={resonance.hook_archetypes}, "
                       f"length={resonance.median_length_s}s, cadence={resonance.cut_cadence_s}s")

            # Store resonance profile
            await asyncio.to_thread(memory.store_resonance, icp.name, resonance)

            # === Phase 3: Generation ===
            job["status"] = "Generating"
            _log(job, "Capturing product walkthrough...")

            capture_path, brand_signals = await capture_product(url, prompt, job_id, auth_state_path=auth_state_path)
            _log(job, f"Captured: {capture_path}")
            if brand_signals.get("colors"):
                _log(job, f"Brand signals: colors={brand_signals['colors'][:4]}, fonts={brand_signals.get('fonts', [])[:2]}")

        # Generate assets in parallel (via to_thread since they're sync)
        _log(job, "Generating cards, B-roll, and music...")

        # Cards per profile, B-roll, and music can run concurrently
        card_tasks = []
        for profile in profiles:
            card_tasks.append(
                asyncio.to_thread(generate_cards, icp, profile, resonance, job_id, prompt,
                                  brand_signals=brand_signals)
            )

        broll_task = asyncio.to_thread(
            generate_broll, icp, resonance, job_id, prompt,
            profiles[0].aspect_ratio if profiles else "16:9",
            brand_signals=brand_signals,
        )
        music_task = asyncio.to_thread(
            generate_music, resonance, int(resonance.median_length_s), job_id
        )
        voiceover_task = asyncio.to_thread(
            generate_voiceover, icp, resonance, job_id, prompt
        )

        all_results = await asyncio.gather(
            *card_tasks, broll_task, music_task, voiceover_task,
            return_exceptions=True,
        )

        # Unpack results
        cards_per_profile = {}
        for i, profile in enumerate(profiles):
            result = all_results[i]
            if isinstance(result, Exception):
                _log(job, f"Card generation failed for {profile.name}: {result}")
                cards_per_profile[profile.name] = {}
            else:
                cards_per_profile[profile.name] = result

        broll_result = all_results[len(profiles)]
        broll_path = broll_result if not isinstance(broll_result, Exception) else None
        if isinstance(broll_result, Exception):
            _log(job, f"B-roll generation failed: {broll_result}")

        music_result = all_results[len(profiles) + 1]
        music_path = music_result if not isinstance(music_result, Exception) else None
        if isinstance(music_result, Exception):
            _log(job, f"Music generation failed: {music_result}")

        voiceover_result = all_results[len(profiles) + 2]
        voiceover_path = voiceover_result if not isinstance(voiceover_result, Exception) else None
        if isinstance(voiceover_result, Exception):
            _log(job, f"Voiceover generation failed: {voiceover_result}")
        elif voiceover_path:
            _log(job, f"Voiceover generated: {voiceover_path}")

        # === Compose per profile ===
        _log(job, "Composing videos per profile...")

        outputs = {}
        for profile in profiles:
            try:
                final_path = await compose_final(
                    capture_path=capture_path,
                    cards=cards_per_profile.get(profile.name, {}),
                    broll_path=broll_path,
                    music_path=music_path,
                    voiceover_path=voiceover_path,
                    profile=profile,
                    job_id=job_id,
                )
                outputs[profile.name] = str(final_path)
                _log(job, f"Composed {profile.name}: {final_path}")
            except Exception as e:
                _log(job, f"Composition failed for {profile.name}: {e}")

        # === Phase 4: Self-Critique Loop ===
        job["status"] = "Critiquing"
        iteration = 0
        best_scores = {}
        best_outputs = dict(outputs)

        while iteration < max_iterations:
            _log(job, f"=== Critique iteration {iteration + 1}/{max_iterations} ===")

            all_pass = True
            regen_needed = {}

            for profile in profiles:
                if profile.name not in outputs:
                    continue

                video_path = Path(outputs[profile.name])
                if not video_path.exists():
                    continue

                _log(job, f"Critiquing {profile.name}...")
                critique = await asyncio.to_thread(
                    critique_video, video_path, icp, resonance, profile.name
                )

                _log(job, f"  Scores: {critique.scores}")
                _log(job, f"  Weighted: {critique.weighted_score:.1f}/10")
                _log(job, f"  Feedback: {critique.feedback}")

                # Track iteration
                iter_record = {
                    "version": iteration + 1,
                    "profile": profile.name,
                    "scores": critique.scores,
                    "weighted_score": critique.weighted_score,
                    "output_path": str(video_path),
                }
                job.setdefault("iterations", []).append(iter_record)

                # Track best
                prev_best = best_scores.get(profile.name, 0)
                if critique.weighted_score > prev_best:
                    best_scores[profile.name] = critique.weighted_score
                    best_outputs[profile.name] = str(video_path)

                if critique.weighted_score < THRESHOLD and critique.regen_actions:
                    all_pass = False
                    regen_needed[profile.name] = critique

            if all_pass or iteration >= max_iterations - 1:
                if all_pass:
                    _log(job, "All profiles pass threshold!")
                else:
                    _log(job, "Max iterations reached, using best results.")
                break

            # === Regenerate weak components ===
            job["status"] = "Iterating"
            iteration += 1

            for profile_name, critique in regen_needed.items():
                profile = next(p for p in profiles if p.name == profile_name)
                _log(job, f"Regenerating for {profile_name}: "
                          f"{[a['component'] for a in critique.regen_actions]}")

                for action in critique.regen_actions:
                    component = action["component"]
                    try:
                        if component == "hook":
                            new_cards = await asyncio.to_thread(
                                generate_cards, icp, profile, resonance,
                                f"{job_id}_v{iteration}", prompt,
                                brand_signals=brand_signals,
                            )
                            cards_per_profile[profile_name].update(new_cards)
                        elif component == "broll":
                            new_broll = await asyncio.to_thread(
                                generate_broll, icp, resonance,
                                f"{job_id}_v{iteration}", prompt,
                                profile.aspect_ratio,
                                brand_signals=brand_signals,
                            )
                            if new_broll:
                                broll_path = new_broll
                        elif component == "cta":
                            new_cards = await asyncio.to_thread(
                                generate_cards, icp, profile, resonance,
                                f"{job_id}_v{iteration}", prompt,
                                brand_signals=brand_signals,
                            )
                            if "cta" in new_cards:
                                cards_per_profile[profile_name]["cta"] = new_cards["cta"]
                    except Exception as e:
                        _log(job, f"Regen of {component} failed: {e}")

                # Recompose
                try:
                    final_path = await compose_final(
                        capture_path=capture_path,
                        cards=cards_per_profile.get(profile_name, {}),
                        broll_path=broll_path,
                        music_path=music_path,
                        profile=profile,
                        job_id=f"{job_id}_v{iteration}",
                    )
                    outputs[profile_name] = str(final_path)
                    _log(job, f"Recomposed {profile_name}: {final_path}")
                except Exception as e:
                    _log(job, f"Recomposition failed for {profile_name}: {e}")

        # === Finalize ===
        job["status"] = "Completed"
        job["best"] = best_outputs
        _log(job, f"Job complete. Best outputs: {best_outputs}")

        # Store run to memory
        await asyncio.to_thread(
            memory.store_run, icp.name, job_id,
            job.get("iterations", []), best_outputs
        )

    except Exception as e:
        job["status"] = "Failed"
        _log(job, f"Job failed: {e}")
        logger.exception(f"Job {job_id} failed")


def _log(job: dict, msg: str) -> None:
    """Append a timestamped log entry."""
    import datetime
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
    entry = f"[{ts}] {msg}"
    job.setdefault("logs", []).append(entry)
    logger.info(f"[{job.get('job_id', '?')}] {msg}")
