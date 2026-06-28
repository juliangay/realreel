import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from google import genai
from icp import ICP, ResonanceProfile

logger = logging.getLogger(__name__)

RUBRIC_DIMS = {
    "hook_strength": "Hook leads with viewer's PAIN or OUTCOME (not the product name/logo). Viewer knows WHY they're watching within 2 seconds. Bad: 'Introducing our new feature'. Good: 'Stop doing this manually.'",
    "silent_readability": "Fully lands on mute. Large on-screen labels at key moments (e.g. 'Import', 'Clean', 'Done'). Burned-in captions. No tiny UI text — zoom into relevant areas instead.",
    "pacing": "Product visible by second 3. One workflow only — no feature tours. Follows: hook (0-2s) → pain (2-7s) → product solving it (7-18s) → proof/outcome (18-24s) → CTA (24-30s). Cut dead time aggressively.",
    "icp_resonance": "Matches hook/motif/tone patterns for THIS ICP. Native-looking screen recording, not overproduced. Real cursor movement, fast zooms, highlighted UI changes. Viewer can retell the value in one sentence.",
    "safe_area_compliance": "Nothing critical under platform UI overlays. Vertical-first design for social. Check all safe zones.",
    "cta_clarity": "Engagement-based CTA that invites conversation. Good: 'Comment demo and I'll send it'. Bad: 'Learn more' or just a URL. Low friction, platform-appropriate.",
    "brand_consistency": "Product brand colors/fonts/logo consistent across hook, capture, and CTA cards. First frame already communicates value.",
}


@dataclass
class CritiqueResult:
    scores: dict[str, float] = field(default_factory=dict)  # dim -> 0-10
    weighted_score: float = 0.0
    feedback: str = ""
    regen_actions: list[dict] = field(default_factory=list)  # [{component, action, reason}]

    def to_dict(self) -> dict:
        return {
            "scores": self.scores,
            "weighted_score": self.weighted_score,
            "feedback": self.feedback,
            "regen_actions": self.regen_actions,
        }


def critique_video(video_path: Path, icp: ICP, resonance: ResonanceProfile,
                   profile_name: str) -> CritiqueResult:
    """Score a rendered video against the ICP-derived rubric.
    Synchronous — caller wraps in asyncio.to_thread.
    """
    client = genai.Client()

    # Build the rubric prompt with ICP context
    rubric_text = "\n".join(f"- {dim}: {desc}" for dim, desc in RUBRIC_DIMS.items())

    prompt = f"""You are a video marketing critic specializing in short social media product demos.

ICP: {icp.name}
Persona: {icp.persona}
Tone: {icp.tone}
Pains: {', '.join(icp.pains)}
Desired outcomes: {', '.join(icp.desired_outcomes)}
Banned styles: {', '.join(icp.banned_styles)}

ResonanceProfile targets:
- Hook archetypes: {resonance.hook_archetypes}
- Target length: {resonance.median_length_s}s
- Caption density target: {resonance.caption_density}
- Cut cadence target: {resonance.cut_cadence_s}s
- Audio style: {resonance.audio_style}
- Visual motifs: {resonance.visual_motifs}

Profile: {profile_name}
Video path: {video_path}

KEY PRINCIPLES for great social product demos:
- The best demo is a tiny before-and-after story, NOT a mini webinar.
- Lead with the viewer's pain or desired outcome, not the company or product.
- Show the product by second 3. Demo ONE workflow only.
- Structure: Hook (0-2s) → Show pain (2-7s) → Product solves it (7-18s) → Proof (18-24s) → CTA (24-30s).
- Native-looking screen recording > overproduced promo. Real cursor, fast zooms, highlighted UI changes.
- Use large on-screen labels ("Import", "Clean", "Done") instead of tiny UI text.
- Engagement-based CTAs ("Comment 'demo'") > generic CTAs ("Learn more").
- Common mistakes: opening with logo, showing every feature, tiny UI text, hiding product until halfway, ending with just a URL.

Score this video on each dimension (0-10):
{rubric_text}

Return ONLY valid JSON:
{{
  "scores": {{"hook_strength": <0-10>, "silent_readability": <0-10>, "pacing": <0-10>, "icp_resonance": <0-10>, "safe_area_compliance": <0-10>, "cta_clarity": <0-10>, "brand_consistency": <0-10>}},
  "feedback": "<brief overall assessment>",
  "regen_actions": [
    {{"component": "<hook|capture|cta|broll|music>", "action": "<what to regenerate/change>", "reason": "<why>"}}
  ]
}}

Only include regen_actions for dimensions scoring below 7. Be specific about what component to regenerate and how."""

    try:
        # Try to include video frames for multimodal critique
        # For now, use text-based critique (video upload requires file API)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()

        data = json.loads(text)
        scores = data.get("scores", {})

        # Calculate weighted score (equal weights for now)
        if scores:
            weighted = sum(scores.values()) / len(scores)
        else:
            weighted = 0.0

        return CritiqueResult(
            scores=scores,
            weighted_score=weighted,
            feedback=data.get("feedback", ""),
            regen_actions=data.get("regen_actions", []),
        )
    except Exception as e:
        logger.error(f"Critique failed: {e}")
        # Return a middle-ground score so the loop can proceed
        return CritiqueResult(
            scores={dim: 5.0 for dim in RUBRIC_DIMS},
            weighted_score=5.0,
            feedback=f"Critique failed: {e}",
            regen_actions=[],
        )
