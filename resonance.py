import json
import logging
from google import genai
from icp import ICP, ReferenceItem, ResonanceProfile

logger = logging.getLogger(__name__)

def extract_resonance_profile(icp: ICP, references: list[ReferenceItem]) -> ResonanceProfile:
    """Analyze references via Gemini to extract what resonates with this ICP.
    Synchronous — caller wraps in asyncio.to_thread.
    """
    client = genai.Client()

    # Build context from references
    ref_summaries = []
    for ref in references[:10]:  # cap to avoid token overflow
        summary = f"- [{ref.platform}] {ref.url}"
        if ref.title:
            summary += f" | {ref.title}"
        if ref.transcript:
            summary += f"\n  Transcript excerpt: {ref.transcript[:500]}"
        if ref.engagement:
            summary += f"\n  Engagement: {ref.engagement}"
        ref_summaries.append(summary)

    prompt = f"""You are analyzing marketing video content that resonates with a specific audience.

ICP (Ideal Customer Profile):
- Name: {icp.name}
- Persona: {icp.persona}
- Pains: {', '.join(icp.pains)}
- Desired outcomes: {', '.join(icp.desired_outcomes)}
- Tone: {icp.tone}
- Banned styles: {', '.join(icp.banned_styles)}

Reference content that resonates with this ICP:
{chr(10).join(ref_summaries)}

Based on these references and the ICP, extract the patterns that make content resonate. Return ONLY valid JSON:
{{
  "hook_archetypes": ["list of hook styles that work, e.g. problem-callout, result-first, POV build"],
  "median_length_s": <number, typical effective length in seconds>,
  "caption_density": <float 0-1, share of runtime with on-screen text>,
  "cut_cadence_s": <float, average shot length in seconds>,
  "audio_style": "<description of audio approach>",
  "cta_patterns": ["list of CTA styles that work"],
  "visual_motifs": ["list of visual patterns, e.g. real screen capture, cursor visible, dark UI"],
  "avoid": ["list of styles to avoid based on ICP + underperforming patterns"]
}}"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = response.text.strip()
        # Strip markdown code fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            if text.endswith("```"):
                text = text[:-3]
            text = text.strip()
        data = json.loads(text)
        return ResonanceProfile.from_dict(data)
    except Exception as e:
        logger.error(f"Gemini resonance extraction failed: {e}")
        # Return sensible defaults based on ICP
        return ResonanceProfile(
            hook_archetypes=["problem-callout", "result-first"],
            median_length_s=20.0,
            caption_density=0.7,
            cut_cadence_s=2.0,
            audio_style="lo-fi build music" if "technical" in icp.persona.lower() else "ambient",
            cta_patterns=["end-card CTA"],
            visual_motifs=["real screen capture", "cursor visible"],
            avoid=list(icp.banned_styles),
        )
