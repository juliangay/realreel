from dataclasses import dataclass, field


@dataclass
class ICP:
    name: str                       # "Seed-stage technical founders"
    persona: str                    # one-paragraph description
    pains: list[str] = field(default_factory=list)
    desired_outcomes: list[str] = field(default_factory=list)
    platforms: list[str] = field(default_factory=list)            # ["x","linkedin","youtube","tiktok"]
    seed_accounts: list[str] = field(default_factory=list)        # X handles the ICP follows
    seed_reference_urls: list[str] = field(default_factory=list)  # known-good videos
    keywords: list[str] = field(default_factory=list)             # semantic search intents for Exa
    tone: str = ""                       # "builder-to-builder, no fluff"
    banned_styles: list[str] = field(default_factory=list)        # "corporate VO", etc.

    def to_dict(self) -> dict:
        """Serialize for storage/transport."""
        return {
            "name": self.name, "persona": self.persona,
            "pains": self.pains, "desired_outcomes": self.desired_outcomes,
            "platforms": self.platforms, "seed_accounts": self.seed_accounts,
            "seed_reference_urls": self.seed_reference_urls,
            "keywords": self.keywords, "tone": self.tone,
            "banned_styles": self.banned_styles,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ICP":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class ResonanceProfile:
    hook_archetypes: list[str] = field(default_factory=list)      # "problem-callout", "result-first"
    median_length_s: float = 20.0
    caption_density: float = 0.7          # share of runtime with on-screen text
    cut_cadence_s: float = 2.0            # avg shot length
    audio_style: str = "lo-fi build music"
    cta_patterns: list[str] = field(default_factory=list)
    visual_motifs: list[str] = field(default_factory=list)        # "real screen capture", "cursor visible"
    avoid: list[str] = field(default_factory=list)                # styles that underperform

    def to_dict(self) -> dict:
        return {f: getattr(self, f) for f in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: dict) -> "ResonanceProfile":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class ReferenceItem:
    url: str
    platform: str  # "x", "youtube", "web"
    title: str = ""
    transcript: str = ""
    thumbnail_path: str | None = None
    engagement: dict = field(default_factory=dict)  # {views, likes, reposts, ...}
    embedding: list[float] | None = None

    def to_dict(self) -> dict:
        d = {f: getattr(self, f) for f in self.__dataclass_fields__}
        d.pop("embedding", None)  # stored separately in vector index
        return d
