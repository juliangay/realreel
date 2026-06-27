from dataclasses import dataclass

@dataclass
class RenderProfile:
    name: str
    width: int
    height: int
    fps: int = 30
    duration_s: int = 20
    safe_top: int = 0
    safe_bottom: int = 0
    safe_right: int = 0
    frame_template: str | None = None
    frame_cutout: tuple[int, int, int, int] | None = None  # (x, y, w, h)
    captions: bool = True
    audio: str = "muted_first"  # "muted_first" | "sound_on"

    @property
    def aspect_ratio(self) -> str:
        from math import gcd
        g = gcd(self.width, self.height)
        return f"{self.width // g}:{self.height // g}"


# Pre-defined profiles per spec §8.1
PROFILES: dict[str, RenderProfile] = {
    "social_vertical": RenderProfile(
        name="social_vertical", width=1080, height=1920,
        duration_s=20, safe_top=140, safe_bottom=520, safe_right=110,
        frame_template="templates/phone_9x16.png",
        frame_cutout=(90, 240, 900, 1440),  # example cutout for phone frame
        captions=True, audio="muted_first",
    ),
    "feed_portrait": RenderProfile(
        name="feed_portrait", width=1080, height=1350,
        duration_s=20, captions=True, audio="muted_first",
    ),
    "square": RenderProfile(
        name="square", width=1080, height=1080,
        duration_s=20, captions=True, audio="muted_first",
    ),
    "landscape": RenderProfile(
        name="landscape", width=1920, height=1080,
        duration_s=30,
        frame_template="templates/laptop_16x9.png",
        frame_cutout=(240, 60, 1440, 900),
        captions=True, audio="muted_first",
    ),
    "youtube": RenderProfile(
        name="youtube", width=1920, height=1080,
        duration_s=45, fps=30, captions=False, audio="sound_on",
    ),
}

def get_profile(name: str) -> RenderProfile:
    if name not in PROFILES:
        raise ValueError(f"Unknown profile: {name}. Available: {list(PROFILES.keys())}")
    return PROFILES[name]

def get_profiles(names: list[str]) -> list[RenderProfile]:
    return [get_profile(n) for n in names]
