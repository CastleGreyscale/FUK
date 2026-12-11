"""Prompt slots: what a tag's category is for, the order a prompt is built in,
and the check for a subject the scene's light never reaches.

A prompt written as a portrait plus a separate description of the room
renders as a portrait pasted over a background plate: the model lights the
wall with the lamp the prompt names and gives the person its default even
portrait light. Two things keep the subject in the scene:

- Order. Framing, then the place, then who is in it, then the light, which
  sits right after the subject so it reads as light falling on them. Style
  stays a trailing sentence as before.
- Light that lands on the subject. Lighting tags are written about the face,
  so using one does this; so does any sentence that puts light or shadow on
  a face, hair or body. `slot_warnings` flags a prompt with a subject and
  neither.
- Light early enough to count. A long subject block (a pasted wardrobe
  paragraph) pushes the lighting toward the end of what the text encoder
  was trained on, where it barely registers, and the subject goes flat
  again. `slot_warnings` flags that too, given the model's token budget.

Everything here is plain string work over text already resolved, cheap
enough to run on every keystroke's resolve.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Category (prompt_tag_categories.json) -> slot. Categories not listed, and
# chips with no category, go to "style", which is where every chip went
# before slots had an order.
SLOT_OF_CATEGORY: dict[str, str] = {
    "composition": "frame",
    "camera": "frame",
    "location": "scene",
    "setting": "scene",
    "atmosphere": "scene",
    "subject": "subject",
    "character": "subject",
    "wardrobe": "subject",
    "prop": "subject",
    "lighting": "light",
    "color": "style",
    "style": "style",
}

# Categories that always mean a person in the shot. "subject" is left out on
# purpose: it holds poses, but also knives and neon signs, which need no face
# light. A prop or a sign still slots with the subject for ordering.
PERSON_CATEGORIES = frozenset({"character", "wardrobe"})

# Build order. The author's own text goes in with the subject: it is normally
# who is in the shot and what they are doing.
SLOT_ORDER = ("frame", "scene", "subject", "light", "style")


def slot_of(category: str | None) -> str:
    return SLOT_OF_CATEGORY.get((category or "").strip().lower(), "style")


# --- Light on the subject -----------------------------------------------------

# Words that put light or shadow somewhere. Tag text uses some of them for
# colour or material, which is not light falling on anyone:
# - "light" before a colour, a part of the body or a material ("light brown
#   hair", "light eyebrows", "lightweight cotton") is a shade or a weight;
# - a "healthy glow" is skin;
# - "highlights" in hair are dye, so highlight words are not counted at all.
_COLOURS = (
    r"brown|blue|green|grey|gray|pink|red|blonde?|yellow|purple|orange|tan|"
    r"olive|beige|golden|gold|amber|ash|auburn|caramel|chestnut|honey|"
    r"platinum|sandy|hazel|copper|silver|cream|ivory|peach|"
    r"skin|skinned|complexion|colou?red|toned|tones?|shade|weight|fabric|"
    r"cotton|linen|wash|hair|eyebrows?|brows?|eyes|lashes|freckl\w*|"
    r"stubble|beard|makeup"
)
_LIGHT_RE = re.compile(
    r"\b(?:"
    rf"light(?:s|ing)?\b(?!\s*[-,]?\s*(?:{_COLOURS})\b)"
    r"|lit|backlit|backlight\w*|illuminat\w*"
    r"|(?<!healthy )(?<!natural )(?<!radiant )(?<!dewy )glow\w*"
    # "rim" alone is the edge of a glass; rim light, rim-lit and "rims her
    # hair" are light.
    r"|rim[- ]?l(?:ight|it)\w*|rims"
    r"|shadow\w*|bathe[sd]?|bathing|catch(?:es)? the light|chiaroscuro"
    r")",
    re.IGNORECASE,
)
# Parts of a person that light can fall on. These only ever mean a person.
_BODY = (
    r"face|faces|facial|cheek\w*|jaw\w*|forehead|eye sockets?|eyebrows?|"
    r"hair|hairline|skin|complexion"
)
# These also name parts of things (a bottle's neck, a glass's lip, the
# mouth of a cave, a clock's hands), so they count only after her, his or
# their.
_BODY_OWNED = (
    r"temples?|chin|nose|eyes?|brows?|lips?|mouth|neck|shoulders?|arms?|"
    r"hands?|body|torso|chest|back|profile|figure|features|silhouette|head"
)
_BODY_RE = re.compile(
    rf"\b(?:{_BODY})\b|\b(?:her|his|their)\s+(?:\w+\s+){{0,2}}?(?:{_BODY_OWNED})\b"
    # Or the person themselves: "she is lit from an overhead street lamp".
    # Not "they": in a scene that is as often the signs or the lamps.
    r"|\b(?:she|he|her|him|his)\b"
    r"|\bthe\s+(?:\w+\s+)?(?:woman|man|girl|boy|subject|person|figure|character)\b",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"[^.!?\n]+")


def lights_subject(text: str) -> bool:
    """True when some sentence puts light or shadow on a face, hair or body."""
    for sentence in _SENTENCE_RE.findall(text or ""):
        if _LIGHT_RE.search(sentence) and _BODY_RE.search(sentence):
            return True
    return False


def first_subject_light(text: str) -> int | None:
    """Character offset of the first sentence that lights the subject (see
    lights_subject), or None. A lighting tag's text counts: it names the face."""
    for m in _SENTENCE_RE.finditer(text or ""):
        sentence = m.group(0)
        if _LIGHT_RE.search(sentence) and _BODY_RE.search(sentence):
            return m.start() + (len(sentence) - len(sentence.lstrip()))
    return None


# --- Token budgets --------------------------------------------------------------

# Mirrors PROMPT_LIMITS in src/utils/promptLimits.js (keyed by models.json
# `pipeline`; see there for where each number comes from). Change both together.
PROMPT_LIMITS: dict[str, dict] = {
    "qwen": {"trained": 512, "max": 4096, "label": "Qwen-Image"},
    "qwen21": {"max": 8192, "label": "Qwen-Image 2.1"},
    "flux2": {"max": 470, "label": "FLUX.2"},
    "krea2": {"max": 507, "label": "Krea 2"},
    "wan": {"max": 512, "label": "Wan 2.2"},
}

# Same estimate as the length readout: about 4 characters per token.
CHARS_PER_TOKEN = 4

# Where in the budget lighting stops counting for much. Measured on the
# dark-room renders of 2026-12-10 (Qwen-Image, 512 trained): lighting from
# about token 300 integrated, from about token 425 it went flat. Two thirds
# of 512 is 341, between the two.
LIGHT_BURIED_AT = 2 / 3


def token_budget(pipeline: str | None) -> tuple[int, str] | None:
    """(tokens, model label) a prompt should fit for this pipeline: the length
    it was trained on, else the length the pipeline keeps. None if unknown."""
    limit = PROMPT_LIMITS.get((pipeline or "").strip().lower())
    if not limit:
        return None
    return limit.get("trained") or limit["max"], limit["label"]


def estimate_tokens(text: str) -> int:
    return -(-len(text or "") // CHARS_PER_TOKEN)


def slot_warnings(categories: Iterable[str | None], resolved: str,
                  budget: tuple[int, str] | None = None) -> list[dict]:
    """Gaps in a prompt's slots. `categories` are those of the markers it used,
    `resolved` its text with every marker expanded, `budget` the model's
    token_budget (light_buried is skipped without one).

    subject_unlit: a person is in the prompt (a character or wardrobe tag)
    and a scene around them (a setting or location tag, or any light at all),
    but no lighting tag, and no sentence lights a face, hair or body. That is
    the prompt that renders a person evenly lit on top of a lit set. A bare
    character study, with no scene and no light named, is left alone: there
    is no set to sit apart from.

    light_buried: a person is lit, but the first sentence that does it starts
    past LIGHT_BURIED_AT of the budget, where the model weighs it least.
    """
    cats = {(c or "").strip().lower() for c in categories if c}
    has_light = any(slot_of(c) == "light" for c in cats)
    has_scene = any(slot_of(c) == "scene" for c in cats) or bool(_LIGHT_RE.search(resolved or ""))
    warnings: list[dict] = []
    if (cats & PERSON_CATEGORIES and has_scene and not has_light
            and not lights_subject(resolved)):
        warnings.append({
            "code": "subject_unlit",
            "message": ("Nothing lights the subject. Add a lighting tag, or say "
                        "where the scene's light falls on their face, hair and "
                        "body, or they'll render evenly lit on top of the set."),
        })
    elif cats & PERSON_CATEGORIES and budget:
        start = first_subject_light(resolved)
        tokens, label = budget
        if start is not None:
            at = estimate_tokens(resolved[:start])
            if at > tokens * LIGHT_BURIED_AT:
                warnings.append({
                    "code": "light_buried",
                    "message": (f"The lighting starts around token {at} of the {tokens} "
                                f"{label} handles well, where it counts least, so the "
                                "subject may render flat. Move it up next to the subject "
                                "or shorten the subject block."),
                })
    return warnings


# --- Compile ------------------------------------------------------------------

_TRAILING_MARKER_RE = re.compile(r"#[A-Za-z0-9][A-Za-z0-9_\-]*(?::[A-Za-z_]+)?\s*$")


def _ensure_sentence(text: str, sentence_end: re.Pattern) -> str:
    """End `text` with a full stop, unless it ends on a `#marker`: whether
    that needs one depends on the tag's own text, which may already have it."""
    text = text.strip()
    if text and not sentence_end.search(text) and not _TRAILING_MARKER_RE.search(text):
        text += "."
    return text


def assemble(
    text: str,
    chips: list[dict],
    sentence_end: re.Pattern,
    style_label: str = "Style",
) -> str:
    """Build a prompt from the author's text and slot chips, in slot order.

    `chips` are {"slot", "piece"}: `piece` is what goes in (a `#marker`, kept
    raw so it resolves live like an inline one, or for style the expanded
    phrase). Frame, scene and light chips each make a paragraph; subject chips
    join the author's text; style becomes the trailing "Style: …" sentence it
    always was.
    """
    by_slot: dict[str, list[str]] = {s: [] for s in SLOT_ORDER}
    for c in chips:
        by_slot.setdefault(c["slot"], []).append(c["piece"])

    paragraphs: list[str] = []
    for slot in ("frame", "scene"):
        if by_slot[slot]:
            paragraphs.append(" ".join(by_slot[slot]))

    subject = " ".join(p for p in [(text or "").strip(), *by_slot["subject"]] if p)
    if subject:
        paragraphs.append(subject)

    if by_slot["light"]:
        paragraphs.append(" ".join(by_slot["light"]))

    if by_slot["style"]:
        label = (style_label or "Style").strip() or "Style"
        paragraphs.append(f"{label}: " + ", ".join(by_slot["style"]) + ".")

    # Each paragraph but the last ends as a sentence, so the model reads them
    # as separate statements rather than one run-on.
    out = [_ensure_sentence(p, sentence_end) if i < len(paragraphs) - 1 else p
           for i, p in enumerate(paragraphs)]
    return "\n\n".join(out)
