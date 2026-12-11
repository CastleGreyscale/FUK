"""
Strict tag rules — keep each prompt tag to its own category.

A prompt tag is dropped into many different scenes, so it must describe one
thing in isolation. A hair tag that says "catching the soft studio light", or a
face tag that says "against a plain white backdrop", drags that light and that
backdrop into every scene it is used in, and fights the scene's own lighting
and any lighting tag. Likewise a face tag that names an eye colour clashes with
the eye tag it is combined with.

This module decides, from the describe focus (free text) or from a tag's
category, what kind of element is being described and which content groups it
must leave out; builds the matching instructions for the vision LLM; and lints
text for content from the excluded groups, so the caller can run a cleanup pass
or warn.

Pure functions, no I/O.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Content groups: what a tag may be told to leave out.
#   label  — short name shown in the UI
#   rule   — the "do not mention" line for the LLM
#   lint   — regex for content from the group (None: prompt-only)
# ---------------------------------------------------------------------------

_LIGHT_ADJ = (
    r"soft|hard|harsh|diffused|even|directional|ambient|natural|studio|neon|warm|"
    r"cool|key|rim|back|fill|overhead|side|window|sun"
)
_EYE_COLOURS = r"blue|green|brown|hazel|amber|grey|gray|violet"

GROUPS: Dict[str, Dict[str, Optional[str]]] = {
    "backdrop": {
        "label": "backdrop",
        "rule": "the background, backdrop, setting or surroundings — never "
                "\"against a … background\", a studio backdrop or a backdrop colour",
        "lint": r"\bback ?drops?\b|\bbackgrounds?\b|\bsurroundings\b|\bstudio\b"
                r"|\bagainst (?:a|the) (?:[\w-]+ ){0,3}(?:void|sky|wall|seamless)\b",
    },
    "lighting": {
        "label": "lighting",
        "rule": "lighting of any kind — light sources, light direction, soft, hard, "
                "diffused or even light, shadows cast by the light, glow or colour "
                "cast from the surroundings, or how light catches, reflects off or "
                "highlights anything. Give surface finish instead: glossy, matte, "
                "satin, metallic, reflective, translucent. An element that is itself "
                "a light (a lamp, neon tube, screen, flame) may glow in its own "
                "colour, but say nothing of how its light falls on anything else",
        "lint": r"\blighting\b|\blit\b|\billuminat\w*"
                rf"|\b(?:{_LIGHT_ADJ})[- ]?lights?\b|\bsunlight\b|\blight sources?\b"
                r"|\bcatch(?:es|ing)? (?:the |soft |directional |bright )?(?:light|glow)\b"
                r"|\breflect(?:s|ing)? (?:the |soft |ambient |neon )?light\b"
                r"|\bglow(?:s|ing)? (?:of|from)\b|\bneon (?:glow|light|hues|tones)\b"
                r"|\bcatchlights?\b|\bchiaroscuro\b"
                r"|\b(?:harsh|deep|soft|gentle|cast|crisp|sharp) shadows?\b|\bshadows? (?:cast|fall)\b",
    },
    "camera": {
        "label": "camera",
        "rule": "the camera, lens, shot size, composition, depth of field, or where "
                "anything sits in the image",
        "lint": r"\bcamera\b|\b\d+ ?mm\b|\bfocal length\b|\bdepth of field\b|\bbokeh\b"
                r"|\b(?:close-up|close up|medium shot|wide shot|full shot|shot size)\b"
                r"|\b(?:out of|in) focus\b|\bthe viewer\b"
                r"|\b(?:left|right|center|centre|top|bottom) of (?:the )?(?:image|shot|composition)\b",
    },
    "pose": {
        "label": "pose",
        "rule": "pose, posture, gesture, or what the hands are doing or holding",
        "lint": r"\bhands? (?:grips?|gripping|holds?|holding|tucked|rests?|resting|clasp\w*|pull\w*)\b"
                r"|\b(?:grips?|holding) (?:a|an|the)\b|\bpos(?:e|es|ed|ing)\b|\bposture\b"
                r"|\b(?:standing|seated|sitting|leaning|kneeling|crouching)\b"
                r"|\barms? (?:crossed|raised|folded)\b",
    },
    "hair": {
        "label": "hair",
        "rule": "hair — its cut, colour, length or style",
        "lint": r"\bhair\b|\bbangs\b|\bbraids?\b|\bponytail\b|\bhairstyle\b",
    },
    "makeup": {
        "label": "makeup",
        "rule": "makeup — lipstick, lip gloss, eyeliner, eyeshadow, mascara, blush",
        "lint": r"\bmake-?up\b|\blipstick\b|\blip gloss\b|\beyeliner\b|\beye ?shadow\b"
                r"|\bmascara\b|\bblush\b|\brouge\b",
    },
    "eye_colour": {
        "label": "eye colour",
        "rule": "eye or iris colour",
        "lint": rf"\b(?:{_EYE_COLOURS})[- ](?:eyes?|eyed|irises|iris)\b"
                rf"|\b(?:irises|iris|eyes) (?:is|are) (?:an? )?(?:[\w-]+ )?(?:{_EYE_COLOURS})\b",
    },
    "expression": {
        "label": "expression",
        "rule": "facial expression or emotion — smile, frown, open or parted mouth, gaze",
        "lint": r"\bsmil(?!ey)\w*|\bgrin\w*|\bfrown\w*|\bscowl\w*|\bsnarl\w*|\bsmirk\w*"
                r"|\bmouth (?:is )?(?:open|closed|agape|parted)\b|\blips (?:are )?parted\b"
                r"|\bgaz(?:e|es|ing)\b|\bexpression\b",
    },
    "skin_texture": {
        "label": "skin texture",
        "rule": "skin texture — pores, wrinkles, fine lines, freckles, blemishes",
        "lint": r"\bpores?\b|\bwrinkl\w*|\bfreckle[sd]?\b|\bblemish\w*|\bfine lines\b",
    },
    "head_angle": {
        "label": "head angle",
        "rule": "head angle, which way the face is turned or tilted, or gaze direction",
        "lint": r"\bthree[- ]quarters?\b(?! sleeves?)|\bprofile\b|\bstraight-on\b"
                r"|\b(?:head|face|chin) (?:is )?(?:turned|tilted|angled|raised|lowered)\b"
                r"|\bturned (?:slightly )?(?:to the )?(?:left|right)\b|\bgaz(?:e|es|ing)\b"
                r"|\blooking (?:up|down|left|right|at)\b|\bfacing (?:the )?(?:camera|left|right)\b",
    },
    "wardrobe": {
        "label": "wardrobe",
        "rule": "clothing or accessories",
        "lint": r"\bwear(?:s|ing)\b|\b(?:dress|jacket|coat|shirt|blouse|pants|trousers|skirt"
                r"|shoes|boots|sneakers|socks|gloves|hat|hood)\b",
    },
    "body": {
        "label": "body",
        "rule": "body shape or build",
        "lint": r"\bcurvaceous\b|\bmuscular\b|\bslender\b|\bphysique\b|\bbust\b",
    },
    "people": {
        "label": "people",
        "rule": "people, characters or figures",
        "lint": r"\b(?:man|men|woman|women|person|people|character|girl|boy)s?\b",
    },
    # Product-listing voice. A wardrobe tag goes into a lit scene; "pristine
    # condition" and "all items feature glossy finishes" pull a catalogue shot
    # with catalogue light, and a carried sack or gift box is a prop.
    "catalogue": {
        "label": "catalogue wording",
        "rule": "product-listing wording: condition notes (\"pristine\", \"brand "
                "new\", \"in excellent condition\"), summaries such as \"all items "
                "feature…\", \"no visible fasteners\", or anything carried or held "
                "(a bag, a sack, a gift) — that is a prop, not wardrobe",
        "lint": r"\bpristine\b|\bin (?:good|excellent|perfect|mint|new|like-new) condition\b"
                r"|\bbrand[- ]new\b|\ball (?:items|pieces|garments|elements) (?:feature|are|have)\b"
                r"|\bno visible (?:fasteners|wear|damage|stains|seams)\b"
                r"|\bholding\b|\bcarr(?:y|ies|ying)\b",
    },
}

# ---------------------------------------------------------------------------
# Kinds: what is being described, the groups it must leave out, and a brief of
# what to cover. Classification order matters — first match wins, so
# "lighting on the face" is lighting and "eye colour" is iris, not eyes.
# ---------------------------------------------------------------------------

_SUBJECT_BASE = ("backdrop", "lighting", "camera")

KINDS: Dict[str, Dict] = {
    "lighting": {
        "match": r"\blighting\b|\blight (?:setup|direction|source)|\bshadows?\b|illuminat"
                 r"|\b(?:key|rim|fill|back) light",
        "exclude": ("backdrop", "camera", "head_angle", "skin_texture", "makeup",
                    "wardrobe", "expression", "eye_colour"),
        "cover": "the light alone: where each source sits relative to the subject, "
                 "its hardness, contrast, colour temperature, and where highlights and "
                 "shadows fall on the face or form",
        "extra": "Describe only the light. Do not describe hairstyle, hair colour or "
                 "texture, and do not say which way the head is turned — another tag "
                 "sets the pose.",
    },
    "setting": {
        "match": r"setting|environment|location|background|backdrop|\broom\b|interior"
                 r"|exterior|street|alley|landscape|scenery",
        "exclude": ("camera", "people", "pose", "wardrobe"),
        "cover": "the place: architecture, surfaces, materials, props in it, weather, "
                 "atmosphere, and its light sources and lighting",
        "extra": "Describe the empty place, with no one in it.",
    },
    "camera": {
        "match": r"camera|lens|framing|composition|shot size|\bangle\b",
        "exclude": ("lighting", "backdrop", "wardrobe", "hair", "makeup",
                    "eye_colour", "skin_texture"),
        "cover": "camera height and angle, lens feel, shot size, and where the subject "
                 "sits in the image",
        "extra": "",
    },
    "color": {
        "match": r"palette|colou?r grade|\bgrade\b|colou?r scheme",
        "exclude": ("camera", "pose"),
        "cover": "the palette and grade: dominant hues, saturation, contrast, and how "
                 "colours relate",
        "extra": "",
    },
    "expression": {
        "match": r"expression|emotion",
        "exclude": ("backdrop", "lighting", "camera", "hair", "makeup", "eye_colour",
                    "wardrobe"),
        "cover": "the expression feature by feature: brows, eyelids, eyes and where "
                 "they look relative to the face, mouth, lips, teeth, creases from the "
                 "expression",
        "extra": "Give gaze direction relative to the face (upward, to the side), never "
                 "relative to the camera.",
    },
    "pose": {
        "match": r"\bpose|posture|gesture|stance|\bhands?\b|\blegs?\b|\barms?\b",
        "exclude": ("backdrop", "lighting", "camera", "wardrobe", "hair",
                    "expression", "makeup"),
        "cover": "the pose: position of head, torso, arms, hands, fingers and legs, "
                 "joint angles and weight",
        "extra": "Leave out clothing, the ground and the surroundings.",
    },
    "makeup": {
        "match": r"make-?up|lipstick|eyeshadow|eyeliner|mascara",
        "exclude": _SUBJECT_BASE + ("hair", "eye_colour", "expression", "wardrobe",
                                    "head_angle"),
        "cover": "each product: where it is applied, colour, finish (matte, glossy, "
                 "shimmer), edge sharpness and shape",
        "extra": "",
    },
    "iris": {
        "match": r"\biris|eye colou?r|colou?r of the eyes?",
        "exclude": _SUBJECT_BASE + ("hair", "makeup", "head_angle", "expression"),
        "cover": "the iris: base colour, secondary tones, pattern, limbal ring, pupil, "
                 "and the sclera",
        "extra": "",
    },
    "eyes": {
        "match": r"\beyes?\b|eyelid|lashes|\bbrows?\b|eyebrow",
        "exclude": _SUBJECT_BASE + ("hair", "makeup", "eye_colour", "expression",
                                    "head_angle"),
        "cover": "eye shape: lid shape and crease, inner and outer corners, tilt, "
                 "spacing, depth, lashes and brows",
        "extra": "",
    },
    "hair": {
        "match": r"\bhair|haircut|braid|\bbun\b|bangs|fringe|ponytail",
        "exclude": _SUBJECT_BASE + ("makeup", "eye_colour", "expression",
                                    "skin_texture", "wardrobe", "head_angle"),
        "cover": "the hair: cut, length, parting, layering, volume, curl pattern, "
                 "texture, colour and its variation from root to tip",
        "extra": "Describe the hair, not the face it is on.",
    },
    "skin": {
        "match": r"\bskin|complexion|freckles|pores",
        "exclude": _SUBJECT_BASE + ("hair", "makeup", "eye_colour", "expression",
                                    "wardrobe", "head_angle"),
        "cover": "the skin: tone and undertone, texture, pores, lines, freckles, marks, "
                 "and finish (matte, dewy)",
        "extra": "",
    },
    "face": {
        "match": r"\bface|facial|\bhead\b|features|ethnicity",
        "exclude": _SUBJECT_BASE + ("hair", "makeup", "eye_colour", "expression",
                                    "skin_texture", "head_angle", "wardrobe"),
        "cover": "facial structure: face shape, forehead, brow ridge, cheekbones, jaw, "
                 "chin, eye shape and spacing, nose, lip shape and fullness, eyebrows, "
                 "complexion tone and apparent ethnicity",
        "extra": "Describe the face in a neutral, relaxed state.",
    },
    "wardrobe": {
        "match": r"wardrobe|cloth|outfit|garment|dress|jacket|coat|shirt|pants|trousers"
                 r"|shoes|boots|footwear|costume|uniform|\bhat\b|accessor",
        "exclude": _SUBJECT_BASE + ("pose", "hair", "makeup", "expression",
                                    "skin_texture", "body", "catalogue"),
        "cover": "each garment and accessory: cut, fit, construction, fastenings, "
                 "material, colour, pattern, surface finish and any visible wear",
        "extra": "Describe the clothes as worn, not the body wearing them or what the "
                 "hands do, in about 40 words: only garments a camera would see. "
                 "This is not a product listing.",
    },
    "element": {
        "match": None,   # default: subject, prop, character, object
        "exclude": _SUBJECT_BASE,
        "cover": "form, structure, materials and texture, colour, markings, surface "
                 "finish and condition",
        "extra": "",
    },
}

_KIND_ORDER = ["lighting", "setting", "camera", "color", "expression", "makeup",
               "iris", "eyes", "pose", "hair", "skin", "face", "wardrobe"]


def classify_focus(text: str) -> str:
    """Kind for one focus phrase."""
    t = (text or "").lower()
    for kind in _KIND_ORDER:
        if re.search(KINDS[kind]["match"], t):
            return kind
    return "element"


def focus_kinds(focus: str) -> List[str]:
    """Kinds for each comma-separated piece of the focus, deduplicated, in order."""
    out: List[str] = []
    for piece in (focus or "").split(","):
        piece = piece.strip()
        if piece:
            k = classify_focus(piece)
            if k not in out:
                out.append(k)
    return out or ["element"]


def excluded_groups(kinds: Iterable[str]) -> List[str]:
    """Groups to leave out. With several kinds a group is excluded only when every
    kind excludes it — "hair, wardrobe" may mention both hair and clothes."""
    sets = [set(KINDS[k]["exclude"]) for k in kinds]
    common = set.intersection(*sets) if sets else set(_SUBJECT_BASE)
    return [g for g in GROUPS if g in common]


def kind_for_category(category: Optional[str], subcategory: Optional[str] = None,
                      name: str = "") -> str:
    """Kind for a stored tag, from its category/subcategory (for linting the
    library). Falls back to classifying the subcategory or name."""
    cat = (category or "").lower()
    sub = (subcategory or "").lower()
    if cat == "lighting":
        return "lighting"
    if cat in ("setting", "location", "atmosphere"):
        return "setting"
    if cat in ("composition", "camera"):
        return "camera"
    if cat in ("color", "style"):
        return "color"
    if cat == "wardrobe":
        return "wardrobe"
    if cat == "character":
        if sub == "eyes":
            return "iris" if re.search(rf"\b(?:{_EYE_COLOURS})\b", name.lower()) else "eyes"
        guess = classify_focus(sub) if sub else "element"
        if sub in ("face", "head", "nose"):
            return "face"
        if sub == "bodytype":
            return "element"
        return guess
    return "element"


# ---------------------------------------------------------------------------
# Prompt text
# ---------------------------------------------------------------------------

def strict_rules(kinds: List[str]) -> str:
    """The kind-specific block for the strict focus system prompt."""
    groups = excluded_groups(kinds)
    if len(kinds) == 1:
        k = KINDS[kinds[0]]
        cover = k["cover"]
        extra = k["extra"]
    else:
        cover = "; ".join(KINDS[k]["cover"] for k in kinds)
        extra = ""
    lines = [
        "This description is saved as a reusable prompt tag and dropped into many "
        "different scenes, so it must describe the element in isolation, as if it "
        "had no surroundings and no lighting of its own.",
        "",
        f"Cover: {cover}.",
        "",
        "Do NOT mention any of the following — another tag or the scene supplies them:",
    ]
    lines += [f"- {GROUPS[g]['rule']}" for g in groups]
    if extra:
        lines += ["", extra]
    return "\n".join(lines)


def cleanup_instructions(groups: List[str]) -> str:
    """System prompt for the text-only cleanup pass."""
    items = "\n".join(f"- {GROUPS[g]['rule']}" for g in groups)
    return (
        "You edit prompt-tag text. Remove every word, phrase or clause that "
        "describes any of the following:\n"
        f"{items}\n\n"
        "Keep all other wording exactly as written. Only repair grammar and "
        "punctuation where something was removed. Do not add anything new. Output "
        "only the edited text, with no preamble or quotes."
    )


# ---------------------------------------------------------------------------
# Lint
# ---------------------------------------------------------------------------

_COMPILED: Dict[str, "re.Pattern"] = {
    g: re.compile(spec["lint"], re.IGNORECASE) for g, spec in GROUPS.items() if spec["lint"]
}


_MARKER = re.compile(r"#[\w-]+")


def lint(text: str, groups: Iterable[str]) -> List[Dict]:
    """Content from the given groups found in text:
    [{"group", "label", "matches": [str, ...]}], groups in GROUPS order.
    #tag markers are ignored — a composite tag is checked through its parts."""
    wanted = set(groups)
    text = _MARKER.sub(" ", text or "")
    out = []
    for g in GROUPS:
        if g not in wanted or g not in _COMPILED:
            continue
        found: List[str] = []
        for m in _COMPILED[g].finditer(text):
            s = m.group(0)
            if s.lower() not in (f.lower() for f in found):
                found.append(s)
        if found:
            out.append({"group": g, "label": GROUPS[g]["label"], "matches": found})
    return out


def lint_tag(value: str, category: Optional[str], subcategory: Optional[str] = None,
             name: str = "") -> Tuple[str, List[Dict]]:
    """(kind, findings) for a stored tag."""
    kind = kind_for_category(category, subcategory, name)
    return kind, lint(value, excluded_groups([kind]))
