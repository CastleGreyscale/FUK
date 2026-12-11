"""Prompt slots: slot-ordered compile and the unlit-subject check."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fuk" / "ui"))

import llm_endpoints as le
import prompt_slots as ps

# The prompt behind the "pasted on" renders of 2026-12-10: a portrait, then a
# room whose lights only ever land on the wall.
UNLIT = (
    "a woman with large eyes, light brown arched eyebrows and full lips. "
    "Short tousled bob with visible strands. smoking a cigarette on the left\n\n"
    "A warm yellow lamp with a pleated fabric shade casts a soft glow on a "
    "textured wall, while a deep red light source creates stark silhouettes "
    "against the wall. A dark glass bottle with a narrow neck and a clear "
    "glass with a faint liquid rim sit on a surface that reflects the red "
    "light, creating a warm glow on the glass's base."
)


def test_slot_of():
    assert ps.slot_of("lighting") == "light"
    assert ps.slot_of("Setting") == "scene"
    assert ps.slot_of("character") == "subject"
    assert ps.slot_of("composition") == "frame"
    assert ps.slot_of("style") == "style"
    assert ps.slot_of(None) == "style"
    assert ps.slot_of("something-new") == "style"


def test_lights_subject():
    assert not ps.lights_subject(UNLIT)
    # A shade, not a light.
    assert not ps.lights_subject("She has light brown hair and light-skinned cheeks.")
    # Colour and material wording from real character tags.
    assert not ps.lights_subject("Complexion is smooth, warm-toned skin with a healthy glow.")
    assert not ps.lights_subject("Spiky hair, Light golden blonde color.")
    assert not ps.lights_subject("Eyes are medium-sized, with sparse, light eyebrows.")
    assert not ps.lights_subject("Curls cascade around the face, highlighted by lighter tones.")
    assert ps.lights_subject("The lamp lights the left side of her face warm yellow.")
    assert ps.lights_subject("Hard red light from the right rims her hair.")
    assert ps.lights_subject("Her face falls into deep shadow.")
    assert ps.lights_subject("A red rim light catches her shoulder.")
    assert ps.lights_subject("Light falls across her left shoulder.")
    assert ps.lights_subject("she is lit from an overhead street lamp from off camera")
    assert ps.lights_subject("The woman is backlit by the window.")
    assert not ps.lights_subject("Neon signs glow and they reflect on the wet street.")
    # Object parts: a bottle's neck, a glass's rim, a cave's mouth.
    assert not ps.lights_subject("Red light glows on the bottle's narrow neck and the glass rim.")
    assert not ps.lights_subject("Light spills from the mouth of the cave.")
    # Light and a body part, but in different sentences.
    assert not ps.lights_subject("A lamp glows. She has a narrow jaw.")


def test_warns_on_person_without_light():
    warnings = ps.slot_warnings(["character", "setting"], UNLIT)
    assert [w["code"] for w in warnings] == ["subject_unlit"]


def test_no_warning_with_a_lighting_tag_or_lit_subject():
    assert ps.slot_warnings(["character", "lighting"], UNLIT) == []
    lit = UNLIT + " The lamp lights the left side of her face."
    assert ps.slot_warnings(["character"], lit) == []


def test_no_warning_without_a_person():
    # A neon sign is a "subject" tag but needs no face light.
    assert ps.slot_warnings(["subject", "setting"], UNLIT) == []
    assert ps.slot_warnings([], UNLIT) == []
    assert ps.slot_warnings(["prop"], UNLIT) == []


def test_no_warning_for_a_bare_character_study():
    # A face tag on its own: no set, so nothing for the face to sit apart from.
    assert ps.slot_warnings(["character"], "Oval face with a narrow jaw and hazel eyes.") == []
    # A setting tag makes it a scene even when the text names no light.
    assert [w["code"] for w in ps.slot_warnings(
        ["character", "setting"], "Oval face. A small kitchen.")] == ["subject_unlit"]


# --- Through llm_endpoints ---------------------------------------------------

TAGS = [
    {"name": "room", "value": "A dim room with a red wall and a lamp on the left.", "category": "setting"},
    {"name": "medium", "value": "Eye-level medium shot", "category": "composition"},
    {"name": "face", "value": "Oval face with a narrow jaw", "category": "character"},
    {"name": "coat", "value": "a black wool coat", "category": "wardrobe"},
    {"name": "key-right", "value": "A hard key light from the right lights the right side of the face",
     "category": "lighting"},
    {"name": "grainy", "value": "grainy 16mm film", "category": "style"},
    {"name": "loose", "value": "loose phrase tag", "category": None},
    {"name": "tvwall", "value": "a wall of televisions", "category": "prop"},
    {"name": "store", "value": "A showroom with #tvwall in the background", "category": "setting"},
]


@pytest.fixture
def vocab(monkeypatch):
    monkeypatch.setattr(le, "_load_tags", lambda: TAGS)
    monkeypatch.setattr(le, "_storyboard_context", lambda: ([], {"image": "", "video": ""}))
    monkeypatch.setattr(le, "_lora_tokens", lambda *a, **k: [])
    monkeypatch.setattr(le, "_resolve_active_lora_triggers", lambda *a, **k: set())
    return Path("/nonexistent")


def compile_(cfg, text, chips):
    return le._compile_prompt(text=text, config_dir=cfg, model=None,
                              active_loras=None, style_chips=chips)


def test_compile_orders_chips_by_slot(vocab):
    res = compile_(vocab, "a woman smoking a cigarette",
                   ["#grainy", "#key-right", "#face", "#room", "#medium"])
    assert res["compiled"] == (
        "#medium\n\n"
        "#room\n\n"
        "a woman smoking a cigarette #face\n\n"
        "#key-right\n\n"
        "Style: grainy 16mm film."
    )
    assert res["style_sentence"] == "Style: grainy 16mm film."
    assert set(res["expanded_markers"]) == {"#grainy", "#key-right", "#face", "#room", "#medium"}


def test_compile_style_only_matches_old_behaviour(vocab):
    res = compile_(vocab, "a woman smoking", ["#grainy", "#loose", "a raw phrase"])
    assert res["compiled"] == "a woman smoking.\n\nStyle: grainy 16mm film, loose phrase tag, a raw phrase."


def test_compile_unknown_and_duplicate_chips(vocab):
    res = compile_(vocab, "", ["#nope", "#room", "#room"])
    assert res["compiled"] == "#room"
    assert res["unknown_markers"] == ["#nope"]


def test_compile_then_resolve_reads_in_order(vocab):
    compiled = compile_(vocab, "a woman smoking", ["#key-right", "#face", "#room"])["compiled"]
    res = le._resolve_prompt(text=compiled, config_dir=vocab, model=None,
                             active_loras=None, apply_mood=False)
    text = res["resolved"]
    assert text.index("dim room") < text.index("a woman") < text.index("Oval face") < text.index("key light")
    assert res["slot_warnings"] == []


def test_resolve_warns_for_unlit_person(vocab):
    res = le._resolve_prompt(text="#face in #room, a lamp glows on the wall", config_dir=vocab,
                             model=None, active_loras=None, apply_mood=False)
    assert [w["code"] for w in res["slot_warnings"]] == ["subject_unlit"]


def test_resolve_counts_only_markers_the_author_wrote(vocab):
    # #tvwall (a prop) comes in through the setting tag: not a subject.
    res = le._resolve_prompt(text="#store", config_dir=vocab, model=None,
                             active_loras=None, apply_mood=False)
    assert res["slot_warnings"] == []
    res = le._resolve_prompt(text="#coat in #store", config_dir=vocab, model=None,
                             active_loras=None, apply_mood=False)
    assert [w["code"] for w in res["slot_warnings"]] == ["subject_unlit"]


def test_expand_messages_carry_the_rules_and_gaps(vocab):
    msgs = le._build_expand_messages(text="#face in #room", config_dir=vocab, mode="image",
                                     model=None, active_loras=None, style_chips=None, intent=None)
    assert "Light the subject with the scene's own light sources" in msgs[0]["content"]
    assert "Gaps to fix: Nothing lights the subject." in msgs[1]["content"]


# --- Light buried ------------------------------------------------------------

FILLER = "a red velvet dress with white fur trim and a black belt, "


def lit_at(tokens):
    """A prompt whose lighting sentence starts at about `tokens` tokens."""
    head = "Oval face with a narrow jaw. "
    body = (FILLER * 200)[: tokens * ps.CHARS_PER_TOKEN - len(head) - 2] + ". "
    return head + body + "The lamp lights the left side of her face warm yellow."


def test_light_buried_matches_the_measured_renders():
    qwen = ps.token_budget("qwen")
    assert qwen == (512, "Qwen-Image")
    # img_gen_019-022 lit from ~token 300 and integrated; 023/024 from ~425 and went flat.
    assert ps.slot_warnings(["character"], lit_at(300), qwen) == []
    warns = ps.slot_warnings(["character"], lit_at(425), qwen)
    assert [w["code"] for w in warns] == ["light_buried"]
    assert "token 425 of the 512 Qwen-Image" in warns[0]["message"]


def test_light_buried_needs_a_budget_and_a_person():
    assert ps.slot_warnings(["character"], lit_at(425), None) == []
    assert ps.slot_warnings(["setting"], lit_at(425), ps.token_budget("qwen")) == []
    # A model trained on long prompts has room for it.
    assert ps.slot_warnings(["character"], lit_at(425), ps.token_budget("qwen21")) == []
    assert ps.token_budget("ltx2") is None


def test_first_subject_light():
    text = "A dim room. A lamp glows on the wall. The lamp lights her face."
    assert text[ps.first_subject_light(text):].startswith("The lamp lights her face")
    assert ps.first_subject_light("A lamp glows on the wall.") is None


def test_model_pipeline_reads_models_json(tmp_path):
    (tmp_path / "models.json").write_text(
        '{"_comment": "x", "qwen_image_2512": {"pipeline": "qwen"},'
        ' "qwen_image_21": {"pipeline": "qwen21"}}')
    assert le._model_pipeline(tmp_path, "qwen_image_2512") == "qwen"
    # Not the id's first word: both of these start with "qwen".
    assert le._model_pipeline(tmp_path, "qwen_image_21") == "qwen21"
    assert le._model_pipeline(tmp_path, "nope") is None
    assert le._model_pipeline(tmp_path / "missing", "qwen_image_2512") is None


def test_resolve_passes_the_model_budget(vocab, tmp_path, monkeypatch):
    (tmp_path / "models.json").write_text('{"qwen_image_2512": {"pipeline": "qwen"}}')
    text = "#face in #room. " + FILLER * 30 + ". A warm lamp lights the left side of her face."
    res = le._resolve_prompt(text=text, config_dir=tmp_path, model="qwen_image_2512",
                             active_loras=None, apply_mood=False)
    assert [w["code"] for w in res["slot_warnings"]] == ["light_buried"]
    res = le._resolve_prompt(text=text, config_dir=tmp_path, model=None,
                             active_loras=None, apply_mood=False)
    assert res["slot_warnings"] == []


def test_expand_messages_carry_costume_rule_and_word_budget(vocab, tmp_path):
    (tmp_path / "models.json").write_text('{"qwen_image_2512": {"pipeline": "qwen"}}')
    msgs = le._build_expand_messages(text="#face in #room", config_dir=tmp_path, mode="image",
                                     model="qwen_image_2512", active_loras=None,
                                     style_chips=None, intent=None)
    assert "Clothing, fur, fabric, props and skin take the scene's light" in msgs[0]["content"]
    assert "keep the positive prompt under 307 words" in msgs[1]["content"]
