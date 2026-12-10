"""Strict tag rules: focus classification, exclusions and lint."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fuk" / "ui"))

import tag_rules as tr  # noqa: E402


def test_focus_classification():
    assert tr.focus_kinds("the hair") == ["hair"]
    assert tr.focus_kinds("the face") == ["face"]
    assert tr.focus_kinds("eye colour") == ["iris"]
    assert tr.focus_kinds("the eyes") == ["eyes"]
    assert tr.focus_kinds("lighting on the face") == ["lighting"]
    assert tr.focus_kinds("the facial expression") == ["expression"]
    assert tr.focus_kinds("wardrobe and clothing") == ["wardrobe"]
    assert tr.focus_kinds("the setting and environment") == ["setting"]
    assert tr.focus_kinds("a rusty chainsaw") == ["element"]
    assert tr.focus_kinds("") == ["element"]


def test_every_subject_kind_drops_backdrop_and_lighting():
    for kind in ("element", "hair", "face", "eyes", "iris", "skin", "makeup",
                 "wardrobe", "expression", "pose"):
        groups = tr.excluded_groups([kind])
        assert "backdrop" in groups and "lighting" in groups, kind


def test_setting_and_lighting_keep_their_own_content():
    assert "lighting" not in tr.excluded_groups(["setting"])
    assert "backdrop" not in tr.excluded_groups(["setting"])
    lighting = tr.excluded_groups(["lighting"])
    assert "lighting" not in lighting
    assert "head_angle" in lighting and "skin_texture" in lighting


def test_mixed_focus_only_excludes_what_both_exclude():
    groups = tr.excluded_groups(tr.focus_kinds("the hair, wardrobe and clothing"))
    assert "hair" not in groups and "wardrobe" not in groups
    assert "lighting" in groups and "backdrop" in groups


def test_lint_catches_the_audited_leaks():
    hair = tr.excluded_groups(["hair"])
    found = tr.lint("Strands catch directional light against the plain white backdrop, "
                    "emphasized by soft lighting without harsh shadows.", hair)
    assert {f["group"] for f in found} == {"lighting", "backdrop"}

    face = tr.excluded_groups(["face"])
    found = tr.lint("Oval face, dark brown irises, full lips coated in glossy red lipstick, "
                    "long brown hair falls beside the face.", face)
    assert {f["group"] for f in found} == {"eye_colour", "makeup", "hair"}

    lighting = tr.excluded_groups(["lighting"])
    found = tr.lint("The face is angled in a three-quarter view, gaze upward; hard light "
                    "from the right reveals pores, against a solid black background.", lighting)
    assert {f["group"] for f in found} == {"backdrop", "skin_texture", "head_angle", "expression"}


def test_lint_leaves_clean_text_alone():
    assert tr.lint("A blunt bob, jaw length, sleek and glossy, light brown with darker roots.",
                   tr.excluded_groups(["hair"])) == []
    # material finish, self-lit props, garment sleeves and smiley prints are fine
    assert tr.lint("Glossy patent leather jacket with three-quarter sleeves.",
                   tr.excluded_groups(["wardrobe"])) == []
    assert tr.lint("Yellow boots with a black smiley face on the toe.",
                   tr.excluded_groups(["wardrobe"])) == []
    assert tr.lint("Red neon tubing glowing in a stacked FüK script.",
                   tr.excluded_groups(["element"])) == []
    # irises mentioned for structure, not colour
    assert tr.lint("Whites visible around the irises.", ["eye_colour"]) == []
    # composite tags are checked through their parts
    assert tr.lint("#eastern-face-3 #hair-messy-bob", tr.excluded_groups(["face"])) == []


def test_strict_rules_text_names_the_exclusions():
    text = tr.strict_rules(["hair"])
    assert "lighting of any kind" in text
    assert "makeup" in text and "backdrop" in text
    assert "clothing or accessories" in text
