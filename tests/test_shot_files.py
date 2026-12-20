"""Shot file names: `{project}_{shot}_{version}.json`, old `_shot{id}_` still read."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fuk" / "ui"))

import shot_files as sf


@pytest.mark.parametrize(
    "name, expected",
    [
        ("proj_010_261220.json", ("proj", "010", "261220", False)),
        ("proj_intro_261220b.json", ("proj", "intro", "261220b", False)),
        ("my_proj_alt-2_v03.json", ("my_proj", "alt-2", "v03", False)),
        # Old names: the `shot` marker comes off the id.
        ("proj_shot01_251229.json", ("proj", "01", "251229", True)),
        ("randomgens_shotfire_260831.json", ("randomgens", "fire", "260831", True)),
        ("a_shotx_shot01_261220.json", ("a_shotx", "01", "261220", True)),
        ("proj_shot01_odd_version.json", ("proj", "01", "odd_version", True)),
        # A project name containing `_shot` doesn't make a new file look old.
        ("a_shotx_01_261220.json", ("a_shotx", "01", "261220", False)),
    ],
)
def test_parse(name, expected):
    assert tuple(sf.parse_shot_filename(name)) == expected


@pytest.mark.parametrize(
    "name",
    [
        "proj_storyboard.json",
        "my_proj_storyboard.json",
        "storytest1_storyboard_260613.json",
        "storytest1_storyboard_260613h.json",
        "settings.json",
        "proj_261220.json",
    ],
)
def test_not_shot_files(name):
    assert sf.parse_shot_filename(name) is None


def test_round_trip():
    name = sf.shot_filename("proj", "010", "261220")
    assert name == "proj_010_261220.json"
    assert tuple(sf.parse_shot_filename(name)) == ("proj", "010", "261220", False)


@pytest.mark.parametrize("shot_id", ["010", "intro", "Main-2", "s01"])
def test_new_ids_allowed(shot_id):
    assert sf.new_shot_id_problem(shot_id) is None


@pytest.mark.parametrize("shot_id", ["", "_x", "a_b", "shot01", "Shotgun", "shot", "storyboard", "x" * 33])
def test_new_ids_refused(shot_id):
    assert sf.new_shot_id_problem(shot_id)


@pytest.fixture
def project(tmp_path, monkeypatch):
    import project_endpoints as pe

    monkeypatch.setattr(pe, "_project_folder", tmp_path)
    monkeypatch.setattr(pe, "_cache_root", tmp_path / "cache")
    monkeypatch.setattr(pe, "_load_defaults", dict)
    monkeypatch.setattr(pe, "_project_state", None)
    return pe


def test_cache_dir_new_and_old(project):
    project._project_state = {"project": {"name": "proj", "shot": "010", "version": "261220"}}
    assert project.get_project_cache_dir().name == "proj_010_261220"

    old = project._cache_root / "proj_shot01_251229"
    old.mkdir(parents=True)
    project._project_state = {"project": {"name": "proj", "shot": "01", "version": "251229"}}
    assert project.get_project_cache_dir() == old


def test_create_new_shot(project, tmp_path):
    import asyncio

    from fastapi import HTTPException

    r = asyncio.run(project.create_new({"projectName": "proj", "shotNumber": "010"}))
    assert r["filename"].startswith("proj_010_") and "shot" not in r["filename"]
    assert json.loads((tmp_path / r["filename"]).read_text())["project"]["shot"] == "010"

    # An old-style file for the same shot today takes that version.
    version = sf.parse_shot_filename(r["filename"]).version
    (tmp_path / f"proj_shot02_{version}.json").write_text("{}")
    r2 = asyncio.run(project.create_new({"projectName": "proj", "shotNumber": "02"}))
    assert r2["filename"] == f"proj_02_{version}a.json"

    with pytest.raises(HTTPException):
        asyncio.run(project.create_new({"projectName": "proj", "shotNumber": "shot03"}))


def test_storyboard_finds_both_styles(tmp_path):
    import storyboard_endpoints as se
    import storyboard_manager as sm

    (tmp_path / "proj_shot01_251229.json").write_text("{}")
    (tmp_path / "proj_storyboard_260613.json").write_text("{}")
    (tmp_path / "proj_010_261220.json").write_text("{}")
    assert se._latest_shot_file(tmp_path, "01").name == "proj_shot01_251229.json"
    assert se._latest_shot_file(tmp_path, "010").name == "proj_010_261220.json"
    assert se._latest_shot_file(tmp_path, "storyboard") is None
    assert sm.project_name_from_folder(tmp_path) == "proj"
