"""The PhotoCraft panel: hotkey triggers, the action installer, the preview
layer, shot settings, and whole runs, against a fake PhotoCraft and a fake
generator (no GPU, no PhotoCraft).

The fake speaks PhotoCraft's control protocol (auth, then JSON lines) and
behaves as PhotoCraft 0.24.6 did when probed: a snapshot is not a history
state and leaves the revision alone; every edit adds a history state and bumps
the revision; history.selectState moves back and the next edit drops the
states after it; action keys live in prefs `shortcuts["actions.play:<name>"]`.
"""

from __future__ import annotations

import io
import json
import random
import socketserver
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fuk" / "ui"))
sys.path.insert(0, str(ROOT / "fuk"))

import photocraft_bridge as pb
import photocraft_endpoints as pce
import photocraft_session as ps
import project_endpoints as pe

TOKEN = "cd" * 32
W, H = 320, 192


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def _rgba(w, h, colour):
    a = np.zeros((h, w, 4), np.uint8)
    a[:] = colour
    return a


# ============================================================================
# Fake PhotoCraft
# ============================================================================

class FakeApp:
    def __init__(self, base: Path):
        self.base = base
        self.calls: list[tuple[str, dict]] = []
        self.notices: list[dict] = []
        self.next_id = 100
        self.docs = [self._new_doc("shot.ora", [
            {"id": 2, "name": "@a red car", "visible": True, "x": 100, "y": 50, "px": _rgba(40, 30, (255, 0, 0, 255))},
            {"id": 4, "name": "plate", "visible": True, "x": 0, "y": 0, "px": _rgba(W, H, (90, 90, 90, 255))},
        ], path="in/shot.ora")]
        self.active = 0
        self.actions: list[dict] = []
        self.sets: list[str] = []
        self.recording = None
        self.shortcuts: dict[str, str] = {}
        self.command_keys = {"window.toggle.layers": "F7", "file.revert": "F12"}

    def _new_doc(self, name, layers, path=None, w=W, h=H):
        return {"index": len(getattr(self, "docs", [])), "name": name, "path": path, "width": w, "height": h,
                "depth": 8, "selection": None, "layers": layers, "history": ["Open"], "redo": [],
                "revision": 1, "snapshots": [{"id": 0, "name": name}], "next_snap": 1}

    def _doc(self, index=None):
        index = self.active if index is None else index
        return next(d for d in self.docs if d["index"] == index)

    @staticmethod
    def _active_layer(d):
        ids = [l["id"] for l in d["layers"]]
        return d.get("active_layer") if d.get("active_layer") in ids else ids[0]

    def _edit(self, d, label):
        d["history"].append(label)
        d["redo"] = []
        d["revision"] += 1

    def handle(self, method, params):
        self.calls.append((method, params))
        if method == "app.save":
            doc = self._doc()
            path = self.base / params["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            self._write_ora(doc, path)
            return {"path": params["path"], "warnings": []}
        if method == "app.open":
            arr = np.array(Image.open(self.base / params["path"]).convert("RGBA"))
            self.next_id += 1
            doc = self._new_doc(Path(params["path"]).name, [
                {"id": self.next_id, "name": "Background", "visible": True, "x": 0, "y": 0, "px": arr}],
                path=params["path"], w=arr.shape[1], h=arr.shape[0])
            doc["index"] = len(self.docs)
            self.docs.append(doc)
            self.active = doc["index"]
            return {"path": params["path"], "name": doc["name"], "warnings": []}
        if method == "ui.notice.post":
            self.notices.append(params)
            return {"id": len(self.notices)}
        if method == "engine.execute":
            return self.command(params["command"], params.get("params") or {})
        raise KeyError(method)

    def command(self, cmd, p):
        if cmd == "session.inspect":
            return {"active": self.active, "documents": [
                {k: d[k] for k in ("index", "name", "path", "width", "height", "revision")} | {"dirty": False}
                for d in self.docs]}
        if cmd == "document.inspect":
            if not self.docs:
                raise KeyError("no document open")
            d = self._doc(p.get("document"))
            return {"name": d["name"], "path": d["path"], "width": d["width"], "height": d["height"],
                    "depth": 8, "hasSelection": d["selection"] is not None, "history": list(d["history"]),
                    "revision": d["revision"], "snapshots": list(d["snapshots"]),
                    "activeLayer": self._active_layer(d),
                    "layers": [{"id": l["id"], "name": l["name"]} for l in d["layers"]]}
        if cmd == "document.activate":
            self.active = p["document"]
            return {"document": self.active}
        if cmd == "layer.list":
            d = self._doc(p.get("document"))
            return {"layers": [{"id": l["id"], "name": l["name"], "visible": l["visible"], "kind": "Pixel",
                                "bounds": [l["x"], l["y"], l["px"].shape[1], l["px"].shape[0]]}
                               for l in d["layers"]], "activeLayer": self._active_layer(d)}
        if cmd == "layer.select":
            self._doc()["active_layer"] = p["layer"]
            return None
        if cmd == "image.duplicate":
            src = self._doc()
            dup = {**src, "index": len(self.docs), "name": p.get("name", "copy"), "path": None,
                   "layers": [dict(l) for l in src["layers"]], "history": ["Duplicate"], "snapshots": [], "selection": None}
            self.docs.append(dup)
            self.active = dup["index"]
            return {"document": dup["index"]}
        if cmd == "layer.setProps":
            d = self._doc()
            for l in d["layers"]:
                if l["id"] in (p.get("layers") or [p.get("layer", d["layers"][0]["id"])]):
                    l["visible"] = p.get("visible", l["visible"])
                    l["name"] = p.get("name", l["name"])
            return None
        if cmd == "layer.new.layer":
            d = self._doc()
            self.next_id += 1
            d["layers"].insert(0, {"id": self.next_id, "name": p.get("name", "Layer"), "visible": True,
                                   "x": 0, "y": 0, "px": _rgba(d["width"], d["height"], (0, 0, 0, 0))})
            self._edit(d, "New Layer")
            return None
        if cmd == "select.loadSelection":   # channel "selection" of another document
            self._doc()["selection"] = self._doc(p.get("document"))["selection"]
            return None
        if cmd == "edit.fill":              # no selection: the whole layer, as PhotoCraft does
            d = self._doc()
            x, y, w, h = d["selection"] or (0, 0, d["width"], d["height"])
            d["layers"][0]["px"][y:y + h, x:x + w] = (255, 255, 255, 255)
            return None
        if cmd == "layer.layerMask.fromTransparency":
            layer = next(l for l in self._doc()["layers"] if l["id"] == p["layer"])
            layer["mask"], px = layer["px"][..., 3].copy(), layer["px"].copy()
            px[..., 3] = 255
            layer["px"] = px
            self._edit(self._doc(), "From Transparency")
            return None
        if cmd == "layer.copyToDocument":
            src, dst = self._doc(p.get("source")), self._doc(p["document"])
            self.next_id += 1
            layer = next(l for l in src["layers"] if l["id"] == p["layers"][0])
            at = [l["id"] for l in dst["layers"]].index(self._active_layer(dst))
            dst["active_layer"] = self.next_id
            dst["layers"].insert(at, {**layer, "id": self.next_id, "name": p.get("name", layer["name"])})
            self._edit(dst, "Duplicate Layer")
            return {"layers": [self.next_id]}
        if cmd == "layer.delete":
            d = self._doc()
            before = len(d["layers"])
            d["layers"] = [l for l in d["layers"] if l["id"] != p["layer"]]
            if len(d["layers"]) == before:
                raise KeyError("no such layer")
            self._edit(d, "Delete Layer")
            return None
        if cmd == "file.close":
            index = p.get("document", self.active)
            self.docs = [d for d in self.docs if d["index"] != index]
            for i, d in enumerate(self.docs):
                d["index"] = i
            self.active = 0 if self.docs else None
            return None
        if cmd == "history.newSnapshot":
            d = self._doc()
            if p.get("replaceExisting"):
                d["snapshots"] = [s for s in d["snapshots"] if s["name"] != p["name"]]
            d["snapshots"].append({"id": d["next_snap"], "name": p["name"]})
            d["next_snap"] += 1
            return {"snapshot": d["next_snap"] - 1, "name": p["name"]}
        if cmd == "history.deleteSnapshot":
            d = self._doc()
            d["snapshots"] = [s for s in d["snapshots"] if s["id"] != p["snapshot"]]
            return {"snapshot": p["snapshot"]}
        if cmd == "history.selectState":
            d = self._doc()
            state = p["state"]
            # the doc's layers aren't rewound here; tests look at history and layer names
            d["redo"] = d["history"][state + 1:] + d["redo"]
            d["history"] = d["history"][:state + 1]
            d["layers"] = [l for l in d["layers"] if l["name"] != pb.PREVIEW_LAYER]
            d["revision"] += 1
            return {"state": state, "changed": True}
        if cmd == "actions.list":
            return {"actions": [{"name": a["name"], "set": a["set"], "steps": len(a["steps"])} for a in self.actions],
                    "sets": list(self.sets), "recording": self.recording}
        if cmd == "actions.get":
            a = next(a for a in self.actions if a["name"] == p["action"])
            return {"name": a["name"], "steps": [list(s) for s in a["steps"]]}
        if cmd == "actions.newSet":
            self.sets.append(p["name"])
            return {"set": p["name"]}
        if cmd == "actions.record":
            self.actions.append({"name": p["name"], "set": p.get("set"), "steps": []})
            self.recording = p["name"]
            return {"action": p["name"]}
        if cmd == "actions.stop":
            self.recording = None
            return {"steps": 0}
        if cmd == "actions.insert":
            a = next(a for a in self.actions if a["name"] == p["action"])
            a["steps"].append([p["id"], p.get("params") or {}])
            return {"steps": len(a["steps"])}
        if cmd == "actions.delete":
            self.actions = [a for a in self.actions if a["name"] != p["action"]]
            self.shortcuts.pop(pb.SHORTCUT_PREFIX + p["action"], None)
            return {"deleted": p["action"]}
        if cmd == "prefs.get":
            return dict(self.shortcuts)
        if cmd == "prefs.set":
            self.shortcuts.update(p["value"])
            return {"shortcuts": dict(self.shortcuts)}
        if cmd == "prefs.reset":
            self.shortcuts.pop(p["path"][len("shortcuts."):], None)
            return None
        if cmd == "edit.keyboardShortcuts":
            return {"commands": [{"id": k, "shortcut": v} for k, v in self.command_keys.items()]}
        raise KeyError(cmd)

    def press(self, verb):
        """What playing a FUK action does in PhotoCraft."""
        self.command("history.newSnapshot", {"name": pb.TRIGGER_PREFIX + verb, "replaceExisting": True})

    def _write_ora(self, doc, path):
        stack = "".join(
            f'<layer name="{l["name"]}" visibility="{"visible" if l["visible"] else "hidden"}" '
            f'src="data/l{l["id"]}.png" x="{l["x"]}" y="{l["y"]}"/>' for l in doc["layers"])
        merged = np.zeros((doc["height"], doc["width"], 4), np.uint8)
        for l in reversed(doc["layers"]):
            if l["visible"]:
                c = pb.to_canvas(l["px"], l["x"], l["y"], doc["width"], doc["height"])
                merged = np.where(c[..., 3:4] > 0, c, merged)
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("stack.xml", f'<image w="{doc["width"]}" h="{doc["height"]}"><stack>{stack}</stack></image>')
            for l in doc["layers"]:
                z.writestr(f"data/l{l['id']}.png", _png(l["px"]))
            z.writestr("mergedimage.png", _png(merged))


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        app: FakeApp = self.server.app
        authed = False
        for line in self.rfile:
            req = json.loads(line)
            if not authed:
                ok = req.get("method") == "auth" and req["params"].get("token") == TOKEN
                self.wfile.write((json.dumps({"id": req["id"], "ok": ok}) + "\n").encode())
                authed = ok
                if not ok:
                    return
                continue
            with self.server.app_lock:
                try:
                    reply = {"id": req["id"], "ok": True, "result": app.handle(req["method"], req.get("params") or {})}
                except KeyError as e:
                    reply = {"id": req["id"], "ok": False, "error": f"{e.args[0]}"}
            self.wfile.write((json.dumps(reply) + "\n").encode())


@pytest.fixture
def fake(tmp_path):
    ex = pb.Exchange(tmp_path / "pc")
    ex.ensure()
    ex.token_file.write_text(TOKEN)
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.app = FakeApp(ex.base)
    server.app_lock = threading.Lock()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, ex
    server.shutdown()
    server.server_close()


def _client(server, ex):
    return pb.PhotoCraftClient(server.server_address[1], ex.token_file)


# ============================================================================
# Pure rules
# ============================================================================

@pytest.mark.parametrize("supports,mask,entities,expected", [
    ({"inpaint", "edit_image"}, True, True, "inpaint"),
    ({"edit_image"}, True, False, "control"),
    ({"eligen"}, False, True, "eligen"),
    ({"context_image"}, False, True, "control"),
    ({"negative_prompt"}, False, False, "text"),
    ({"inpaint"}, False, False, "text"),
])
def test_auto_input_follows_document_and_model(supports, mask, entities, expected):
    kind, _ = ps.resolve_input("auto", supports, "m", has_mask=mask, has_entities=entities)
    assert kind == expected


def test_auto_warns_when_a_selection_cannot_be_used():
    _, warnings = ps.resolve_input("auto", {"edit_image"}, "m", has_mask=True, has_entities=False)
    assert warnings


def test_explicit_inputs_refuse_what_the_model_cannot_do():
    with pytest.raises(ps.RunError):
        ps.resolve_input("inpaint", {"edit_image"}, "m", has_mask=True, has_entities=False)
    with pytest.raises(ps.RunError):
        ps.resolve_input("eligen", {"eligen"}, "m", has_mask=False, has_entities=False)
    # the composite on an inpaint-only model is image-to-image over the whole picture
    assert ps.resolve_input("composite", {"inpaint"}, "m", has_mask=False, has_entities=False)[0] == "inpaint"


def test_payload_carries_each_input_kind():
    slot = {"prompt": "a cat", "steps": 30, "guidance_scale": 3, "detail_bias": 0.8,
            "loras": [{"key": "x", "multiplier": 0.5}]}
    inputs = {"width": 320, "height": 192, "composite": "/c.png", "mask": "/m.png", "eligen_dir": "/e"}
    control = ps.build_payload(slot, "m", {"context_image"}, "control", inputs, steps=30, seed=7, live_preview=True)
    assert control["control_image_paths"] == ["/c.png"] and control["denoising_strength"] == 0.8
    assert control["loras"] == slot["loras"] and control["live_preview"] is True
    inpaint = ps.build_payload(slot, "m", {"inpaint"}, "inpaint", inputs, steps=30, seed=7, live_preview=False)
    assert inpaint["inpaint_image_path"] == "/c.png" and inpaint["inpaint_mask_path"] == "/m.png"
    assert "control_image_paths" not in inpaint
    text = ps.build_payload(slot, "m", set(), "text", inputs, steps=30, seed=7, live_preview=False)
    assert not {"control_image_paths", "inpaint_image_path", "eligen_source"} & set(text)


def test_reference_layers_are_ordered_by_number_then_position():
    names = ["_ref3", "plate", "_ref container", "_reference", "_Ref2", "_ref", "_mask", "_ref2x"]
    refs = pb.edit_layers(names)[""]["refs"]
    assert [names[i] for i in refs] == ["_ref container", "_ref", "_Ref2", "_ref3"]


def test_masks_and_references_pair_up_by_name():
    names = ["_mask door", "_ref2 door", "_ref_Door", "_mask", "_ref", "_ref sky", "_mask2", "_ref2", "plate"]
    edits = {k: (v["mask"], [names[i] for i in v["refs"]]) for k, v in pb.edit_layers(names).items()}
    assert edits == {"door": (0, ["_ref_Door", "_ref2 door"]), "": (3, ["_ref", "_ref sky"]), "2": (6, ["_ref2"])}


def test_result_layers_point_to_their_entry():
    assert pb.parse_result("FUK img_gen_012 s1234 door") == {
        "layer": "FUK img_gen_012 s1234 door", "entry": "img_gen_012", "seed": 1234}
    assert pb.parse_result("FUK preview s1234") is None


def test_each_edit_keeps_its_own_prompt():
    state = _shot()
    ps.apply_settings(state, {"edit": "door"})
    ps.apply_settings(state, {"prompt": "a red door", "steps": 12})
    # a prompt sent together with a switch belongs to the edit being left
    ps.apply_settings(state, {"prompt": "a green door", "edit": ""})
    image = state["tabs"]["image"]
    slot = image["modelSettings"]["qwen_image"]
    assert slot["prompt"] == "web prompt" and slot["steps"] == 12
    assert image["photocraft"]["edits"] == {"door": {"prompt": "a green door"}}


def test_layer_names_in_the_prompt_become_image_numbers():
    names = ["_ref container", "_ref2"]
    assert pb.name_references("put _ref container by _REF2, like _ref.", names) == \
        "put image 2 by image 3, like image 2."
    assert pb.name_references("keep my_ref and _reference", names) == "keep my_ref and _reference"
    assert pb.name_references("take _ref", []) == "take _ref"


def test_an_edit_model_inpaints_with_the_document_in_view():
    inputs = {"width": 320, "height": 192, "composite": "/c.png", "mask": "/m.png", "references": [
        {"image": 2, "layer": "_ref", "path": "/r.png", "size": [9, 9]}]}
    slot = {"prompt": "the box from _ref"}
    kw = {"steps": 9, "seed": 7, "live_preview": False}
    p = ps.build_payload(slot, "m", {"inpaint", "edit_image"}, "inpaint", inputs, **kw)
    assert p["control_image_paths"] == ["/c.png", "/r.png"] and p["inpaint_mask_path"] == "/m.png"
    assert p["prompt"] == "the box from image 2"
    p = ps.build_payload(slot, "m", {"inpaint", "edit_image"}, "inpaint", {**inputs, "references": []}, **kw)
    assert p["control_image_paths"] == ["/c.png"]


def test_reference_image_is_the_layers_own_pixels_on_white():
    px = np.zeros((60, 80, 4), np.uint8)
    px[10:40, 20:70] = (200, 30, 30, 255)
    px[10, 20] = (0, 0, 0, 0)
    out = pb.reference_image(px)
    assert out.shape == (30, 50, 3)
    assert tuple(out[0, 0]) == (255, 255, 255) and tuple(out[5, 5]) == (200, 30, 30)
    assert pb.reference_image(np.zeros((8, 8, 4), np.uint8)) is None


def test_document_summary_lists_reference_layers_not_groups():
    summary = ps._doc_summary({"layers": [
        {"name": "_ref", "kind": "Group", "children": [{"name": "_ref2", "kind": "Pixel"}]},
        {"name": "_ref1", "kind": "Smart Object"}]})
    assert summary["references"] == ["_ref1", "_ref2"]


def test_only_the_first_edit_image_is_forced_to_the_output_size(tmp_path):
    base = pytest.importorskip("core.pipeline_base")
    paths = []
    for name, size in (("doc", (800, 450)), ("square", (1250, 1250)), ("tall", (100, 200))):
        paths.append(tmp_path / f"{name}.png")
        Image.new("RGB", size).save(paths[-1])
    cls = type("P", (), {"log_prefix": "T", "resolve_image_list": base.PipelineRunner.resolve_image_list})
    doc, square, tall = cls().resolve_image_list(paths, 1680, 944)
    assert doc.size == (1680, 944)
    assert square.size == (1264, 1264)
    assert tall.size == (896, 1776)


def test_seed_modes_match_the_image_tab():
    rng = random.Random(1)
    assert ps.effective_seed({"seedMode": "fixed", "seed": 42}, rng) == 42
    assert ps.effective_seed({"seedMode": "fixed", "lastUsedSeed": 41}, rng) == 41, "an empty box keeps the last one"
    assert ps.effective_seed({"seedMode": "increment", "lastUsedSeed": 41}, rng) == 42
    assert ps.effective_seed({"seedMode": "increment", "lastUsedSeed": 2**32 - 1}, rng) == 0
    a, b = ps.effective_seed({"seedMode": "random"}, rng), ps.effective_seed({"seedMode": "random"}, rng)
    assert a != b
    slot = {"seedMode": "increment", "seed": 1}
    ps.record_seed(slot, 9)
    assert slot == {"seedMode": "increment", "seed": 9, "lastUsedSeed": 9}
    fixed = {"seedMode": "fixed", "seed": 1}
    ps.record_seed(fixed, 9)
    assert fixed["seed"] == 1 and fixed["lastUsedSeed"] == 9


def _shot(active="qwen_image"):
    return {"tabs": {"image": {"activeModel": active, "modelSettings": {
        "qwen_image": {"prompt": "web prompt", "loras": [{"key": "a"}], "seed": 5, "seedMode": "fixed"},
        "flux2_klein_4b": {"prompt": ""},          # blank: switched to once, never used
    }}}}


def test_new_model_slot_inherits_and_active_model_is_untouched():
    state = _shot()
    ps.apply_settings(state, {"model": "flux2_klein_4b"})
    ps.apply_settings(state, {"prompt": "panel prompt"})
    image = state["tabs"]["image"]
    assert image["activeModel"] == "qwen_image"
    assert image["photocraft"]["model"] == "flux2_klein_4b"
    flux = image["modelSettings"]["flux2_klein_4b"]
    assert flux["prompt"] == "panel prompt" and flux["loras"] == [{"key": "a"}]
    assert image["modelSettings"]["qwen_image"]["prompt"] == "web prompt"


def test_settings_refuse_unknown_keys_and_inputs():
    with pytest.raises(ValueError):
        ps.apply_settings(_shot(), {"width": 5})
    with pytest.raises(ValueError):
        ps.apply_settings(_shot(), {"input": "sideways"})


def test_triggers_only_read_fuk_snapshots():
    info = {"snapshots": [{"id": 0, "name": "shot"}, {"id": 3, "name": "fuk:generate"},
                          {"id": 4, "name": "fuk:cancel"}, {"id": 5, "name": "fukish"}]}
    assert pb.triggers(info) == [(3, "generate"), (4, "cancel")]


# ============================================================================
# Bridge helpers against the fake
# ============================================================================

def test_pressed_key_is_consumed_once(fake):
    server, ex = fake
    server.app.press("generate")
    with _client(server, ex) as pc:
        info = pc.execute("document.inspect")
        assert pb.consume_triggers(pc, info) == ["generate"]
        assert pb.consume_triggers(pc, pc.execute("document.inspect")) == []
    assert server.app.docs[0]["history"] == ["Open"], "a trigger must leave no history state"


def test_install_actions_skips_taken_keys_and_moves_free_ones(fake):
    server, ex = fake
    app = server.app
    app.shortcuts = {pb.SHORTCUT_PREFIX + "Old action": "F9"}
    with _client(server, ex) as pc:
        out = pb.install_actions(pc, {"cancel": "F7"})
        again = pb.install_actions(pc, {"cancel": "F7"})
    assert out["installed"] and again["installed"]
    assert [a["name"] for a in app.actions].count("FUK Generate") == 1, "reinstalling replaces, never duplicates"
    assert app.shortcuts[pb.SHORTCUT_PREFIX + "FUK Generate"] == "F9"
    assert pb.SHORTCUT_PREFIX + "Old action" not in app.shortcuts
    assert out["conflicts"] == {"cancel": ["window.toggle.layers"]}
    assert pb.SHORTCUT_PREFIX + "FUK Cancel" not in app.shortcuts
    steps = next(a for a in app.actions if a["name"] == "FUK Quick Preview")["steps"]
    assert steps == [["history.newSnapshot", {"name": "fuk:preview", "replaceExisting": True}]]


def _frame(v):
    return np.full((H, W, 3), v, np.uint8)


def test_preview_layer_rewinds_when_untouched(fake):
    server, ex = fake
    doc = server.app.docs[0]
    with _client(server, ex) as pc:
        layer = pb.PreviewLayer(ex, {"index": 0, "name": "shot.ora", "path": "in/shot.ora"})
        for v in (10, 20, 30):
            layer.update(pc, _frame(v))
        assert sum(l["name"] == pb.PREVIEW_LAYER for l in doc["layers"]) == 1
        assert layer.clear(pc) == "rewound"
        assert doc["history"] == ["Open"]
        pb.place_array(pc, ex, _frame(99), "FUK final", 0)
    assert doc["history"] == ["Open", "Duplicate Layer"] and doc["redo"] == []


def test_preview_layer_is_deleted_after_a_user_edit(fake):
    server, ex = fake
    doc = server.app.docs[0]
    with _client(server, ex) as pc:
        layer = pb.PreviewLayer(ex, {"index": 0, "name": "shot.ora", "path": "in/shot.ora"})
        layer.update(pc, _frame(10))
        pc.execute("layer.new.layer", name="user paint")
        assert layer.clear(pc) == "deleted"
    assert "user paint" in [l["name"] for l in doc["layers"]]
    assert pb.PREVIEW_LAYER not in [l["name"] for l in doc["layers"]]


def test_find_document_survives_index_shifts(fake):
    server, ex = fake
    app = server.app
    with _client(server, ex) as pc:
        ident = {"index": 0, "name": "shot.ora", "path": "in/shot.ora"}
        app.docs.insert(0, app._new_doc("other.png", [], path="in/other.png"))
        for i, d in enumerate(app.docs):
            d["index"] = i
        assert pb.find_document(pc, ident) == 1


# ============================================================================
# Shot files
# ============================================================================

@pytest.fixture
def project(tmp_path, monkeypatch):
    folder = tmp_path / "proj"
    folder.mkdir()
    filename = "demo_shot01_v1.json"
    (folder / filename).write_text(json.dumps(_shot()))
    monkeypatch.setattr(pe, "_project_folder", folder)
    monkeypatch.setattr(pe, "_cache_root", folder / "cache")
    monkeypatch.setattr(pe, "_project_state", json.loads((folder / filename).read_text()))
    monkeypatch.setattr(pe, "_current_filename", filename)
    monkeypatch.setattr(pe, "_external_edits", {})
    return folder, filename


def test_patch_shot_updates_file_memory_and_counts_external_edits(project):
    folder, filename = project
    pe.patch_shot_file(filename, lambda s: ps.apply_settings(s, {"prompt": "from photocraft"}))
    on_disk = json.loads((folder / filename).read_text())
    assert on_disk["tabs"]["image"]["modelSettings"]["qwen_image"]["prompt"] == "from photocraft"
    assert pe.get_project_state() == on_disk
    assert pe._external_edits == {filename: 1}
    with pytest.raises(ValueError):
        pe.patch_shot_file("../../etc/passwd", lambda s: None)


# ============================================================================
# Whole runs
# ============================================================================

class FakeGenerator:
    """Stands in for /api/generate/image: writes an entry, a preview, then the result."""

    def __init__(self, gens, seed_used=1234):
        self.gens = gens
        self.payloads = []
        self.seed_used = seed_used

    def __call__(self, payload):
        self.payloads.append(payload)
        gen_id = f"g{len(self.payloads)}"
        with pe.pinned_shot(payload["shot_file"]) as found:     # what _claim_job does
            assert found
            gen_dir = pe.get_generation_output_dir("img_gen")
        self.gens[gen_id] = {"type": "image", "status": "queued", "phase": "queued", "gen_dir": str(gen_dir)}
        threading.Thread(target=self._run, args=(gen_id, gen_dir, payload), daemon=True).start()
        return gen_id

    def _run(self, gen_id, gen_dir, payload):
        g = self.gens[gen_id]
        g["status"] = "running"
        w, h = payload["width"], payload["height"]
        if payload["live_preview"]:
            Image.fromarray(np.full((h, w, 3), 50, np.uint8)).save(gen_dir / "preview.png")
            g["outputs"] = {"preview": "api/project/cache/x/preview.png?step=1"}
            time.sleep(1.0)
        if g["status"] == "cancelled":
            g["phase"] = "cancelled"
            return
        Image.fromarray(np.full((h, w, 3), 200, np.uint8)).save(gen_dir / "generated.png")
        (gen_dir / "metadata.json").write_text(json.dumps({"prompt": payload["prompt"], "seed": self.seed_used,
                                                           "control_image": [str(gen_dir / "control")]}))
        g.update(status="complete", phase="complete", progress=1.0, seed_used=self.seed_used)



def test_a_browser_save_cannot_write_away_a_server_edit(project):
    """The web UI's save names the server edits it has merged; a stale one is
    refused (409) so it merges and saves again, and an unconditional save works
    as before."""
    import asyncio

    from fastapi import HTTPException

    folder, filename = project
    stale = json.loads((folder / filename).read_text())
    pe.patch_shot_file(filename, lambda s: ps.apply_settings(s, {"prompt": "from photocraft"}))
    with pytest.raises(HTTPException) as e:
        asyncio.run(pe.save_file(filename, stale, known_edits=0))
    assert e.value.status_code == 409 and e.value.detail["external_edits"] == 1
    assert "from photocraft" in (folder / filename).read_text()
    assert asyncio.run(pe.save_file(filename, stale, known_edits=1))["success"]
    assert asyncio.run(pe.save_file(filename, stale))["success"]

@pytest.fixture
def session(fake, project, monkeypatch):
    server, ex = fake
    gens = {}
    gen = FakeGenerator(gens)
    monkeypatch.setattr(pce, "_ctx", {"defaults": {"tools": {"photocraft": {
        "port": server.server_address[1], "root": str(ex.root)}}, "image": {"steps": 20}}})
    monkeypatch.setattr(ps, "_ctx", {"start_generation": gen, "active_generations": gens,
                                     "model_supports": lambda m: ["context_image", "inpaint", "negative_prompt"]})
    monkeypatch.setitem(ps._state, "run", None)
    monkeypatch.setitem(ps._state, "parked", None)
    monkeypatch.setitem(ps._state, "pick", None)
    monkeypatch.setitem(ps.PANEL_DEFAULTS, "mask_reach", 0)     # most tests check the plain mask
    return server, ex, gen, project


def _wait(predicate, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def _result_layer(server):
    return next(l for l in server.app.docs[0]["layers"] if l["name"].startswith("FUK "))


def _run_done():
    return ps._state["run"]["status"] in ("done", "failed", "cancelled")


def test_full_run_places_layer_records_seed_and_keeps_entry(session):
    server, _, gen, (folder, filename) = session
    doc = server.app.docs[0]
    ps.start_run("full")
    assert _wait(_run_done), ps._state["run"]
    run = ps._state["run"]
    assert run["status"] == "done", run["error"]
    assert run["kind"] == "control" and gen.payloads[0]["control_image_paths"]
    names = [l["name"] for l in doc["layers"]]
    assert names[1].startswith("FUK img_gen_") and names[1].endswith("s1234") and names[2] == "plate"
    assert pb.PREVIEW_LAYER not in names
    assert doc["history"] == ["Open", "Duplicate Layer"], "the preview frames must leave no history"
    slot = json.loads((folder / filename).read_text())["tabs"]["image"]["modelSettings"]["qwen_image"]
    assert slot["lastUsedSeed"] == 1234 and slot["seed"] == 5, "fixed mode keeps its seed"
    entry = Path(pe.get_cache_root()) / run["entry"]
    meta = json.loads((entry / "metadata.json").read_text())
    assert (entry / "source.png").exists() and meta["source_app"] == "photocraft"
    assert any(n["tone"] == "good" for n in server.app.notices)


def test_selection_makes_an_inpaint_run(session):
    server, _, gen, _ = session
    server.app.docs[0]["selection"] = (10, 10, 50, 40)
    ps.start_run("full")
    assert _wait(_run_done)
    assert ps._state["run"]["kind"] == "inpaint"
    # Only the selection is repainted (a duplicate starts without one: the
    # export has to load it across, or the mask covers the whole canvas).
    mask = np.asarray(Image.open(gen.payloads[0]["inpaint_mask_path"]).convert("L")) > 127
    ys, xs = np.nonzero(mask)
    assert 0 < mask.mean() < 0.5 and (xs.min(), ys.min()) == (10, 10)


def test_mask_reach_lets_the_edit_out_only_where_the_picture_changed():
    base = np.full((200, 300, 3), 90, np.uint8)
    base[:, 150:] = 220                                     # a wall the paint stops short of
    over = base.copy()
    over[:, :150] = (200, 120, 60)                          # new sky, right up to the wall
    over[:, 150:] += 4                                      # the VAE's drift
    mask = np.zeros((200, 300), np.uint8)
    mask[:, :130] = 255
    strict = pb.adaptive_alpha(mask, base, over, 4, 0)
    assert (strict == pb.inpaint_alpha(mask, (300, 200), 4)).all() and strict[100, 144] == 0
    alpha = pb.adaptive_alpha(mask, base, over, 4, 32)
    assert alpha[100, 100] == 255 and alpha[100, 144] > 220, "the gap is filled"
    assert alpha[100, 156:].max() == 0, "the wall keeps its own pixels"
    far = pb.adaptive_alpha(mask, base, np.full_like(base, 0), 4, 32)
    assert far[100, 175:].max() == 0, "never further than the reach"


def test_the_model_gets_the_grown_mask_and_the_entry_keeps_the_painted_one(session):
    server, _, gen, (_, filename) = session
    pe.patch_shot_file(filename, lambda s: ps.apply_settings(s, {"mask_reach": 32}))
    server.app.docs[0]["selection"] = (100, 60, 120, 80)
    ps.start_run("full")
    assert _wait(_run_done) and ps._state["run"]["status"] == "done", ps._state["run"]["error"]
    entry = Path(pe.get_cache_root()) / ps._state["run"]["entry"]
    left = [np.nonzero(np.asarray(Image.open(p).convert("L")) > 127)[1].min()
            for p in (gen.payloads[0]["inpaint_mask_path"], entry / "control" / "inpaint_mask.png")]
    assert left == [68, 100]
    assert json.loads((entry / "metadata.json").read_text())["photocraft"]["mask_reach"] == 32
    layer = _result_layer(server)                           # the fake repaints everything
    assert layer["mask"][100, 90] > 240 and layer["mask"][100, 60] == 0


def test_inpaint_result_lands_with_the_mask_and_the_entry_is_pasted_back(session):
    server, _, _, _ = session
    doc = server.app.docs[0]
    doc["selection"] = (100, 60, 120, 80)
    ps.start_run("full")
    assert _wait(_run_done)
    run = ps._state["run"]
    assert run["status"] == "done", run["error"]
    layer = _result_layer(server)
    assert layer["mask"][100, 160] == 255 and layer["mask"][5, 5] == 0
    assert 0 < layer["mask"][100, 100] < 255, "the edge is feathered"
    assert (layer["px"][5, 5] == (200, 200, 200, 255)).all(), "the whole picture is under the mask"
    assert doc["history"] == ["Open", "Duplicate Layer"] and doc["selection"] == (100, 60, 120, 80)
    entry = Path(pe.get_cache_root()) / run["entry"]
    pasted = Image.open(entry / "generated.png").convert("RGB")
    assert pasted.getpixel((160, 100)) == (200, 200, 200) and pasted.getpixel((5, 5)) == (90, 90, 90)
    assert json.loads((entry / "metadata.json").read_text())["inpaint_preserve"] is True


def _paint(server, id, name, box, colour=(255, 255, 255, 255), at=0):
    x, y, w, h = box
    server.app.docs[0]["layers"].insert(at, {"id": id, "name": name, "visible": True, "x": x, "y": y,
                                             "px": _rgba(w, h, colour)})


def test_a_named_edit_uses_its_own_mask_reference_and_prompt(session, monkeypatch):
    server, _, gen, (_, filename) = session
    monkeypatch.setitem(ps._ctx, "model_supports", lambda m: ["edit_image", "inpaint"])
    doc = server.app.docs[0]
    _paint(server, 20, "_mask", (0, 0, 30, 30))
    _paint(server, 21, "_mask door", (200, 100, 40, 40))
    _paint(server, 22, "_ref", (0, 0, 300, 300), (255, 0, 0, 255))
    # the door's reference is the active layer, at the very bottom of the stack
    _paint(server, 23, "_ref door", (0, 0, 280, 280), (0, 0, 255, 255), at=len(doc["layers"]))
    doc["active_layer"], doc["selection"] = 23, (5, 5, 10, 10)
    pe.patch_shot_file(filename, lambda s: ps.apply_settings(s, {"edit": "door"}))
    ps.start_run("full")
    assert _wait(_run_done)
    assert "prompt" in ps._state["run"]["error"], "an edit doesn't borrow the main prompt"

    pe.patch_shot_file(filename, lambda s: ps.apply_settings(s, {"prompt": "the door from _ref door"}))
    ps.start_run("full")
    assert _wait(_run_done)
    run, payload = ps._state["run"], gen.payloads[0]
    assert run["status"] == "done", run["error"]
    assert payload["prompt"] == "the door from image 2"
    ys, xs = np.nonzero(np.asarray(Image.open(payload["inpaint_mask_path"]).convert("L")) > 127)
    assert (xs.min(), ys.min(), xs.max(), ys.max()) == (200, 100, 239, 139)
    refs = payload["control_image_paths"][1:]
    assert len(refs) == 1 and Image.open(refs[0]).getpixel((0, 0)) == (0, 0, 255)
    names = [l["name"] for l in doc["layers"]]
    assert names[names.index("plate") - 1].endswith("s1234 door"), "on the picture, not under it"


def test_rerun_makes_a_take_from_the_same_inputs_above_the_old_layer(session, monkeypatch):
    server, _, gen, (folder, filename) = session
    monkeypatch.setitem(ps._ctx, "model_supports", lambda m: ["edit_image", "inpaint"])
    doc = server.app.docs[0]
    _paint(server, 21, "_mask", (200, 100, 40, 40))
    _paint(server, 22, "_ref", (0, 0, 300, 300), (255, 0, 0, 255))
    with pytest.raises(ps.RunError):
        ps.load_rerun()                     # no result layer selected
    ps.start_run("full")
    assert _wait(_run_done)
    first = ps._state["run"]["layer"]
    # what the real server writes and the fake generator doesn't
    entry = Path(pe.get_cache_root()) / ps._state["run"]["entry"]
    (entry / "control").mkdir(exist_ok=True)
    Image.open(Path(gen.payloads[0]["inpaint_mask_path"]).with_name("mask.png")).save(entry / "control" / "inpaint_mask.png")
    Image.open(gen.payloads[0]["control_image_paths"][1]).save(entry / "control" / "control_1.png")
    meta = json.loads((entry / "metadata.json").read_text())
    (entry / "metadata.json").write_text(json.dumps(
        {**meta, "model": "qwen_image", "prompt_source": "first take", "infer_steps": 9, "guidance_scale": 2.5,
         "loras": []}))

    # the document moves on: nothing of this may reach the new take
    server.app.docs[0]["layers"] = [l for l in doc["layers"] if not l["name"].startswith("_")]
    _paint(server, 30, "paint over", (0, 0, W, H), (1, 2, 3, 255))
    doc["active_layer"] = next(l["id"] for l in doc["layers"] if l["name"] == first)
    ps.load_rerun()
    view = ps.settings_view()
    assert (view["prompt"], view["seed"], view["steps"], view["loras"]) == ("first take", 1234, 9, 0)
    pe.patch_shot_file(filename, lambda s: ps.apply_settings(s, {"prompt": "second take", "seed": 77}))
    gen.seed_used = 77
    ps.start_run("full")
    assert _wait(_run_done)
    run, payload = ps._state["run"], gen.payloads[1]
    assert run["status"] == "done", run["error"]
    assert payload["prompt"] == "second take" and payload["seed"] == 77
    assert Image.open(payload["inpaint_image_path"]).getpixel((100, 5)) == (90, 90, 90)
    assert Image.open(payload["control_image_paths"][1]).getpixel((0, 0)) == (255, 0, 0)
    layers = {l["name"]: l for l in doc["layers"]}
    names = list(layers)
    assert names.index(run["layer"]) == names.index(first) - 1 and "mask" in layers[run["layer"]]
    assert not layers[first]["visible"] and layers[run["layer"]]["visible"]
    assert ps.settings_view()["rerun"]["layer"] == run["layer"], "the next take goes above this one"

    ps.stop_rerun()
    assert ps.settings_view()["prompt"] == "web prompt"
    slot = json.loads((folder / filename).read_text())["tabs"]["image"]["modelSettings"]["qwen_image"]
    assert slot["seed"] == 5 and slot["prompt"] == "web prompt"


def test_rerun_refuses_a_layer_from_another_shot(session):
    server, _, _, _ = session
    ps.start_run("full")
    assert _wait(_run_done)
    layer = _result_layer(server)
    layer["name"] = layer["name"].replace("s1234", "s999")
    with pytest.raises(ps.RunError, match="different picture"):
        ps.load_rerun()


def test_a_model_slot_that_drops_the_original_places_the_whole_picture(session):
    server, _, _, (_, filename) = session
    pe.patch_shot_file(filename, lambda s: ps.writable_slot(s, "qwen_image").update(inpaint_preserve=False))
    server.app.docs[0]["selection"] = (100, 60, 120, 80)
    ps.start_run("full")
    assert _wait(_run_done)
    assert ps._state["run"]["status"] == "done", ps._state["run"]["error"]
    assert "mask" not in _result_layer(server)


def _add_references(server):
    """A big layer hanging off the canvas, a small one, and an empty one."""
    layers = server.app.docs[0]["layers"]
    layers.insert(0, {"id": 7, "name": "_ref2", "visible": False, "x": 5, "y": 5,
                      "px": _rgba(40, 30, (0, 0, 255, 255))})
    layers.insert(0, {"id": 8, "name": "_ref container", "visible": True, "x": -50, "y": -50,
                      "px": _rgba(600, 600, (0, 255, 0, 255))})
    layers.insert(0, {"id": 9, "name": "_ref3", "visible": True, "x": 0, "y": 0,
                      "px": _rgba(10, 10, (0, 0, 0, 0))})


@pytest.mark.parametrize("selection", [None, (10, 10, 50, 40)])
def test_reference_layers_follow_the_document_as_image_2_and_on(session, monkeypatch, selection):
    server, _, gen, _ = session
    monkeypatch.setitem(ps._ctx, "model_supports", lambda m: ["edit_image", "inpaint"])
    _add_references(server)
    server.app.docs[0]["selection"] = selection
    ps.start_run("full")
    assert _wait(_run_done)
    run, payload = ps._state["run"], gen.payloads[0]
    assert run["status"] == "done", run["error"]
    assert run["kind"] == ("inpaint" if selection else "control")
    doc, big, small = [Image.open(p) for p in payload["control_image_paths"]]
    assert doc.size == (W, H) and doc.getpixel((100, 100)) == (90, 90, 90), "references stay out of the document"
    assert big.size == (600, 600) and big.getpixel((0, 0)) == (0, 255, 0)
    assert small.size == (40, 30)
    assert any("_ref2" in w and "40×30" in w for w in run["warnings"])
    assert any("_ref3" in w and "nothing painted" in w for w in run["warnings"])
    meta = json.loads((Path(pe.get_cache_root()) / run["entry"] / "metadata.json").read_text())
    assert [(r["image"], r["layer"]) for r in meta["photocraft"]["references"]] == [
        (2, "_ref container"), (3, "_ref2")]


def test_reference_layers_warn_on_a_model_that_cannot_use_them(session):
    server, _, gen, _ = session
    _add_references(server)
    ps.start_run("full")
    assert _wait(_run_done)
    assert len(gen.payloads[0]["control_image_paths"]) == 1
    assert any("reference images" in w for w in ps._state["run"]["warnings"])


def test_preview_run_parks_its_entry_and_save_brings_it_back(session):
    server, _, gen, (folder, filename) = session
    ps.start_run("preview")
    assert _wait(_run_done)
    run = ps._state["run"]
    assert run["status"] == "done" and run["entry"] is None
    cache = pe.get_project_cache_dir()
    assert not list(cache.glob("img_gen_*")), "a quick preview leaves nothing in History"
    assert gen.payloads[0]["width"] == 256, "previews pull at preview_scale, 256 px at least"
    slot = json.loads((folder / filename).read_text())["tabs"]["image"]["modelSettings"]["qwen_image"]
    assert "lastUsedSeed" not in slot
    out = ps.save_preview()
    entry = Path(pe.get_cache_root()) / out["entry"]
    assert (entry / "generated.png").exists()
    meta = json.loads((entry / "metadata.json").read_text())
    assert _result_layer(server)["name"] == f"FUK {entry.name} s1234", "the layer now points to its entry"
    assert meta["control_image"] and all(p.startswith(str(entry)) for p in meta["control_image"]), \
        "paths in the metadata follow the entry"
    with pytest.raises(ps.RunError):
        ps.save_preview()


OTHER = "demo_02_v1.json"


def _add_shot(folder, prompt="the other shot"):
    """A second shot in the project, with its own prompt."""
    state = _shot()
    state["project"] = {"name": "demo", "shot": "02", "version": "v1"}
    ps.apply_settings(state, {"prompt": prompt})
    (folder / OTHER).write_text(json.dumps(state))


def _open_in_fuk(folder, filename):
    import asyncio
    asyncio.run(pe.load_file(filename))


def test_a_picked_shot_gets_the_run_while_fuk_has_another_open(session):
    _, _, gen, (folder, filename) = session
    _add_shot(folder)
    before = (folder / filename).read_text()
    ps.pick_shot(OTHER)
    ps.start_run("full")
    assert _wait(_run_done)
    run = ps._state["run"]
    assert run["status"] == "done", run["error"]
    assert run["shot"] == gen.payloads[0]["shot_file"] == OTHER
    assert gen.payloads[0]["prompt"] == "the other shot"
    assert run["entry"].startswith("demo_02_v1/")
    slot = json.loads((folder / OTHER).read_text())["tabs"]["image"]["modelSettings"]["qwen_image"]
    assert slot["lastUsedSeed"] == 1234
    assert (folder / filename).read_text() == before, "the shot open in FUK is left alone"
    assert pe.get_current_filename() == filename


def test_the_panel_shows_and_edits_the_picked_shot(session):
    import asyncio

    _, _, _, (folder, filename) = session
    _add_shot(folder)

    async def go():
        assert (await ps.session_state())["shot"] == {
            "filename": filename, "picked": False, **pe.get_current_project_info()}
        state = await ps.shot_route(ps.ShotRequest(filename=OTHER))
        assert state["shot"]["filename"] == OTHER and state["shot"]["picked"] and state["shot"]["shot"] == "02"
        assert state["open_shot"] == filename and state["settings"]["prompt"] == "the other shot"
        out = await ps.update_settings(ps.SettingsPatch(values={"prompt": "edited"}))
        assert out["settings"]["prompt"] == "edited", "the answer is the shot as just written"
        assert pe._external_edits == {OTHER: 1}
        state = await ps.shot_route(ps.ShotRequest(filename=None))
        assert state["shot"]["filename"] == filename and not state["shot"]["picked"]

    asyncio.run(go())


def test_a_pick_must_be_a_shot_and_ends_with_its_file_or_project(session, monkeypatch, tmp_path):
    _, _, _, (folder, filename) = session
    _add_shot(folder)
    for bad in ("nope_01_v1.json", "demo_storyboard.json", "../../etc/passwd"):
        with pytest.raises(ps.RunError):
            ps.pick_shot(bad)
    ps.pick_shot(OTHER)
    assert ps._current_shot() == OTHER
    (folder / OTHER).rename(folder / "gone.txt")
    assert ps._current_shot() == filename
    (folder / "gone.txt").rename(folder / OTHER)
    other_project = tmp_path / "second"
    other_project.mkdir()
    (other_project / OTHER).write_text((folder / OTHER).read_text())
    monkeypatch.setattr(pe, "_project_folder", other_project)
    assert ps._current_shot() == filename, "a pick doesn't carry over to another project's shot of the same name"


def test_a_run_and_its_saved_preview_stay_in_the_shot_they_started_in(session):
    _, _, _, (folder, _) = session
    _add_shot(folder)
    home = pe.get_project_cache_dir().name
    ps.start_run("preview")
    _open_in_fuk(folder, OTHER)
    assert _wait(_run_done)
    assert ps._state["run"]["status"] == "done", ps._state["run"]["error"]
    assert ps.save_preview()["entry"].startswith(f"{home}/")
    assert not list(pe.get_project_cache_dir().glob("img_gen_*")), "nothing lands in the shot opened meanwhile"


def test_cancel_stops_the_run_and_removes_the_preview(session):
    server, _, _, _ = session
    doc = server.app.docs[0]
    ps.start_run("full")
    assert _wait(lambda: ps._state["run"].get("preview_url"))
    assert ps.cancel_run()
    assert _wait(_run_done)
    assert ps._state["run"]["status"] == "cancelled"
    assert pb.PREVIEW_LAYER not in [l["name"] for l in doc["layers"]]


def test_second_run_is_refused_while_one_is_going(session):
    ps.start_run("full")
    with pytest.raises(ps.RunError):
        ps.start_run("preview")
    assert _wait(_run_done)


def test_watcher_turns_a_key_press_into_a_run(session, monkeypatch):
    server, _, _, _ = session
    monkeypatch.setitem(ps._state, "watch", True)
    ps.start_watcher()
    try:
        server.app.press("preview")
        assert _wait(lambda: ps._state["run"] is not None and _run_done())
        assert ps._state["run"]["origin"] == "hotkey" and ps._state["run"]["mode"] == "preview"
        assert ps._state["doc"]["entities"] == 1
    finally:
        ps.stop_watcher()
        ps._watcher.join(timeout=5)


def test_bridge_routes_wait_out_the_watchers_short_hold():
    """The watcher takes the bridge lock several times a second; a pull that
    lands in that moment waits for it rather than failing as busy."""
    import asyncio

    pce._op_lock.acquire()
    threading.Timer(0.3, pce._op_lock.release).start()
    assert asyncio.run(pce._locked(lambda: "ran")) == "ran"
