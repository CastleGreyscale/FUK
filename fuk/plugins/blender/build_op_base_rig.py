"""Generate the canonical OpenPose base rig with Auto-Rig Pro.

    blender --window-geometry 0 0 900 700 \
        --python build_op_base_rig.py -- newRig/OP_base_rig.blend
    blender --background --factory-startup --python openpose_gn_prototype.py -- \
        --from newRig/OP_base_rig.blend --out newRig/OP_base.blend

Needs Auto-Rig Pro installed and enabled, and a WINDOW: ARP's operators read
the 3D viewport's overlay, so --background fails. The window opens, builds,
saves and quits on its own; a log is written beside OUT.

What it builds: a fresh ARP human with the face module, its reference bones set
to anthropometric proportions for a 1.75 m adult (Drillis & Contini, tabulated
in Winter, Biomechanics and Motor Control of Human Movement), then Match to Rig.

  * Body: shoulder line 0.810, hip joints 0.530, knee 0.285, ankle 0.039 of
    stature; upper arm 0.186, forearm 0.146, hand 0.108, foot 0.152; shoulder
    joints 0.21 and hip joints 0.11 of stature apart. Bone DIRECTIONS are ARP's
    (its A-pose, its leg splay); only lengths and widths change.
  * The neck base sits on the shoulder line, because OpenPose's neck keypoint
    is the midpoint of the shoulders (COCO-18 synthesises it so, DWPose too).
  * Face references are placed from the calibrated face template in
    openpose_gn_prototype.py, which is already life-size for this stature
    (eye-to-chin 116mm against 0.066 x 1.75m = 115.5mm). Built, the neutral face
    lands on the template within 3mm. ARP's own default face layout is used
    only for the interior bones (teeth, tongue, lip rolls, jaw pivot), moved and
    scaled onto the new face.

Why not ARP's stock human or the OPii kit: they share one body (OPii is ARP's
human with a shorter head), with upper arms ~25% short, shoulders ~40% narrow
and long shins. Measured against the same tables, Dec 2026.
"""
import sys, importlib, traceback
from pathlib import Path
import bpy
from mathutils import Vector

OUT = str(Path(sys.argv[-1]).resolve())
LOG = OUT + ".log"
GEN = str(Path(__file__).resolve().parent)

STATURE = 1.75
# fractions of stature
SHOULDER_Z, HIP_Z, KNEE_Z, ANKLE_Z = 0.818 - 0.008, 0.530, 0.285, 0.039
CHIN_Z, EYE_Z = 0.870, 0.936
UPPER_ARM, FOREARM, HAND_LEN, FOOT_LEN = 0.186, 0.146, 0.108, 0.152
SHOULDER_W, HIP_W, CLAVICLE_IN = 0.21, 0.11, 0.02
NOSE_TIP_FWD = 0.10        # m in front of the head pivot


def log(*a):
    with open(LOG, "a") as f:
        print(*a, file=f)


def run():
    try:
        build()
    except Exception:
        log(traceback.format_exc())
    bpy.ops.wm.quit_blender()


def build():
    AR = importlib.import_module("bl_ext.superhivemarket_com.auto_rig_pro.src.auto_rig")
    sys.path.insert(0, GEN)
    G = importlib.import_module("openpose_gn_prototype")
    tmpl = G.face_template_mm()

    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=win, area=area, region=region,
                                   space_data=area.spaces.active):
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o)
        bpy.ops.arp.append_arp(rig_preset="human")
        rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        eb = rig.data.edit_bones
        for b in eb:
            b.select = b.select_head = b.select_tail = False
        eb.active = eb["head_ref.x"]
        eb["head_ref.x"].select = True
        AR.set_facial(enable=True)
        bpy.ops.object.mode_set(mode="EDIT")
        eb = rig.data.edit_bones
        reshape(eb, tmpl)
        bpy.ops.object.mode_set(mode="OBJECT")
        r = bpy.ops.arp.match_to_rig()
        log("match_to_rig:", r)
        if rig.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        bpy.ops.wm.save_as_mainfile(filepath=OUT)
        log("saved", OUT)


def reshape(eb, tmpl):
    H = STATURE
    refs = [b for b in eb if "_ref" in b.name and not b.name.startswith("c_")]
    old = {b.name: (b.head.copy(), b.tail.copy()) for b in refs}
    new = {}

    def put(name, head, tail):
        new[name] = (Vector(head), Vector(tail))

    def oh(n): return old[n][0]
    def ot(n): return old[n][1]

    # --- torso: hip joint -> shoulder line mapped onto the target heights ---
    hip_old, sh_old = oh("thigh_ref.l").z, ot("shoulder_ref.l").z
    hip_new, sh_new = HIP_Z * H, SHOULDER_Z * H

    def zmap(z):
        return hip_new + (z - hip_old) * (sh_new - hip_new) / (sh_old - hip_old)

    root_h, root_t = oh("root_ref.x"), ot("root_ref.x")
    put("root_ref.x", (root_h.x, root_h.y, zmap(root_h.z)), (root_t.x, root_t.y, zmap(root_t.z)))
    s1 = zmap(root_t.z)
    neck_y = ot("spine_02_ref.x").y
    s2 = (s1 + sh_new) / 2
    put("spine_01_ref.x", (0, oh("spine_01_ref.x").y, s1), (0, ot("spine_01_ref.x").y, s2))
    # The neck base sits ON the shoulder line: OpenPose's neck keypoint is the
    # midpoint of the shoulders (COCO-18 synthesises it that way, DWPose too).
    put("spine_02_ref.x", (0, oh("spine_02_ref.x").y, s2), (0, neck_y, sh_new))
    head_base = CHIN_Z * H + 0.01 * H
    head_y = oh("head_ref.x").y
    put("neck_ref.x", (0, neck_y, sh_new), (0, head_y, head_base))
    put("head_ref.x", (0, head_y, head_base), (0, head_y, H))

    # --- arms ---
    for s, sign in (("l", 1), ("r", -1)):
        sh_y = ot(f"shoulder_ref.{s}").y
        joint = Vector((sign * SHOULDER_W * H / 2, sh_y, sh_new))
        put(f"shoulder_ref.{s}", (sign * CLAVICLE_IN * H, oh(f"shoulder_ref.{s}").y, sh_new), joint)
        d_up = (ot(f"arm_ref.{s}") - oh(f"arm_ref.{s}")).normalized()
        elbow = joint + d_up * UPPER_ARM * H
        put(f"arm_ref.{s}", joint, elbow)
        d_fo = (ot(f"forearm_ref.{s}") - oh(f"forearm_ref.{s}")).normalized()
        wrist = elbow + d_fo * FOREARM * H
        put(f"forearm_ref.{s}", elbow, wrist)
        # hand + fingers: move with the wrist, scaled to hand length
        w_old = oh(f"hand_ref.{s}")
        tip = ot(f"middle3_ref.{s}") if f"middle3_ref.{s}" in old else ot(f"hand_ref.{s}")
        k = HAND_LEN * H / (tip - w_old).length
        for n in old:
            if n.endswith("." + s) and (n.startswith(("hand_", "thumb", "index", "middle", "ring", "pinky"))):
                put(n, wrist + (oh(n) - w_old) * k, wrist + (ot(n) - w_old) * k)

    # --- legs ---
    for s, sign in (("l", 1), ("r", -1)):
        hip = Vector((sign * HIP_W * H / 2, oh(f"thigh_ref.{s}").y, hip_new))
        d_th = (ot(f"thigh_ref.{s}") - oh(f"thigh_ref.{s}")).normalized()
        knee = hip + d_th * ((KNEE_Z * H - hip.z) / d_th.z)
        put(f"thigh_ref.{s}", hip, knee)
        d_sh = (ot(f"leg_ref.{s}") - oh(f"leg_ref.{s}")).normalized()
        ankle = knee + d_sh * ((ANKLE_Z * H - knee.z) / d_sh.z)
        put(f"leg_ref.{s}", knee, ankle)
        # foot: follow the ankle, scale heel-to-toe in plan, keep heights
        a_old = oh(f"foot_ref.{s}")
        heel, toe = oh(f"foot_heel_ref.{s}"), ot(f"toes_ref.{s}")
        k = FOOT_LEN * H / abs(heel.y - toe.y)

        def fmap(p):
            d = p - a_old
            return Vector((ankle.x + d.x * k, ankle.y + d.y * k, p.z if p.z < 0.2 else ankle.z + d.z))
        for n in (f"foot_ref.{s}", f"toes_ref.{s}", f"foot_bank_01_ref.{s}",
                  f"foot_bank_02_ref.{s}", f"foot_heel_ref.{s}"):
            if n in old:
                put(n, fmap(oh(n)), fmap(ot(n)))
        hd, tl = new[f"foot_ref.{s}"]
        new[f"foot_ref.{s}"] = (ankle.copy(), tl)

    # --- face: template (mm, origin nose tip, +x figure's left, forward -Y) ---
    face_names = [n for n in old if n not in new]
    tip = Vector((0.0, head_y - NOSE_TIP_FWD, EYE_Z * H - tmpl[69][1] / 1000))

    def T(i, d=(0, 0, 0)):
        tl, tu, tf = tmpl[i]
        return tip + Vector(((tl + d[0]) / 1000, -(tf + d[2]) / 1000, (tu + d[1]) / 1000))

    # Everything first by a similarity transform from ARP's default face
    # (nose tip -> nose tip, scaled by eye-to-chin), then the bones that mark
    # template landmarks are put on them exactly.
    o_tip, o_eye, o_chin = oh("nose_02_ref.x"), oh("eye_offset_ref.l"), oh("chin_01_ref.x")
    k = (tmpl[69][1] - tmpl[8][1]) / 1000 / (o_eye.z - o_chin.z)
    for n in face_names:
        put(n, tip + (oh(n) - o_tip) * k, tip + (ot(n) - o_tip) * k)

    FWD = Vector((0, -1, 0))
    UP = Vector((0, 0, 1))

    def fwd_bone(n, p, length=0.014):
        put(n, p, p + FWD * length)

    def up_bone(n, p, length=0.006):
        put(n, p, p + UP * length)

    def mirror(i):
        return {v: k for k, v in G._FACE_MIRROR.items()}.get(i, i)

    def lid_poly(idxs, f):
        """Point at fraction f of the lateral span along template points idxs."""
        pts = [T(i) for i in idxs]
        xs = [abs(p.x) for p in pts]
        target = xs[0] + (xs[-1] - xs[0]) * f
        for a, b, xa, xb in zip(pts, pts[1:], xs, xs[1:]):
            if xa <= target <= xb:
                return a.lerp(b, (target - xa) / (xb - xa))
        return pts[-1]

    for s, sign in (("l", 1), ("r", -1)):
        def L(i):          # template index for this side
            return i if s == "l" else mirror(i)

        def side(p):       # template is built for the left; mirror its points
            return Vector((sign * abs(p.x), p.y, p.z)) if s == "r" else p

        eye_c = side(T(69, (0, 0, -12)))
        put(f"eye_offset_ref.{s}", eye_c, eye_c + FWD * 0.034)
        inner, outer = side(T(42)), side(T(45))
        for n, p in ((f"eyelid_corner_01_ref.{s}", inner), (f"eyelid_corner_02_ref.{s}", outer)):
            put(n, eye_c, p)
        for lid, idxs in (("top", (42, 43, 44, 45)), ("bot", (42, 47, 46, 45))):
            for j, f in ((1, 0.25), (2, 0.5), (3, 0.75)):
                n = f"eyelid_{lid}_0{j}_ref.{s}"
                if n in old:
                    put(n, eye_c, side(lid_poly(idxs, f)))
            if f"eyelid_{lid}_ref.{s}" in old:
                put(f"eyelid_{lid}_ref.{s}", eye_c, side(lid_poly(idxs, 0.5)))
        brow = (22, 23, 24, 25, 26)
        for n, f in ((f"eyebrow_01_end_ref.{s}", 0.0), (f"eyebrow_01_ref.{s}", 1 / 3),
                     (f"eyebrow_02_ref.{s}", 2 / 3), (f"eyebrow_03_ref.{s}", 1.0)):
            up_bone(n, side(lid_poly(brow, f)), 0.009)
        bc = side(lid_poly(brow, 0.5))
        put(f"eyebrow_full_ref.{s}", bc + UP * 0.031, bc + UP * 0.062)
        up_bone(f"lips_top_ref.{s}", side(T(52)))
        up_bone(f"lips_top_01_ref.{s}", side(T(53)))
        up_bone(f"lips_smile_ref.{s}", side(T(54)))
        up_bone(f"lips_corner_mini_ref.{s}", side(T(54)), 0.003)
        up_bone(f"lips_bot_ref.{s}", side(T(56)))
        up_bone(f"lips_bot_01_ref.{s}", side(T(55)))
        # cheek_inflate's width is what scales the jaw contour (FACE_CHEEK_CONTOUR)
        fwd_bone(f"cheek_inflate_ref.{s}", side(T(13, (0, 0, 8))), 0.038)
        up_bone(f"cheek_smile_ref.{s}", side(T(14, (-14, 5, 24))), 0.019)

    up_bone("lips_top_ref.x", T(51))
    up_bone("lips_bot_ref.x", T(57))
    fwd_bone("nose_02_ref.x", T(30))
    fwd_bone("nose_01_ref.x", T(33))
    fwd_bone("nose_03_ref.x", T(28))
    fwd_bone("chin_01_ref.x", T(8))

    # Parent first. Connected chains stay connected: a child's head and its
    # parent's tail were computed as the same point, so writing either agrees.
    def depth(n):
        d, p = 0, eb[n].parent
        while p is not None:
            d, p = d + 1, p.parent
        return d
    for n in sorted(new, key=depth):
        h, t = new[n]
        b = eb[n]
        b.head, b.tail = h, t
    bad = [n for n in new if (eb[n].head - new[n][0]).length > 1e-5
           or (eb[n].tail - new[n][1]).length > 1e-5]
    log("reference bones off target after writing:", bad)
    log("reshaped", len(new), "of", len(old), "reference bones")


bpy.app.timers.register(run, first_interval=3.0)
