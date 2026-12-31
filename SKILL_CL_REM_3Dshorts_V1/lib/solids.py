"""Solid animals: real bodies with bones, muscles and combed hair, lit by the sun of the scene and drawn for the camera's real place. Loaded only when a Short uses one.

kind in cast.py or cast.json
  cow, calf   cattle.py (what they do, keys of the plan), cow3d.py      body_c coat, white_c blaze, mark "star" or "patch" + patch_c, strap_c, bell_c; cow~3 = another cow of the herd
  horse3      horse3d.py: a draught horse in harness                    coat bay, grey or chestnut; plan keys path, rear, scare, head, wind
  camel3      camel3d.py: stands, chews, blinks and sways, nose to -x
The flat ox, horse, sheep and camel of animals.py and puppet.py are for far away and for toy-like scenes; close to the camera take a solid one.
Coat colours come out lighter in the sun than they look in the list: choose them darker than you want them.
"""
import math

import numpy as np

import puppet as PU

KINDS = ("cow", "calf", "camel3", "horse3")
BOX = dict(beast="cow3d", camel3d="camel3d", horse3d="horse3d")                       # the key of the drawing -> who paints it


def _mod(name):
    try:
        return __import__(name)
    except ImportError as e:
        if "numba" in str(e):
            raise SystemExit("solid animals need the Python package numba; run tools/setup.py once more, it installs it")
        raise


def stand(s, t, w, h, st, near=.24, front=.75, back=.95):
    """w: middle of the feet, h: heading on the ground in degrees (0 = +x, 90 = +z)"""
    k = float(s.d.get("size", 1.0))
    c = getattr(s, "cam_now", None)
    cam = np.array(c[0], float) if c else w + [0, 1.5, 12.0]
    v = (cam - w)[[0, 2]]
    v = v / (np.hypot(*v) + 1e-9)
    right = np.array([v[1], -v[0]])
    hd = np.array([math.cos(math.radians(h)), math.sin(math.radians(h))])
    yb = math.degrees(math.atan2(float(hd @ right), float(hd @ v)))
    sa, ca = math.sin(math.radians(yb)), math.cos(math.radians(yb))
    if abs(sa) > .42:                                             # from beside: the picture stands along the body
        nr = np.array([-hd[1], hd[0]])
        nr = nr if nr @ v > 0 else -nr
        st["fwd"] = round(near * k, 3)
        w = w + np.array([nr[0], 0, nr[1]]) * st["fwd"]
        v1 = (cam - w)[[0, 2]]
        v1 = v1 / (np.hypot(*v1) + 1e-9)
        yb += math.degrees(math.atan2(float(v @ np.array([v1[1], -v1[0]])), float(v @ v1)))
        p = math.degrees(math.atan2(nr[0], nr[1]) - math.atan2(v1[0], v1[1]))
        s.spec["turn"] = st["plane"] = round((p + 180) % 360 - 180, 2)
    else:
        st["fwd"] = round((front * ca if ca > 0 else -back * ca) * k, 3)
        w = w + np.array([v[0], 0, v[1]]) * st["fwd"]
        s.spec["turn"] = 0
    q = cam - w
    st["yaw_b"], st["eye"] = round(yb, 1), (round(float(q[1]), 2), round(float(math.hypot(q[0], q[2])), 2))
    for a, b in list(st.items()):
        if isinstance(b, (float, np.floating)):
            st[a] = round(float(b), 4)
    return w, st


def state(s, t):
    """where the animal is and how it stands at time t (called by compile.Actor)"""
    k = s.d["kind"]
    if k in ("cow", "calf"):
        return _mod("cattle").beast_state(s, t)
    if k == "horse3":
        w, st = _mod("horse3d").horse_state(s, t)
        st["face"] = PU.face("calm")
        return w, st
    s.plain = True
    try:
        p, st = s.state(t)
    finally:
        s.plain = False
    return stand(s, t, np.asarray(p, float), float(s.spec.get("heading", 180)), st, near=.30, front=.30, back=.30)


def design(d, who):
    """another cow of the herd (cow~3), in a cow's own colours"""
    v = who.partition("~")[2]
    if v and d["kind"] in ("cow", "calf"):
        r = np.random.default_rng(int(v) * 7 + 3)
        pal = (("#59391f", "#fff6e8"), ("#332a30", "#fff6e8"), ("#94602f", "#fff3dc"), ("#563722", "#fbeee0"), ("#c4a074", "#fffaf0"), ("#4a322c", "#fff6e8"))
        q = pal[int(v) % len(pal)]
        d.update(seed=int(v) * 11 + 5, body_c=q[0], white_c=q[1], strap_c=("#5f412a", "#4a4038", "#6f5a3a", "#7a4a2c")[int(r.integers(4))], bell_c=("#8f7444", "#7d7a74")[int(r.integers(2))])
    elif v and d["kind"] == "horse3":
        d.update(seed=int(v) * 11 + 5, coat=("bay", "grey", "chestnut")[int(v) % 3])
    d["own_v"] = _mod({"cow": "cattle", "calf": "cattle", "horse3": "horse3d", "camel3": "camel3d"}[d["kind"]]).MARK
    return d


REST = {"cow": dict(yaw_b=-62, yaw_h=-30, mood=(.60, .0, 1.0, 0, -.010), legs=[(0, 0, 0)] * 4), "horse3": dict(yaw_b=-62, legs=None), "camel3": dict(yaw_b=-62)}
REST["calf"] = REST["cow"]


def draw(d, st):
    """the shapes of the animal: one entry that carries it whole; `paint` turns it into a picture. Without a state from a shot it stands and looks at us (cast sheets)"""
    k = d["kind"]
    if "eye" not in st or "yaw_b" not in st:
        st = {**dict(t=1.0, eye=(1.5, 9.0), light=dict(c="#ffe9c4", dir=(-.55, .83), face=.5)), **{a: b for a, b in st.items() if a in ("t", "light")}, **REST[k]}
        if k == "horse3":
            legs, tip, bob, nod = _mod("horse3d").gait(0.0, 0.0)
            st.update(legs=legs, tip=tip, bob=bob, nod=nod)
    return _mod({"cow": "cow3d", "calf": "cow3d", "horse3": "horse3d", "camel3": "camel3d"}[k]).picture(d, st)


def paint(shape, win, ppm):
    return _mod(BOX[next(k for k in BOX if k in shape)]).paint(shape, win, ppm)
