"""Two places for the giant snow car of snowcar.py, and the things they are made of: a factory yard and a country road at a creek.
Everything is original and made by code. Own materials start with "yd_". The light list of all of this is index_works.py.

PLACE factoryyard (look: yardday)
  The concrete apron of a big factory on a warm afternoon. The car stands at the zero, nose to +x. Behind it (z = -7.5) runs a brick hall from
  x = -44 to +24 with an open, lit door at x = -14.25 and a wing that comes forward at x = 24; behind the tail a timber ramp leads up to the roof,
  the biplane waits at its foot.
  Round the car: a tall ladder and a staging at the nose, paint tins, a forge, a bench, a drawing board, packing cases, drums, a welding set,
  a chain hoist, a loose wheel and two spares; far round: fence, street houses, wagons, a yard crane, a power house, a chimney, a water tower, a city in haze.
  The ground is flat at y = 0. The camera stays inside x -44..44, y 0.25..46, z -6.6..40 (it cannot go behind the hall's wall).
  Kept clear for walking: z = 4 to 6.5 from x = -8 to 9, and the lane of the rolling tyre from (9, 6) to (3, 3).
  Settings (the plan's "setup", or peek.py --opt):
    "sign"       the hung board over the car, default "WORKS YARD"; "" = no board
    "shop_sign"  the board over the open door, default "ERECTING SHOP"; "slogan": big letters on the wall, default "SAFETY FIRST"; "" = none
    "tank"       letters on the water tower, default "CAR WORKS"
    "crates"     what is stencilled on the three lettered packing cases, default ["THIS SIDE UP", "FRAGILE", "ENGINE"]
    "car"        settings for snowcar.snowcar(), such as {"body": "#2f6fb4", "lettering": ["RIVER", "SURVEY"], "stowed": ["steps"]}
    "plane"      settings for snowcar.biplane(), such as {"trim": "#1f5fa8", "mark": "K-417"}
    "without"    a list of what to leave out: "car" (also its ladder, staging, ramp and plane: a free apron for something else), "plane", "skids",
                 "tyres", "clutter" (benches, cases, drums, tools), "leaves" (puddles, stains, leaves)
  Moving parts:
    sc and its own parts    see snowcar.py
    plane, plane_prop       the biplane, at PLANE["ground"] = [-19.4, 0, 0]. Tested places: PLANE["foot"], PLANE["top"] (both ends of the ramp, rot [0, 0, 21.3])
                            and PLANE["pad"] = [-2.4, 3.68, 0] (on the roof, rot [0, 0, 0]); skid_pos(s) is the place s metres up the ramp
    towline                 the winch rope from the roof down the ramp: put it away (pos [0, -80, 0]) once the plane is up
    tyre                    the loose wheel, hub at TYRE_START = [9.0, 1.5, 5.0], rot [0, -26.6, 0]. It rolls along its own -x: 38.2 degrees of rot z
                            for each metre; TYRE_END = [6.3, 1.5, 3.65] with rot [0, -26.6, 115] is 3.0 m on
    sign                    the hung board, hanging from [2.75, 9.55, -5.75]: rot [a, 0, 0] swings it on its chains (tested with 14)
  Standing points: door (at the foot of the car's steps), rungs, crank_man (on the roof at the winch), front, yard, roll0, roll1 (behind the loose tyre),
    bench, tail, skid_foot, plans (at the drawing board), ladder (foot of the tall ladder), ladder_top, staging (on the planks at the nose, 2.15 m up), smoke
    (the chimney's mouth, 42 m up). A hand on the tall ladder: the rung at [4.51, 2.155, 2.70].
  Materials to recolour: yd_brick (the hall), yd_door (doors and the fence), yd_steelgreen (window bars, door frames), yd_apron (the concrete),
    yd_drum_r, yd_drum_g, yd_drum_k, yd_drum_b, yd_paint_red, yd_paint_cream, yd_wheel (the loose wheels' discs), wood, wood_dark.
  Good camera positions (camera x, y, z, look-at x, y, z, lens angle; tested in pictures):
YARD_CAMERAS

PLACE creekroad (look: autumnday)
  A two-lane concrete road along x crosses a creek at the zero on a short bridge. The creek comes from -z, runs under the bridge and bends east
  into a pool beside the road (x = -4 to 9, z = 4 to 10). Autumn trees, a rail fence, telegraph poles, a farm to the north-west, a cut corn field
  with pumpkins to the north-east, hills in haze. By default the car lies in the pool, nose down, its tail up on the west bank (IN_CREEK), the railing
  broken, a tow lorry on the road with its cable on the car's tail, a hand rope, three parked cars.
  The road and the bridge deck are at y = 0, the kerbs 0.18, the railing's top rail 1.1; the water is at -1.74, the creek bed at -2.2.
  Ground height: works.creek_ground(x, z); people given "at": [x, z] stand on it. The camera stays inside x -70..70, y -1.45..46, z -34..40.
  Settings:
    "crashed"    true by default. false = the time before: the car stands on the road at ON_ROAD = [-13, 0.02, 0], the railing is whole, and what the
                 accident brought (wreck, lorry, rope, handrope, jacks) waits 80 m down, ready to be keyed up
    "season"     "autumn" (default) or "summer": green crowns, no fallen leaves
    "year"       cast into two end posts of the bridge, default none
    "warning"    the words on the two yellow signs before the bridge, default ["NARROW", "BRIDGE"]; [] = no signs
    "route"      the white route shield, default ["ROUTE", "30"]; [] = none
    "car"        settings for snowcar.snowcar()
    "without"    a list of what to leave out: "car" (then nothing is broken), "traffic" (lorry, parked cars, ropes), "farm", "corn"
  Moving parts:
    sc and its own parts    the car. ON_ROAD and IN_CREEK = pos [-3.3, -1.04, 6.0], rot [0, -4, -25] are its two tested places
    railing                 the length of railing that breaks away (x = -4.5 to -1.5 on the +z side): whole at pos [0, 0, 0], away at [0, -80, 0]
    wreck                   what the crash leaves: stumps, bent iron, lumps of concrete, tyre marks, ruts, rings on the water: shown at [0, 0, 0]
    lorry                   the tow lorry at [-17.5, 0.02, 1.9], yaw 180 (its nose to -x); rope = its cable to the car's tail; handrope = a rope from the
                            car's rear wheel to the bank; jacks = baulks, jacks and a bucket on the bank. Away: pos [0, -80, 0]
    car0, car1, car2        three parked cars
  The crash, as it was tested (t in seconds; the car's wheels roll 38.2 degrees a metre while it is on the road):
    car      t = 0 at [-12, 0.02, 0]; t = 0.55 at [-6.5, 0.02, 0.4], rot [0, -10, 0] (ease "linear"); t = 1.10 at IN_CREEK (ease "in")
    railing  whole (pos [0, 0, 0]) until t = 0.72, then thrown off: [0.35, 0.10, 1.9] rot [40, 6, -5], then [0.7, -3.2, 3.4] rot [95, 14, -12], then away
    wreck    away until t = 1.11 (the nose meets the water), then pos [0, 0, 0]; lorry, rope, handrope and jacks only in later shots
  Standing points: bank0 to bank5 (onlookers on the south bank, z = 11 to 12.4), bridge0 to bridge2 (on the deck at the +z railing), rope0, rope1
    (two people hauling on the hand rope, hands 0.98 m up), shoulder0 to shoulder2 (road sides), road, lorry_man (beside the lorry's crane).
  Where the drivers are: the snow car's as in snowcar.py (in IN_CREEK the cabin is tilted: use the seat moved by hand, see there). The lorry's cab
    is closed and its panes are painted: nobody shows inside. Stand its driver at lorry_man, or at the cab door at [-19.0, 0, 3.5].
  Materials to recolour: yd_water, yd_grass, yd_highway (the road), yd_conc (bridge and railing), yd_corn, yd_pumpkin, yd_crown_o/_y/_r/_g with
    _d and _l for their dark and light tones (the tree crowns), yd_leaf_a to yd_leaf_d (fallen leaves).
  Good camera positions (tested in pictures):
CREEK_CAMERAS

BUILDING BLOCKS (the first argument is the scene; `at` is the point on the ground under the thing, yaw turns it in degrees; nothing is returned unless said)
  the machines   car(S, name="sc", pos, rot, **settings) -> key points: the snow car in any pose, rot = [roll, yaw, pitch]
                 plane(S, name="plane", pos, rot, parent=None, **settings) -> key points
                 wheel(S, at, yaw=0, name=None): a loose wheel, 3.0 across; with a name a part that rolls
                 skids(S, at=(0, 0, 0), yaw=0, towline=True): the loading ramp, 9.25 m along, 3.6 up; skid_pos(s) -> (pos, rot) of the plane s metres up it
  a factory      shop(S, at=(0, 0, -7.5), yaw=0, sign, slogan, looks): the brick hall, 68 x 30 m, 13.4 high, with a wing 26 m forward at one end
                 hall(S, at, yaw=0, looks): the lit inside behind an open door, 18 m wide, 9.6 high, 21.5 deep
                 water_tower(S, at, h=17.0, r=2.9, text="", face=225.0)   chimney(S, at, h=42.0, spot="smoke")
                 hung_sign(S, text, at, yaw=0, name="sign", w=7.4, h=1.9, wall=1.45, board, ink): a board on chains, part `name`
                 skyline(S, seed=5)   far_block(S, x, z, w, d, h, mat, r=None, yaw=0, roof=True)
                 board_fence(S, at, length=20.0, yaw=0, h=2.5)   timber_stack(S, at, yaw=0, n=6, rows=4, length=6.0, seed=1)   lamp_pole(S, at, h=6.4, yaw=0)
  yard things    gantry(S, at, yaw=0, w=4.6, h=4.5)   workbench(S, at, yaw=0, w=2.4)   forge(S, at, yaw=0)   weld_cart(S, at, yaw=0)   easel(S, at, yaw=0)
                 crate(S, at, w=1.0, h=.8, d=.8, yaw=0, mat="wood", batten="wood_dark", text=None)   drum(S, at, mat="yd_drum_r", yaw=0, lying=False, h=.88, r=.29)
                 tin(S, at, s=1.0, paint=None, yaw=0, lid=True)   bucket(S, at, mat="yd_tin", s=1.0, fill=None)   hand_truck(S, at, yaw=0, lean=-18)
                 sawhorse(S, at, yaw=0, h=1.0, w=1.2, mat="wood_dark")   ladder(S, at, yaw=0, length=4.2, lean=0, w=.46, rungs=13, mat="wood")
                 trestle(h, w, spread) and ladder_mesh(L_, w, n) give the bare meshes
  road, creek    bridge(S, at=(0, 0, 0), yaw=0, broken=False, year="", name="railing", pool_wall=False): 9.6 x 7.9 m; part `name` is the length that breaks
                 railing(S, at, length=6.0, yaw=0, ends=True)   road_sign(S, at, lines, yaw=-90, kind="diamond" or "shield", h=2.2)
  country        autumn_tree(S, at, h=9.0, seed=1, kind="o" "y" "r" "g", n=90, far=False)   corn_shocks(S, pts, seed=1, h=2.2)   pumpkins(S, pts, seed=1)
                 cattails(S, pts, seed=1)   silo(S, at, h=11.0, r=2.2)   wind_pump(S, at, yaw=0, h=9.0)   haystack(S, at, r=3.0)   mailbox(S, at, yaw=0)
                 milk_stand(S, at, yaw=0)   press_camera(S, at, yaw=0)
  The tow lorry and the parked cars are rides.lorry(S, at, yaw, "#3a5f7a", "tow", "#e9dfc8", node="lorry") and rides.car(S, at, yaw, "classic", ...).
  mats(S) and creek_mats(S) make every surface of the two places at once; a single block makes only what it needs.
"""
import math

import cv2
import numpy as np

import looks                                                      # noqa: E402,F401
import land as L                                                  # noqa: E402
import outdoors as O                                              # noqa: E402
import props as P                                                 # noqa: E402
import rides as V                                                 # noqa: E402
import tex as T                                                   # noqa: E402
from kit import Mesh, box, cyl, extrude, lathe, many, sag, sheet, sphere, trs, tube   # noqa: E402
import snowkit as K                                               # noqa: E402
import snowcar as C                                               # noqa: E402

SEED = 0x793                                                      # the yard's scatter (leaves, stains, far houses): another number lays them differently

# ---------------------------------------------------------------- tested key values (pos and rot for moving parts)
ON_ROAD = dict(pos=[-13.0, 0.02, 0.0], rot=[0.0, 0.0, 0.0])       # part "sc" in creekroad: on the road before the bridge, heading +x
IN_CREEK = dict(pos=[-3.3, -1.04, 6.0], rot=[0.0, -4.0, -25.0])    # part "sc" in creekroad: off the +z side of the bridge, nose down in the pool, rear wheels on the west bank
TYRE_START = dict(pos=[9.0, 1.5, 5.0], rot=[0.0, -26.6, 0.0])     # part "tyre" in factoryyard; it rolls along its own -x: 38.2 degrees of rot z per metre
TYRE_END = dict(pos=[6.3, 1.5, 3.65], rot=[0.0, -26.6, 115.0])
SKID_FOOT, SKID_TOP = (-16.2, 0.0), (-6.95, 3.6)                  # x and y of the skids' running surface at both ends
SKID_ANG = math.degrees(math.atan2(SKID_TOP[1] - SKID_FOOT[1], SKID_TOP[0] - SKID_FOOT[0]))     # 21.3 degrees
LADDER_Z = 3.16                                                   # the foot of the ladder at the car's side
PLANE = dict(ground=dict(pos=[-19.4, 0.0, 0.0], rot=[0, 0, 0]), foot=dict(pos=[SKID_FOOT[0] + .2, .08, 0.0], rot=[0, 0, SKID_ANG]),        # part "plane" in factoryyard: on the ground behind
             top=dict(pos=[SKID_TOP[0] - .3, SKID_TOP[1] - .12, 0.0], rot=[0, 0, SKID_ANG]), pad=dict(pos=[C.PADX, C.PAD_TOP, 0.0], rot=[0, 0, 0]))   # the skids, at their foot, at their top, on the roof pad
SIGN = dict(pos=[2.75, 9.55, -5.75], rot=[0.0, 0.0, 0.0])          # part "sign" in factoryyard: it hangs from this point (the iron rail), so rot x swings it


def skid_pos(s):
    """where the biplane's part stands when it has gone s metres up the skids (0 = at their foot, 9.4 = at their top): (pos, rot) for a key.
    Its wheels then stand on the planks: 3 cm above the running surface, the body sloping with the skids"""
    a = math.radians(SKID_ANG)
    x = SKID_FOOT[0] + .2 + s * math.cos(a)
    return [round(x, 3), round((x - SKID_FOOT[0]) * math.tan(a) + .03, 3), 0.0], [0, 0, round(SKID_ANG, 1)]


# ---------------------------------------------------------------- small helpers
def _j(ms):
    m = ms[0]
    for q in ms[1:]:
        m = m + q
    return m


def _both(m):
    return m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _quad(a, b, c, d, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    """flat picture on four corners: lower left, lower right, upper right, upper left"""
    return Mesh([a, b, c, d], [[0, 1, 2], [0, 2, 3]], uv=uv)


def _lay(w, d, y=.008):
    """a picture lying on the ground, facing up, w along x and d along z, with the whole texture on it"""
    return Mesh([[-w / 2, y, d / 2], [w / 2, y, d / 2], [w / 2, y, -d / 2], [-w / 2, y, -d / 2]], [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]])


class Grp:
    """a group of shapes built in its own metres, then stood somewhere and turned; or hung on a moving part"""

    def __init__(s, S, at=(0, 0, 0), yaw=0.0, node=None, parent=None, rot=None):
        s.S, s.at, s.yaw, s.node = S, tuple(float(v) for v in at), yaw, node
        if node and node not in S.nodes:
            S.node(node, at, rot or (0, yaw, 0), parent=parent)

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, **k):
        if tuple(at) != (0, 0, 0) or tuple(rot) != (0, 0, 0) or not np.isscalar(scale) or scale != 1.0:
            m = m.move(at, rot, scale)
        if s.node:
            s.S.add(m, mat, node=s.node, **k)
        else:
            s.S.add(m.move(rot=(0, s.yaw, 0)), mat, s.at, **k)

    def line(s, paths, w=.008, mat="ink"):
        if s.node:
            s.S.line(paths, w, node=s.node, mat=mat)
        else:
            s.S.line(paths, w, s.at, (0, s.yaw, 0), mat=mat)

    def world(s, p):
        a = math.radians(s.yaw)
        return (s.at[0] + p[0] * math.cos(a) + p[2] * math.sin(a), s.at[1] + p[1], s.at[2] - p[0] * math.sin(a) + p[2] * math.cos(a))


def _grp(S):
    """the first argument of a building block is the scene, or a group of this module (then `at` and `yaw` are measured in the group)"""
    return S if isinstance(S, Grp) else Grp(S)


class _Put:
    """`with _Put(S, at, yaw, zero):` what is added inside is built round the point `zero` and afterwards stands at `at`, turned by yaw degrees:
    meshes and scattered copies outside moving parts, new moving parts, lamps and standing points"""

    def __init__(s, S, at=(0, 0, 0), yaw=0, zero=(0, 0, 0)):
        s.S, s.yaw = S, float(yaw)
        s.M = trs(at, (0, yaw, 0)) @ trs(tuple(-float(v) for v in zero))
        s.still = not yaw and np.allclose(s.M, np.eye(4))

    def __enter__(s):
        S = s.S
        s.n = {k: len(v) for k, v in S.parts.items()}
        s.nodes, s.spots = set(S.nodes), set(S.spots)
        s.lamps, s.inst = len(getattr(S, "lamps", [])), len(getattr(S, "inst", []))
        return s

    def at(s, p):
        return [float(v) for v in (s.M @ [p[0], p[1], p[2], 1.0])[:3]]

    def __exit__(s, *err):
        S = s.S
        if s.still or err[0]:
            return
        r, t = s.M[:3, :3], s.M[:3, 3]
        for k, v in S.parts.items():
            if k[0] is None:
                for i in range(s.n.get(k, 0), len(v)):
                    m = v[i]
                    v[i] = Mesh(m.v @ r.T + t, m.i, m.n @ r.T, m.uv, [np.asarray(q) @ r.T + t for q in m.e])
        for n in set(S.nodes) - s.nodes:
            if S.nodes[n]["parent"] is None:
                S.nodes[n]["at"] = s.at(S.nodes[n]["at"])
                S.nodes[n]["rot"] = [S.nodes[n]["rot"][0], S.nodes[n]["rot"][1] + s.yaw, S.nodes[n]["rot"][2]]
        for n in set(S.spots) - s.spots:
            S.spots[n]["at"], S.spots[n]["yaw"] = s.at(S.spots[n]["at"]), S.spots[n]["yaw"] + s.yaw
        for q in getattr(S, "lamps", [])[s.lamps:]:
            q["at"] = s.at(q["at"])
        for q in getattr(S, "inst", [])[s.inst:]:
            if q["node"] is None:
                q["m"] = (q["m"].astype(float) @ s.M.T).astype("<f4")


def _opt(S, key, default):
    """a choice for this place from the plan's "setup", or its default"""
    return (getattr(S, "opt", None) or {}).get(key, default)


def _slug(text, n=24):
    return "".join(c for c in str(text).lower() if c.isalnum())[:n] or "x"


def _ss(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _scatter(S, pts, mats3, seed=1, size=.075, y=.012):
    """fallen leaves: small pointed quads lying nearly flat; pts = n x 3"""
    r = np.random.default_rng(seed)
    pts = np.asarray(pts, float).reshape(-1, 3)
    for k, m in enumerate(mats3):
        p = pts[k::len(mats3)]
        if not len(p):
            continue
        n = len(p)
        a = r.uniform(0, 6.283, n)
        Lh, Wh = size * r.uniform(.7, 1.4, n), size * .55 * r.uniform(.7, 1.2, n)
        d = np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1)
        e = np.stack([-np.sin(a), np.zeros(n), np.cos(a)], 1)
        c = p + [0, y, 0]
        up = np.stack([np.zeros(n), r.uniform(0, .5, n) * size, np.zeros(n)], 1)          # one tip curls up
        v = np.stack([c - d * Lh[:, None], c + e * Wh[:, None], c + d * Lh[:, None] + up, c - e * Wh[:, None]], 1).reshape(-1, 3)
        i = np.arange(n)[:, None] * 4
        tri = np.vstack([i + [0, 2, 1], i + [0, 3, 2]])
        S.add(Mesh(v, tri, np.tile([0., 1., 0.], (len(v), 1))), m, shadow=False)


def _grid(x0, x1, z0, z1, cell, fn):
    x, z = np.meshgrid(np.arange(x0, x1 + cell * .5, cell), np.arange(z0, z1 + cell * .5, cell))
    m = sheet(np.stack([x, fn(x, z), z], 2), flip=True)
    m.uv = m.v[:, [0, 2]].copy()
    return m


def _split(S, m, parts, **k):
    """one piece of ground, several surfaces: each triangle goes to the first rule that holds for its middle"""
    c = m.v[m.i].mean(1)
    left = np.ones(len(c), bool)
    for mat, rule in parts:
        sel = left & (rule(c[:, 0], c[:, 1], c[:, 2]) if rule else True)
        if sel.any():
            S.add(Mesh(m.v, m.i[sel], m.n, m.uv), mat, **k)
        left &= ~sel


# ---------------------------------------------------------------- painted surfaces
def tex_apron(n=2048, seed=31):
    """the works yard: big concrete slabs with tar joints, cracks, oil, rust and damp"""
    x = T.slabs("#a9a398", "#463f38", n, 2, seed, False, .06, 5, 26).astype(np.float32)
    oil = np.clip(T.noise(n, 5, seed + 1, 4) * 2.3 - 1.30, 0, 1)
    damp = np.clip(T.noise(n, 3, seed + 2, 3) * 1.8 - .9, 0, 1)
    x *= (1 - .34 * oil - .10 * damp)[..., None]
    rust = np.clip(T.noise(n, 11, seed + 3, 3) * 3.4 - 2.55, 0, 1)[..., None]
    x = x * (1 - .5 * rust) + T.rgb("#8a5b34") * .5 * rust
    x = x * (1 + .10 * T.strokes(n, 900, 160, 6, .1, .25, seed + 4))[..., None]              # the marks of the screed board
    r = np.random.default_rng(seed)
    x = T.done(x)
    for _ in range(1300):                                         # stones of the mix and small pits
        c, w = (int(r.integers(0, n)), int(r.integers(0, n))), int(r.integers(1, 4))
        cv2.circle(x, c, w, (86, 82, 76) if r.random() < .6 else (198, 192, 180), -1, cv2.LINE_AA)
    return x


def tex_cinder(n=1024, seed=33):
    return T.blotch("#5d5750", "#3a3532", "#857c70", n, 7, seed, 520, "#8f887c")


def tex_panes(n=1024, cols=4, rows=4, seed=41):
    """factory glazing: small panes in steel bars; most mirror the sky, some are lamp-lit, dusty, painted over or broken"""
    r = np.random.default_rng(seed)
    im = np.zeros((n, n, 3), np.float32)
    w, h = n // cols, n // rows
    v = np.linspace(0, 1, h)[:, None, None]
    for a in range(rows):
        for b in range(cols):
            q = r.random()
            if q < .09:
                top, bot = np.array([40, 46, 58.]), np.array([26, 30, 40.])
            elif q < .25:
                top, bot = np.array([246, 204, 122.]), np.array([222, 162, 80.])
            elif q < .36:
                top, bot = np.array([152, 160, 148.]), np.array([126, 134, 126.])
            else:
                k = r.uniform(.82, 1.10)
                top, bot = np.array([172, 200, 220.]) * k, np.array([84, 110, 142.]) * k
            im[a * h:(a + 1) * h, b * w:(b + 1) * w] = top + (bot - top) * v
            if q >= .36 and r.random() < .5:                      # a streak of light across the glass
                x0 = b * w + int(r.uniform(.1, .6) * w)
                cv2.line(im, (x0, (a + 1) * h - 8), (x0 + int(w * .35), a * h + 8), (236, 244, 250), int(w * .07), cv2.LINE_AA)
    im *= (.86 + .26 * T.noise(n, 12, seed, 3))[..., None]
    x = T.done(im)
    bar = max(8, n // 80)
    for a in range(rows + 1):
        cv2.line(x, (0, a * h), (n, a * h), (34, 40, 42), bar)
    for b in range(cols + 1):
        cv2.line(x, (b * w, 0), (b * w, n), (34, 40, 42), bar)
    return x


def tex_door(n=1024, seed=43, base="#48624c"):
    """a works door: upright painted boards, peeling at the bottom, with dirt running down"""
    x = T.planks(base, n, 10, seed, "#1c241e", False)
    x = np.rot90(x).astype(np.float32)                            # boards stand upright
    v = np.linspace(0, 1, n)[:, None]
    wear = np.clip(T.noise(n, 9, seed + 1, 4) * 2.4 - 1.9 + v * 1.25, 0, 1)[..., None]
    x = x * (1 - wear) + T.rgb("#8a7a64") * wear
    x *= (1 - .30 * T.rust_runs(n, 40, seed + 2, 16, 380))[..., None]
    return T.done(x)


def tex_wallconc(n=1024, seed=45, base="#b4ad9f"):
    """cast concrete: the lines of the form boards, rust and damp running down, a dark foot"""
    f = np.clip(T.noise(n, 6, seed, 5) * .7 + T.noise(n, 40, seed + 1, 3) * .3, 0, 1)
    x = T.paint(base, "#%02x%02x%02x" % tuple(T.hx(base, .74)), "#%02x%02x%02x" % tuple(T.hx(base, 1.14)), f)
    for k in range(8):
        y = int((k + .5) * n / 8)
        x[y - 3:y + 3] *= .72
        x[y + 3:y + 7] *= 1.10
    run = T.rust_runs(n, 60, seed + 2, 22, 520)[..., None]
    x = x * (1 - .46 * run) + T.rgb("#5d4a36") * .46 * run
    v = np.linspace(0, 1, n)[:, None, None]
    x = x * (1 - .34 * np.clip((v - .72) / .28, 0, 1) * (.6 + .8 * T.noise(n, 14, seed + 3, 3)[..., None]))
    return T.cracks(T.done(x), n, 10, T.hx(base, .45), seed + 4, 34, 2)


def tex_blueprint(w=1024, h=768):
    """a blueprint of the car: white lines on blue"""
    im = np.zeros((h, w, 3), np.uint8)
    im[:] = (40, 82, 158)
    im = T.done(im * (.88 + .22 * T.noise(max(w, h), 5, 3, 4)[:h, :w, None]))
    wh, fa = (236, 242, 250), (120, 160, 214)
    for x in range(40, w, 56):
        cv2.line(im, (x, 30), (x, h - 30), fa, 1, cv2.LINE_AA)
    for y in range(30, h, 56):
        cv2.line(im, (40, y), (w - 40, y), fa, 1, cv2.LINE_AA)
    cv2.rectangle(im, (24, 20), (w - 24, h - 20), wh, 4)
    body = np.array([(150, 330), (190, 262), (330, 232), (640, 228), (700, 196), (820, 196), (880, 250), (900, 330), (870, 372), (700, 392), (300, 392), (180, 372)], np.int32)
    cv2.polylines(im, [body], True, wh, 5, cv2.LINE_AA)
    for cx in (360, 720):
        for rr, t in ((92, 5), (56, 3), (14, -1)):
            cv2.circle(im, (cx, 404), rr, wh, t, cv2.LINE_AA)
    for x in range(300, 640, 62):
        cv2.rectangle(im, (x, 262), (x + 40, 296), wh, 3, cv2.LINE_AA)
    cv2.line(im, (150, 520), (900, 520), wh, 2, cv2.LINE_AA)
    for x in (150, 900):
        cv2.line(im, (x, 500), (x, 540), wh, 2, cv2.LINE_AA)
    cv2.rectangle(im, (w - 330, h - 180), (w - 40, h - 36), wh, 3)
    for k in range(4):
        cv2.line(im, (w - 310, h - 150 + k * 28), (w - 80 - 40 * (k % 2), h - 150 + k * 28), wh, 3, cv2.LINE_AA)
    cv2.circle(im, (250, 620), 70, wh, 3, cv2.LINE_AA)            # the tyre, from the front
    cv2.circle(im, (250, 620), 38, wh, 2, cv2.LINE_AA)
    cv2.rectangle(im, (430, 560), (640, 690), wh, 3)
    return im


def tex_text(text, w=1024, h=256, fg="#f4efe2", pad=.10):
    """letters on nothing, for words painted on walls, crates and tanks"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    size = int(h * (1 - 2 * pad))
    f = ImageFont.truetype(T.FONT, size)
    while d.textlength(text, font=f) > w * .95 and size > 10:
        size -= 4
        f = ImageFont.truetype(T.FONT, size)
    bb = d.textbbox((0, 0), text, font=f)
    d.text(((w - bb[2] - bb[0]) / 2, (h - bb[3] - bb[1]) / 2), text, font=f, fill=fg)
    a = np.asarray(im).copy()
    wear = np.clip(T.noise(max(w, h), 22, 9, 3)[:h, :w] * 2.6 - .55, 0, 1)             # old paint: worn through here and there
    a[..., 3] = (a[..., 3] * (.55 + .45 * wear)).astype(np.uint8)
    return a


def tex_stain(n=512, seed=51, col=(24, 21, 24), amax=.80, drops=16):
    """spilt oil or a damp patch: an uneven blot, darker inside, with drops round it (RGBA)"""
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n * 2 - 1
    a, rr = np.arctan2(yy, xx), np.hypot(xx, yy)
    ph = r.uniform(0, 6.28, 4)
    edge = .60 * (1 + .22 * np.sin(2 * a + ph[0]) + .14 * np.sin(3 * a + ph[1]) + .08 * np.sin(5 * a + ph[2]) + .05 * np.sin(9 * a + ph[3]))
    al = np.clip((edge - rr) / .20, 0, 1) * (.50 + .50 * T.noise(n, 6, seed, 3))
    al = (al * amax * 255).astype(np.float32)
    for _ in range(drops):
        q, d = r.uniform(0, 6.28), r.uniform(.62, .92)
        cv2.circle(al, (int((.5 + .5 * d * math.cos(q)) * n), int((.5 + .5 * d * math.sin(q)) * n)), int(r.integers(2, 9)), float(amax * 200), -1, cv2.LINE_AA)
    return np.dstack([np.full((n, n), c, np.float32) for c in col] + [cv2.GaussianBlur(al, (0, 0), 1.5)]).astype(np.uint8)


def tex_soot(n=512, seed=53, col=(30, 26, 28)):
    """dirt that has run down a wall from a sill or a coping (RGBA; the top of the picture is the top of the wall)"""
    run = T.rust_runs(n, 46, seed, 26, 460)
    run[:n // 2] = np.maximum(run[:n // 2], 0)
    v = np.linspace(0, 1, n)[:, None]
    u = np.linspace(-1, 1, n)[None, :]
    al = np.clip(run * 1.1 + .35 * (1 - v) ** 2.2, 0, 1) * (1 - v) ** .7 * (1 - np.abs(u) ** 6) * (.6 + .6 * T.noise(n, 8, seed + 1, 3))
    return np.dstack([np.full((n, n), c, np.float32) for c in col] + [np.clip(al, 0, 1) * 190]).astype(np.uint8)


def tex_litter(n=1024, seed=55, count=520, pal=("#d9762c", "#b8432a", "#e9b64a", "#8a5a2c", "#c9872e", "#a83a22")):
    """fallen leaves lying thick in the middle and thin at the edge (RGBA)"""
    r = np.random.default_rng(seed)
    im = np.zeros((n, n, 4), np.uint8)
    for _ in range(count):
        d, q = abs(r.normal(0, .26)), r.uniform(0, 6.28)
        c = np.array([.5 + d * math.cos(q), .5 + d * math.sin(q)]) * n
        if not (12 < c[0] < n - 12 and 12 < c[1] < n - 12):
            continue
        a, Lh, Wh = r.uniform(0, 6.28), r.uniform(9, 17) * n / 1024, r.uniform(4, 8) * n / 1024
        u, w_ = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        pts = np.int32([c - u * Lh, c - u * Lh * .2 + w_ * Wh, c + u * Lh * .55 + w_ * Wh * .7, c + u * Lh, c + u * Lh * .55 - w_ * Wh * .7, c - u * Lh * .2 - w_ * Wh])
        col = T.rgb(pal[int(r.integers(len(pal)))]) * r.uniform(.8, 1.15)
        cv2.fillPoly(im, [pts + [3, 4]], (30, 22, 20, 120), cv2.LINE_AA)
        cv2.fillPoly(im, [pts], (*[int(min(255, v)) for v in col], 255), cv2.LINE_AA)
        cv2.line(im, tuple(int(v) for v in c - u * Lh), tuple(int(v) for v in c + u * Lh), (*[int(v * .62) for v in col], 255), 1, cv2.LINE_AA)
    return im


def tex_facade(n=512, seed=57, wall="#8f7f76", cols=6, rows=6):
    """a far building: rows of dark windows, a few lit, soot on the wall"""
    r = np.random.default_rng(seed)
    x = T.done(T.rgb(wall) * (.82 + .30 * T.noise(n, 5, seed, 4))[..., None])
    w, h = n // cols, n // rows
    for a in range(rows):
        for b in range(cols):
            c = (58, 70, 90) if r.random() > .16 else (214, 180, 110)
            cv2.rectangle(x, (b * w + w // 4, a * h + h // 5), (b * w + 3 * w // 4, a * h + 3 * h // 4), c, -1)
            cv2.rectangle(x, (b * w + w // 4, a * h + h // 5), (b * w + 3 * w // 4, a * h + 3 * h // 4), (40, 38, 44), 2)
        cv2.line(x, (0, a * h + 4), (n, a * h + 4), tuple(int(v * .7) for v in T.rgb(wall)), 3)
    return x


# ---------------------------------------------------------------- materials
PLAIN = (("yd_tyre", "#22212a", .36, 0), ("yd_wheel", "#c9412a", .28, .08), ("yd_steelgreen", "#3f5a4c", .5, .3), ("yd_girder", "#4a5560", .55, .45), ("yd_rail", "#8a8f98", .30, .8),
         ("yd_yellow", "#d8a020", .5, .1), ("yd_oxy", "#2f5f48", .4, .2), ("yd_acet", "#7a2a26", .4, .2), ("yd_drum_r", "#a63a28", .45, .2), ("yd_drum_g", "#3f6a52", .45, .2),
         ("yd_drum_k", "#2b2d34", .4, .3), ("yd_drum_b", "#2f4f86", .45, .2), ("yd_tin", "#b8bcc2", .3, .7), ("yd_paint_red", "#d8452a", .2, 0), ("yd_paint_cream", "#f0e6cc", .3, 0),
         ("yd_enamel", "#2f5a48", .25, .1), ("yd_white", "#efe9da", .6, 0), ("yd_hose_r", "#8a2f28", .6, 0), ("yd_hose_k", "#23222a", .6, 0), ("yd_chain", "#5a5f68", .4, .7),
         ("yd_dark", "#17161c", .95, 0), ("yd_leaf_a", "#d9762c", .8, 0), ("yd_leaf_b", "#b8432a", .8, 0), ("yd_leaf_c", "#e9b64a", .8, 0), ("yd_leaf_d", "#8a5a2c", .85, 0),
         ("yd_crown_o", "#d27a26", .85, 0), ("yd_crown_od", "#9a4a1e", .9, 0), ("yd_crown_ol", "#f0a83a", .8, 0), ("yd_crown_y", "#e2b93a", .85, 0), ("yd_crown_yd", "#a8842a", .9, 0),
         ("yd_crown_yl", "#f6d868", .8, 0), ("yd_crown_r", "#b8402a", .85, 0), ("yd_crown_rd", "#7a2a22", .9, 0), ("yd_crown_rl", "#e2683a", .8, 0), ("yd_crown_g", "#7a8a3a", .85, 0),
         ("yd_crown_gd", "#4f6a30", .9, 0), ("yd_crown_gl", "#b4b84a", .8, 0),
         ("yd_corn_l", "#d9c184", .9, 0), ("yd_pumpkin", "#e07a1e", .5, 0), ("yd_cat", "#5a3a24", .9, 0), ("yd_grass_l", "#b9b460", .9, 0), ("yd_grass_d", "#6f8038", .9, 0), ("yd_sign_y", "#f2c230", .5, 0),
         ("yd_white_p", "#f1eee4", .6, 0), ("yd_milk", "#aeb6bc", .35, 0))
YARD = ("yd_apron", "yd_cinder", "yd_brick", "yd_brick_dk", "yd_brick_in", "yd_stone", "yd_panes", "yd_panes_lit", "yd_corr", "yd_corr_rust", "yd_door", "yd_conc", "yd_plate", "yd_tank", "yd_far_a", "yd_far_b",
        "yd_far_c", "yd_blueprint", "yd_litter", "yd_litter2", "yd_stain0", "yd_stain1", "yd_stain2", "yd_soot", "yd_in_floor")
CREEK = ("yd_grass", "yd_bank", "yd_bed", "yd_gravel", "yd_rut", "yd_rock", "yd_stubble", "yd_highway", "yd_water", "yd_corn", "yd_hill_a", "yd_hill_b")


def _plain(S):
    """the engine's shared materials and the plain colours of this module (names start with yd_): quick, nothing of its own is painted"""
    if "yd_dark" in S.mats:
        return
    if "wood" not in S.mats:
        P.mats(S)
    L.mats(S)
    for n, c, r, m in PLAIN:
        S.mat(n, c, rough=r, metal=m)
    S.mat("yd_far_d", "#8f97a8", rough=1)
    S.mat("yd_in_green", "#3f5f48", rough=.4, emit=.30)
    S.mat("yd_in_dark", "#2a2420", rough=.95, emit=.05)
    S.mat("yd_in_steel", "#c9a060", rough=.5, metal=.3, emit=.18)
    S.mat("yd_glow", "#ffcf86", kind="flat", emit=1.25)
    S.mat("yd_skid", "#262226", rough=.7, alpha=.55)
    if "ember" not in S.mats:
        S.mat("ember", "#ffb03a", kind="flat", emit=1.8)
    if "reed" not in S.mats:
        S.mat("reed", "#c9a868", rough=.9)


def _tex(S, *names):
    """the painted surfaces of this module; each is painted when it is first wanted"""
    g = lambda name, fn, *a, **k: T.get(S.texdir, "yd_" + name, fn, *a, **k)
    brick = lambda: g("brick", T.bricks, "#9a4630", "#b7a58a", 2048, 12, 61)
    R = dict(
        yd_apron=lambda: S.mat("yd_apron", "#ffffff", g("apron", tex_apron), 6.0, .86, bump=.75),
        yd_cinder=lambda: S.mat("yd_cinder", "#ffffff", g("cinder", tex_cinder), 5.0, .96, bump=.6),
        yd_brick=lambda: S.mat("yd_brick", "#ffffff", brick(), 2.6, .92, bump=.8),
        yd_brick_dk=lambda: S.mat("yd_brick_dk", "#b9aca6", brick(), 2.6, .94, bump=.8),
        yd_brick_in=lambda: S.mat("yd_brick_in", "#ffd7a8", brick(), 2.6, .9, emit=.30),
        yd_stone=lambda: S.mat("yd_stone", "#ffffff", g("stone", T.blotch, "#c9bfa9", "#958a76", "#e3dac6", 1024, 7, 63, 60, "#a59a86"), 2.2, .9, bump=.4),
        yd_panes=lambda: S.mat("yd_panes", "#ffffff", g("panes", tex_panes), 1.44, .14, metal=.25, bump=.5),
        yd_panes_lit=lambda: S.mat("yd_panes_lit", "#ffe9c4", g("panes", tex_panes), 1.44, .3, emit=.45),
        yd_corr=lambda: S.mat("yd_corr", "#ffffff", g("corr", T.ribs, "#77827e", 1024, 8, 65, .55), 2.4, .62, metal=.3, bump=.5),
        yd_corr_rust=lambda: S.mat("yd_corr_rust", "#ffffff", g("corr_r", T.ribs, "#8a5a3c", 1024, 8, 66, .7), 2.4, .8, metal=.15, bump=.5),
        yd_door=lambda: S.mat("yd_door", "#ffffff", g("door", tex_door), 3.0, .72, bump=.6),
        yd_conc=lambda: S.mat("yd_conc", "#ffffff", g("wallconc", tex_wallconc), 3.2, .9, bump=.6),
        yd_plate=lambda: S.mat("yd_plate", "#ffffff", g("plate", T.plates, "#3c4450", 1024, 3, 3, 67, .45), 3.0, .5, metal=.4, bump=.5),
        yd_tank=lambda: S.mat("yd_tank", "#ffffff", g("tank", T.plates, "#5f2f28", 1024, 3, 4, 68, .5), 4.4, .6, metal=.25, bump=.5),
        yd_far_a=lambda: S.mat("yd_far_a", "#c9b9ac", g("facade", tex_facade), 14.0, .95),
        yd_far_b=lambda: S.mat("yd_far_b", "#a9aebc", g("facade", tex_facade), 17.0, .95),
        yd_far_c=lambda: S.mat("yd_far_c", "#b99a86", g("facade", tex_facade), 11.0, .95),
        yd_blueprint=lambda: S.mat("yd_blueprint", "#ffffff", g("blueprint", tex_blueprint), 1.0, .7),
        yd_litter=lambda: S.mat("yd_litter", "#ffffff", g("litter", tex_litter), 1.0, .9, alpha=.995),
        yd_litter2=lambda: S.mat("yd_litter2", "#ffffff", g("litter2", tex_litter, 1024, 56, 260), 1.0, .9, alpha=.995),
        yd_stain0=lambda: S.mat("yd_stain0", "#ffffff", g("stain0", tex_stain, 512, 51, (24, 21, 24), .80), 1.0, .28, alpha=.995),
        yd_stain1=lambda: S.mat("yd_stain1", "#ffffff", g("stain1", tex_stain, 512, 52, (38, 30, 26), .62), 1.0, .8, alpha=.995),
        yd_stain2=lambda: S.mat("yd_stain2", "#ffffff", g("stain2", tex_stain, 512, 54, (58, 44, 30), .5), 1.0, .8, alpha=.995),
        yd_soot=lambda: S.mat("yd_soot", "#ffffff", g("soot", tex_soot), 1.0, .95, alpha=.995),
        yd_in_floor=lambda: S.mat("yd_in_floor", "#d8b98a", g("apron", tex_apron), 6.0, .8, emit=.22),
        yd_grass=lambda: S.mat("yd_grass", "#ffffff", g("grass", T.grass, "#8f9c46", "#5c7632", "#cdc468", 2048, 64), 6.0, .92, bump=.5),
        yd_bank=lambda: S.mat("yd_bank", "#ffffff", g("bank", T.blotch, "#7a6248", "#4f3d2e", "#9a8262", 1024, 6, 77, 420, "#b5a68a"), 3.5, .9, bump=.7),
        yd_bed=lambda: S.mat("yd_bed", "#ffffff", g("bed", T.stones, ("#8f8a7e", "#6f6658", "#a39478", "#5f6268"), 1024, 22, 96, "#2f2a2a"), 2.6, .45, bump=.8),
        yd_gravel=lambda: S.mat("yd_gravel", "#ffffff", g("gravel", T.blotch, "#a89c86", "#7a705f", "#c4b9a2", 1024, 9, 79, 1400, "#ded6c4"), 3.0, .92, bump=.6),
        yd_rut=lambda: S.mat("yd_rut", "#ffffff", g("rut", T.blotch, "#4f3d2c", "#2f241c", "#6f5a42", 1024, 8, 81, 200, "#8a7a5c"), 2.0, .6, bump=.8),
        yd_rock=lambda: S.mat("yd_rock", "#ffffff", g("rock", T.blotch, "#8d877c", "#5f5a54", "#b0a99a", 1024, 5, 83, 80, "#c9c2b2"), 1.6, .8, bump=.6),
        yd_stubble=lambda: S.mat("yd_stubble", "#ffffff", g("stubble", tex_stubble), 7.0, .95, bump=.6),
        yd_highway=lambda: S.mat("yd_highway", "#ffffff", g("highway", tex_highway), 9.0, .86, bump=.6),
        yd_water=lambda: S.mat("yd_water", "#ffffff", g("water", T.water, "#2a5a74", "#4f97b0", "#eefaf6", 2048, 7), 7.0, .14, bump=.55, flow=(0, .07)),
        yd_corn=lambda: S.mat("yd_corn", "#ffffff", g("straw", tex_straw), 1.6, .92, bump=.5),
        yd_hill_a=lambda: S.mat("yd_hill_a", "#f2d9a4", g("fields", T.fields), 150.0, .95),
        yd_hill_b=lambda: S.mat("yd_hill_b", "#b9c0c4", g("fields", T.fields), 210.0, .95))
    for n in names:
        if n not in S.mats:
            R[n]()


def _need(S, *names):
    """before a building block draws: the plain colours and the painted surfaces it uses"""
    _plain(S)
    _tex(S, *names)


def _words(S, text, w=1024, h=256, fg="#f4efe2"):
    """the material with these letters on nothing (see tex_text); made once for each text, size and colour"""
    key = "yd_txt_%s_%d_%s" % (_slug(text), h, fg[1:])
    if key not in S.mats:
        S.mat(key, "#ffffff", T.get(S.texdir, key, tex_text, text, w, h, fg), 1.0, .8, alpha=.995)
    return key


def mats(S):
    """every surface of the factory yard, and the car's (own names start with yd_ and sc_)"""
    _plain(S)
    K.mats(S)
    _tex(S, *YARD)
    C.mats(S)


def creek_mats(S):
    """every surface of the creek road"""
    mats(S)
    _tex(S, *CREEK)


# ---------------------------------------------------------------- the car and the biplane in a place
def tyre_parts(seg=44):
    """a loose wheel of the car in its own metres, simply made: smooth tyre 3.0 across and 1.0 wide round a red disc, axle along z. Returns [(mesh, material)]"""
    t = [(.80, -.40), (.84, -.455), (1.00, -.485), (1.12, -.49), (1.15, -.505), (1.18, -.49), (1.30, -.475), (1.42, -.40), (1.485, -.25), (1.50, -.10), (1.50, .10), (1.485, .25), (1.42, .40),
         (1.30, .475), (1.18, .49), (1.15, .505), (1.12, .49), (1.00, .485), (.84, .455), (.80, .40)]
    out = [(lathe(t, seg).move(rot=(90, 0, 0)), "yd_tyre")]
    for sd in (-1, 1):
        d = [(.80, .40), (.80, .30), (.74, .24), (.62, .22), (.50, .14), (.32, .14), (.26, .20), (.16, .22), (.001, .23)]
        m = lathe(d, seg).move(rot=(90 * sd, 0, 0))
        out.append((m if sd > 0 else m.outward((0, 0, 0)), "yd_wheel"))
        out.append((many(cyl(.035, .05, seg=6), [((math.cos(a) * .40, math.sin(a) * .40, sd * (.14 if sd > 0 else .19)), (90, 0, 0), 1.0) for a in np.linspace(0, 6.283, 13)[:-1]]), "yd_rail"))
        out.append((lathe([(.70, .25), (.72, .27), (.74, .25)], seg).move(rot=(90 * sd, 0, 0)), "yd_rail"))
        out.append((cyl(.016, .10, seg=5).move((.70, .0, sd * .30), (90 * sd, 0, 0)), "yd_rail"))             # the valve
        out.append((box(.26, .012, .06, .004).move((0, 1.26, sd * .497), (90, 0, 0)), "yd_white"))            # a chalk mark that shows the turning
    return out


def car(S, name="sc", pos=(0, 0, 0), rot=(0, 0, 0), **settings):
    """the giant snow car as part `name`, standing at pos and turned by rot = [roll, yaw, pitch]; settings go on to snowcar.snowcar(). Returns its key points in the car's own metres"""
    pts = dict(C.snowcar(S, name, tuple(float(v) for v in pos), 0, **settings))
    S.nodes[name]["at"], S.nodes[name]["rot"] = [float(v) for v in pos], [float(v) for v in rot]
    return {k: tuple(float(x) for x in v) for k, v in pts.items()}


def plane(S, name="plane", pos=(0, 0, 0), rot=(0, 0, 0), parent=None, **settings):
    """the cabin biplane as part `name`; settings go on to snowcar.biplane(). Returns its key points in its own metres"""
    pts = C.biplane(S, name, tuple(float(v) for v in pos), 0, parent=parent, **settings)
    S.nodes[name]["at"], S.nodes[name]["rot"] = [float(v) for v in pos], [float(v) for v in rot]
    return pts


# ---------------------------------------------------------------- things that lie about a factory yard
# The first argument of each is the scene (or a group of this module); `at` is the point on the ground under it, yaw turns it (degrees).
def drum(S, at, mat="yd_drum_r", yaw=0, lying=False, h=.88, r=.29):
    """a steel oil drum with rolled hoops, a rim and a bung, 0.88 m high. mat: yd_drum_r (red), yd_drum_g, yd_drum_k (black), yd_drum_b; lying = on its side"""
    g = _grp(S)
    _need(g.S)
    m = [cyl(r, h, seg=18)] + [lathe([(r, y - .02), (r + .016, y), (r, y + .02)], 18) for y in (h * .33, h * .67)]
    m += [lathe([(r + .004, y - .012), (r + .014, y), (r + .004, y + .012)], 18) for y in (.012, h - .012)]
    rot = (0, yaw, 90) if lying else (0, yaw, 0)
    p = (at[0], at[1] + (r if lying else 0), at[2])
    g.add(_j(m), mat, p, rot)
    g.add(_j([cyl(.035, .022, seg=8).move((r * .55, h - .004, 0)), cyl(.018, .018, seg=6).move((-r * .5, h - .004, r * .3))]), "yd_rail", p, rot)
    g.add(cyl(r - .02, .006, seg=18).move((0, h - .016, 0)), "yd_dark", p, rot, shadow=False)


def tin(S, at, s=1.0, paint=None, yaw=0, lid=True):
    """a paint tin with a wire handle, 0.2 m high (s = size); open with paint in it when paint is a material name (yd_paint_red, yd_paint_cream)"""
    g = _grp(S)
    _need(g.S)
    r, h = .085 * s, .20 * s
    g.add(_j([cyl(r, h, seg=12), lathe([(r, h - .012), (r + .008, h), (r, h + .006)], 12)]), "yd_tin", at, (0, yaw, 0))
    a = np.linspace(0, math.pi, 9)
    g.add(tube(np.stack([np.cos(a) * r, h * .82 + np.sin(a) * r * 1.05 * (.25 if lid else 1), a * 0 + r * .9 * (1 if lid else 0)], 1), .005, 4, caps=False), "yd_chain", at, (0, yaw, 0), shadow=False)
    if paint:
        g.add(cyl(r - .008, .006, seg=12).move((0, h - .004, 0)), paint, at, shadow=False)
        g.add(_j([box(.03, h * .55, .008, .003).move((r * .7, h * .40, r * .72), (0, 40, 0)), box(.022, h * .3, .008, .003).move((-r * .2, h * .62, r + .001))]), paint, at, (0, yaw, 0), shadow=False)
    elif lid:
        g.add(cyl(r - .006, .012, seg=12).move((0, h - .002, 0)), "yd_tin", at)


def crate(S, at, w=1.0, h=.8, d=.8, yaw=0, mat="wood", batten="wood_dark", text=None):
    """a nailed packing case w long, h high, d deep, with battens on every edge and across the sides; text = stencilled on the long side and the lid"""
    g = _grp(S)
    S = g.S
    _need(S)
    gg = Grp(S, g.world(at), g.yaw + yaw)
    gg.add(box(w * .97, h * .97, d * .97, .012), mat, (0, h * .015, 0))
    t = .07
    bt = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            bt.append(box(t, h, t * .5, .006).move((sx * (w - t) / 2, 0, sz * (d - t * .4) / 2)))
            bt.append(box(t * .5, h, t, .006).move((sx * (w - t * .4) / 2, 0, sz * (d - t) / 2)))
    for y in (0, h - t):
        for sz in (-1, 1):
            bt.append(box(w, t, t * .5, .006).move((0, y, sz * (d - t * .4) / 2)))
        for sx in (-1, 1):
            bt.append(box(t * .5, t, d, .006).move((sx * (w - t * .4) / 2, y, 0)))
    for sz in (-1, 1):
        bt.append(box(t * .9, math.hypot(w - t, h - t) * .98, t * .4, .004).move((0, h / 2, sz * (d - t * .3) / 2), (0, 0, 0)).move(rot=(0, 0, 0)))
    gg.add(_j(bt[:-2]), batten)
    ang = math.degrees(math.atan2(w - t, h - t))
    for sz in (-1, 1):
        L_ = math.hypot(w - t, h - t) * .97
        gg.add(box(t * .9, L_, t * .4, .004).move((0, -L_ / 2, 0)).move(rot=(0, 0, sz * ang)).move((0, h / 2, sz * (d - t * .3) / 2)), batten)
    gg.add(many(sphere(.011, 5, 3), [((sx * (w / 2 - .035), y, sz * (d / 2 + .004)), (0, 0, 0), 1.0) for sx in (-1, 1) for sz in (-1, 1) for y in np.linspace(.1, h - .1, 4)]), "yd_chain", shadow=False)
    if text:
        tname = _words(S, text, 1024, 200, "#1c1a1e")
        ww, hh = min(w * .74, 1.9), min(h * .30, .30)
        gg.add(_quad((-ww / 2, h * .52 - hh / 2, d / 2 * .97 + .004), (ww / 2, h * .52 - hh / 2, d / 2 * .97 + .004), (ww / 2, h * .52 + hh / 2, d / 2 * .97 + .004), (-ww / 2, h * .52 + hh / 2, d / 2 * .97 + .004)), tname, shadow=False)
        gg.add(_quad((-ww / 2, h + .004, hh / 2), (ww / 2, h + .004, hh / 2), (ww / 2, h + .004, -hh / 2), (-ww / 2, h + .004, -hh / 2)), tname, shadow=False)


def bucket(S, at, mat="yd_tin", s=1.0, fill=None):
    """a bucket with a wire handle, 0.28 m high (s = size); fill = the material of what is in it"""
    g = _grp(S)
    _need(g.S)
    g.add(lathe([(.11, 0), (.15, .26), (.158, .27), (.15, .28), (.14, .27), (.105, .012), (.001, .012)], 12), mat, at, scale=s)
    a = np.linspace(0, math.pi, 9)
    g.add(tube(np.stack([np.cos(a) * .15, .26 + np.sin(a) * .05, a * 0 + .1], 1), .006, 4, caps=False), "yd_chain", at, scale=s, shadow=False)
    if fill:
        g.add(cyl(.14, .01, seg=12).move((0, .22, 0)), fill, at, scale=s, shadow=False)


def spoked_wheel(r=.22, w=.05, n=8):
    m = [lathe([(r - .03, -w / 2), (r, -w / 2), (r, w / 2), (r - .03, w / 2), (r - .03, -w / 2)], 16), cyl(.035, w * 1.5, seg=8).move((0, -w * .75, 0))]
    m += [tube([(0, 0, 0), (math.cos(a) * (r - .02), 0, math.sin(a) * (r - .02))], .008, 4) for a in np.linspace(0, 6.283, n + 1)[:-1]]
    return _j(m).move(rot=(90, 0, 0))


def weld_cart(S, at, yaw=0):
    """an old gas welding set: two bottles chained on a hand truck (1.4 m high), gauges, two hoses lying 3 m along its own +x, and a torch"""
    g = _grp(S)
    _need(g.S)
    gg = Grp(g.S, g.world(at), g.yaw + yaw)
    for z, mat, hh in ((-.13, "yd_oxy", 1.36), (.13, "yd_acet", 1.05)):
        r = .105 if z < 0 else .125
        gg.add(lathe([(.001, .06), (r * .8, .06), (r, .10), (r, hh - .12), (r * .55, hh), (.035, hh + .03), (.035, hh + .10)], 14), mat, (0, .06, z))
        gg.add(_j([cyl(.022, .14, seg=6).move((0, hh + .14, z), (0, 0, 90)).move((.07, 0, 0)), cyl(.045, .02, seg=10).move((.10, hh + .13, z), (0, 0, -90)), cyl(.045, .02, seg=10).move((.10, hh + .05, z), (0, 0, -90)),
                   sphere(.03, 7, 5).move((0, hh + .19, z))]), "brass")
    gg.add(_j([tube([(-.14, .12, sz * .28), (-.16, 1.25, sz * .22), (-.30, 1.42, sz * .22)], .016, 6) for sz in (-1, 1)] + [tube([(-.16, y, -.25), (-.16, y, .25)], .012, 5) for y in (.3, .75, 1.2)] +
              [tube([(-.30, 1.42, -.22), (-.30, 1.42, .22)], .018, 6), box(.34, .02, .52, .006).move((.02, .05, 0))]), "yd_dark")
    gg.add(tube([(-.15, .9, -.27), (.13, .9, -.27), (.14, .9, .27), (-.15, .9, .27)], .008, 4), "yd_chain")
    for sz in (-1, 1):
        gg.add(spoked_wheel(.17, .045, 6), "yd_dark", (-.16, .17, sz * .33))
    hose = lambda z0, k: [(.10, 1.2 + (-.3 if z0 > 0 else 0), z0), (.35, .55, z0 + .1 * k), (.5, .03, z0 + .3 * k), (1.0, .03, z0 + .9 * k), (1.7, .03, z0 + .7 * k), (2.3, .03, z0 + 1.2 * k), (2.9, .03, z0 + 1.0 * k)]
    gg.add(tube(hose(-.13, 1.0), .014, 5), "yd_hose_k", shadow=False)
    gg.add(tube([(p[0], p[1], p[2] + .035) for p in hose(.13, 1.0)], .014, 5), "yd_hose_r", shadow=False)
    gg.add(_j([tube([(2.9, .03, .9), (3.2, .035, .93), (3.3, .06, .95)], .012, 5), cyl(.02, .1, seg=6).move((2.95, .012, .9), (0, 0, -90))]), "brass")


def workbench(S, at, yaw=0, w=2.4):
    """a fitter's bench w long, 0.9 m high, the tool board 1.4 m: thick plank top, a leg vice, tools and a lunch left on it, a shelf below. The front is its own +z"""
    g = _grp(S)
    S = g.S
    _need(S, "yd_plate")
    gg = Grp(S, g.world(at), g.yaw + yaw)
    gg.add(box(w, .09, .78, .012), "wood", (0, .80, 0))
    gg.add(_j([box(.10, .80, .10, .01).move((sx * (w / 2 - .12), 0, sz * .30)) for sx in (-1, 1) for sz in (-1, 1)] + [box(w - .2, .10, .05, .008).move((0, .62, sz * .33)) for sz in (-1, 1)] +
              [box(w - .24, .04, .62, .008).move((0, .22, 0))]), "wood_dark")
    gg.add(box(w * .96, .55, .04, .008), "wood_dark", (0, .89, -.37))                      # the back board: tools hang on it
    hang = []
    for k, x in enumerate(np.linspace(-w * .40, w * .40, 7)):
        hh = .22 + .1 * (k % 3)
        hang.append(box(.035, hh, .014, .004).move((x, 1.34 - hh, -.345)))
        hang.append((cyl(.045, .014, seg=8).move(rot=(90, 0, 0)) if k % 2 else box(.11, .05, .02, .006)).move((x, 1.34 - hh - .04, -.345)))
    gg.add(_j(hang), "yd_rail")
    gg.add(_j([box(.16, .20, .10, .012).move((w / 2 - .30, .89, .28)), box(.05, .16, .22, .01).move((w / 2 - .30, .95, .40)), box(.05, .16, .03, .006).move((w / 2 - .30, .95, .52))]), "yd_plate")
    gg.add(_j([tube([(w / 2 - .30, 1.0, .30), (w / 2 - .30, 1.0, .64)], .012, 5), tube([(w / 2 - .40, 1.0, .64), (w / 2 - .20, 1.0, .64)], .009, 4)]), "yd_rail")
    gg.add(_j([box(.10, .035, .035, .006).move((-.55, .89, .12), (0, 20, 0)), cyl(.014, .30, seg=6).move((-.52, .905, .12), (0, 20, 90)), box(.30, .012, .035, .004).move((-.1, .892, .22), (0, -30, 0)),
               box(.24, .012, .03, .004).move((-.02, .892, .05), (0, 14, 0)), cyl(.03, .012, seg=8).move((.12, .892, .0))]), "yd_rail")
    bucket(gg, (.45, .89, -.12), "yd_dark", .7)
    gg.add(many(sphere(.016, 5, 3), [((.45 + math.cos(a) * q, .89 + .155 + .01 * (k % 3), -.12 + math.sin(a) * q), (0, 0, 0), 1.0) for k, (a, q) in enumerate(zip(np.linspace(0, 12, 22), np.linspace(.01, .085, 22)))]), "yd_rail", shadow=False)
    gg.add(_j([cyl(.028, .5, seg=8).move((-.95, .92, -.08), (90, 62, 0)), cyl(.024, .44, seg=8).move((-.90, .92, .02), (90, 70, 0))]), "yd_white")
    gg.add(lathe([(.045, 0), (.05, .11), (.03, .14), (.012, .16), (.012, .22)], 10), "yd_enamel", (-.25, .89, -.18))
    gg.add(tube([(-.25, 1.04, -.18), (-.17, 1.10, -.18), (-.10, 1.08, -.18)], .006, 4), "brass", shadow=False)
    gg.add(_j([cyl(.04, .24, seg=10), cyl(.045, .05, seg=10).move((0, .24, 0))]), "yd_drum_r", (.82, .89, -.2))      # a flask
    gg.add(lathe([(.035, 0), (.042, .08), (.045, .085), (.038, .08), (.032, .008), (.001, .008)], 10), "yd_white", (.95, .89, -.08))
    gg.add(box(.22, .10, .14, .02), "yd_tin", (.86, .89, .12), (0, -12, 0))                # the lunch tin
    gg.add(box(.5, .20, .22, .012), "wood_dark", (-.55, .26, .05), (0, 6, 0))              # a tool chest below
    gg.add(tube([(-.75, .50, .05), (-.75, .56, .05), (-.35, .56, .05), (-.35, .50, .05)], .010, 4), "yd_chain")
    tin(gg, (.3, .26, .1), 1.0)
    tin(gg, (.52, .26, -.05), .8)
    return gg


def forge(S, at, yaw=0):
    """a rivet forge, 0.8 m high: an iron pan of glowing coke on three legs, a hand blower, tongs"""
    g = _grp(S)
    _need(g.S, "yd_plate")
    gg = Grp(g.S, g.world(at), g.yaw + yaw)
    gg.add(lathe([(.05, .60), (.30, .64), (.36, .78), (.37, .80), (.34, .78), (.28, .68), (.001, .66)], 14), "yd_plate")
    gg.add(_j([tube([(math.cos(a) * .26, .66, math.sin(a) * .26), (math.cos(a) * .40, 0, math.sin(a) * .40)], .018, 5) for a in (.4, 2.5, 4.6)] + [cyl(.11, .22, seg=10).move((-.42, .34, 0), (90, 0, 0)).move((0, 0, -.11)),
              tube([(-.42, .40, 0), (-.2, .56, 0), (-.05, .62, 0)], .03, 6), tube([(-.42, .34, .12), (-.42, .34, .22), (-.42, .22, .22)], .010, 4)]), "yd_dark")
    r = np.random.default_rng(4)
    gg.add(many(sphere(.035, 6, 4), [((r.normal(0, .11), .71 + r.uniform(0, .03), r.normal(0, .11)), (0, 0, 0), (1, .7, 1)) for _ in range(22)]), "ember", shadow=False)
    gg.add(many(sphere(.03, 5, 3), [((r.normal(0, .16), .70, r.normal(0, .16)), (0, 0, 0), (1, .8, 1)) for _ in range(26)]), "yd_dark")
    gg.add(_j([tube([(.20, .80, .05), (.62, .86, .16)], .008, 4), tube([(.20, .80, .08), (.62, .86, .12)], .008, 4)]), "yd_rail")
    return gg


def easel(S, at, yaw=0):
    """a drawing board on three legs, 1.95 m high, with a blueprint of a vehicle pinned on it; the drawing faces its own +z"""
    g = _grp(S)
    _need(g.S, "yd_blueprint")
    gg = Grp(g.S, g.world(at), g.yaw + yaw)
    gg.add(_j([tube([(sx * .62, 0, .10), (sx * .50, 1.95, -.16)], .028, 6) for sx in (-1, 1)] + [tube([(0, 0, -.85), (0, 1.9, -.20)], .026, 6), box(1.30, .05, .09, .008).move((0, .78, .02), (0, 0, 0))]), "wood_dark")
    tilt = -8.0
    gg.add(box(1.5, 1.08, .03, .008).move((0, 0, -.015)).move(rot=(tilt, 0, 0)).move((0, .84, 0)), "wood")
    q = _quad((-.70, .04, .006), (.70, .04, .006), (.70, 1.04, .006), (-.70, 1.04, .006)).move(rot=(tilt, 0, 0)).move((0, .84, 0))
    gg.add(q, "yd_blueprint", shadow=False)
    gg.add(many(sphere(.014, 6, 4), [((sx * .68, .84 + y, .012 + (y - .0) * math.tan(math.radians(-tilt)) * 0 - y * .139), (0, 0, 0), 1.0) for sx in (-1, 1) for y in (.07, 1.0)]), "brass", shadow=False)
    return gg


def gantry(S, at, yaw=0, w=4.6, h=4.5):
    """a travelling chain hoist, w wide and h high: a steel beam on two A-frames with castors, a chain block, load chain and hook (the hook hangs 1.9 m up)"""
    g = _grp(S)
    _need(g.S, "yd_plate")
    gg = Grp(g.S, g.world(at), g.yaw + yaw)
    fr = []
    for sx in (-1, 1):
        x = sx * w / 2
        fr += [tube([(x, .16, sz * 1.0), (x, h - .1, sz * .06)], .055, 7) for sz in (-1, 1)]
        fr += [tube([(x, 1.5, -.66), (x, 1.5, .66)], .035, 6), box(.14, .10, 2.3, .02).move((x, .10, 0)), tube([(x, h - .25, 0), (x - sx * .9, h - .12, 0)], .035, 6)]
    gg.add(_j(fr), "yd_yellow")
    gg.add(_j([box(w + .5, .30, .035, .008).move((0, h - .06, 0)), box(w + .5, .03, .20, .008).move((0, h - .08, 0)), box(w + .5, .03, .20, .008).move((0, h + .22, 0))]), "yd_girder")
    gg.add(many(sphere(.018, 5, 3), [((x, h + .09, sz * .022), (0, 0, 0), 1.0) for x in np.arange(-w / 2, w / 2 + .01, .28) for sz in (-1, 1)]), "yd_rail", shadow=False)
    gg.add(many(spoked_wheel(.09, .05, 4), [((sx * w / 2, .09, sz * 1.05), (0, 0, 0), 1.0) for sx in (-1, 1) for sz in (-1, 1)]), "yd_dark")
    cx = .7
    gg.add(_j([box(.34, .16, .26, .02).move((cx, h - .26, 0)), lathe([(.02, -.30), (.15, -.26), (.17, -.10), (.15, .04), (.02, .08)], 12).move((cx, h - .56, 0))]), "yd_plate")
    gg.add(tube([(cx, h - .86, 0), (cx, 2.05, 0)], .016, 5), "yd_chain")
    a = np.linspace(-.3, 4.3, 14)
    gg.add(tube(np.stack([cx + np.sin(a) * .09 - .0, 1.93 - np.cos(a) * .09, a * 0], 1), .016, 5), "yd_chain")
    gg.add(lathe([(.03, 0), (.05, .05), (.03, .10)], 8).move((cx, 1.98, 0)), "yd_plate")
    lp = [(cx - .2, h - .5, .12), (cx - .24, 2.4, .14), (cx - .2, 1.3, .16), (cx - .1, 1.16, .16), (cx - .02, 1.3, .16), (cx - .06, 2.4, .14), (cx - .08, h - .5, .12)]
    gg.add(tube(lp, .009, 4, caps=False), "yd_chain", shadow=False)
    return gg


def trestle(h=1.0, w=1.2, spread=.42):
    """a carpenter's trestle in its own metres: top bar along z"""
    m = [box(.10, .10, w, .01).move((0, h - .10, 0))]
    for sz in (-1, 1):
        for sx in (-1, 1):
            m.append(tube([(sx * .04, h - .06, sz * (w / 2 - .12)), (sx * spread, 0, sz * (w / 2 - .04))], .035, 5))
        m.append(tube([(-spread * .55, h * .42, sz * (w / 2 - .07)), (spread * .55, h * .42, sz * (w / 2 - .07))], .022, 4))
    m.append(tube([(spread * .5, h * .48, -w / 2 + .1), (spread * .5, h * .48, w / 2 - .1)], .020, 4))
    return _j(m)


def ladder_mesh(L_=4.2, w=.46, n=13):
    """a wooden ladder in its own metres: lies along +y from 0 to L_"""
    m = [box(.05, L_, .09, .008).move((sx * w / 2, 0, 0)) for sx in (-1, 1)]
    m += [cyl(.017, w, seg=6).move((-w / 2, y, 0), (0, 0, -90)) for y in np.linspace(.3, L_ - .25, n)]
    return _j(m)


def sawhorse(S, at, yaw=0, h=1.0, w=1.2, mat="wood_dark"):
    """a carpenter's trestle h high and w long, top bar along its own z; two of them carry a plank"""
    g = _grp(S)
    _need(g.S)
    g.add(trestle(h, w, .42 if h < 1.5 else .46), mat, at, (0, yaw, 0))


def ladder(S, at, yaw=0, length=4.2, lean=0, w=.46, rungs=13, mat="wood"):
    """a wooden ladder with its foot at `at`. lean = degrees from upright, its top towards its own -z (90 = lying on the ground).
    Against a wall d metres behind its foot, up to the height y: lean = degrees(atan2(d, y)), length a little more than hypot(d, y). Rungs are 0.3 m apart"""
    g = _grp(S)
    _need(g.S)
    g.add(ladder_mesh(length, w, rungs).move(rot=(-lean, 0, 0)), mat, at, (0, yaw, 0))


def wheel(S, at, yaw=0, name=None, seg=44):
    """a loose wheel of the snow car, simply made (no tread): 3.0 m across, 1.0 wide, standing upright on `at`, the axle along its own z.
    With a name it is a moving part whose zero is the hub, 1.5 m up: it rolls along its own -x with rot z rising, 38.2 degrees for each metre"""
    _need(S)
    if name:
        S.node(name, (at[0], at[1] + 1.5, at[2]), (0, yaw, 0))
        for m, mat in tyre_parts(seg):
            S.add(m, mat, node=name)
    else:
        for m, mat in tyre_parts(seg):
            S.add(m, mat, (at[0], at[1] + 1.5, at[2]), (0, yaw, 0))


def hand_truck(S, at, yaw=0, lean=-18):
    """a two-wheeled sack truck, 1.3 m, leaning back by `lean` degrees"""
    g = _grp(S)
    _need(g.S)
    gg = Grp(g.S, g.world(at), g.yaw + yaw)
    m = _j([tube([(0, .12, sz * .2), (0, 1.25, sz * .17), (-.12, 1.36, sz * .17)], .016, 5) for sz in (-1, 1)] + [tube([(0, y, -.19), (0, y, .19)], .012, 4) for y in (.3, .62, .95, 1.25)] + [box(.26, .015, .42, .004).move((.13, .10, 0))])
    gg.add(m.move(rot=(0, 0, lean)), "yd_steelgreen")
    gg.add(many(spoked_wheel(.12, .04, 5), [((-.03, .12, sz * .25), (0, 0, 0), 1.0) for sz in (-1, 1)]), "yd_dark")


def lamp_pole(S, at, h=6.4, yaw=0):
    """an old yard lamp: timber pole h high, iron bracket, enamel shade; the lamp hangs out 1.1 m towards yaw (0 = +z)"""
    _need(S)
    S.add(tube([(0, 0, 0), (0, h, 0)], [.13, .09], 8), "bark", at)
    a = math.radians(yaw)
    d = np.array([math.sin(a), 0, math.cos(a)])
    p = np.array(at, float)
    S.add(tube([p + [0, h - .5, 0], p + [0, h - .12, 0] + d * .5, p + [0, h - .2, 0] + d * 1.1], .022, 5), "yd_dark")
    S.add(lathe([(.03, .16), (.10, .12), (.30, 0), (.31, -.02), (.28, 0)], 14), "yd_enamel", p + [0, h - .36, 0] + d * 1.1)
    S.add(sphere(.07, 8, 6), "yd_white", p + [0, h - .40, 0] + d * 1.1, shadow=False)
    S.add(many(lathe([(.03, 0), (.045, .03), (.03, .06), (.001, .10)], 6), [((p[0] + sx * .25 * d[2], h - .82, p[2] - sx * .25 * d[0]), (0, 0, 0), 1.0) for sx in (-1, 1)]), "flask")
    S.add(box(.08, .08, .8, .008).move(rot=(0, yaw + 90, 0)), "bark", (p[0], h - .95, p[2]))


# ---------------------------------------------------------------- the factory hall
EAVE, TOOTH, BAY, WALL_Z = 10.4, 3.0, 8.5, -7.5
WALL_E = 24.0
BAYS = ("window", "window", "blank", "open", "window", "window", "shut", "window")      # from west to east


def _wallpoly(pts, depth=.5, zc=-.25):
    return extrude(pts, depth).move((0, 0, zc))


def _bay(kind, tooth=True, r=None):
    """one bay of the brick front in wall metres (x along the wall, middle at 0; z = 0 is the wall face). Returns [(mesh, material)]"""
    out = []
    hw = BAY / 2 - .55                                            # the clear panel between two piers
    A = lambda m, mat: out.append((m, mat))
    if kind == "window":
        ww, sill, spring = 2.0, 2.3, 6.5
        arc = [(ww * math.cos(a), spring + ww * math.sin(a)) for a in np.linspace(math.pi, 0, 15)[1:-1]]
        A(_wallpoly([(-hw, 0), (hw, 0), (hw, EAVE), (-hw, EAVE)][:2] + [(hw, EAVE), (ww, EAVE)][:1] + [(-hw, EAVE)]) if False else _wallpoly([(-hw, 0), (hw, 0), (hw, sill), (-hw, sill)]), "yd_brick")
        A(_wallpoly([(-hw, sill), (-ww, sill), (-ww, spring)] + arc + [(ww, spring), (ww, sill), (hw, sill), (hw, EAVE), (-hw, EAVE)]), "yd_brick")
        ring = [(ww * math.cos(a), spring + ww * math.sin(a)) for a in np.linspace(0, math.pi, 15)] + [((ww + .40) * math.cos(a), spring + (ww + .40) * math.sin(a)) for a in np.linspace(math.pi, 0, 15)]
        A(extrude(ring, .16).move((0, 0, .0)), "yd_stone")
        A(_j([box(.46, .62, .26, .02).move((0, spring + ww - .06, -.03)), box(.5, .30, .24, .02).move((-ww - .20, spring - .28, -.03)), box(.5, .30, .24, .02).move((ww + .20, spring - .28, -.03)),
              box(ww * 2 + .7, .22, .60, .02).move((0, sill - .22, -.14))]), "yd_stone")
        V_ = [(0, spring, -.36)] + [(ww * math.cos(a), spring + ww * math.sin(a), -.36) for a in np.linspace(0, math.pi, 15)]
        fan = Mesh(V_, [[0, k + 1, k + 2] for k in range(14)])
        pane = _quad((-ww, sill, -.36), (ww, sill, -.36), (ww, spring, -.36), (-ww, spring, -.36)) + fan
        pane.uv = pane.v[:, :2].copy()
        A(pane, "yd_panes")
        bars = [box(.10, spring - sill + math.sqrt(max(ww * ww - x * x, 0)), .12, .01).move((x, sill, -.33)) for x in (-ww * .34, ww * .34)]
        bars += [box(ww * 2, .10, .12, .01).move((0, y, -.33)) for y in np.arange(sill + 1.4, spring + .01, 1.4)]
        bars += [tube([(0, spring, -.30), (ww * math.cos(a), spring + ww * math.sin(a), -.30)], .04, 4) for a in (math.pi / 4, math.pi * 3 / 4)]
        bars += [box(.14, spring - sill, .16, .01).move((sx * (ww - .07), sill, -.30)) for sx in (-1, 1)]
        A(_j(bars), "yd_steelgreen")
        if r is not None:                                         # one or two lights stand open
            for _ in range(int(r.integers(1, 3))):
                cx, cy = (-1.34, 0, 1.34)[int(r.integers(3))], sill + 1.4 * int(r.integers(0, 3)) + .06
                m = _quad((-.62, 0, 0), (.62, 0, 0), (.62, 1.26, 0), (-.62, 1.26, 0))
                m.uv = m.v[:, :2].copy()
                m = _both(m).move(rot=(-26, 0, 0)).move((cx, cy, -.28))
                A(m, "yd_panes")
                A(box(1.2, 1.2, .04, .01).move((cx, cy + .02, -.37)), "yd_dark")
        A(box(hw * 2, .95, .18, .03).move((0, 0, .05)), "yd_stone")
    else:
        dw, dh = 2.8, 6.2
        A(_wallpoly([(-hw, 0), (-dw, 0), (-dw, dh), (dw, dh), (dw, 0), (hw, 0), (hw, EAVE), (-hw, EAVE)]) if kind != "blank" else _wallpoly([(-hw, 0), (hw, 0), (hw, EAVE), (-hw, EAVE)]), "yd_brick")
        if kind != "blank":
            A(_j([box(dw * 2 + .9, .42, .62, .02).move((0, dh - .02, -.25)), box(dw * 2 + .9, .06, .70, .01).move((0, dh + .40, -.25)), box(dw * 2 + .9, .06, .70, .01).move((0, dh - .06, -.25))]), "yd_girder")
            A(many(sphere(.03, 5, 3), [((x, dh + .19, .075), (0, 0, 0), 1.0) for x in np.arange(-dw - .3, dw + .31, .3)]), "yd_rail")
            for sx in (-1, 1):
                A(box(.5, .95, .2, .03).move((sx * (hw - .25 + .0), 0, .05)).move((sx * -(hw - dw - .5) / 2 * 0, 0, 0)), "yd_stone")
                A(box(.16, dh, .16, .02).move((sx * (dw - .0), 0, -.02)), "yd_girder")
        else:
            A(box(hw * 2, .95, .18, .03).move((0, 0, .05)), "yd_stone")
            A(_j([box(hw * 2 - 1.0, .14, .12, .02).move((0, y, .02)) for y in (1.6, 8.9)] + [box(.14, 7.3, .12, .02).move((sx * (hw - .5), 1.6, .02)) for sx in (-1, 1)]), "yd_brick")
    A(box(hw * 2, .26, .22, .03).move((0, 9.25, .03)), "yd_stone")
    A(many(box(.26, .26, .22, .02), [((x, EAVE - .40, .04), (0, 0, 0), 1.0) for x in np.arange(-hw + .2, hw - .1, .52)]), "yd_brick")
    A(box(hw * 2 + 1.1, .16, .34, .02).move((0, EAVE - .14, .06)), "yd_stone")
    if tooth:
        A(_wallpoly([(-BAY / 2, EAVE), (BAY / 2, EAVE), (BAY / 2, EAVE + .45), (-BAY / 2, EAVE + TOOTH)]), "yd_brick")
        ang, Ls = math.degrees(math.atan2(TOOTH - .45, BAY)), math.hypot(BAY, TOOTH - .45)
        A(box(Ls + .2, .14, .70, .02).move((0, -.02, 0)).move(rot=(0, 0, -ang)).move((0, EAVE + (TOOTH + .45) / 2, -.25)), "yd_stone")
        A(box(.7, .34, .7, .03).move((-BAY / 2 + .2, EAVE + TOOTH - .05, -.25)), "yd_stone")
    else:
        A(_wallpoly([(-BAY / 2, EAVE), (BAY / 2, EAVE), (BAY / 2, EAVE + .7), (-BAY / 2, EAVE + .7)]), "yd_brick")
        A(box(BAY, .14, .70, .02).move((0, EAVE + .7, -.25)), "yd_stone")
    pier = [box(1.1, EAVE, .9, .03).move((sx * BAY / 2, 0, -.15)) for sx in (-1,)]
    A(_j(pier), "yd_brick")
    A(_j([box(1.3, 1.0, 1.06, .04).move((-BAY / 2, 0, -.13)), box(1.3, .28, 1.02, .03).move((-BAY / 2, EAVE - .28, -.13)), box(1.22, .18, .98, .03).move((-BAY / 2, 6.3, -.13))]), "yd_stone")
    return out


def _leaf(w, h, wicket=False):
    """one leaf of a sliding works door in its own metres: bottom middle at 0, hangs in the x-y plane"""
    out = []
    m = box(w, h, .09, .01)
    m.uv = np.stack([m.v[:, 0] + m.v[:, 2], m.v[:, 1]], 1)
    out.append((m, "yd_door"))
    fr = [box(w, .16, .05, .008).move((0, y, .06)) for y in (0, h * .46, h - .16)] + [box(.16, h, .05, .008).move((sx * (w / 2 - .08), 0, .06)) for sx in (-1, 1)]
    for sy, y0 in ((1, .16), (-1, h * .46 + .16)):
        Ld = math.hypot(w - .3, h * .46 - .2)
        an = math.degrees(math.atan2(h * .46 - .2, w - .3))
        fr.append(box(Ld, .13, .045, .006).move((0, -.065, 0)).move(rot=(0, 0, sy * an)).move((0, y0 + (h * .46 - .2) / 2 - .02, .06)))
    out.append((_j(fr), "yd_steelgreen"))
    out.append((many(sphere(.022, 5, 3), [((sx * (w / 2 - .08), y, .088), (0, 0, 0), 1.0) for sx in (-1, 1) for y in np.arange(.3, h - .1, .45)]), "yd_rail"))
    gl = _quad((-w / 2 + .3, h - 1.35, .05), (w / 2 - .3, h - 1.35, .05), (w / 2 - .3, h - .3, .05), (-w / 2 + .3, h - .3, .05))
    gl.uv = gl.v[:, :2].copy()
    out.append((gl, "yd_panes"))
    out.append((_j([box(.10, .26, .12, .02).move((sx * (w / 2 - .5), h - .04, .02)) for sx in (-1, 1)] + [cyl(.10, .06, seg=10).move((sx * (w / 2 - .5), h + .24, -.01), (90, 0, 0)) for sx in (-1, 1)]), "yd_plate"))
    if wicket:
        out.append((_j([box(.05, 1.95, .03, .006).move((sx * .42 + .5, .2, .09)) for sx in (-1, 1)] + [box(.89, .05, .03, .006).move((.5, 2.15, .09)), box(.05, .14, .05, .01).move((.80, 1.1, .11))]), "yd_rail"))
    return out


def shop(S, at=(0, 0, WALL_Z), yaw=0, sign="ERECTING SHOP", slogan="SAFETY FIRST", looks=("yardday",)):
    """a long brick factory hall, 68 m long, 30 deep, 10.4 to the eaves, 13.4 to the roof teeth: piers, arched windows with real reveals, two great
    sliding doors, a saw-tooth roof, downpipes, a wall clock, lamps over the doors. `at` is on the ground at the wall face; the wall runs along its own x
    from -44 to +24 and the hall lies behind it (-z); at the +x end a wing with three more windows stands 26 m forward (+z), closing that side of the yard.
    The open door (5.6 wide, 6.2 high, middle at x = -14.25) shows the lit inside, see hall(); the shut one is at x = +11.25.
    sign = the painted board over the open door, slogan = big letters on the blank bay ("" = none). looks = the looks in which the lamps inside shine"""
    _need(S, "yd_brick", "yd_brick_dk", "yd_stone", "yd_panes", "yd_panes_lit", "yd_corr", "yd_door", "yd_plate", "yd_soot", "yd_brick_in", "yd_in_floor")
    with _Put(S, at, yaw, (0, 0, WALL_Z)):
        _shop(S, sign, slogan, looks)


def _shop(S, sign, slogan, looks):
    r = np.random.default_rng(12)
    x0 = WALL_E - BAY * len(BAYS)
    put = lambda m, mat, cx, **k: S.add(m.move((cx, 0, 0)), mat, (0, 0, WALL_Z), **k)
    for k, kind in enumerate(BAYS):
        cx = x0 + BAY * (k + .5)
        for m, mat in _bay(kind, True, r):
            put(m, mat, cx)
        # the roof tooth behind this bay: glass to the west, ribbed iron sloping east
        zb = -30.0
        g = _quad((cx - BAY / 2, EAVE + .45, -.5), (cx - BAY / 2, EAVE + .45, zb), (cx - BAY / 2, EAVE + TOOTH, zb), (cx - BAY / 2, EAVE + TOOTH, -.5))
        g.uv = np.stack([g.v[:, 2], g.v[:, 1]], 1)
        S.add(g.outward((cx, EAVE, -15)), "yd_panes_lit", (0, 0, WALL_Z))
        sl = _quad((cx - BAY / 2, EAVE + TOOTH, -.5), (cx - BAY / 2, EAVE + TOOTH, zb), (cx + BAY / 2, EAVE + .45, zb), (cx + BAY / 2, EAVE + .45, -.5))
        sl.uv = np.stack([sl.v[:, 2], sl.v[:, 0] * 1.06], 1)
        S.add(sl.outward((cx, 0, -15)), "yd_corr", (0, 0, WALL_Z))
    S.add(_j([box(1.1, EAVE + .7, .9, .03).move((WALL_E, 0, -.15)), box(.6, EAVE, 30, .03).move((x0, 0, -15.2))]), "yd_brick", (0, 0, WALL_Z))
    S.add(box(BAY * len(BAYS), .4, 29.6, .02), "yd_dark", ((x0 + WALL_E) / 2, EAVE, WALL_Z - 15.2))        # nothing shows through between the teeth
    for k in range(3):                                            # the east end wall, seen in views of the tail
        for m, mat in _bay("window", False, r):
            S.add(m.move((-(BAY * (k + .5) + .4), 0, 0)).move(rot=(0, 90, 0)), mat, (WALL_E, 0, WALL_Z))
    S.add(box(.6, EAVE, 4.6, .03), "yd_brick", (WALL_E - .3, 0, WALL_Z - 27.9))
    S.add(box(BAY * len(BAYS), EAVE, .5, .03), "yd_brick_dk", ((x0 + WALL_E) / 2, 0, WALL_Z - 30.2))
    # downpipes with hopper heads on every second pier, soot under the sills and copings
    pipes, heads = [], []
    for k in range(0, len(BAYS) + 1, 2):
        x = x0 + BAY * k + .72
        pipes.append(tube([(x, EAVE - .5, .26), (x, .5, .26), (x + .1, .30, .42)], .07, 7))
        heads.append(lathe([(.08, 0), (.17, .26), (.18, .30)], 4).move((x, EAVE - .78, .26), (0, 45, 0)))
        pipes += [box(.22, .05, .06, .01).move((x, y, .22)) for y in (2.2, 5.0, 7.8)]
    S.add(_j(pipes + heads), "yd_plate", (0, 0, WALL_Z))
    for k, kind in enumerate(BAYS):
        cx = x0 + BAY * (k + .5)
        if kind == "window":
            S.add(_quad((cx - 2.4, .1, .012), (cx + 2.4, .1, .012), (cx + 2.4, 2.1, .012), (cx - 2.4, 2.1, .012)), "yd_soot", (0, 0, WALL_Z), shadow=False)
        S.add(_quad((cx - 3.7, 6.2, .012), (cx + 3.7, 6.2, .012), (cx + 3.7, 9.2, .012), (cx - 3.7, 9.2, .012), uv=((0, 0), (1.6, 0), (1.6, 1), (0, 1))), "yd_soot", (0, 0, WALL_Z), shadow=False)
    # ---- the west door stands open: its leaf is parked on the blank bay; inside, a lit hall with a coach being built
    ko, ks = BAYS.index("open"), BAYS.index("shut")
    co, cs = x0 + BAY * (ko + .5), x0 + BAY * (ks + .5)
    S.add(_j([box(12.6, .14, .12, .02).move((co - 3.4, 6.56, .30)), box(6.4, .14, .12, .02).move((cs, 6.56, .30))] + [box(.08, .5, .30, .01).move((x, 6.36, .16)) for x in np.r_[np.arange(co - 9.4, co + 2.9, 1.5), np.arange(cs - 3, cs + 3.1, 1.5)]]), "yd_girder", (0, 0, WALL_Z))
    for m, mat in _leaf(5.9, 6.3):
        S.add(m.move((co - 6.2, .06, .40)), mat, (0, 0, WALL_Z))
    for sx in (-1, 1):
        for m, mat in _leaf(2.95, 6.3, wicket=sx > 0):
            S.add(m.move((cs + sx * 1.56, .06, .40)), mat, (0, 0, WALL_Z))
    S.add(box(.16, 6.2, .05, .01), "yd_glow", (cs, .06, WALL_Z + .34), shadow=False)
    _hall(S, co, looks)
    # words on the wall: a painted board over the open door, big letters on the blank bay
    if sign:
        key = "yd_sign_" + _slug(sign)
        S.mat(key, "#ffffff", T.get(S.texdir, key, T.sign, sign, 1024, 170, "#1d2a24", "#f2ead6", "#f2ead6", .78, None, .3, 71), 1.0, .7)
        S.add(box(5.9, 1.02, .10, .02), "yd_steelgreen", (co, 7.20, WALL_Z + .08))
        S.add(_quad((co - 2.85, 7.26, .14), (co + 2.85, 7.26, .14), (co + 2.85, 8.16, .14), (co - 2.85, 8.16, .14)), key, (0, 0, WALL_Z), shadow=False)
    if slogan:
        cb = x0 + BAY * (BAYS.index("blank") + .5)
        S.add(_quad((cb - 3.0, 7.45, .02), (cb + 3.0, 7.45, .02), (cb + 3.0, 8.55, .02), (cb - 3.0, 8.55, .02)), _words(S, slogan, 1024, 190, "#efe6d2"), (0, 0, WALL_Z), shadow=False)
    # lamps over the doors, a ladder fixed to the wall, a clock
    for cx in (co - 3.4, co + 3.4, cs - 3.4, cs + 3.4):
        S.add(tube([(cx, 6.9, .1), (cx, 7.3, .5), (cx, 7.1, .95)], .025, 5), "yd_dark", (0, 0, WALL_Z))
        S.add(lathe([(.03, .16), (.12, .10), (.30, 0), (.31, -.02), (.27, 0)], 12), "yd_enamel", (cx, 6.9, WALL_Z + .95))
        S.add(sphere(.07, 7, 5), "yd_glow", (cx, 6.86, WALL_Z + .95), shadow=False)
    lx = x0 + BAY * 5 - .95
    S.add(_j([tube([(lx + sx * .22, .9, .16), (lx + sx * .22, EAVE + .3, .16)], .022, 5) for sx in (-1, 1)] + [tube([(lx - .22, y, .16), (lx + .22, y, .16)], .014, 4) for y in np.arange(1.1, EAVE + .2, .34)]), "yd_plate", (0, 0, WALL_Z))
    ck = x0 + BAY * 4
    S.add(_j([cyl(.62, .14, seg=24).move(rot=(90, 0, 0)).move((ck, 7.75, .30))]), "yd_plate", (0, 0, WALL_Z))
    S.add(cyl(.54, .02, seg=24).move(rot=(90, 0, 0)).move((ck, 7.75, .44)), "yd_white", (0, 0, WALL_Z), shadow=False)
    S.line([[(ck, 7.75, .47), (ck + .30, 7.95, .47)], [(ck, 7.75, .47), (ck - .08, 8.17, .47)]] + [[(ck + math.sin(a) * .44, 7.75 + math.cos(a) * .44, .47), (ck + math.sin(a) * .50, 7.75 + math.cos(a) * .50, .47)] for a in np.linspace(0, 6.283, 13)[:-1]], .022, (0, 0, WALL_Z))


def hall(S, at=(0, 0, 0), yaw=0, looks=("yardday",)):
    """the lit inside of a factory hall, to stand behind any open door: 18 m wide, 9.6 high, 21.5 deep, open towards its own +z.
    A railway coach being built (seen from its end), staging, a travelling crane, hanging lamps, tall lit windows at the back; its own warm lamps shine in `looks`.
    `at` is on the ground in the middle of the door, on the outer wall face; the hall begins 0.5 m behind it"""
    _need(S, "yd_brick_in", "yd_in_floor")
    with _Put(S, at, yaw, (0, 0, WALL_Z)):
        _hall(S, 0.0, looks)


def _hall(S, cx, looks):
    z0, z1 = WALL_Z - .5, WALL_Z - 22.0
    fl = _quad((cx - 9, .01, z0), (cx + 9, .01, z0), (cx + 9, .01, z1), (cx - 9, .01, z1))
    fl.uv = fl.v[:, [0, 2]].copy()
    S.add(fl, "yd_in_floor")
    for sx in (-1, 1):
        w = _quad((cx + sx * 9, 0, z0), (cx + sx * 9, 0, z1), (cx + sx * 9, 9.6, z1), (cx + sx * 9, 9.6, z0))
        w.uv = np.stack([w.v[:, 2], w.v[:, 1]], 1)
        S.add(w.outward((cx, 4, (z0 + z1) / 2)).flat() if False else Mesh(w.v, w.i if sx < 0 else w.i[:, ::-1], None, w.uv), "yd_brick_in")
    bk = _quad((cx - 9, 0, z1), (cx + 9, 0, z1), (cx + 9, 9.6, z1), (cx - 9, 9.6, z1))
    bk.uv = bk.v[:, :2].copy()
    S.add(bk, "yd_brick_in")
    S.add(many(_quad((-1.3, 0, 0), (1.3, 0, 0), (1.3, 3.6, 0), (-1.3, 3.6, 0)), [((cx + dx, 3.4, z1 + .05), (0, 0, 0), 1.0) for dx in (-5.5, 0, 5.5)]), "yd_glow", shadow=False)
    S.add(_j([box(.12, 3.6, .08, .01).move((cx + dx + q, 3.4, z1 + .08)) for dx in (-5.5, 0, 5.5) for q in (-.43, .43)] + [box(2.6, .10, .08, .01).move((cx + dx, 3.4 + y, z1 + .08)) for dx in (-5.5, 0, 5.5) for y in (.9, 1.8, 2.7)]), "yd_in_dark")
    S.add(_quad((cx - 9, 9.6, z1), (cx + 9, 9.6, z1), (cx + 9, 9.6, z0), (cx - 9, 9.6, z0)), "yd_in_dark")
    # the coach: we look at its end
    zc = WALL_Z - 6.0
    prof = [(-1.5, 1.25), (1.5, 1.25), (1.5, 3.5), (1.36, 3.92), (.85, 4.22), (0, 4.34), (-.85, 4.22), (-1.36, 3.92), (-1.5, 3.5)]
    S.add(extrude(prof, 14.0), "yd_in_green", (cx, 0, zc - 7.0))
    S.add(_j([box(.86, 2.0, .06, .01).move((cx, 1.30, zc + .03)), box(3.04, .16, .5, .02).move((cx, 1.12, zc - .1))]), "yd_in_dark")
    S.add(many(_quad((-.28, 0, 0), (.28, 0, 0), (.28, .8, 0), (-.28, .8, 0)), [((cx + sx * .95, 2.35, zc + .012), (0, 0, 0), 1.0) for sx in (-1, 1)] + [((cx, 2.45, zc + .07), (0, 0, 0), (.9, .8, 1))]), "yd_glow", shadow=False)
    S.add(_j([box(.08, 2.9, .10, .01).move((cx + sx * 1.46, 1.25, zc + .06)) for sx in (-1, 1)] + [cyl(.16, .3, seg=10).move((cx + sx * .88, 1.02, zc + .05), (90, 0, 0)) for sx in (-1, 1)] + [box(.3, .22, .5, .03).move((cx, .88, zc + .2))] +
              [cyl(.46, .12, seg=16).move((cx + sx * .72, .46, zc - 1.6 - dz), (0, 0, 90)).move((-.06 * sx, 0, 0)) for sx in (-1, 1) for dz in (0, 1.9)] + [box(1.9, .22, 2.9, .04).move((cx, .50, zc - 2.5))]), "yd_in_dark")
    for sx in (-1, 1):                                            # staging along the coach, the crane rails and the crane
        S.add(_j([box(.9, .06, 9.0, .01).move((cx + sx * 2.3, 2.1, zc - 5.2))] + [tube([(cx + sx * q, 0, zc - dz), (cx + sx * q, 2.1, zc - dz)], .04, 5) for q in (1.9, 2.7) for dz in (.9, 3.7, 6.5, 9.3)]), "yd_in_steel")
        S.add(box(.4, .5, 21, .03), "yd_in_steel", (cx + sx * 8.6, 7.2, (z0 + z1) / 2))
    S.add(_j([box(17.2, .7, .45, .03).move((cx, 7.7, zc - 3.4)), box(.9, .5, .9, .04).move((cx + 2.2, 7.25, zc - 3.4))]), "yd_yellow")
    S.add(tube([(cx + 2.2, 7.25, zc - 3.4), (cx + 2.2, 5.3, zc - 3.4)], .02, 4), "yd_chain")
    for dx, dz in ((-4.5, 3.0), (4.5, 3.0), (-4.5, 10.0), (4.5, 10.0), (0, 1.2)):
        p = (cx + dx, 6.6, WALL_Z - dz)
        S.add(tube([(p[0], 9.5, p[2]), p], .012, 4), "yd_in_dark", shadow=False)
        S.add(lathe([(.03, .20), (.14, .14), (.40, 0), (.41, -.02), (.36, 0)], 12), "yd_in_dark", p)
        S.add(sphere(.11, 8, 6), "lamp_on", (p[0], p[1] - .06, p[2]), shadow=False)
    S.lamp((cx, 5.6, WALL_Z - 3.0), "#ffc27a", 9.0, 16.0, tuple(looks))
    S.lamp((cx, 3.0, WALL_Z + 1.2), "#ffc27a", 3.0, 7.0, tuple(looks))


def water_tower(S, at, h=17.0, r=2.9, text="", face=225.0):
    """a riveted water tank on four braced legs: balcony, ladder, riser pipe, conical roof. h = height of the legs, r = radius of the tank; it is h + 7.4 high in all.
    text = letters painted round the tank (none by default); they face the angle `face` (degrees, 0 = +x, 90 = -z)"""
    _need(S, "yd_plate", "yd_tank", "yd_corr_rust")
    g = Grp(S, at)
    legs, rods = [], []
    b0, b1 = 3.6, 2.35
    cor = [(1, 1), (1, -1), (-1, -1), (-1, 1)]
    P_ = lambda k, t: (cor[k][0] * (b0 + (b1 - b0) * t), h * t, cor[k][1] * (b0 + (b1 - b0) * t))
    for k in range(4):
        legs.append(tube([P_(k, 0), P_(k, 1.02)], .17, 7))
        for t in (.02, .34, .67, 1.0):
            legs.append(tube([P_(k, t), P_((k + 1) % 4, t)], .09, 5))
        for t0, t1 in ((.02, .34), (.34, .67), (.67, 1.0)):
            rods += [tube([P_(k, t0), P_((k + 1) % 4, t1)], .03, 4), tube([P_((k + 1) % 4, t0), P_(k, t1)], .03, 4)]
        legs.append(box(.9, .5, .9, .05).move(P_(k, 0)).move((0, -.2, 0)))
    g.add(_j(legs), "yd_girder")
    g.add(_j(rods), "yd_plate")
    g.add(cyl(.34, h - 1.2, seg=10), "yd_plate")
    tank = lathe([(.34, h - 1.7), (1.5, h - 1.35), (2.35, h - .7), (r, h + .2), (r, h + 5.0)], 28)
    g.add(tank, "yd_tank")
    g.add(_j([lathe([(r + .01, y - .05), (r + .05, y), (r + .01, y + .05)], 28) for y in (h + .25, h + 1.8, h + 3.4, h + 4.95)]), "yd_plate")
    g.add(lathe([(r + .22, h + 4.95), (r + .22, h + 5.08), (.20, h + 6.7), (.12, h + 7.3), (.001, h + 7.35)], 28), "yd_corr_rust")
    g.add(sphere(.2, 8, 6), "yd_plate", (0, h + 7.4, 0))
    g.add(lathe([(r, h + .12), (r + 1.0, h + .12), (r + 1.0, h + .22), (r, h + .22)], 28), "yd_plate")
    a = np.linspace(0, 2 * math.pi, 29)
    g.add(_j([tube(np.stack([np.cos(a) * (r + .98), a * 0 + y, np.sin(a) * (r + .98)], 1), .03, 4, caps=False) for y in (h + .75, h + 1.25)] + [tube([(math.cos(q) * (r + .98), h + .2, math.sin(q) * (r + .98)), (math.cos(q) * (r + .98), h + 1.25, math.sin(q) * (r + .98))], .028, 4) for q in a[:-1:2]]), "yd_plate")
    g.add(_j([tube([(b0 + .1 - (b0 - b1) * t0 + sx * .0, h * t0, sx * .22 + b0 - (b0 - b1) * t0 + .0) for t0 in (0, 1.02)], .025, 4) for sx in (-1, 1)]), "yd_plate")
    if not text:
        return
    key = _words(S, text, 1024, 220, "#efe9da")
    f, half = math.radians(face), 1.9 / r
    aa = np.linspace(f - half * 1.25, f + half * 1.25, 12)     # left to right for somebody who looks up at it
    Vv = np.array([[(math.cos(q) * (r + .03), y, -math.sin(q) * (r + .03)) for q in aa] for y in (h + 2.0, h + 3.25)])
    dm = sheet(Vv)
    dm.uv = np.stack([np.tile(np.linspace(0, 1, 12), 2), np.repeat([0., 1.], 12)], 1)
    g.add(dm.outward((0, h + 2.6, 0)), key, shadow=False)


def chimney(S, at, h=42.0, spot="smoke"):
    """a factory chimney: a round brick stack h high (4.2 across at the foot, 2.4 at the head) with iron bands and a corbelled head.
    spot = the name of the standing point at its mouth, the place for smoke (None = none)"""
    _need(S, "yd_brick_dk", "yd_plate")
    S.add(lathe([(2.1, 0), (2.1, 3.0), (1.85, 3.3), (1.75, 3.6), (1.12, h - 2.0), (1.34, h - 1.4), (1.34, h - .7), (1.18, h - .5), (1.18, h)], 20), "yd_brick_dk", at)
    S.add(_j([lathe([(np.interp(y, [3.6, h - 2], [1.75, 1.12]) + .02, y), (np.interp(y, [3.6, h - 2], [1.75, 1.12]) + .05, y + .12), (np.interp(y, [3.6, h - 2], [1.75, 1.12]) + .02, y + .24)], 20) for y in np.arange(7, h - 3, 5.0)]), "yd_plate", at)
    S.add(cyl(1.05, .1, seg=16).move((0, h - .3, 0)), "yd_dark", at)
    if spot:
        S.spot(spot, (at[0], at[1] + h + .5, at[2]))


def hung_sign(S, text, at=(0, 9.55, 0), yaw=0, name="sign", w=7.4, h=1.9, wall=1.45, board="#17324a", ink="#fbf1d6"):
    """a big painted board as moving part `name`: thick planks in a moulded frame with iron straps, w wide and h high, hung on two chains
    from an iron rail that two brackets carry off a wall. `at` is the middle of the rail; the board hangs 0.75 m below it and reads from its own +z;
    the wall is `wall` metres behind the rail (wall = 0: no brackets, hang the rail on something else). The part's zero is on the rail, so rot x swings the board"""
    _need(S, "yd_plate")
    with _Put(S, at, yaw):
        _hung_sign(S, text, name, w, h, wall, board, ink)


def _hung_sign(S, text, name, w, h, wall, board, ink):
    cx, ry, cz = 0.0, 0.0, 0.0
    t = .13
    top = -.75                                                    # the board's upper edge, below the rail
    S.node(name, (0, 0, 0), (0, 0, 0))
    A = lambda m, mat, **k: S.add(m, mat, node=name, **k)
    rows = 5
    pl = _j([box(w, h / rows - .012, t, .012).move((.012 * ((k * 7) % 3 - 1), top - h + k * h / rows + .006, 0)) for k in range(rows)])
    pl.uv = np.stack([pl.v[:, 0], pl.v[:, 1] + pl.v[:, 2]], 1)
    A(pl, "wood_dark")
    fw, fh = w - .26, h - .26
    if text:
        key = "yd_board_%s_%s%s" % (_slug(text), board[1:], ink[1:])
        S.mat(key, "#ffffff", T.get(S.texdir, key, T.sign, text, 2048, max(128, int(round(2048 * fh / fw / 128.0)) * 128), board, ink, ink, .70, None, .22, 39), 1.0, .55, bump=.25)
        A(_quad((-fw / 2, top - h / 2 - fh / 2, t / 2 + .006), (fw / 2, top - h / 2 - fh / 2, t / 2 + .006), (fw / 2, top - h / 2 + fh / 2, t / 2 + .006), (-fw / 2, top - h / 2 + fh / 2, t / 2 + .006)), key, shadow=False)
    fr = [box(w + .22, .17, t + .12, .03).move((0, y, 0)) for y in (top - .06, top - h - .11)] + [box(.17, h + .10, t + .12, .03).move((sx * (w / 2 + .025), top - h - .05, 0)) for sx in (-1, 1)]
    A(_j(fr), "yd_paint_cream")
    hx = w * .3716                                                # the chains hang this far from the middle
    A(_j([box(.11, h + .30, .03, .008).move((sx * hx, top - h - .15, t / 2 + .075)) for sx in (-1, 1)] + [box(.11, .03, t + .20, .008).move((sx * hx, top + .14, 0)) for sx in (-1, 1)] +
         [box(w * .96, .10, .05, .01).move((0, top - h * q, -t / 2 - .03)) for q in (.25, .75)]), "yd_plate")
    A(many(sphere(.035, 6, 4), [((sx * hx, top - h * q, t / 2 + .10), (0, 0, 0), (1, 1, .6)) for sx in (-1, 1) for q in (.06, .5, .94)]), "yd_rail")
    lk = []                                                       # the chains: links turned a quarter turn each
    for sx in (-1, 1):
        ys = np.arange(top + .17, -.03, .085)
        for k, y in enumerate(ys):
            a = np.linspace(0, 2 * math.pi, 9)
            ring = np.stack([np.cos(a) * .034, np.sin(a) * .058, a * 0], 1)
            lk.append(tube(ring, .011, 4, caps=False).move((sx * hx, y + .03, 0), (0, 90 * (k % 2), 0)))
    A(_j(lk), "yd_chain")
    A(_j([tube([(sx * hx + math.cos(q) * .06, math.sin(q) * .06, 0) for q in np.linspace(0, 2 * math.pi, 9)], .014, 4, caps=False) for sx in (-1, 1)]), "yd_plate")
    # fixed to the wall: the rail and its two brackets
    wz, rl, bx = cz - wall, w / 2 + .9, w / 2 + .55
    S.add(tube([(cx - rl, ry, cz), (cx + rl, ry, cz)], .045, 8), "yd_plate")
    S.add(_j([sphere(.08, 8, 6).move((cx + sx * rl, ry, cz)) for sx in (-1, 1)]), "yd_plate")
    if not wall:
        return
    br = []
    for sx in (-1, 1):
        x = cx + sx * bx
        br += [box(.09, .12, cz - wz + .25, .01).move((x, ry - .17, (cz + wz) / 2 + .1)), tube([(x, ry - 1.55, wz), (x, ry - .15, cz - .1)], .035, 6), box(.30, 2.0, .05, .01).move((x, ry - 1.75, wz - .02)),
               tube([(x, ry + 1.2, wz), (x, ry - .05, cz + .22)], .012, 4)]
        br += [tube([(x + math.cos(q) * .07, ry + math.sin(q) * .07 - .0, cz) for q in np.linspace(0, 2 * math.pi, 9)], .02, 4, caps=False).move(rot=(0, 0, 0))]
    S.add(_j(br), "yd_girder")
    S.add(many(sphere(.03, 5, 3), [((cx + sx * bx + q, ry - 1.75 + y, wz + .03), (0, 0, 0), 1.0) for sx in (-1, 1) for q in (-.09, .09) for y in (.2, 1.0, 1.8)]), "yd_rail", shadow=False)


def far_block(S, x, z, w, d, h, mat="yd_far_a", r=None, yaw=0.0, roof=True):
    """one far building for the background: a block w wide, d deep, h high with painted rows of windows; sometimes a set-back top or a tank on the roof.
    mat: yd_far_a, yd_far_b, yd_far_c (three wall colours). r = a numpy random generator, or None"""
    _need(S, mat)
    r = r if r is not None else np.random.default_rng(int(abs(x) * 7 + abs(z) * 13))
    m = box(w, h, d, .1)
    m.uv = np.stack([np.where(np.abs(m.n[:, 0]) > .5, m.v[:, 2], m.v[:, 0]), m.v[:, 1]], 1)
    S.add(m, mat, (x, 0, z), (0, yaw, 0), shadow=False)
    if roof:
        q = r.random()
        if q < .35:
            m2 = box(w * .6, h * .28, d * .6, .1)
            m2.uv = np.stack([np.where(np.abs(m2.n[:, 0]) > .5, m2.v[:, 2], m2.v[:, 0]), m2.v[:, 1]], 1)
            S.add(m2, mat, (x, h, z), (0, yaw, 0), shadow=False)
            if r.random() < .5:
                S.add(lathe([(w * .12, 0), (.1, w * .5)], 6), "yd_far_d", (x, h * 1.28, z), shadow=False)
        elif q < .7:
            S.add(_j([cyl(w * .11, w * .16, seg=8).move((w * .2, w * .12, 0)), lathe([(w * .125, 0), (.05, w * .07)], 8).move((w * .2, w * .28, 0))] + [tube([(w * .2 + sx * w * .08, 0, sz * w * .08), (w * .2 + sx * w * .08, w * .12, sz * w * .08)], .12, 4) for sx in (-1, 1) for sz in (-1, 1)]), "yd_far_d", (x, h, z), shadow=False)


def skyline(S, seed=5):
    """a big city far behind everything, in haze, all round the place 150 to 400 m away: blocks, towers, stacks, a gas holder, a grain elevator.
    The strip in front (z = -20 to 60, x within 120) stays free"""
    _need(S, "yd_far_a", "yd_far_b", "yd_far_c")
    r = np.random.default_rng(seed)
    ms = ("yd_far_a", "yd_far_b", "yd_far_c")
    for k in range(90):                                           # two rings of blocks
        a = r.uniform(0, 2 * math.pi)
        d = r.uniform(150, 250) if k < 50 else r.uniform(260, 400)
        h = r.uniform(12, 34) if k < 50 else r.uniform(30, 120) * (1.0 if abs(math.sin(a + .9)) > .4 else .5)
        w = r.uniform(14, 34)
        x, z = math.cos(a) * d, math.sin(a) * d
        if -20 < z < 60 and abs(x) < 120:
            continue
        far_block(S, x, z, w, r.uniform(12, 26), h, ms[k % 3], r, r.uniform(-12, 12))
    st = []
    for k in range(16):                                           # works stacks on the horizon
        a, d = r.uniform(0, 2 * math.pi), r.uniform(170, 330)
        if -10 < math.sin(a) * d < 50 and abs(math.cos(a) * d) < 100:
            continue
        st.append(lathe([(2.2, 0), (1.2, r.uniform(40, 70))], 8).move((math.cos(a) * d, 0, math.sin(a) * d)))
    S.add(_j(st), "yd_far_d", shadow=False)
    gx, gz = -150, -150                                           # a gas holder in its guide frame
    S.add(cyl(22, 26, seg=24), "yd_far_b", (gx, 0, gz), shadow=False)
    S.add(_j([tube([(gx + math.cos(a) * 23, 0, gz + math.sin(a) * 23), (gx + math.cos(a) * 23, 38, gz + math.sin(a) * 23)], .5, 4) for a in np.linspace(0, 6.283, 13)[:-1]] +
             [tube([(gx + math.cos(a) * 23, y, gz + math.sin(a) * 23) for a in np.linspace(0, 6.283, 25)], .35, 4, caps=False) for y in (20, 38)]), "yd_far_d", shadow=False)
    ex, ez = 190, -120                                            # a grain elevator: a row of silos under a head house
    S.add(many(cyl(7, 34, seg=12), [((ex + k * 13.5, 0, ez + sz * 7), (0, 0, 0), 1.0) for k in range(6) for sz in (-1, 1)]), "yd_far_a", shadow=False)
    far_block(S, ex + 34, ez, 80, 12, 44, "yd_far_c", r, 0, False)
    far_block(S, ex - 4, ez, 14, 16, 62, "yd_far_c", r, 0, False)


# ---------------------------------------------------------------- factoryyard
CRATES = ("THIS SIDE UP", "FRAGILE", "ENGINE")


def factoryyard(S):
    """the concrete apron of a big factory on a warm afternoon, the giant snow car standing in front of the brick hall. See the top of this file for
    its settings, moving parts, standing points and camera positions"""
    O._base(S, ("yardday",), [-44, 44, .25, 46, -6.6, 40])
    K.clouds(S, 5, ((300, 13, 9, 60), (340, 25, 7, 78)))
    mats(S)
    out = set(_opt(S, "without", ()))
    r = np.random.default_rng(SEED)
    # ---- ground: cinders far out, the concrete apron, rails set flush in it, a wagon turntable
    gd = sheet(np.array([[[x, -.03, z] for x in (-500, 500)] for z in (-500, 500)]), flip=True)
    gd.uv = gd.v[:, [0, 2]].copy()
    S.add(gd, "yd_cinder")
    ap = _grid(-48, 48, -7.6, 24, 4.0, lambda x, z: x * 0)
    S.add(ap, "yd_apron")
    S.add(_j([box(96.6, .20, .30, .03).move((0, -.17, 24.1)), box(.30, .20, 31.9, .03).move((-48.1, -.17, 8.2)), box(.30, .20, 31.9, .03).move((48.1, -.17, 8.2))]), "yd_stone")
    TA = 10.6                                                     # the track along the yard
    kd = BAYS.index("open")
    xd = WALL_E - BAY * len(BAYS) + BAY * (kd + .5)
    rails, groove = [], []
    for s_ in (-1, 1):
        rails.append(box(140, .012, .075, .003).move((0, 0, TA + s_ * .7175)))
        groove.append(box(140, .003, .06, .001).move((0, .0005, TA + s_ * .7175 - s_ * .075)))
        rails.append(box(.075, .012, TA + 21.5, .003).move((xd + s_ * .7175, 0, (TA - 21.5) / 2 + 1.0)))
        groove.append(box(.06, .003, TA + 21.5, .001).move((xd + s_ * .7175 - s_ * .075, .0005, (TA - 21.5) / 2 + 1.0)))
    S.add(_j(rails), "yd_rail", shadow=False)
    S.add(_j(groove), "yd_dark", shadow=False)
    S.add(cyl(2.35, .014, seg=40), "wood_grey", (xd, 0, TA), shadow=False)
    S.add(lathe([(2.35, .0), (2.35, .018), (2.50, .018), (2.50, 0)], 40), "yd_plate", (xd, 0, TA), shadow=False)
    S.add(_j([box(4.7, .020, .075, .003).move((0, 0, s_ * .7175)) for s_ in (-1, 1)]), "yd_rail", (xd, 0, TA), shadow=False)
    S.add(many(cyl(.33, .008, seg=14), [((x, .002, z), (0, 0, 0), 1.0) for x, z in ((6.2, 12.6), (-21.5, 5.4), (17.5, -3.0))]), "yd_plate", shadow=False)
    S.add(many(box(.62, .008, .42, .003), [((x, .002, z), (0, a, 0), 1.0) for x, z, a in ((-4.0, 13.4, 0), (11.0, 8.4, 0), (-26, 14, 90))]), "yd_dark", shadow=False)
    # ---- the hall, the city, the rest of the factory
    shop(S, sign=_opt(S, "shop_sign", "ERECTING SHOP"), slogan=_opt(S, "slogan", "SAFETY FIRST"))
    if _opt(S, "sign", "WORKS YARD"):
        hung_sign(S, _opt(S, "sign", "WORKS YARD"), SIGN["pos"], 0, "sign")
    skyline(S)
    chimney(S, (-34.0, 0, -46.0))
    water_tower(S, (32.5, 0, -15.0), text=_opt(S, "tank", "CAR WORKS"))
    _surround(S, r)
    # ---- the car, the biplane and its skids, the loose tyre
    pts = None
    if "car" not in out:
        pts = car(S, "sc", (0, 0, 0), (0, 0, 0), **dict(_opt(S, "car", None) or {}))
        if "skids" not in out:
            skids(S)
        if "plane" not in out:
            plane(S, "plane", PLANE["ground"]["pos"], PLANE["ground"]["rot"], **dict(_opt(S, "plane", None) or {}))
            # the bridle it hangs on: from both wheels' axles to a ring on the winch rope in front of it
            ring_ = (2.35, .20, 0)
            S.add(_j([tube([(1.25, .36, sz * .93), (1.8, .30, sz * .45), ring_], .032, 6) for sz in (-1, 1)] + [tube([ring_, (2.9, .19, 0)], .040, 7)]), "rope", node="plane")
            a_ = np.linspace(0, 2 * np.pi, 15)
            S.add(tube(np.stack([ring_[0] + np.cos(a_) * .09, ring_[1] + a_ * 0, np.sin(a_) * .09], 1), .022, 6, caps=False), "yd_plate", node="plane")
    if "tyres" not in out:
        wheel(S, (TYRE_START["pos"][0], 0, TYRE_START["pos"][2]), TYRE_START["rot"][1], "tyre")
        for k, (x, lean) in enumerate(((12.4, 15.0), (14.35, -15.0))):  # the two spares lean together
            for m, mat in tyre_parts(36):
                S.add(m.move(rot=(0, 90, 0)).move((0, 1.5, 0)).move(rot=(0, 0, -lean)), mat, (x + (1.5 * math.sin(math.radians(lean))) * 0, -.02, -3.6), (0, 8, 0))
        S.add(_j([box(.5, .18, 1.6, .03).move((x, 0, -3.6), (0, 8, 0)) for x in (12.2, 14.55)]), "wood_dark")
    _yard_things(S, pts, r, out)
    # ---- standing points
    if pts:
        S.spot("door", (pts["door"][0], 0, pts["door"][2] + .35))
        S.spot("rungs", (pts["ladder"][0], 0, pts["ladder"][2] + .6))
        S.spot("crank_man", (pts["crank"][0] - .15, pts["pad"][1], pts["crank"][2] + .75))
    S.spot("front", (9.5, 0, 2.0))
    S.spot("yard", (2.0, 0, 6.0))
    S.spot("roll0", (9.9, 0, 6.2))
    S.spot("roll1", (8.2, 0, 6.5))
    S.spot("bench", (-2.3, 0, 10.1))
    S.spot("tail", (-9.2, 0, 4.4))
    S.spot("skid_foot", (-17.6, 0, 3.0))
    S.spot("plans", (.3, 0, 7.2))


def skids(S, at=(0, 0, 0), yaw=0, towline=True):
    """a timber ramp for loading the biplane on the snow car: two runways with a middle board, 9.25 m along and 3.6 m up (21.3 degrees),
    on three braced trestles, with spare baulks and a coil of rope at its foot. In its own metres the car stands at the zero, nose to +x: the foot of
    the ramp is at x = -16.2 on the ground, its top at x = -6.95, y = 3.6, just behind the car's roof pad. See skid_pos() for the way up.
    towline = the winch rope as moving part `towline`, from the winch on the roof over the roller at the tail and down the ramp"""
    _need(S, "yd_plate")
    with _Put(S, at, yaw):
        _skids(S, towline)


def _skids(S, towline):
    (x0, y0), (x1, y1) = SKID_FOOT, SKID_TOP
    Ls, ang = math.hypot(x1 - x0, y1 - y0), math.degrees(math.atan2(y1 - y0, x1 - x0))
    g = Grp(S, (x0, y0, 0))
    run = []
    for sz in (-.86, .86):
        run.append(box(Ls + .5, .10, .46, .01).move((Ls / 2 - .1, -.11, sz)))
        run += [box(Ls + .5, .11, .06, .008).move((Ls / 2 - .1, -.01, sz + q)) for q in (-.24, .24)]
    run.append(box(Ls + .5, .07, .30, .01).move((Ls / 2 - .1, -.10, 0)))
    m = _j(run)
    m.uv = np.stack([m.v[:, 0], m.v[:, 2] + m.v[:, 1]], 1)
    g.add(m.move(rot=(0, 0, ang)), "wood")
    g.add(many(box(.12, .12, 2.5, .01), [((s_ * math.cos(math.radians(ang)), s_ * math.sin(math.radians(ang)) - .20, 0), (0, 0, ang), 1.0) for s_ in np.arange(.8, Ls, 1.25)]), "wood_dark")
    g.add(many(sphere(.022, 5, 3), [((s_ * math.cos(math.radians(ang)) + .0, s_ * math.sin(math.radians(ang)) + .012, sz), (0, 0, 0), 1.0) for s_ in np.arange(.8, Ls, 1.25) for sz in (-1.06, -.66, .66, 1.06)]), "yd_rail", shadow=False)
    bents = []
    for xx in (x0 + 2.9, x0 + 5.3, x0 + 7.6):
        hh = (xx - x0) * math.tan(math.radians(ang)) - .30
        b = [tube([(xx - x0, hh, sz * 1.15), (xx - x0, 0, sz * 1.55)], .075, 6) for sz in (-1, 1)]
        b += [box(.16, .16, 2.9, .01).move((xx - x0, hh - .08, 0)), box(.14, .12, 3.4, .01).move((xx - x0, .0, 0)), tube([(xx - x0, hh * .92, -1.1), (xx - x0, .12, 1.45)], .04, 5), tube([(xx - x0, hh * .92, 1.1), (xx - x0, .12, -1.45)], .04, 5)]
        bents += b
    g.add(_j(bents), "wood_dark")
    g.add(_j([tube([(2.9, 2.9 * math.tan(math.radians(ang)) - .4, sz * 1.2), (5.3, .12, sz * 1.5)], .04, 5) for sz in (-1, 1)] + [tube([(5.3, 5.3 * math.tan(math.radians(ang)) - .4, sz * 1.2), (7.6, .12, sz * 1.5)], .04, 5) for sz in (-1, 1)]), "wood_dark")
    g.add(_j([box(.9, .12, .5, .01).move((-.25, -.01, sz), (0, 0, 8)) for sz in (-.86, .86)]), "wood")       # run-on wedges at the foot
    g.add(_j([box(.10, .5, .10, .01).move((Ls * math.cos(math.radians(ang)) - .10, Ls * math.sin(math.radians(ang)) - .52, sz)) for sz in (-1.12, -.6, .6, 1.12)]), "yd_plate")
    S.add(many(box(1.9, .16, .24, .012), [((x0 - 1.4 + .1 * k, .0 + .17 * (k // 3), 3.0 + .27 * (k % 3) + .03 * (k // 3)), (0, 3 * (k % 2) - 1, 0), 1.0) for k in range(8)]), "wood_dark")
    S.add(tube(sag((x0 - .2, .08, 2.2), (x0 + 3.8, .06, 2.7), .0, 6), .03, 5), "rope")
    P.coil(S, (x0 + 4.2, 0, 2.9), .36, 4)
    if not towline:
        return
    up = (y1 - y0) / (x1 - x0)
    S.node("towline", (0, 0, 0))
    S.add(tube([(-.18, C.PAD_TOP + .055, .02), (-4.95, C.PAD_TOP + .085, .0), (x1 + .10, y1 + .16, 0), (x1 - 1.2, y1 - 1.2 * up + .17, 0), (x0 + 3.0, y0 + 3.0 * up + .17, 0)], .040, 8), "rope", node="towline")
    S.add(_j([cyl(.10, .16, seg=12).move((0, -.08, 0)).move(rot=(90, 0, 0)).move((-4.95, C.PAD_TOP + .02, 0))]), "yd_plate", node="towline")


def _yard_things(S, pts, r, out=()):
    """everything on the apron round the car. Kept clear: z = 4 to 6.5 for x = -8 to 9, and the tyre lane from (9, 6) to (3, 3)"""
    g0 = Grp(S)
    cr = list(_opt(S, "crates", CRATES)) + [None] * 3
    if pts:
        # the tall ladder against the side at x = 4.5 and a staging of trestles and planks at the nose
        # it stands against the side wall (z 2.30, upright up to y 3.1) and ends just above the place where it touches it
        lz0, ltop = LADDER_Z, (3.05, 2.37)
        Ll = 3.42
        lean = math.degrees(math.atan2(lz0 - ltop[1], ltop[0]))
        S.add(ladder_mesh(Ll, .48, 13).move(rot=(-lean, 0, 0)), "wood", (4.5, 0, lz0))
        fy = 2.2
        S.spot("ladder_top", (4.5, fy, lz0 - (lz0 - ltop[1]) * fy / ltop[0] + .04))
        S.spot("ladder", (5.35, 0, 3.75))
        S.add(_j([trestle(2.1, 1.0, .46).move((5.75, 0, 2.2 + .0), (0, 0, 0)), trestle(2.1, 1.0, .46).move((7.25, 0, 1.75), (0, 0, 0))]), "wood_dark", (0, 0, 0))
        pl = _j([box(2.3, .05, .28, .008).move((6.5, 2.10 + .002 * k, 1.62 + .29 * k), (0, -16.5, 0)) for k in range(3)])
        S.add(pl, "wood")
        S.spot("staging", (6.5, 2.15, 2.05))
        tin(g0, (6.1, 2.15, 2.35), 1.0, "yd_paint_red", 20, False)
        tin(g0, (6.95, 2.15, 1.9), .9)
        # red lead and cream paint at the foot of the ladder
        for k, (x, z, s_, p_) in enumerate(((3.75, 3.3, 1.0, "yd_paint_red"), (3.52, 3.52, .85, None), (5.5, 2.9, 1.1, "yd_paint_cream"), (5.75, 3.12, .8, None), (3.95, 3.62, .8, None))):
            tin(g0, (x, 0, z), s_, p_, k * 40, p_ is None)
        S.add(_lay(.9, .7, .006), "yd_stain0", (3.7, 0, 3.45), (0, 30, 0), shadow=False)
        for hub in ("hubFR", "hubRR"):                             # chocks under the wheels
            hx_ = pts[hub][0]
            S.add(_j([extrude([(0, 0), (.55, 0), (0, .32)], .5).move((hx_ + sx * 1.02, 0, 2.05), (0, 0 if sx > 0 else 180, 0)) for sx in (-1, 1)]), "wood_dark")
    if "clutter" in out:
        if "leaves" not in out:
            _yard_floor(S, r)
        return
    # a rivet bucket, the forge
    forge(g0, (1.2, 0, 7.5), 30)
    bucket(g0, (1.9, 0, 7.75), "yd_dark", 1.0)
    # the fitter's bench and the drawings west of the middle, both outside the walking strip
    workbench(g0, (-2.3, 0, 11.0), 0)
    easel(g0, (-4.75, 0, 11.7), 14)
    # packing cases, oil drums, a hand truck
    crate(g0, (-6.6, 0, 8.3), 1.7, 1.1, 1.1, 8, text=cr[0])
    crate(g0, (-6.75, 1.1, 8.35), 1.1, .7, .9, -6, mat="wood_grey")
    crate(g0, (-5.25, 0, 8.9), .9, .8, .8, 24, mat="wood_grey", text=cr[1])
    crate(g0, (-8.3, 0, 8.6), 1.2, .9, 1.0, -14)
    hand_truck(g0, (-7.9, 0, 7.75), 80)
    for k, (x, z, mt) in enumerate(((7.2, 8.3, "yd_drum_r"), (7.86, 8.42, "yd_drum_k"), (7.5, 8.95, "yd_drum_g"), (8.2, 9.05, "yd_drum_r"), (6.5, 8.8, "yd_drum_b"))):
        drum(g0, (x, 0, z), mt, k * 50)
    drum(g0, (9.3, 0, 8.6), "yd_drum_k", 28, lying=True)
    S.add(_lay(1.9, 1.5, .006), "yd_stain0", (9.0, 0, 9.3), (0, 50, 0), shadow=False)
    for x, z, mt in ((-12.6, -6.2, "yd_drum_g"), (-11.9, -6.3, "yd_drum_r"), (16.9, -6.2, "yd_drum_k"), (17.6, -6.35, "yd_drum_k"), (17.2, -5.6, "yd_drum_b"), (3.2, -6.3, "yd_drum_r")):
        drum(g0, (x, 0, z), mt)
    # welding set in front of the nose, its hoses running to the car
    weld_cart(g0, (11.6, 0, 3.6), 196)
    # the chain hoist on its gantry near the tail, a crated engine under the hook
    gantry(g0, (-11.6, 0, 8.9), 0)
    crate(g0, (-10.9, 0, 8.9), 1.3, 1.0, 1.0, 4, mat="wood_grey", text=cr[2])
    S.add(_j([tube([(-10.9 + sx * .5, 1.0, 8.9 + sz * .4), (-10.9, 1.9, 8.9)], .012, 4) for sx in (-1, 1) for sz in (-1, 1)]), "yd_chain", shadow=False)
    # between the car and the wall: timber, a second ladder lying down, buckets, a broom, sawhorses with a plank
    S.add(many(box(4.2, .14, .28, .012), [((-1.0 + .12 * (k % 3), .15 * (k // 4), -5.9 + .30 * (k % 4)), (0, 1.5 * (k % 3) - 1, 0), 1.0) for k in range(11)]), "wood")
    S.add(ladder_mesh(3.6, .44, 11).move(rot=(90, 0, 0)).move(rot=(0, 96, 0)), "wood", (6.4, .06, -5.4))
    S.add(_j([trestle(.8, .9, .36).move((x, 0, -4.6)) for x in (8.6, 10.4)]), "wood_dark")
    S.add(box(2.6, .05, .3, .008).move((9.5, .80, -4.6)), "wood")
    bucket(g0, (9.2, .85, -4.6), "yd_tin", 1.0, "yd_paint_cream")
    bucket(g0, (-4.9, 0, -4.4), "yd_tin", 1.0)
    S.add(_j([tube([(-5.4, 0, -6.6), (-5.45, 1.55, -7.0)], .016, 5), box(.34, .16, .07, .02).move((-5.4, 0, -6.6))]), "wood_dark")
    # fire buckets on the wall, a hose reel
    for k, x in enumerate((-9.4, -8.9, 15.9)):
        bucket(g0, (x, 1.25, WALL_Z + .55), "yd_drum_r", 1.0)
        S.add(box(.05, .05, .5, .01), "yd_plate", (x, 1.56, WALL_Z + .3))
    S.add(_j([lathe([(.06, -.1), (.40, -.1), (.42, -.07), (.42, .07), (.40, .1), (.06, .1)], 16).move(rot=(90, 0, 0))]), "yd_hose_r", (-1.5, 1.4, WALL_Z + .5))
    S.add(tube([(-1.5, 1.0, WALL_Z + .5), (-1.4, .05, WALL_Z + .8), (-.2, .04, WALL_Z + 1.3), (1.0, .04, WALL_Z + 1.0)], .03, 5), "yd_hose_r", shadow=False)
    # a long air hose across the yard, chains, scattered rivets and bolts, chocks under the wheels
    hp = [(-3.0, .03, 9.2), (-1.5, .03, 9.9), (.5, .03, 9.6), (2.4, .03, 10.4), (4.6, .03, 9.8), (6.0, .03, 10.3)]
    hq = np.linspace(0, len(hp) - 1, 60)                             # it lies in lazy bends
    from scipy.interpolate import CubicSpline
    S.add(tube(list(CubicSpline(np.arange(len(hp)), np.array(hp))(hq)), .022, 6), "yd_hose_k", shadow=False)
    pp = np.array([(r.uniform(2.6, 6.2), .012, r.uniform(2.6, 3.9)) for _ in range(70)] + [(r.uniform(-4.6, -2.0), .012, r.uniform(7.2, 7.7)) for _ in range(40)] + [(r.uniform(.6, 2.2), .012, r.uniform(7.0, 8.2)) for _ in range(40)])
    S.add(many(sphere(.016, 5, 3), [(p, (0, 0, 0), (1, .7, 1)) for p in pp[::2]]), "yd_rail", shadow=False)
    S.add(many(cyl(.008, .05, seg=5), [(p, (90, r.uniform(0, 360), 0), 1.0) for p in pp[1::2]]), "yd_plate", shadow=False)
    if "leaves" not in out:
        _yard_floor(S, r)


def _yard_floor(S, r):
    """puddles and stains on the concrete, leaves blown into the corners"""
    for k, (x, z, w) in enumerate(((2.4, 11.6, 1.2), (-7.6, 11.9, .9), (10.8, 6.9, .8), (-14.5, 5.6, 1.1), (15.5, 11.5, 1.3), (-2.2, 5.2, .5), (5.6, 14.6, 1.0), (-20, 12, 1.4))):
        S.add(_lay(w * 3.4, w * 2.4, .004), "yd_stain1", (x, 0, z), (0, 37 * k, 0), shadow=False)
        P.puddle(S, (x, -.004, z), w * .62, 20 + k)
    for k in range(26):
        x, z = r.uniform(-30, 30), r.uniform(-5.5, 20)
        if abs(x) < 7.5 and abs(z) < 3.2:
            continue
        w = r.uniform(.6, 2.6)
        S.add(_lay(w, w * r.uniform(.6, 1.0), .005 + .0004 * k), "yd_stain%d" % (k % 3), (x, 0, z), (0, r.uniform(0, 360), 0), shadow=False)
    lv = [(r.uniform(-40, 23), 0, WALL_Z + .22 + abs(r.normal(0, .5))) for _ in range(520)] + [(r.uniform(-30, 30), 0, r.uniform(-6, 22)) for _ in range(380)]
    lv += [(x + r.normal(0, .5), 0, z + r.normal(0, .4)) for x, z in ((-6.6, 9.3), (7.5, 9.5), (-11.5, 10.0), (-17, 3.4), (13.4, -2.4), (-3.3, 8.7)) for _ in range(46)]
    _scatter(S, [p for p in lv if not (abs(p[0]) < 7.2 and abs(p[2]) < 2.9)], ("yd_leaf_a", "yd_leaf_b", "yd_leaf_c", "yd_leaf_d"), 5, .075)
    for k, (x, z, w) in enumerate(((-30, -6.3, 5.0), (-9, -6.4, 4.0), (8.0, -6.5, 3.6), (20, -6.3, 4.4), (-17.5, 13.5, 3.2), (13, 13.0, 3.0))):
        S.add(_lay(w, 1.6 if z < 0 else w * .7, .007), "yd_litter" if k % 2 else "yd_litter2", (x, 0, z), (0, 0 if z < 0 else 30 * k, 0), shadow=False)


def board_fence(S, at, length=20.0, yaw=0, h=2.5):
    """a tall tarred board fence, `length` metres along its own x with `at` at its middle, h high: boards, a post every 3.2 m and two rails on its own -z side"""
    _need(S, "yd_door")
    g = Grp(_grp(S).S, _grp(S).world(at), _grp(S).yaw + yaw)
    fm = box(length, h, .08, .01)
    fm.uv = np.stack([fm.v[:, 0] + fm.v[:, 2], fm.v[:, 1]], 1)
    g.add(fm, "yd_door")
    g.add(many(box(.16, h + .3, .16, .01), [((x, 0, -.1), (0, 0, 0), 1.0) for x in np.arange(-length / 2, length / 2 + .1, 3.2)]), "wood_dark")
    g.add(_j([box(length, .12, .06, .01).move((0, y, -.07)) for y in (h * .2, h * .76)]), "wood_dark")


def timber_stack(S, at, yaw=0, n=6, rows=4, length=6.0, seed=1):
    """sawn baulks stacked on two bearers: n side by side, `rows` high, each `length` long along its own x (0.32 wide, 0.22 thick)"""
    _need(S)
    r = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    g = Grp(_grp(S).S, _grp(S).world(at), _grp(S).yaw + yaw)
    tm = _j([box(length, .22, .32, .012).move((r.uniform(-.1, .1), .24 * j + .12, (i - n / 2) * .36), (0, r.uniform(-1, 1), 0)) for j in range(rows) for i in range(n)])
    tm.uv = np.stack([tm.v[:, 0], tm.v[:, 2] + tm.v[:, 1]], 1)
    g.add(tm, "wood")
    g.add(many(box(.14, .12, n * .4, .01), [((dx, 0, 0), (0, 0, 0), 1.0) for dx in (-length * .367, length * .367)]), "wood_dark")


def _surround(S, r):
    """what stands round the apron: a board fence and street houses to the south, wagons and a yard crane to the east, the power house, stacks of timber and steel to the west"""
    # south: tarred board fence with posts and telegraph poles, a row of brick houses behind it
    fz = 24.6
    board_fence(S, (10, 0, fz), 160)
    L.telegraph(S, [(x, 0, fz - 1.4) for x in range(-66, 91, 22)], 8.6, 0, drop=.7)
    for k, x in enumerate(np.arange(-64, 90, 17.0)):
        w, h = r.uniform(12, 16), r.uniform(9, 17)
        far_block(S, x + r.uniform(-2, 2), fz + 16 + r.uniform(0, 6), w, 12, h, ("yd_far_c", "yd_far_a", "yd_far_b")[k % 3], r, 0)
    for k, (x, z, hh, seed) in enumerate(((-26, fz + 4.5, 8.5, 3), (22, fz + 5.5, 9.5, 5), (-48, fz + 6, 7.5, 7), (46, fz + 4.8, 8.0, 9))):
        P.tree(S, (x, 0, z), hh, seed, 90)
    # east: two coaches on the yard track, a yard crane on its runway, a long car shed
    V.wagon(S, (31.0, 0, 10.6), 0, "coach", "#3d5a44")
    V.wagon(S, (42.2, 0, 10.6), 0, "goods", "#7a3a2a")
    cr = []
    for x in (36.0, 46.0, 56.0):
        for z in (-5.0, 22.0):
            cr += [tube([(x - .6, 0, z), (x, 8.0, z)], .16, 5), tube([(x + .6, 0, z), (x, 8.0, z)], .16, 5), tube([(x - .4, 2.8, z), (x + .4, 2.8, z)], .09, 4), tube([(x - .2, 5.6, z), (x + .2, 5.6, z)], .09, 4)]
    cr += [box(22.5, .6, .4, .04).move((46, 8.0, z)) for z in (-5.0, 22.0)]
    cr += [box(1.1, .9, 28.0, .05).move((41.5, 8.6, 8.5)), box(1.6, .7, 1.8, .05).move((41.5, 7.9, 4.0))]
    S.add(_j(cr), "yd_girder")
    S.add(tube([(41.5, 7.9, 4.0), (41.5, 4.4, 4.0)], .03, 4), "yd_chain", shadow=False)
    shed = box(30, 7.5, 46, .06)
    shed.uv = np.stack([np.where(np.abs(shed.n[:, 0]) > .5, shed.v[:, 2], shed.v[:, 0]), shed.v[:, 1]], 1)
    S.add(shed, "yd_brick_dk", (76, 0, 0))
    S.add(_j([_quad((60.9, 2.2, z - 1.6), (60.9, 2.2, z + 1.6), (60.9, 6.0, z + 1.6), (60.9, 6.0, z - 1.6)) for z in np.arange(-18, 19, 6.0)]).outward((0, 4, 0)), "yd_panes")
    S.add(extrude([(-15.4, 0), (15.4, 0), (0, 3.4)], 46.6).move(rot=(0, 0, 0)), "yd_corr", (76, 7.5, 0))
    S.add(many(box(.9, .6, .9, .03), [((sx_, 0, z_), (0, 0, 0), 1.0) for sx_ in (27.4,) for z_ in (-3.0, 2.0)]), "yd_stone")
    # west: the power house with its stacks and coal, timber and steel in stacks
    ph = box(22, 9.0, 20, .06)
    ph.uv = np.stack([np.where(np.abs(ph.n[:, 0]) > .5, ph.v[:, 2], ph.v[:, 0]), ph.v[:, 1]], 1)
    S.add(ph, "yd_brick_dk", (-64, 0, -14))
    S.add(extrude([(-11.4, 0), (11.4, 0), (0, 2.6)], 20.6), "yd_corr", (-64, 9.0, -14))
    S.add(box(6, 1.6, 21, .05), "yd_corr", (-64, 11.0, -14))
    S.add(_j([_quad((-52.9, 2.0, z - 1.5), (-52.9, 2.0, z + 1.5), (-52.9, 6.6, z + 1.5), (-52.9, 6.6, z - 1.5)) for z in (-20, -14, -8)]).outward((-64, 4, -14)), "yd_panes")
    S.add(many(lathe([(.8, 0), (.62, 13.0), (.72, 13.0), (.72, 13.4)], 10), [((-60 - 4 * k, 9.0, -18), (0, 0, 0), 1.0) for k in range(2)]), "yd_plate")
    S.add(many(K.lump(1, .55, 12, 6), [((-70 + r.uniform(-4, 4), -.1, 2 + r.uniform(-3, 3)), (0, r.uniform(0, 360), 0), (r.uniform(3, 5), r.uniform(2.2, 3.4), r.uniform(3, 5))) for _ in range(5)]), "yd_dark")
    for k, (x, z, n, yw) in enumerate(((-38, 14.5, 6, 4), (-41, 3.0, 5, 92), (-30, 19.5, 4, -3))):
        timber_stack(S, (x, 0, z), yw, n, 4 + k, 6.0, r)
    S.add(_j([cyl(.16, 7.0, seg=8).move((-25 + .34 * (k % 5) + .17 * (k // 5), .16 + .29 * (k // 5), 15.0), (90, 0, 0)).move((0, 0, -3.5)) for k in range(12)]).move(rot=(0, 86, 0)), "yd_plate", (-21, 0, 17.5))
    # yard lamps
    for x, z, yw in ((-18.5, 13.6, 150), (16.5, 14.4, 200), (-36, 21, 160), (30, 21.5, 200)):
        lamp_pole(S, (x, 0, z), 6.6, yw)


# ================================================================ creekroad
CREEK_SEED = 0x406                                                # the scatter of this place (trees, stones, leaves)
BED, WATER = -2.2, -1.74                                          # the creek bed and the water level; the land round it is at 0
RAIL_Z, KERB = 3.68, .18                                          # the railing's middle line and the height of the kerb it stands on


def _chaikin(p, n=3):
    """rounds the corners of a line of (x, z) points"""
    p = np.asarray(p, float)
    for _ in range(n):
        q = np.empty((len(p) * 2 - 2, 2))
        q[0::2] = p[:-1] * .75 + p[1:] * .25
        q[1::2] = p[:-1] * .25 + p[1:] * .75
        p = np.vstack([p[:1], q, p[-1:]])
    return p


LN = _chaikin([(-7, -150), (6, -112), (-7, -84), (5, -60), (-4, -40), (3, -24), (0, -11), (0, -4), (0, 3.6)])      # the creek comes from the north
LB = _chaikin([(0, 3.6), (.4, 5.4), (2.2, 6.6), (5.0, 6.75)], 2)                                                   # bends east in a pool
LE = _chaikin([(5.0, 6.75), (9, 6.7), (13, 6.9), (18, 8.8), (25, 15), (33, 27), (48, 42), (80, 64), (150, 96)])    # and leaves to the south-east
LA = np.vstack([LN, LB[1:-1], LE])


def _dist(px, pz, line):
    """for points (x, z): distance to a line of points, how far along the line the nearest point lies, and the side (+1 or -1)"""
    px, pz = np.asarray(px, float), np.asarray(pz, float)
    a, d = line[:-1], line[1:] - line[:-1]
    L2 = (d ** 2).sum(1)
    P = np.stack([px.ravel(), pz.ravel()], 1)
    best, bs, bside = np.full(len(P), 1e9), np.zeros(len(P)), np.ones(len(P))
    s0 = np.r_[0, np.cumsum(np.sqrt(L2))]
    for k in range(len(a)):
        w = P - a[k]
        t = np.clip((w @ d[k]) / L2[k], 0, 1)
        q = w - t[:, None] * d[k]
        dd = np.hypot(q[:, 0], q[:, 1])
        m = dd < best
        best[m], bs[m] = dd[m], s0[k] + t[m] * math.sqrt(L2[k])
        bside[m] = np.where(-d[k][1] * q[m, 0] + d[k][0] * q[m, 1] >= 0, 1.0, -1.0)
    return best.reshape(px.shape), bs.reshape(px.shape), bside.reshape(px.shape)


def _creek_e(x, z):
    """how far a point lies outside the edge of the creek bed (below 0 = on the bed; from 1.4 on = on top of the bank), and the same for the pool alone"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    dn = _dist(x, z, LN)[0] - 1.7
    de = _dist(x, z, LE)[0] - 1.7
    qx, qz = np.abs(x - 2.55) - 4.05, np.abs(z - 6.75) - .95
    ep = np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - .9
    es = np.where((x > 3.4) & (z < 4.25), 9.0, np.minimum(de, ep))                   # east of the bridge the road stands on a wall
    return np.minimum(dn, es), ep


def creek_h(x, z):
    """height of the land in the creek place: level (0) wherever people stand, cut 2.2 m deep by the creek, rolling a little far from the road"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    e, ep = _creek_e(x, z)
    t = np.clip(e / 1.4, 0, 1)
    bank = t * t * (3 - 2 * t)
    bed = BED - .26 * np.clip(-ep / 1.1, 0, 1) + .05 * np.sin(x * 2.3 + z * 1.1) * np.sin(z * 1.9 - x * .7)
    far = _ss((np.abs(z) - 24) / 46)
    roll = far * np.maximum(1.2 * np.sin(x * .021 + 1.3) * np.cos(z * .017 + .4) + .8 * np.sin(x * .043 - z * .031) + .9, 0)
    return bed + (roll - bed) * bank


def tex_highway(n=2048, seed=71):
    """9 m of an old concrete road; up the picture = across the road. Two lanes of slabs, a tarred middle joint,
    cross joints, tar in the cracks, oil down the middle of each lane, dark wheel tracks, dirt washed over the edges"""
    r = np.random.default_rng(seed)
    f = np.clip(T.noise(n, 6, seed, 5) * .6 + T.noise(n, 48, seed + 1, 3) * .4, 0, 1)
    x = T.paint("#b9b2a2", "#8d8779", "#d4cdbc", f).astype(np.float32)
    v = np.linspace(0, 1, n)[:, None]
    tr = sum(np.exp(-((v - c) / .035) ** 2) for c in (.13, .37, .63, .87))
    oil = sum(np.exp(-((v - c) / .018) ** 2) for c in (.25, .75)) * (.4 + .9 * T.noise(n, 9, seed + 2, 3))
    x *= (1 - .12 * tr - .24 * np.clip(oil, 0, 1))[..., None]
    ed = np.clip((np.abs(v - .5) - .43) / .07, 0, 1) * (.4 + 1.2 * T.noise(n, 14, seed + 3, 3))
    ed = np.clip(ed, 0, 1)[..., None] * .6
    x = T.done(x * (1 - ed) + T.rgb("#8a7a5c") * ed)
    tar = (40, 38, 42)
    cv2.polylines(x, [np.int32([(i, n // 2 + 4 * math.sin(i * .013) + r.normal(0, .8)) for i in range(0, n + 1, 16)])], False, tar, 8, cv2.LINE_AA)
    for xx in (n // 4, 3 * n // 4):
        cv2.polylines(x, [np.int32([(xx + 3 * math.sin(j * .02), j) for j in range(0, n + 1, 16)])], False, tar, 7, cv2.LINE_AA)
    x = T.cracks(x, n, 16, tar, seed + 5, 26, 3)
    for _ in range(420):
        c, w = (int(r.integers(0, n)), int(r.integers(0, n))), int(r.integers(1, 4))
        cv2.circle(x, c, w, (98, 94, 86) if r.random() < .6 else (206, 200, 188), -1, cv2.LINE_AA)
    return x


def tex_straw(n=512, seed=73, base="#cdb37a", dark="#8f7848", light="#ecdca6"):
    """dry corn stalks standing side by side: streaks running up the picture"""
    f = cv2.resize(T.noise(n, 56, seed, 2)[:n // 16], (n, n), interpolation=cv2.INTER_LINEAR)
    f = np.clip(f * .8 + T.noise(n, 7, seed + 1, 3) * .3, 0, 1)
    return T.done(T.paint(base, dark, light, f))


def tex_stubble(n=1024, seed=75):
    """a cut corn field: brown soil, rows of pale stubble, a furrow between the rows"""
    r = np.random.default_rng(seed)
    x = T.done(np.asarray(T.blotch("#8a6f4a", "#5f4a30", "#a88c60", n, 6, seed, 300, "#c9b98a"), np.float32)).copy()
    for row in range(8):
        y0 = int((row + .5) * n / 8)
        cv2.line(x, (0, y0 + 12), (n, y0 + 12), (72, 56, 38), 5, cv2.LINE_AA)
        for i in range(0, n, 8):
            if r.random() < .85:
                yy, Ls = y0 + int(r.normal(0, 5)), int(r.integers(7, 18))
                cv2.line(x, (i, yy), (i + int(r.normal(0, 3)), yy - Ls), (228, 208, 152) if r.random() < .7 else (152, 130, 82), 2, cv2.LINE_AA)
    return x


def creek_ground(x, z):
    """the height people stand on in creekroad: the bridge deck and the road at 0, the land and the creek bed elsewhere"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    return np.where((np.abs(x) <= 4.8) & (np.abs(z) <= 3.95), 0.0, creek_h(x, z))


def _creek_land(S):
    """the ground, cut by the creek, with its surfaces; the water on top"""
    xs = np.unique(np.r_[-420, -300, -220, -160, -120, -90, -70, -56, -46, np.arange(-40, 60.01, .5), 3.4, 3.45, 68, 80, 96, 120, 160, 220, 300, 420])
    zs = np.unique(np.r_[-420, -300, -220, -160, -120, -90, -70, -56, -44, -36, np.arange(-30, 34.01, .5), 4.25, 4.3, 40, 48, 60, 76, 96, 120, 160, 220, 300, 420])
    xs, zs = xs[xs != 3.5], zs[zs != 4.5]
    X, Z = np.meshgrid(xs, zs)
    m = sheet(np.stack([X, creek_h(X, Z), Z], 2), flip=True)
    m.uv = m.v[:, [0, 2]].copy()
    c = m.v[m.i].mean(1)
    e = _creek_e(c[:, 0], c[:, 2])[0]
    az = np.abs(c[:, 2])
    kind = np.full(len(c), 4)
    kind[(c[:, 2] < -8.5) & (c[:, 2] > -112) & (c[:, 0] > 9) & (c[:, 0] < 150) & (e > 5)] = 3
    kind[(az > 3.4) & (az < 4.7) & (np.abs(c[:, 0]) < 300)] = 2
    kind[e < 1.55] = 1
    kind[e < .12] = 0
    for k, mat in enumerate(("yd_bed", "yd_bank", "yd_gravel", "yd_stubble", "yd_grass")):
        if (kind == k).any():
            S.add(Mesh(m.v, m.i[kind == k], m.n, m.uv), mat)
    # water: a strip along the stream and a sheet over the pool; the picture on it runs with the stream
    def strip(line, s0, w, y):
        t = np.gradient(line, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        nr = np.stack([-t[:, 1], t[:, 0]], 1)
        s = s0 + np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
        k = np.linspace(-1, 1, 5)
        Vv = np.array([[(q[0] + n_[0] * w * u, y, q[1] + n_[1] * w * u) for u in k] for q, n_ in zip(line, nr)])
        w_ = sheet(Vv).outward((line[0, 0], -999, line[0, 1]))
        w_.uv = np.array([[u * w, -a] for a in s for u in k])
        S.add(w_, "yd_water", shadow=False)
    sN = float(np.hypot(*np.diff(LN, axis=0).T).sum())
    sB = float(np.hypot(*np.diff(LB, axis=0).T).sum())
    strip(LN, 0.0, 2.9, WATER)
    k0 = int(np.argmax(LE[:, 0] >= 8.6))
    strip(LE[k0:], sN + sB + float(np.hypot(*np.diff(LE[:k0 + 1], axis=0).T).sum()), 2.9, WATER - .003)
    px, pz = np.meshgrid(np.arange(-4.5, 9.01, .5), np.arange(3.6, 10.61, .5))
    d, s, sd = _dist(px, pz, LA)
    pm = sheet(np.stack([px, px * 0 + WATER, pz], 2), flip=True)
    pm.uv = np.stack([(d * sd).ravel(), -s.ravel()], 1)
    S.add(pm, "yd_water", shadow=False)


def _rail_panel(x0, x1, z):
    """one length of the concrete railing between two posts: top and bottom rail, eight square balusters"""
    Lp, cx = x1 - x0 - .34, (x0 + x1) / 2
    ms = [box(Lp, .16, .26, .02).move((cx, KERB + .76, z)), box(Lp, .14, .22, .02).move((cx, KERB + .06, z))]
    ms += [box(.13, .56, .13, .015).move((x0 + .17 + (k + .5) * Lp / 8, KERB + .20, z)) for k in range(8)]
    return _j(ms)


def _rail_post(x, z, end=False):
    w, h = (.52, 1.22) if end else (.34, 1.04)
    ms = [box(w, h, w, .025).move((x, KERB, z)), box(w + .10, .09, w + .10, .02).move((x, KERB + h, z))]
    if end:
        ms.append(lathe([(w * .66, 0), (.02, .24)], 4, False).move((x, KERB + h + .09, z), (0, 45, 0)))
    return _j(ms)


def railing(S, at, length=6.0, yaw=0, ends=True):
    """a concrete post-and-baluster railing, 1.04 m high, along its own x from `at`: a post every 3 m, a top and a bottom rail, eight square balusters
    in each length. ends = the first and the last post are thicker and carry a pointed cap"""
    g = _grp(S)
    _need(g.S, "yd_conc")
    n = max(1, int(round(length / 3.0)))
    ms = [_rail_post(3.0 * k, 0, ends and k in (0, n)) for k in range(n + 1)] + [_rail_panel(3.0 * k, 3.0 * k + 3, 0) for k in range(n)]
    Grp(g.S, g.world(at), g.yaw + yaw).add(_j(ms).move((0, -KERB, 0)), "yd_conc")


def bridge(S, at=(0, 0, 0), yaw=0, broken=False, year="", name="railing", pool_wall=False):
    """a short concrete road bridge: a deck 9.6 m long and 7.9 wide on three beams between two abutments 3 m deep, kerbs, a post-and-baluster
    railing on both sides, wing walls. `at` is the middle of the road on the deck, the road runs along its own x.
    The first length of the railing on the +z side (x = -4.5 to -1.5) is moving part `name`, so that something can break through it: with
    broken=True it waits 80 m below and the gap is open. year = cast into two end posts. pool_wall = a wall 13.6 m long that carries the road on along the +z side, east of the bridge"""
    _need(S, "yd_conc", "yd_stone", "yd_plate", "yd_soot")
    with _Put(S, at, yaw):
        _bridge(S, broken, year, name, pool_wall)


def _bridge(S, broken, year, name, pool_wall):
    S.add(box(9.6, .55, 7.9, .03).move((0, -.55, 0)), "yd_conc")
    S.add(_j([box(9.2, .55, .5, .03).move((0, -1.10, z)) for z in (-2.6, 0, 2.6)]), "yd_conc")
    S.add(_j([box(1.3, 2.4, 7.9, .04).move((sx * 4.05, -2.95, 0)) for sx in (-1, 1)]), "yd_conc")
    S.add(_j([box(9.6, KERB, .46, .02).move((0, 0, sz * RAIL_Z)) for sz in (-1, 1)]), "yd_stone")
    S.add(_j([box(.05, .012, 7.0, .002).move((sx * 4.62, .012, 0)) for sx in (-1, 1)]), "yd_dark", shadow=False)
    posts, panels = [], []
    for sz in (-1, 1):
        for k, x in enumerate((-4.5, -1.5, 1.5, 4.5)):
            if not (sz > 0 and k == 0):
                posts.append(_rail_post(x, sz * RAIL_Z, k in (0, 3)))
        for k in range(3):
            if not (sz > 0 and k == 0):
                panels.append(_rail_panel(-4.5 + 3 * k, -1.5 + 3 * k, sz * RAIL_Z))
    S.add(_j(posts + panels), "yd_conc")
    S.node(name, (0, -80 if broken else 0, 0))
    S.add(_j([_rail_post(-4.5, RAIL_Z, True), _rail_panel(-4.5, -1.5, RAIL_Z)]), "yd_conc", node=name)
    # wing walls on the -z side, and the wall that carries the road along the pool
    for sx in (-1, 1):
        w = extrude([(0, -2.9), (3.2, -2.9), (3.2, -1.3), (0, .12)], .42)
        S.add(w.move(rot=(0, 90 - sx * 38, 0)).move((sx * 3.75, 0, -3.95)), "yd_conc")
    if pool_wall:
        S.add(box(13.6, 3.05, .46, .03).move((10.0, -2.9, 4.07)), "yd_conc")
        S.add(box(13.7, .12, .60, .03).move((10.0, .15, 4.07)), "yd_stone")
    S.add(many(cyl(.05, .5, seg=7), [((x, -.62, sz * 3.9), (90 * sz, 0, 0), 1.0) for x in (-2.4, 2.4) for sz in (-1, 1)]), "yd_plate")
    for sx in (-1, 1):                                            # damp and rust under the deck and down the abutments
        for z, w in ((-1.6, 2.6), (1.9, 2.2)):
            S.add(_quad((sx * 3.39, -2.3, z - sx * w / 2), (sx * 3.39, -2.3, z + sx * w / 2), (sx * 3.39, -.55, z + sx * w / 2), (sx * 3.39, -.55, z - sx * w / 2)), "yd_soot", shadow=False)
    if pool_wall:
        S.add(_quad((4.6, -1.6, 4.31), (9.6, -1.6, 4.31), (9.6, .1, 4.31), (4.6, .1, 4.31), uv=((0, 0), (2, 0), (2, 1), (0, 1))), "yd_soot", shadow=False)
    if year:                                                      # cast into an end post on each side of the -z railing
        key = _words(S, str(year), 256, 128, "#3a3632")
        S.add(_quad((4.5 - .2, KERB + .62, -RAIL_Z + .265), (4.5 + .2, KERB + .62, -RAIL_Z + .265), (4.5 + .2, KERB + .84, -RAIL_Z + .265), (4.5 - .2, KERB + .84, -RAIL_Z + .265)), key, shadow=False)
        S.add(_quad((-4.5 + .2, KERB + .62, -RAIL_Z - .265), (-4.5 - .2, KERB + .62, -RAIL_Z - .265), (-4.5 - .2, KERB + .84, -RAIL_Z - .265), (-4.5 + .2, KERB + .84, -RAIL_Z - .265)), key, shadow=False)


def road_sign(S, at, lines, yaw=-90, kind="diamond", h=2.2):
    """an old road sign on a white wooden post, h metres to its middle; it reads from its own +z (yaw -90 faces -x).
    kind "diamond": a yellow diamond 0.92 across with one to three black words (lines). kind "shield": a white route shield, lines = (small word, big number)"""
    _need(S)
    g = Grp(S, at, yaw)
    g.add(box(.10, h + .5, .10, .01), "yd_white_p", (0, 0, -.07))
    g.add(box(.11, .5, .11, .01), "yd_dark", (0, 0, -.07))
    if kind == "diamond":
        s = .46
        g.add(extrude([(0, -s), (s, 0), (0, s), (-s, 0)], .03), "yd_sign_y", (0, h, 0))
        g.line([[(0, -s * .9, .02), (s * .9, 0, .02), (0, s * .9, .02), (-s * .9, 0, .02), (0, -s * .9, .02)]], .022)
        for k, tx in enumerate(lines):
            key = _words(S, tx, 512, 128, "#1a181c")
            y = h + .13 * (len(lines) - 1) - .26 * k
            g.add(_quad((-.34, y - .11, .02), (.34, y - .11, .02), (.34, y + .11, .02), (-.34, y + .11, .02)), key, shadow=False)
    else:
        sh = [(-.30, .30), (-.33, .12), (-.27, -.10), (-.12, -.27), (0, -.36), (.12, -.27), (.27, -.10), (.33, .12), (.30, .30), (.15, .26), (0, .31), (-.15, .26)]
        g.add(extrude(sh[::-1], .03), "yd_white_p", (0, h, 0))
        g.line([[(x * .9, y * .9, .02) for x, y in sh + sh[:1]]], .018)
        for tx, y, hh, ww in ((lines[0], .16, .09, .36), (lines[1], -.06, .30, .44)):
            if not tx:
                continue
            key = _words(S, tx, 512, 256 if hh > .2 else 128, "#1a181c")
            g.add(_quad((-ww / 2, h + y - hh / 2, .02), (ww / 2, h + y - hh / 2, .02), (ww / 2, h + y + hh / 2, .02), (-ww / 2, h + y + hh / 2, .02)), key, shadow=False)


def _wreck(S, pts):
    """all that the crash left, as part `wreck`: the stump of the end post, broken balusters and bent iron, lumps of concrete on the deck,
    the bank and in the water, tyre marks on the road, ruts through the grass, rings on the water round the front wheels"""
    S.node("wreck", (0, 0, 0))
    r = np.random.default_rng(77)
    A = lambda m, mat, **k: S.add(m, mat, node="wreck", **k)
    z = RAIL_Z
    st = [box(.50, .30, .50, .04).move((-4.5, KERB, z), (0, 9, 0)), box(1.1, .14, .22, .02).move((-2.25, KERB + .02, z + .05), (0, -8, -9))]
    st += [box(.13, hh, .13, .02).move((x, KERB, z + .02), (r.uniform(-12, 12), 0, r.uniform(-14, 14))) for x, hh in ((-4.0, .16), (-3.55, .09), (-3.1, .22), (-2.3, .12))]
    st.append(box(.9, .16, .26, .02).move((-1.95, KERB + .70, z + .02), (0, 6, -24)))                    # what is left of the top rail hangs from the next post
    A(_j(st), "yd_conc")
    bars = [tube([(-1.68, KERB + y, z), (-2.2, KERB + y - .08, z + .12), (-2.75, KERB + y - .42, z + .40 + .1 * k)], .012, 4) for k, y in enumerate((.80, .86, .12))]
    bars += [tube([(-4.5 + dx, KERB + .28, z + dz), (-4.5 + dx * 1.6, KERB + .62, z + dz + .2), (-4.3 + dx, KERB + .80, z + .6 + dz)], .012, 4) for dx, dz in ((-.12, -.1), (.12, .1), (.1, -.12))]
    A(_j(bars), "yd_corr_rust")
    A(_j([box(.52, 1.0, .52, .03), box(.62, .09, .62, .02).move((0, 1.0, 0))]).move(rot=(96, 0, 22)).move((-5.25, -.02, 4.95)), "yd_conc")     # the end post, knocked flat
    lumps = [((-3.8, KERB, 3.45), .30), ((-2.7, KERB, 3.62), .22), ((-3.3, .02, 3.05), .18), ((-2.1, .02, 3.2), .12), ((-4.35, -.55, 4.55), .42), ((-3.6, -1.25, 4.65), .34),
             ((-2.5, -1.95, 4.7), .50), ((-1.3, -2.1, 4.45), .40), ((.3, -2.1, 4.75), .34), ((-1.9, -2.0, 5.5), .28), ((-4.9, .0, 4.3), .2), ((-4.2, .0, 5.2), .16)]
    A(_j([box(s * r.uniform(.8, 1.4), s * r.uniform(.5, .9), s * r.uniform(.7, 1.2), s * .12).move(p, tuple(r.uniform(-30, 30, 3) * [1, 6, 1])) for p, s in lumps]), "yd_conc")
    A(box(1.5, .16, .26, .02).move((-1.5, -1.86, 5.05), (8, 34, -7)), "yd_conc")                                 # a length of top rail in the water
    A(many(sphere(.05, 5, 3), [((-4.6 + r.uniform(0, 3.2), KERB * (1 if q else 0) + .02, (3.5 if q else 3.0) + r.uniform(0, .5)), (0, 0, 0), (1, .6, 1)) for q in (0, 1) for _ in range(22)]), "yd_conc", shadow=False)

    def band(a, b, w, mat, y, n=10):
        a, b = np.array(a, float), np.array(b, float)
        t = np.linspace(0, 1, n)[:, None]
        p = a + (b - a) * t + np.stack([np.zeros(n), .25 * np.sin(t[:, 0] * math.pi)], 1) * 0
        d = (b - a) / np.linalg.norm(b - a)
        nr = np.array([-d[1], d[0]])
        Vv = np.array([[(q[0] + nr[0] * w * u, y, q[1] + nr[1] * w * u) for u in (-.5, .5)] for q in p])
        m = sheet(Vv).outward((a[0], -999, a[1]))
        m.uv = np.array([[np.linalg.norm(q - a), (u + .5) * w] for q in p for u in (-.5, .5)])
        A(m, mat, shadow=False)
    band((-21, 1.9), (-13.1, 3.5), .42, "yd_skid", .022)
    band((-21, -1.9), (-6.3, 3.5), .42, "yd_skid", .022)
    band((-13.3, 3.4), (-5.5, 7.75), 1.0, "yd_rut", .018)
    band((-6.6, 3.35), (-5.3, 4.1), 1.0, "yd_rut", .018)
    A(many(K.lump(1, .5, 7, 4), [((-13.1 + 7.6 * q + r.normal(0, .12), 0, 3.5 + 4.2 * q + sd * .62 + r.normal(0, .1)), (0, r.uniform(0, 360), 0), r.uniform(.06, .16)) for q in np.linspace(.05, .95, 26) for sd in (-1, 1)]), "yd_rut")
    M = trs(IN_CREEK["pos"], IN_CREEK["rot"])
    for hub in ("hubFR", "hubFL"):
        c = (M @ [*pts[hub], 1.0])[:3]
        for k, (rr, wd) in enumerate(((1.0, .05), (1.45, .035), (1.95, .022))):
            a = np.linspace(0, 2 * math.pi, 37)
            ring = np.stack([c[0] + np.cos(a) * rr * 1.25, a * 0 + WATER + .012, c[2] + np.sin(a) * rr * .62], 1)
            A(tube(ring, wd, 4, caps=False).move(scale=(1, .12, 1)).move((0, (WATER + .012) * .88, 0)), "foam", shadow=False)


def _traffic(S, pts):
    """the tow lorry with its cable to the car's tail, the hand rope, three parked cars. Parts: lorry, rope, handrope, car0, car1, car2"""
    V.lorry(S, (-17.5, .02, 1.9), 180, "#3a5f7a", "tow", "#e9dfc8", node="lorry")
    V.car(S, (13.5, .02, -1.8), 180, "classic", "#27303a", "#1b1e24", node="car0")
    V.car(S, (21.5, 0, 5.1), 5, "classic", "#7a2a26", "#1b1e24", node="car1")
    V.car(S, (-29.5, 0, -5.0), 176, "classic", "#2f4f3f", "#1b1e24", node="car2")
    if not pts:
        return
    M = trs(IN_CREEK["pos"], IN_CREEK["rot"])
    tail = (M @ [pts["tail"][0] + .1, pts["tail"][1] - .25, pts["tail"][2], 1.0])[:3]
    S.node("rope", (0, 0, 0))
    S.add(tube(sag((-15.0, 1.36, 1.9), tail, .45, 16), .02, 5), "yd_plate", node="rope")
    S.node("handrope", (0, 0, 0))                                  # tied round the hub of the rear wheel, taut to the two men's hands (they stand in front of it), the end lies in the grass
    hub = (M @ [-2.8, 1.5, 2.62, 1.0])[:3]
    hy, hz = HAND_ROPE
    a = np.linspace(0, 2 * math.pi, 15)
    knot = [hub + [.30 * math.cos(q), .30 * math.sin(q), .02] for q in a]
    way = knot + [hub + [-.10, .28, .10], (-6.80, hy, hz), (-7.6, hy - .005, hz), (-8.45, hy, hz), (-8.80, hy - .20, hz + .02), (-9.02, .36, hz + .05), (-9.2, .05, hz + .12), (-9.6, .035, hz + .25)]
    S.add(tube(np.array([np.asarray(q, float) for q in way]), .024, 7), "rope", node="handrope")
    S.into = "handrope"
    P.coil(S, (-9.9, 0, hz + .42), .30, 3)
    S.into = None


HAND_ROPE = (.98, 9.40)                                          # the hand rope where two people haul on it (x = -6.8 to -8.45): its height and its z


def _shock(hh=2.2):
    """one shock of corn stalks in its own metres: (the sheaf, its loose leaves, the string round it)"""
    prof = [(.80, 0), (.72, .22 * hh), (.44, .60 * hh), (.30, .70 * hh), (.36, .76 * hh), (.54, .93 * hh), (.46, hh), (.08, hh * .96)]
    m = lathe(prof, 10, False)
    j = 1 + .10 * np.sin(np.arctan2(m.v[:, 2], m.v[:, 0]) * 5 + m.v[:, 1] * 3)
    m = Mesh(m.v * np.stack([j, np.ones(len(j)), j], 1), m.i, None, np.stack([np.arctan2(m.v[:, 2], m.v[:, 0]) * .9, m.v[:, 1]], 1))
    blades = []
    for k in range(12):
        a, y0 = k * .9, hh * (.80 + .15 * (k % 3) / 2)
        d = np.array([math.cos(a), 0, math.sin(a)])
        e = np.array([-d[2], 0, d[0]]) * .05
        p0, p1, p2 = d * .40 + [0, y0, 0], d * .78 + [0, y0 + .12, 0], d * 1.05 + [0, y0 - .30, 0]
        blades.append(_both(Mesh([p0 - e, p0 + e, p1 + e, p1 - e, p2], [[0, 1, 2], [0, 2, 3], [3, 2, 4]])))
    return m, _j(blades), lathe([(.33, hh * .695), (.35, hh * .71), (.33, hh * .725)], 10)


def _pumpkin():
    pk = sphere(.21, 10, 6, .78)
    return Mesh(pk.v * (1 + .06 * np.cos(np.arctan2(pk.v[:, 2], pk.v[:, 0]) * 8))[:, None] * [1, 1, 1], pk.i)


def corn_shocks(S, pts, seed=1, h=2.2):
    """shocks of cut corn stalks, tied near the top, one at each point of pts (on the ground), each h high and 1.6 m across at the foot, a little crooked"""
    _need(S, "yd_corn")
    r = np.random.default_rng(seed)
    m, bl, tie = _shock(h)
    spots = [(tuple(p), (r.uniform(-3, 3), r.uniform(0, 360), r.uniform(-3, 3)), r.uniform(.85, 1.1)) for p in pts]
    S.add(many(m, spots), "yd_corn")
    S.add(many(bl, spots), "yd_corn_l")
    S.add(many(tie, spots), "rope", shadow=False)


def pumpkins(S, pts, seed=1):
    """pumpkins lying on the ground, one at each point of pts: 0.3 to 0.6 m across, each with its stalk"""
    _need(S)
    r = np.random.default_rng(seed)
    ps = [((p[0], p[1] + .14, p[2]), (r.uniform(-12, 12), r.uniform(0, 360), 0), r.uniform(.7, 1.4)) for p in pts]
    S.add(many(_pumpkin(), ps), "yd_pumpkin")
    S.add(many(cyl(.022, .09, .014, 5).move((0, .15, 0)), ps), "yd_grass_d", shadow=False)


def _corn_field(S, r):
    """a cut corn field: shocks of stalks tied near the top, in rows, with pumpkins between the nearest"""
    hh = 2.2
    m, bl, tie = _shock(hh)
    spots = []
    for i in range(10):
        for jx in range(8):
            x, z = 12.5 + i * 6.4 + r.uniform(-.5, .5), -11.5 - jx * 6.2 + r.uniform(-.5, .5)
            spots.append(((x, creek_h(x, z) - .02, z), (r.uniform(-3, 3), r.uniform(0, 360), r.uniform(-3, 3)), r.uniform(.85, 1.1)))
    S.add(many(m, spots), "yd_corn")
    S.add(many(bl, spots), "yd_corn_l")
    S.add(many(tie, spots), "rope", shadow=False)
    pk = _pumpkin()
    ps = [((r.uniform(10.5, 44), .14, r.uniform(-20, -9.2)), (r.uniform(-12, 12), r.uniform(0, 360), 0), r.uniform(.7, 1.4)) for _ in range(34)]
    S.add(many(pk, ps), "yd_pumpkin")
    S.add(many(cyl(.022, .09, .014, 5).move((0, .15, 0)), ps), "yd_grass_d", shadow=False)
    P.tufts(S, [(r.uniform(9.5, 40), 0, -9.0 - .875 * int(r.integers(0, 12)) + r.normal(0, .05)) for _ in range(260)], .2, ("yd_corn_l", "reed"), 8, 7)


def autumn_tree(S, at, h=9.0, seed=1, kind="o", n=90, far=False):
    """a broad-leaved tree in autumn colour, h high: a bent trunk, boughs, a crown of leaf clumps with sky between.
    kind: o orange, y yellow, r red, g still green. n = leaf clusters round each clump (0 for far ones); far = simpler, no shadow"""
    _need(S)
    mats3 = ("yd_crown_%sd" % kind, "yd_crown_%s" % kind, "yd_crown_%sl" % kind)
    r = np.random.default_rng(seed)
    at = np.array(at, float)
    t = np.linspace(0, 1, 6)
    tr = np.stack([.05 * h * np.sin(t * 2.2 + seed), h * .56 * t, .04 * h * np.sin(t * 3 + seed * 2)], 1)
    S.add(tube(tr, h * np.interp(t, [0, .1, 1], [.062, .042, .02]), 6 if far else 9), "bark", at, shadow=not far)
    kc = 5 if far else 8
    for k in range(kc):
        a = k * 2.4 + seed
        q = r.uniform(.17, .30) * h * (1 if k < kc - 2 else .4)
        e = np.array([math.cos(a) * q, h * (r.uniform(.56, .76) if k < kc - 2 else r.uniform(.82, .93)), math.sin(a) * q])
        if not far:
            S.add(tube([tr[int(r.integers(3, 6))], e * [.5, .85, .5], e], [h * .020, h * .013, h * .005], 5), "bark", at)
        R = h * r.uniform(.13, .19)
        b = sphere(R * .86, 8 if far else 11, 6 if far else 8, .82)
        b.v *= 1 + .10 * np.sin(b.v[:, :1] / R * 5 + k) * np.cos(b.v[:, 1:2] / R * 5)
        S.add(Mesh(b.v, b.i), mats3[0] if (k + seed) % 3 else mats3[1], at + e, shadow=not far)
        if n:
            L.spray(S, at + e, R, n, h * .042, seed * 31 + k, mats3)


def _on_land(xz):
    """(x, z) points as (x, height, z) on the creek land"""
    xz = np.asarray(xz, float).reshape(-1, 2)
    return np.stack([xz[:, 0], creek_h(xz[:, 0], xz[:, 1]), xz[:, 1]], 1)


def cattails(S, pts, seed=1):
    """reed mace for the water's edge, a clump of four to seven at each point of pts: stems 1.2 to 1.9 m with brown heads, long leaves"""
    _need(S)
    r = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    st, hd, lv = [], [], []
    for p in pts:
        p = np.array(p, float)
        for _ in range(int(r.integers(4, 8))):
            b = p + [r.normal(0, .14), 0, r.normal(0, .14)]
            hh, lean = r.uniform(1.2, 1.9), r.normal(0, .08, 2)
            top = b + [lean[0], hh, lean[1]]
            st.append(tube([b, (b + top) / 2 + [lean[0] * .2, 0, lean[1] * .2], top], .012, 3, caps=False))
            if r.random() < .7:
                hd.append(tube([top - [0, .34, 0] - [lean[0] * .15, 0, lean[1] * .15], top - [0, .12, 0]], .032, 5))
            a = r.uniform(0, 6.28)
            d = np.array([math.cos(a), 0, math.sin(a)])
            e = np.array([-d[2], 0, d[0]]) * .025
            m1, m2 = b + d * .12 + [0, hh * .55, 0], b + d * .5 + [0, hh * .72, 0]
            lv.append(_both(Mesh([b - e, b + e, m1 + e, m1 - e, m2], [[0, 1, 2], [0, 2, 3], [3, 2, 4]])))
    if st:
        S.add(_j(st), "yd_grass_d", shadow=False)
        S.add(_j(lv), "yd_grass_l", shadow=False)
    if hd:
        S.add(_j(hd), "yd_cat", shadow=False)


def silo(S, at, h=11.0, r=2.2):
    """a round concrete farm silo with iron hoops and a domed cap: h to the eaves, h + 1.9 in all, radius r"""
    _need(S, "yd_conc", "yd_plate")
    S.add(lathe([(r, 0), (r, h), (r + .12, h + .1), (r * .864, h + .9), (r * .455, h + 1.6), (.05, h + 1.9)], 18), "yd_conc", at)
    S.add(_j([lathe([(r + .01, y), (r + .06, y + .06), (r + .01, y + .12)], 18) for y in np.arange(.8, h - .2, .9)]), "yd_plate", at)


def wind_pump(S, at, yaw=0, h=9.0):
    """a farm wind pump: a braced iron tower h high, a wheel of fifteen tin blades 2.5 m across facing its own +z, a tail vane"""
    _need(S)
    g = Grp(S, at, yaw)
    legs = [tube([(sx * 1.25, 0, sz * 1.25), (sx * .22, h, sz * .22)], .05, 4) for sx in (-1, 1) for sz in (-1, 1)]
    for y in (1.5, 3.5, 5.5, 7.5):
        q = 1.25 - 1.03 * y / 9
        legs += [tube([(q, y * h / 9, q), (-q, y * h / 9, q), (-q, y * h / 9, -q), (q, y * h / 9, -q), (q, y * h / 9, q)], .03, 4, caps=False)]
    g.add(_j(legs), "yd_girder")
    g.add(_j([box(.10, 1.25, .40, .01).move((0, .25, 0)).move(rot=(0, 24, 0)).move(rot=(a, 0, 0)) for a in range(0, 360, 24)]).move(rot=(0, 90, 0)).move((0, h + .3, .35)), "yd_tin")
    g.add(_j([box(.05, .05, 2.2, .01).move((0, h + .28, -1.1)), extrude([(0, -.5), (1.0, -.7), (1.0, .7), (0, .5)], .03).move(rot=(0, 90, 0)).move((0, h + .3, -2.2))]), "yd_tin")


def haystack(S, at, r=3.0):
    """a round stack of hay or straw, 4.5 m high for r = 3"""
    _need(S, "yd_corn")
    k = r / 3.0
    S.add(lathe([(3.0 * k, 0), (3.1 * k, 1.6 * k), (2.6 * k, 3.0 * k), (1.5 * k, 4.0 * k), (.05, 4.5 * k)], 14), "yd_corn", at)


def mailbox(S, at, yaw=0):
    """a tin letter box with a red flag on a wooden post at the roadside, 1.4 m high; its door faces its own +z"""
    _need(S)
    g = Grp(S, at, yaw)
    g.add(box(.10, 1.15, .10, .01), "wood_grey")
    g.add(_j([box(.20, .16, .46, .02).move((0, 1.15, 0)), cyl(.10, .46, seg=10).move((0, 1.31, -.23), (90, 0, 0))]), "yd_tin")
    g.add(box(.02, .14, .10, .004), "yd_paint_red", (.11, 1.30, .1))


def milk_stand(S, at, yaw=0):
    """a low wooden stand at a farm lane with two milk churns on it and one beside it: 1.3 m long, 0.7 high, the churns 0.63 high"""
    _need(S)
    g2 = Grp(S, at, yaw)
    g2.add(_j([box(1.3, .08, .7, .01).move((0, .62, 0))] + [box(.09, .62, .09, .01).move((sx * .55, 0, sz * .26)) for sx in (-1, 1) for sz in (-1, 1)]), "wood_grey")
    can = lathe([(.15, 0), (.16, .38), (.10, .50), (.10, .58), (.125, .60), (.125, .63), (.001, .63)], 12)
    g2.add(many(can, [((-.3, .70, 0), (0, 0, 0), 1.0), ((.2, .70, .05), (0, 0, 0), 1.0), ((.85, 0, .5), (0, 0, 0), 1.0)]), "yd_milk")


def press_camera(S, at, yaw=0):
    """an old plate camera on a wooden tripod, 1.6 m high, its lens towards its own +z"""
    _need(S, "yd_plate")
    g = Grp(_grp(S).S, _grp(S).world(at), _grp(S).yaw + yaw)
    g.add(_j([tube([(math.cos(q) * .55, 0, math.sin(q) * .55), (math.cos(q) * .06, 1.30, math.sin(q) * .06)], .022, 5) for q in (.5, 2.6, 4.7)]), "wood")
    g.add(box(.26, .22, .22, .02), "wood_dark", (0, 1.30, 0))
    g.add(_j([cyl(.06, .12, seg=10).move((0, 1.41, .11), (90, 0, 0)), box(.16, .12, .03, .01).move((0, 1.52, -.06))]), "yd_plate")


def _farm(S, r):
    """a farm north-west of the bridge: white house, red barn, silo, wind pump, a lane with a letter box and milk churns, a hay stack"""
    L.cottage(S, (-44, 0, -40), 6, 9.0, 7.0, 2.9, 2, "#f1eee4", "roof_grey", "#2f5a48", True, seed=4)
    L.barn(S, (-63, 0, -50), 22, 10, 14, 4.6)
    silo(S, (-55.2, 0, -44.5))
    wind_pump(S, (-35.5, 0, -48))
    L.ribbon(S, [(-40, -3.4), (-40.4, -14), (-42, -27), (-46.5, -35.5)], 3.0, L.road_mat(S, "dirt"), .012, 8.0)
    L.picket(S, (-51, 0, -35.2), (-48.2, 0, -35.2))
    L.picket(S, (-45.0, 0, -35.2), (-37, 0, -35.2))
    haystack(S, (-72, 0, -40))
    mailbox(S, (-37.9, 0, -4.9), -90)
    milk_stand(S, (-42.3, 0, -5.2))
    for x, z, h, kd, sd in ((-37, -45.5, 10, "y", 5), (-51.5, -33, 8, "o", 6), (-71, -60, 11, "r", 7), (-56, -62, 9, "y", 8)):
        autumn_tree(S, (x, creek_h(x, z), z), h, sd, kd, 40)


def _green(S, r, leaves=True):
    """trees in autumn colour, reeds, stones, grass, fences, telegraph poles, fallen leaves: everything that grows or lies about"""
    hy = lambda x, z: float(creek_h(x, z))
    scatter = _scatter if leaves else (lambda *a, **k: None)
    kinds = "oyrygoyr"
    near = [(8.5, -10.5, 11, "o"), (-9.5, -12.5, 10, "y"), (-21, -9.8, 9, "r"), (27.5, 9.6, 10.5, "y"), (-27, 16, 12, "o"), (-46, 10, 9, "y"), (34, -8.2, 9.5, "r"), (15.5, 14.5, 8.5, "o")]
    for k, (x, z, h, kd) in enumerate(near):
        autumn_tree(S, (x, hy(x, z), z), h, 20 + k, kd, 100)
        fl = np.array([x, z]) + r.normal(0, h * .28, (240, 2))
        fl = _on_land(fl[(_creek_e(fl[:, 0], fl[:, 1])[0] > 1.5) & (np.abs(fl[:, 1]) > 3.6)])
        scatter(S, fl, {"o": ("yd_leaf_a", "yd_leaf_d", "yd_leaf_c"), "y": ("yd_leaf_c", "yd_leaf_a", "yd_leaf_d"), "r": ("yd_leaf_b", "yd_leaf_a", "yd_leaf_d")}[kd], 60 + k, .085)
        if leaves:
            S.add(_lay(h * .55, h * .5, .012), "yd_litter" if k % 2 else "yd_litter2", (x + .4, hy(x, z), z + .3), (0, 40 * k, 0), shadow=False)
    k = 0
    for z in (-17, -23.5, -30, -38, -47, -57, -68, -80, -95, -112, -130):          # trees along the creek upstream
        for sd in (-1, 1):
            if (k + (sd > 0)) % 3 == 0:
                continue
            i = int(np.argmin(np.abs(LN[:, 1] - z)))
            x = LN[i, 0] + sd * r.uniform(5.2, 8.5)
            if x > 9 and z < -9:                                  # keep out of the corn
                x = LN[i, 0] + sd * 5.4
            autumn_tree(S, (x, hy(x, z), z + r.uniform(-1.5, 1.5)), r.uniform(7.5, 11), 40 + k * 2 + (sd > 0), kinds[(k + (sd > 0)) % 8], 36 if z > -60 else 0, far=z < -60)
        k += 1
    for k, (x, z) in enumerate(((21.5, 19.5), (31.5, 17.5), (30, 31.5), (41.5, 30), (44, 47), (58.5, 47), (70, 64), (62, 70))):    # and downstream
        autumn_tree(S, (x, hy(x, z), z), r.uniform(8, 11), 70 + k, kinds[(k + 3) % 8], 36 if k < 4 else 0, far=k >= 4)
    belt = [(x + r.uniform(-4, 4), -100 + r.uniform(-9, 9)) for x in np.arange(-230, 231, 9.5)] + [(x + r.uniform(-4, 4), 92 + r.uniform(-9, 9)) for x in np.arange(-230, 231, 11)]
    belt += [(-132 + r.uniform(-7, 7), z) for z in np.arange(-85, 86, 11.0)] + [(138 + r.uniform(-7, 7), z) for z in np.arange(-85, 86, 11.0)]
    for k, (x, z) in enumerate(belt):
        if abs(z) < 9 or _creek_e(x, z)[0] < 4:
            continue
        autumn_tree(S, (x, hy(x, z) - .2, z), r.uniform(8, 13), 100 + k, kinds[int(r.integers(0, 8))], 0, far=True)
    for k, (x, z, rr) in enumerate(((-12, -7.4, .8), (16.5, -7.6, .7), (-33, -7.5, .9), (-18.5, 17.2, .9), (11, 16.8, .8), (-7.6, -9.0, .6), (6.9, -13.5, .7), (41, -7.6, .8), (-58, -7.4, 1.0), (12.5, 11.8, .6))):
        P.bush(S, (x, hy(x, z), z), rr, 30 + k)
    # fences and poles
    for a, b in (((-120, 0, -6.6), (-42.5, 0, -6.6)), ((-37.5, 0, -6.6), (-5.6, 0, -6.6)), ((6.2, 0, -6.6), (120, 0, -6.6)), ((-110, 0, 16.6), (-9.8, 0, 16.6)), ((9.4, 0, 16.4), (18.4, 0, 17.6))):
        L.rail_fence(S, a, b, 1.15, "wood_grey", 3)
    S.add(_j([box(.14, 1.33, .14, .015).move((x, 0, 16.55), (rz, 0, rx)) for x, rz, rx in ((-7.4, 4, -7), (-4.9, -3, 5), (7.0, 6, 9))] + [box(2.5, .12, .05, .01).move((-6.1, .30, 16.6), (0, 3, -14)), box(2.4, .12, .05, .01).move((-3.4, .05, 16.9), (8, 14, 0)),
              box(2.3, .12, .05, .01).move((5.6, .06, 16.2), (-6, -20, 2))]), "wood_grey")
    L.telegraph(S, [(x, 0, -5.45) for x in range(-137, 139, 25)], 7.6, 0, drop=.6)
    warn, route = tuple(_opt(S, "warning", ("NARROW", "BRIDGE"))), tuple(_opt(S, "route", ("ROUTE", "30")))
    if warn:
        road_sign(S, (-25.0, 0, 4.9), warn)
        road_sign(S, (27.0, 0, -4.9), warn, yaw=90)
    if route:
        road_sign(S, (-38.0, 0, 4.9), (route + ("",))[:2], kind="shield")
    # stones in the bed, reed mace and grass along the water
    cand = np.stack([r.uniform(-9, 24, 5000), r.uniform(-26, 14, 5000)], 1)
    e = _creek_e(cand[:, 0], cand[:, 1])[0]
    c3 = _on_land(cand)
    under = (np.abs(cand[:, 0]) < 4.8) & (np.abs(cand[:, 1]) < 4.3)
    carbox = (cand[:, 0] > -4.5) & (cand[:, 0] < 4.6) & (cand[:, 1] > 3.4) & (cand[:, 1] < 9.0)
    bed = c3[(e < -.25) & ~carbox]
    P.rocks(S, [((x, y + s * .12, z), s) for (x, y, z), s in zip(bed[:58], r.uniform(.12, .42, 58))], "yd_rock", 5)
    big = [((x, y + .05, z), s) for (x, y, z), s in zip(bed[58:72], r.uniform(.62, .95, 14))]
    P.rocks(S, big, "yd_rock", 6)
    a = np.linspace(0, 2 * math.pi, 25)
    S.add(_j([tube(np.stack([p[0] + np.cos(a) * s * 1.0, a * 0, p[2] + np.sin(a) * s * .9], 1), .03, 4, caps=False).move(scale=(1, .1, 1)).move((0, WATER + .01, 0)) for p, s in big]), "foam", shadow=False)
    cattails(S, c3[(e > .22) & (e < .5) & ~under & ~carbox][:46], r)
    K.reeds(S, c3[(e > .5) & (e < 1.3) & ~under][:150], 3, .7)
    P.tufts(S, list(c3[(e > 1.35) & (e < 2.6) & ~under & (np.abs(cand[:, 1]) > 4.4)][:330]), .34, ("yd_grass_l", "yd_grass_d"), 4, 9)
    P.tufts(S, [(r.uniform(-30, 30), 0, sz * (4.75 + abs(r.normal(0, .5)))) for sz in (-1, 1) for _ in range(120) ], .24, ("yd_grass_l", "yd_grass_d"), 5, 8)
    fg = np.array([(r.uniform(-26, 26), r.uniform(14.2, 21)) for _ in range(330)] + [(x + r.normal(0, .3), 16.6 + r.normal(0, .3)) for x in np.arange(-60, -9, .8)])
    fg = list(_on_land(fg[_creek_e(fg[:, 0], fg[:, 1])[0] > 1.6]))
    P.tufts(S, fg, .42, ("yd_grass_l", "yd_grass_d"), 6, 10)
    K.reeds(S, fg[::3], 7, 1.0)
    P.tufts(S, [(x + r.normal(0, .25), 0, -6.6 + r.normal(0, .25)) for x in np.r_[np.arange(-60, -6, .9), np.arange(7, 60, .9)]], .36, ("yd_grass_l", "yd_grass_d"), 7, 9)
    # leaves on the ground, on the road's edges and on the water
    lv = np.stack([r.uniform(-30, 30, 1500), r.uniform(-9, 15, 1500)], 1)
    lv = _on_land(lv[(_creek_e(lv[:, 0], lv[:, 1])[0] > 1.6) & ~((np.abs(lv[:, 1]) < 3.2) & (r.random(1500) < .8))])
    scatter(S, lv, ("yd_leaf_a", "yd_leaf_b", "yd_leaf_c", "yd_leaf_d"), 9, .08)
    fl = cand[(e < .2) & ~under][:170]
    scatter(S, np.stack([fl[:, 0], fl[:, 0] * 0 + WATER, fl[:, 1]], 1), ("yd_leaf_a", "yd_leaf_c", "yd_leaf_b"), 10, .075, .006)
    # things left on the near bank: baulks and jacks for lifting, a plate camera on its tripod, a stump, a fallen trunk
    S.node("jacks", (0, 0, 0))
    S.into = "jacks"
    g = Grp(S, (-11.9, 0, 9.0), 12)
    tm = _j([box(3.2, .22, .30, .015).move((r.uniform(-.1, .1), .23 * (k // 3), (k % 3 - 1) * .34), (0, r.uniform(-2, 2), 0)) for k in range(8)])
    tm.uv = np.stack([tm.v[:, 0], tm.v[:, 2] + tm.v[:, 1]], 1)
    g.add(tm, "wood")
    g.add(_j([lathe([(.16, 0), (.17, .04), (.09, .08), (.07, .40), (.10, .42), (.10, .47), (.001, .47)], 10).move((x, 0, z)) for x, z in ((2.2, .7), (2.55, 1.15))]), "yd_plate")
    g.add(_j([tube([(2.9, 0, .2), (3.0, 1.32, .12)], .02, 5), box(.22, .30, .02, .006).move((2.89, -.16, .2), (0, 0, -4))]), "wood_dark")
    bucket(g, (1.6, 0, 1.2), "yd_tin", 1.0)
    S.into = None
    press_camera(S, (7.6, 0, 10.55), 200)
    S.add(_j([cyl(.34, .42, .40, 12), cyl(.33, .02, seg=12).move((0, .42, 0))]), "bark", (5.4, 0, 15.4))
    S.add(tube([(-6.5, .22, 18.2), (-4.2, .26, 17.9), (-2.2, .22, 18.3)], [.26, .22, .16], 9), "bark")
    S.add(tube([(6.2, -1.62, 8.75), (8.4, -1.55, 8.9), (10.6, -1.2, 9.25)], [.16, .13, .08], 7), "bark")


def _far_land(S):
    """rolling farm land far off in haze, two layers all round"""
    O.hills(S, "hillA", "yd_hill_a", 11, 150, 250, 15, arc=(-90, 270), y=-1.5, trees=70)
    O.hills(S, "hillB", "yd_hill_b", 12, 260, 400, 34, arc=(-90, 270), y=-2.5)


SUMMER = dict(yd_crown_o="#5f9a3a", yd_crown_od="#3f7430", yd_crown_ol="#8fc04a", yd_crown_y="#74a83c", yd_crown_yd="#4a7c30", yd_crown_yl="#a5cc54",
              yd_crown_r="#4f8f3c", yd_crown_rd="#356a2e", yd_crown_rl="#7fb648", yd_crown_g="#5a8f38", yd_crown_gd="#3c6c2c", yd_crown_gl="#93bf4c")


def creekroad(S):
    """a two-lane country road that crosses a creek on a short concrete bridge, on a clear autumn day; by default the giant snow car lies
    in the pool beside the bridge. See the top of this file for its settings, moving parts, standing points and camera positions"""
    O._base(S, ("autumnday",), [-70, 70, -1.45, 46, -34, 40])
    K.clouds(S, 8, ((330, 12, 9, 64), (370, 24, 7, 84)), col="#fff4e4")
    creek_mats(S)
    out = set(_opt(S, "without", ()))
    crashed = bool(_opt(S, "crashed", True)) and "car" not in out
    autumn = _opt(S, "season", "autumn") != "summer"
    if autumn:                                                    # the engine's own trees and bushes turn too
        for k, c in (("leaf", "#d98a2e"), ("leaf_dark", "#a8521f"), ("leaf_light", "#f2c14a")):
            S.mats[k]["color"] = c
    else:
        for k, c in SUMMER.items():
            S.mats[k]["color"] = c
    S.land = "works.creek_ground"
    r = np.random.default_rng(CREEK_SEED)
    _creek_land(S)
    bridge(S, broken=crashed, year=_opt(S, "year", ""), pool_wall=True)
    L.ribbon(S, [(x, 0.0) for x in np.arange(-420, 421, 20.0)], 7.0, "yd_highway", .015, 9.0)
    pts = None
    if "car" not in out:
        pose = IN_CREEK if crashed else ON_ROAD
        pts = car(S, "sc", pose["pos"], pose["rot"], **dict(_opt(S, "car", None) or {}))
        _wreck(S, pts)
    if "traffic" not in out:
        _traffic(S, pts)
    if "farm" not in out:
        _farm(S, r)
    if "corn" not in out:
        _corn_field(S, r)
    _green(S, r, autumn)
    _far_land(S)
    if not crashed:                                               # the time before: what the accident brought waits 80 m down, a plan can key it up
        for n in ("wreck", "lorry", "rope", "handrope", "jacks"):
            if n in S.nodes:
                S.nodes[n]["at"] = [0.0, -80.0, 0.0]
    for k, (x, z) in enumerate(((-6.4, 11.3), (-3.9, 12.3), (-1.4, 11.0), (1.2, 12.1), (3.7, 11.2), (6.3, 12.4))):
        S.spot("bank%d" % k, (x, 0, z))
    for k, (x, z) in enumerate(((-.6, 2.75), (1.5, 2.55), (3.4, 2.8))):
        S.spot("bridge%d" % k, (x, .02, z))
    for k, x in enumerate((-7.25, -8.12)):                         # two people hauling on the hand rope: it runs in front of them, 0.98 m up
        S.spot("rope%d" % k, (x, 0, HAND_ROPE[1] + .10))
    S.spot("shoulder0", (-8.0, 0, -4.1))
    S.spot("shoulder1", (7.0, 0, -4.1))
    S.spot("shoulder2", (-10.5, 0, 4.2))
    S.spot("road", (-9.5, .02, 0.0))
    S.spot("lorry_man", (-13.6, 0, 3.9))


PLACES = {"factoryyard": factoryyard, "creekroad": creekroad}
