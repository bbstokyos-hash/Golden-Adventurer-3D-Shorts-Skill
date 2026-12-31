"""Place `iceshelf`: a polar ice shelf at a low ice edge, with a moored wooden supply ship, a timber ramp, an unloading
camp, a giant snow car and wheel grooves running inland. Also the camp things as building blocks for your own places.
Original, made by code.

Axes: the sea is west (-x), inland is east (+x), north is -z, the snow lies at about y = 0, the water at SEA_Y (-2.2).
One unit is a metre. The place reaches from x -78 to 150 and z -70 to 70; far cliffs and peaks stand round it.

SETTINGS (plan: "setup": {"iceshelf": {...}}; peek.py: --opt '{...}'); every default keeps the full place
    "car": false          no snow car: the parts sc, sc_*, porch, spare and spare_roll are gone (pitlid still covers the pits)
    "ship": false         no ship, no ramp, no ship's lines: an empty ice edge
    "ramp": false         the ship without the ramp
    "camp": false         no piles, tents, flags or small things round the ramp foot (trodden snow and sledge tracks stay)
    "trek": false         no trail flags, post, crate, wedge, pulk or lost drum inland (the wheel grooves stay)
    "ship_name": "..."    painted on the ship's bow, default SHIP_NAME; "" = no name
    "post": "..."         two words on the board of the post beside the grooves, default POST; "" = bare board; false = no post
    "stencils": [...]     the words on the packing cases, default STENCILS; [] = bare wood
    "colors": {"ice_flag_o": "#2a6fd6", ...}   any material below gets another colour

BUILDING BLOCKS (call mats(S) once first; at = (x, y, z) of the foot, yaw in degrees, sizes in metres)
    mats(S)                                   every material these blocks use
    snow_mats(S)                              only the snow and ice surfaces (ice_snow, ice_trod, ice_shelf ...)
    crate(S, at, w=1.0, h=.6, d=.7, yaw=0, mat="pine_w", text=None, snow=0.0, tip=(0, 0), node=None)
                                              packing case; text = stencilled words; snow = metres of snow on it; returns its group
    drum(S, at, yaw=0, mat="ice_drum_r", lie=False, snow=0.0, tip=(0, 0))      fuel drum .88 high, .6 across
    sledge(S, at, yaw=0, load=True, tip=(0, 0), L=3.3, W=.58)                  hauling sledge, loaded 1 m high
    tent(S, at, yaw=0, w=2.3, L=3.1, h=1.8)   ridge tent, door at +x, guy ropes 1.5 m out, a lamp inside
    skis(S, at, yaw=0, seed=1)                skis (2 m) and sticks stood in the snow
    flag(S, at, h=2.5, mat="ice_flag_o", lean=(4, -3), yaw=20, seed=1)         trail flag on a bamboo cane
    timber(S, at, yaw=0, L=4.4, seed=1)       stack of heavy timbers, 1.2 high
    coil(S, at, yaw=0)                        coiled rope .7 across with a small case
    cart(S, at, yaw=0)                        two-wheeled hand cart tipped on its shafts, 2.6 long
    tarp(S, at, yaw=0, seed=1, words=("STORES", "RADIO"))                      stores under a lashed tarpaulin, 2.5 x 1.7 x 1
    blocks(S, at, yaw=0, seed=1)              wind wall of sawn snow blocks, 3 long, .9 high
    anchor(S, at, yaw=0)                      ice anchor: sunk timber, picket, rope
    bamboo(S, at, yaw=0, seed=1)              seven spare canes leaning together
    shovel(g, at, rot=(8, 0, -6))             snow shovel 1.3 long, added to a group g = Grp(S)
    slabs(S, spots, seed)                     heaps of broken wind crust on this place's snow; spots = (x, z, count, size)
    ship(S, at=SHIP_AT, yaw=SHIP_YAW, name=SHIP_NAME, moor=MOORINGS, node="ship")
                                              the supply ship, 40 long, 9 wide, deck 3.5 above the water, masts 20; at = middle of
                                              its water line; moor=() = no lines; makes the part `node` and five standing points
    Grp(S, at, yaw, tip, node)                a group built in its own metres: .add(mesh, material, at, rot, scale), .world(p)
    snow(x, z), height(x, z)                  the snow / what people stand on, for numbers or arrays
    Open snow, dunes, drifts, runner grooves and crust slabs for a place of your own are in snowkit.py.

THE PLACE iceshelf
  Laid out along the x axis (constants of this file): EDGE_X -34 the ice edge; the ship lies along it at SHIP_AT, bow north;
  RAMP_TOP (-37, 1.3, 0) to RAMP_FOOT (-27, 0, 0), 5.6 wide; STUCK (-12, 0, 0) where the car stands; camp piles both sides of
  the lane z = 0, from x -30 to -3 (list CAMP); wheel grooves 1.9 either side of z = 0 from x 24 to 100, then two pressed
  lines to x 200; PARK (30, 0, 0) a level place on the grooves.
  Ground: S.land = "icecamp.height" (the snow, and the ramp planks from x -37 to -27, |z| < 2.8), so people given as
  "at": [x, z] stand on it. snow(x, z) is the snow alone; it runs from about -.1 to +.5 (drifts in the lee of the piles,
  ridges inland). Put a thing on the snow with y = snow(x, z).
  Moving parts (hidden = 80 m down at pos [0, -80, 0], shown = pos [0, 0, 0] unless said)
    sc                 the snow car (snowcar.py), at STUCK facing +x; move with pos, turn with rot [0, yaw, pitch].
                       Its wheels sc_wFR, sc_wFL, sc_wRR, sc_wRL (radius 1.5, at x +-2.8, z +-1.9) roll with rot [0, 0, a]:
                       a = degrees(metres / 1.5), growing as the car backs towards -x. The car's other parts (door, steering
                       wheel, spare tyres, chains, shelter, snow) are listed at the top of snowcar.py; here sc_snow is shown.
    porch              open timber shelter side for the parked car, hidden: key its pos to the car's middle
    spare, spare_roll  a loose tyre (radius 1.5), hidden: key spare's pos along the ground and spare_roll's rot [0, 0, -a]
    pitlid             the snow over four pits under the car's wheels (each 3.6 x 1.16, .9 deep): shown; hide it and the car
                       can sink .9 m (key sc down with it)
    pitmess            what spinning wheels threw out round the pits: hidden; show it when pitlid goes
    rampbreak          one bay of the ramp's south lane at (-31, .52, 1.9): rot [12, 0, -26] with pos [-31, -.25, 1.9] is broken
                       through; splinters = the torn ends that stay (hidden), splinters2 hangs on rampbreak
    ship               the ship: bob it with small pos / rot keys
    floes, brash       ice on the water: drift them slowly with pos
    milepost           the post with its board at (27.5, 0, -4.4), board faces +z
    crate              a case to sit on at (27.2, 0, 3.1) (.6 x .42 x .5); wedge = a wheel chock at (29, 0, 3)
    pulk               a small loaded hand sledge 1.7 long, hidden; its rope is tied on at (-.86, .35, 0) of the part
  Standing points: ramp_top, ramp_mid, rampbreak, ramp_foot; ship_deck, ship_deck_aft, ship_bridge, ship_funnel, ship_bow;
    camp_ramp, camp_south, camp_north, camp_east; stuck_r, stuck_l, stuck_front, stuck_rear; pit_FR, pit_FL, pit_RR, pit_RL;
    trek_r, trek_l, trek_far, park, milepost, crate, wedge.
  Materials you may recolour with "colors": ice_flag_o, ice_flag_r, ice_flag_k (flags), ice_drum_r, ice_drum_g, ice_drum_k,
    ice_drum_y (drums), ice_crate_g (painted cases), ice_canvas (tents, tarpaulins), ice_bamboo, ice_white and ice_buff (the
    ship's upper works and funnel), ice_hull, ice_deck, ice_board (the post's board), ice_sea, ice_blue (floes), and the
    snow itself: ice_snow, ice_trod, ice_packed, ice_churn, ice_shelf, ice_cap, ice_wall, ice_cliff, ice_cut.
  Camera positions that were looked at (camera x, y, z -> look-at x, y, z, lens in degrees)
    54.3, 42.7, 128.5                  -> -14, 1, 0            40   the whole camp, ship and cliffs from high inland
    -19.9, 4.8, 20                     -> -28.3, 1.9, 1        50   ramp and ship from the camp
    -13.6, 4, 26.3                     -> -22.6, 1.7, 1.6      46   the car at STUCK from behind
    -10.7, 1.4, 9.3                    -> -11.6, 1.1, 2.9      42   close at the car's front right wheel
    -23.8, 2.7, -27.1                  -> -17, 1.3, -8.5       44   the north piles at eye height
    -18.7, 2.4, 20.3                   -> -21, 1, 7.4          44   the south piles, low
    -65, 2.5, 52.5                     -> -34, -0.6, 36        44   the ice edge south of the ship, from over the water
    -83.5, 2.7, -44                    -> -34, -1, -26         44   ship and floes from over the water in the north
    18.3, 5.3, 35                      -> 33.9, 1.9, 0         44   the trek at PARK
    34.2, 1.6, 10.4                    -> 36.2, 1, 3.4         46   the trek's near ground, low
    29.1, 1.9, 3.2                     -> 27.5, 1.5, -4.4      40   the post and its board
    5.2, 6.1, 11.4                     -> 70, 1.5, 0           44   east along the wheel grooves
    -25.4, 3, 11.9                     -> -32, 1.6, 0.5        44   people on the ramp
    -26.7, 2.2, -7.2                   -> -38.5, 1.4, -10.3    40   the ship's name
    -13.1, 2.2, -20.3                  -> -19.2, 0.9, -9.8     40   the tent
    -2.4, 5.9, 10                      -> -9.2, -0.2, 1.9      40   a pit under a wheel (pitlid hidden)
    50.1, 5.7, 28.7                    -> 30, 2, 0             44   the car moved to PARK
"""
import hashlib
import inspect
import math
import os

import cv2
import numpy as np

import looks                                                      # noqa: E402
import props as P                                                 # noqa: E402
import tex as T                                                   # noqa: E402
from kit import Mesh, box, cyl, extrude, lathe, many, sag, sheet, sphere, tube   # noqa: E402
import snowkit as K                                             # noqa: E402
from snowkit import _join, loft, lump                           # noqa: E402

try:
    import snowcar as C                                           # the giant snow car (snowcar.py)
    C_ERR = None
except Exception as _e:                                           # missing or broken: a red box stands in
    C, C_ERR = None, repr(_e)

FONT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(T.__file__))), "assets", "caption.ttf")

# ---------------------------------------------------------------- looks
# polar: a clear polar day, a low warm sun from the south-west, over the camera's left shoulder: what stands on the south side of the camp is lit, long blue shadows fall away
# polargold: the same with a golden evening sun
# polargrey: flat grey light under a closed sky
# (the looks themselves are registered in index_icecamp.py)
LOOKS = ("polar", "polargold", "polargrey")

# ---------------------------------------------------------------- the plan of the place
SEA_Y = -2.2
EDGE_X = -34.0
DECK_Y = 1.3
SHIP_AT, SHIP_YAW = (-41.5, SEA_Y, 4.0), 90.0                     # bow to the north (-z), starboard side to the ice
RAMP_TOP, RAMP_FOOT, RAMP_W = (-37.0, DECK_Y, 0.0), (-27.0, 0.0, 0.0), 5.6
RAMP_DEG = -math.degrees(math.atan2(RAMP_TOP[1] - RAMP_FOOT[1], RAMP_FOOT[0] - RAMP_TOP[0]))    # turn about z that lays x along the ramp, downhill
STUCK = (-12.0, 0.0, 0.0)                                         # where the car stands, and sinks in
AXLE, TRACK = 2.8, 1.9                                            # its wheels: metres before and behind the middle, metres to each side
WHEELS = {"FR": (STUCK[0] + AXLE, TRACK), "FL": (STUCK[0] + AXLE, -TRACK), "RR": (STUCK[0] - AXLE, TRACK), "RL": (STUCK[0] - AXLE, -TRACK)}
PIT_DEPTH, PIT_LEN, PIT_W = .9, 3.6, 1.16
TREK_X0, TREK_X1 = 24.0, 100.0
PARK = (30.0, 0.0, 0.0)
WIND = (-math.cos(math.radians(15)), math.sin(math.radians(15)))  # the wind blows this way (x, z): out of the east-north-east
SPOTS = {"ramp_foot": (-25.0, 0.0, 3.5), "stuck_r": (-12.0, 0.0, 4.2), "stuck_l": (-12.0, 0.0, -4.2), "stuck_front": (-4.5, 0.0, 0.0), "stuck_rear": (-19.5, 0.0, 0.0), "park": PARK}
FLOOR = (-34.8, -2.6, 5.3)                                        # x0, x1, half depth: the level trodden camp floor from the edge to past the car
TREKBAND = (13.0, 54.0, 4.25)                                     # x0, x1, half depth: wheel lanes and walking strips of the trek, level
SNOW = "#dcdfe6"                                                   # lying snow is darker than white, so the sun has room to light it
SHIP_NAME = "SNOW PETREL"                                         # painted on the ship's bow (setting "ship_name"; "" = no name)
POST = "10 MILES"                                                 # painted on the board of the post beside the trek (setting "post")

# the unloading camp: kind, x, z, yaw, radius of its footprint, height of the drift in its lee
CAMP = [
    ("timber", -31.0, -7.4, 84, 2.3, .30), ("crates", -26.8, -7.7, 12, 1.7, .32), ("drums", -22.9, -6.5, -8, 1.5, .24), ("tent", -19.2, -9.8, 20, 2.3, .36),
    ("sledge", -16.3, -7.3, 66, 1.5, .16), ("skis", -13.5, -6.3, 0, .5, .10), ("tent", -13.4, -12.0, -14, 2.3, .34), ("crates", -10.2, -7.4, -24, 1.4, .26),
    ("tarp", -7.3, -7.9, 30, 1.4, .26), ("cart", -4.8, -6.5, -35, 1.2, .14), ("drums", -2.4, -8.3, 40, 1.1, .20), ("blocks", -17.2, -13.6, 10, 1.8, .30),
    ("crates", -23.4, -11.2, 40, 1.4, .26), ("drums", -8.8, -11.4, 0, 1.2, .2),
    ("anchor", -31.6, 9.2, 0, .7, .12), ("drums", -29.6, 6.7, 15, 1.2, .20), ("crates", -27.0, 8.5, -18, 1.3, .24), ("sledge", -25.8, -13.8, 8, 1.6, .18),
    ("crates", -14.4, -9.0, 30, 1.0, .20), ("skis", -24.3, 7.4, 0, .5, .10), ("coil", -12.6, 7.7, 0, .6, .08), ("drums", -7.6, 6.9, -30, 1.0, .18),
    ("crates", -5.0, 8.2, 14, 1.2, .22), ("bamboo", -2.3, 6.3, 0, .5, .10),
]

# ice anchors of the ship's lines: x, z, yaw (the first one stands in the camp)
MOORINGS = [(-31.6, 9.2, 0), (-31.4, -15.5, 10), (-31.2, 23.5, -8)]


_ss, _hash, _sast, _dist, _smooth, _plate = K.ss, K._cell, K.sastrugi, K.dist, K.bent, K.plate      # shared with other snow places (snowkit.py)


# ---------------------------------------------------------------- the shape of the snow
def _vn(x, z, cell, seed):
    """smooth noise 0..1 with features about `cell` metres wide"""
    u, v = np.asarray(x, float) / cell, np.asarray(z, float) / cell
    i, j = np.floor(u), np.floor(v)
    fu, fv = u - i, v - j
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    i, j = i.astype(np.int64), j.astype(np.int64)
    a, b, c, d = _hash(i, j, seed), _hash(i + 1, j, seed), _hash(i, j + 1, seed), _hash(i + 1, j + 1, seed)
    return a + (b - a) * fu + (c - a) * fv + (a - b - c + d) * fu * fv


def _st(x, z):
    """metres along the wind and across it (the +t side faces the sun)"""
    return x * WIND[0] + z * WIND[1], -x * WIND[1] + z * WIND[0]


def edge_x(z):
    """where the shelf ends: a wandering line, nearly straight where the ship lies"""
    z = np.asarray(z, float)
    far = _ss((np.abs(z - 4) - 24) / 30)
    return EDGE_X + .30 * np.sin(z * .43 + 1.0) + .20 * np.sin(z * 1.07 + 2.2) + far * (2.6 * np.sin(z * .083 + .5) + 1.2 * np.sin(z * .21))


def _dcamp(x, z):
    """metres outside the level camp floor"""
    return np.hypot(np.maximum(np.maximum(FLOOR[0] - x, x - FLOOR[1]), 0), np.maximum(np.abs(z) - FLOOR[2], 0))


def _dtrek(x, z):
    return np.hypot(np.maximum(np.maximum(TREKBAND[0] - x, x - TREKBAND[1]), 0), np.maximum(np.abs(z) - TREKBAND[2], 0))


def _free(x, z):
    """0 where people, wheels and things stand (the snow stays level there), 1 where the wind may cut"""
    k = np.minimum(_ss(_dcamp(x, z) / 1.5), _ss(_dtrek(x, z) / 1.3))
    k = np.minimum(k, _ss((x - edge_x(z) - .3) / 1.6))            # a clean lip along the edge
    for _k, ox, oz, _y, r, _h in CAMP:
        k = np.minimum(k, _ss((np.hypot(x - ox, z - oz) - r) / .9))
    return k


def _drift(x, z):
    """snow piled up in the lee of every object, scoured away on its windward side"""
    y = np.zeros(np.shape(x))
    for _k, ox, oz, _y, r, h in CAMP:
        ds, dt = _st(x - ox, z - oz)
        tail = h * np.exp(-(dt / (.62 * r)) ** 2) * np.clip(1 - ds / (4.2 * r), 0, 1) ** 1.3 * _ss((ds + .8 * r) / (.9 * r))
        y += tail - .05 * np.exp(-(((ds + 1.25 * r) / (.5 * r)) ** 2 + (dt / (1.1 * r)) ** 2))
    return y * _ss(_dcamp(x, z) / .8)


# where sledges were hauled from the ramp foot to the piles (centre lines; two runners .5 m apart)
SLEDGE_RUNS = [_smooth(q) for q in (
    [(-26.6, 3.2), (-24.5, 4.4), (-22.6, 5.2), (-21.9, 6.1)], [(-26.4, -3.4), (-23.5, -4.6), (-19.5, -5.0), (-16.6, -5.9)],
    [(-25.8, 3.8), (-20, 4.5), (-13, 4.9), (-8.2, 5.4)], [(-26.0, -3.9), (-17, -4.4), (-11.0, -5.2), (-7.6, -6.6)])]
TREK_RUNS = [_smooth(q) for q in ([(16, 5.7), (22, 4.9), (27.5, 4.35), (32, 4.75), (36.5, 4.15), (41, 4.9), (47, 5.9)], [(17, 4.2), (24, 5.5), (30.5, 5.35), (35.5, 5.25), (39.5, 4.2), (45, 4.6)])]   # hand sledges, on the trek


def _prints():
    """boot prints: trails between the ramp foot, the car and the piles, and places where people stood about"""
    r = np.random.default_rng(40)
    P_ = []

    def trail(a, b, wob=.25):
        a, b = np.array(a, float), np.array(b, float)
        n = int(np.linalg.norm(b - a) / .62)
        hd = math.atan2(b[1] - a[1], b[0] - a[0])
        for k in range(n):
            c = a + (b - a) * (k + r.uniform(.2, .8)) / n
            sd = 1 if k % 2 else -1
            h = hd + r.normal(0, .12)
            P_.append((c[0] - math.sin(hd) * .11 * sd + r.normal(0, wob * .2), c[1] + math.cos(hd) * .11 * sd + r.normal(0, wob * .2), h + sd * .14))

    def mill(c, rad, n):
        for _ in range(n):
            a, d = r.uniform(0, 6.28), rad * math.sqrt(r.uniform(0, 1))
            P_.append((c[0] + math.cos(a) * d, c[1] + math.sin(a) * d, r.uniform(0, 6.28)))
    for sz in (1, -1):
        trail((-26.5, 3.3 * sz), (-16.5, 4.0 * sz))
        trail((-16.5, 4.3 * sz), (-7.2, 3.9 * sz))
        trail((-26.2, 3.7 * sz), (-21.5, 5.6 * sz))
        trail((-15.2, 5.6 * sz), (-12.4, 3.1 * sz))
        trail((-9.0, 5.6 * sz), (-10.6, 3.2 * sz))
        trail((-14.6, 2.9 * sz), (-9.4, 3.0 * sz), .5)
        mill((-12.0, 4.2 * sz), 1.4, 13)
        mill((-14.4, 3.5 * sz), .8, 5)
        mill((-9.3, 3.5 * sz), .8, 5)
    mill((-25.0, 3.5), 1.5, 18)
    trail((-27.0, 1.9), (-23.2, 4.9))
    trail((-23.2, 2.0), (-26.6, 5.0))
    for a, b in (((41.5, 4.75), (36.6, 4.75)), ((36.6, 4.75), (33.2, 5.3)), ((40.8, 3.75), (33.2, 3.85)), ((31.4, 4.6), (24.8, 4.0)), ((31.4, 5.75), (28.0, 4.85)), ((28.0, 4.85), (24.6, 5.0))):
        trail(a, b)                                               # people who walked beside the wheel grooves
    return P_


PRINTS = _prints()


def _stamp(X, Z, H):
    """presses the boot prints into a fine grid as real dents: a sole and a heel with soft walls, a little snow pushed up in front"""
    x0, z0, c = X[0, 0], Z[0, 0], X[0, 1] - X[0, 0]
    for n, (px, pz, hd) in enumerate(PRINTS):
        i0, i1 = int((px - .3 - x0) / c), int((px + .3 - x0) / c) + 2
        j0, j1 = int((pz - .3 - z0) / c), int((pz + .3 - z0) / c) + 2
        if i1 < 1 or j1 < 1 or i0 > X.shape[1] - 2 or j0 > X.shape[0] - 2:
            continue
        sl = (slice(max(j0, 0), j1), slice(max(i0, 0), i1))
        dx, dz = X[sl] - px, Z[sl] - pz
        a, b = dx * math.cos(hd) + dz * math.sin(hd), -dx * math.sin(hd) + dz * math.cos(hd)
        e1 = (np.abs(a - .048) / .108) ** 2.4 + (np.abs(b) / (.052 + .008 * np.clip(a / .1, -1, 1))) ** 2.4    # the sole, wider at the toe
        e2 = (np.abs(a + .108) / .047) ** 2.4 + (np.abs(b) / .041) ** 2.4                                        # the heel
        dent = np.maximum(_ss((1.08 - e1) / .8), 1.12 * _ss((1.08 - e2) / .8))
        deep = .018 + .014 * float(_hash(n, 3, 9))                # some are older and half blown in
        push = .005 * np.exp(-((a - .19) / .035) ** 2 - (b / .06) ** 2)
        H[sl] += -deep * dent + push
    return H


def F(x, z, tier=2):
    """height of the snow. tier 0: swell and dunes (far ground); 1: + wind ridges, wheel grooves, drifts;
    2: + thin eroded layers, sledge and wheel tracks, cracks; 3: + the finest unevenness (boot prints are stamped afterwards)"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    s, t = _st(x, z)
    free, dc = _free(x, z), _dcamp(x, z)
    open_ = _ss((dc - 6) / 40)
    y = .55 * open_ * (_vn(x, z, 46, 11) - .5) + .20 * _ss((dc - 2) / 22) * free * (_vn(x, z, 13, 12) - .5)
    y = y + 3.4 * _ss((x - 120) / 190) ** 1.3                    # the shelf rises a little inland
    y = y + 1.5 * np.exp(-((x - 168 - 18 * np.sin(z / 55)) / 11) ** 2) * (.55 + .9 * _vn(x, z, 17, 13))      # the swell under the far pressure ridge
    y = y + .50 * open_ * free * _sast(s, t, 21.0, 6.5, 31)       # long dunes far out
    if tier >= 1:
        a = (.085 + .215 * _ss((dc - 1.5) / 16)) * free
        y = y + a * _sast(s, t, 5.2, 1.56, 41) + .55 * a * _sast(s, t, 2.6, .78, 43)
        y = y + _drift(x, z)
        # wheel grooves of the trek: level floors where the car stands, sunk a quarter of a metre further east, snow pushed up along both edges
        g = _ss((x - 23.2) / 1.1) * (1 - _ss((x - 104) / 7))
        d = np.abs(np.abs(z) - TRACK)
        lane = _ss((.58 - d) / .12) * g
        floor = -.25 * _ss((x - 37.5) / 4.5) + .005 * np.sin(x * 2.3 + np.sign(z))
        berm = .19 * np.exp(-((d - .80) / .15) ** 2) * (.5 + 1.0 * _vn(x, z, .55, 61)) * g
        y = y * (1 - lane) + floor * lane + berm
        # the ramp lies bedded in the snow near its foot
        bed = _ss((x + 30.6) / .4) * _ss((-27.02 - x) / .12) * _ss((2.95 - np.abs(z)) / .15)
        y = y - .06 * bed + .02 * np.exp(-((x + 26.9) / .16) ** 2) * _ss((2.9 - np.abs(z)) / .2)
    if tier >= 2:
        lay = _vn(x, z, 2.3, 51) * .7 + _vn(x, z, .8, 52) * .3    # thin layers the wind has eaten into, with crisp little steps
        k = lay * 7
        y = y + (.010 + .085 * free) * ((np.floor(k) + _ss((k - np.floor(k) - .70) / .30)) / 7 - .5)
        y = y + (.006 + .012 * free) * (_vn(x, z, .33, 53) - .5) * 2
        # the car's tracks from the ramp to where it stuck: pressed in a finger deep
        d = np.abs(np.abs(z) - TRACK)
        trk = _ss((x + 27.4) / .5) * _ss((-8.3 - x) / .9)
        y = y - .014 * _ss((.52 - d) / .07) * trk + .012 * np.exp(-((d - .60) / .06) ** 2) * trk * (.4 + 1.2 * _vn(x, z, .3, 54))
        for run in SLEDGE_RUNS:                                   # sledge runners
            dd = np.abs(_dist(x, z, run) - .25)
            y = y - .016 * _ss((.05 - dd) / .03) + .006 * np.exp(-((dd - .085) / .03) ** 2)
        if np.max(x) > 16:                                        # out on the trek the snow is softer: the runners of the hand sledges cut deeper
            for run in TREK_RUNS:
                dd = np.abs(_dist(x, z, run) - .27)
                y = y - .050 * _ss((.075 - dd) / .045) + .020 * np.exp(-((dd - .125) / .045) ** 2) * (.4 + 1.2 * _vn(x, z, .4, 56))
        # cracks running along the edge, away from the ramp
        for off, amp, ph in ((2.1, .9, .3), (4.6, 1.3, 2.1)):
            cx = edge_x(z) + off + amp * np.sin(z * .19 + ph) + .25 * np.sin(z * .9 + ph)
            y = y - .30 * np.clip(1 - np.abs(x - cx) / .15, 0, 1) * _ss((np.abs(z - 1) - 8.5) / 3) * _ss((60 - np.abs(z)) / 10)
    if tier >= 3:
        y = y + .004 * (_vn(x, z, .11, 55) - .5) * 2
    return y


def snow(x, z):
    """the snow surface at x, z (numbers or arrays), for standing things on it"""
    one = np.ndim(x) == 0 and np.ndim(z) == 0
    x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float)))
    y = F(x, z, 2)
    return float(y[0]) if one else y


def height(x, z):
    """what people stand on at x, z (numbers or arrays): the snow, and the planks of the ramp where it lies.
    The place sets S.land to this, so people given as "at": [x, z] stand on it and walking people follow it"""
    one = np.ndim(x) == 0 and np.ndim(z) == 0
    x, z = np.broadcast_arrays(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float)))
    y = np.where((x >= RAMP_TOP[0]) & (x <= RAMP_FOOT[0]) & (np.abs(z) <= RAMP_W / 2), ramp_y(x), F(x, z, 2))
    return float(y[0]) if one else y


class _Lv:
    """one grid of the ground. Finer grids lie inside coarser ones; at its border a grid takes the coarser one's shape, so no gap opens"""

    def __init__(s, x0, x1, z0, z1, cell, tier, parent=None, fade=None):
        s.x0, s.x1, s.z0, s.z1, s.c, s.tier, s.parent, s.kids = x0, x1, z0, z1, cell, tier, parent, []
        s.nx, s.nz = int(round((x1 - x0) / cell)), int(round((z1 - z0) / cell))
        X, Z = np.meshgrid(x0 + np.arange(-1, s.nx + 2) * cell, z0 + np.arange(-1, s.nz + 2) * cell)     # one cell more on every side, for the slopes
        H = F(X, Z, tier)
        if tier >= 3:
            H = _stamp(X, Z, H)
        if parent is not None:
            parent.kids.append(s)
            if parent.tier != tier:                               # what only this grid can show fades out towards its border
                inn = np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Z - z0, z1 - Z))
                k = _ss(inn / (fade or 7 * cell))
                H = F(X, Z, parent.tier) * (1 - k) + H * k
        gz, gx = np.gradient(H, cell)
        N = np.stack([-gx, np.ones_like(gx), -gz], 2)
        s.X, s.Z, s.H, s.N = X, Z, H, N / np.linalg.norm(N, axis=2, keepdims=True)
        if parent is not None:
            s.snap()

    def at(s, x, z):
        """this grid's own surface (straight between its points)"""
        fx, fz = (np.asarray(x, float) - s.x0) / s.c + 1, (np.asarray(z, float) - s.z0) / s.c + 1
        i, j = np.clip(np.floor(fx + 1e-7).astype(int), 0, s.H.shape[1] - 2), np.clip(np.floor(fz + 1e-7).astype(int), 0, s.H.shape[0] - 2)
        tx, tz = fx - i, fz - j
        return (s.H[j, i] * (1 - tx) + s.H[j, i + 1] * tx) * (1 - tz) + (s.H[j + 1, i] * (1 - tx) + s.H[j + 1, i + 1] * tx) * tz

    def snap(s):
        p, H, X, Z = s.parent, s.H, s.X, s.Z
        for sl in ((1, slice(1, -1)), (-2, slice(1, -1)), (slice(1, -1), 1), (slice(1, -1), -2)):
            H[sl] = p.at(X[sl], Z[sl])

    def quads(s, holes=()):
        """points, slopes and the squares that are really there: not under a finer grid, not beyond the edge, not in a hole"""
        X, Z, H, N = (a[1:-1, 1:-1] for a in (s.X, s.Z, s.H, s.N))
        idx = np.arange(X.size).reshape(X.shape)
        qx, qz = X[:-1, :-1] + s.c / 2, Z[:-1, :-1] + s.c / 2
        ok = qx > edge_x(qz) - .32
        for k in s.kids:
            ok &= ~((qx > k.x0) & (qx < k.x1) & (qz > k.z0) & (qz < k.z1))
        for a, b, c, d in holes:
            ok &= ~((qx > a) & (qx < b) & (qz > c) & (qz < d))
        Q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], 2)[ok]
        V = np.stack([X, H, Z], 2).reshape(-1, 3)
        return V, N.reshape(-1, 3), Q, qx[ok], qz[ok]


def _emit(S, V, N, Q, mat, **k):
    """adds squares of a grid as one surface; the picture on it lies along the wind"""
    if not len(Q):
        return
    tri = np.vstack([Q[:, [2, 1, 0]], Q[:, [3, 2, 0]]])
    used, inv = np.unique(tri, return_inverse=True)
    v = V[used]
    S.add(Mesh(v, inv.reshape(-1, 3), N[used], np.stack(_st(v[:, 0], v[:, 2]), 1)), mat, **k)


# ---------------------------------------------------------------- painted surfaces
_MEMO = {}


def _wrapmap(img, dx, dy):
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    return cv2.remap(np.pad(img, ((0, 1), (0, 1)), mode="wrap"), ((xx + dx) % n).astype(np.float32), ((yy + dy) % n).astype(np.float32), cv2.INTER_LINEAR)


def _aniso(n, cells, seed, long_, oct_=3):
    """tileable noise stretched along the picture's x: `cells` across, cells / long_ along"""
    return np.clip(cv2.resize(T.noise(n // 2, cells, seed, oct_, w=max(8, int(n / (2 * long_)))), (n, n), interpolation=cv2.INTER_CUBIC), 0, 1)


def _nmap(h, px, gain=1.0):
    """relief picture from heights in metres; px = metres per pixel"""
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px)
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * px)
    N = np.dstack([-dx * gain, dy * gain, np.ones_like(h)])
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    return T.done((N * .5 + .5) * 255)


def _grey(q):
    return T.done(np.repeat(np.clip(q, 0, 1)[..., None] * 255, 3, 2))


def _terr(q, levels, riser=.25):
    """heights 0..1 cut into thin layers with crisp little steps, as the wind eats into packed snow"""
    k = np.clip(q, 0, 1) * levels
    return (np.floor(k) + _ss((k - np.floor(k) - (1 - riser)) / riser)) / levels


def _sparks(n, seed, count):
    r = np.random.default_rng(seed)
    sp = np.zeros((n, n), np.float32)                             # single crystals that flash
    for c in r.integers(2, n - 2, (count, 2)):
        cv2.circle(sp, (int(c[0]), int(c[1])), int(r.integers(1, 3)), 1.0, -1)
    return sp


def _steep(q, k):
    """waves blown over to one side: a long back, a short steep front (no closed lines, which would look like worms)"""
    return _wrapmap(q, (q - .5) * q.shape[0] * k, 0)


def _crust(n, seed):
    """wind-packed snow, heights in metres, wind along the picture's x: soft low drifts leaning over, small ripples on them, grain"""
    k = ("crust", n, seed)
    if k not in _MEMO:
        big = T.noise(n, 3, seed + 1, 3)
        lay = _steep(_aniso(n, 6, seed, 1.9, 2), .060)
        mid = _steep(_aniso(n, 17, seed + 9, 2.2, 2), .018)
        rip = _steep(_aniso(n, 46, seed + 4, 2.6, 2), .006)
        grain, crumb = T.noise(n, 260, seed + 3, 2), T.noise(n, 90, seed + 5, 2)
        h = .052 * lay + .016 * mid * (.35 + .9 * big) + .0042 * rip + .0022 * crumb + .0011 * grain + .008 * big
        _MEMO[k] = h.astype(np.float32), lay, big, _sparks(n, seed, 1500)
    return _MEMO[k]


def _trod(n, seed, tile):
    """trampled snow: boot prints pressed in, their rims pushed up, kicked crumbs lying between them"""
    k = ("trod", n, seed)
    if k not in _MEMO:
        h0, lay, big, sp = _crust(n, seed + 20)
        r = np.random.default_rng(seed)
        px = n / tile
        yy, xx = np.mgrid[-int(.34 * px):int(.34 * px) + 1, -int(.34 * px):int(.34 * px) + 1].astype(np.float32) / px
        dent = np.zeros((n, n), np.float32)
        rim = np.zeros((n, n), np.float32)
        for _ in range(int(tile * tile * 5.0)):
            a, deep = float(r.choice([0, math.pi])) + float(r.normal(0, .7)), float(r.uniform(.15, 1)) ** 1.3
            u, v = xx * math.cos(a) + yy * math.sin(a), -xx * math.sin(a) + yy * math.cos(a)
            w = .050 + .010 * np.clip(u / .13, -1, 1)             # a boot: a narrow heel, a wider ball
            d = np.maximum(np.abs(u) - .085, 0) ** 2 + (v * .062 / w) ** 2
            d = np.sqrt(d)
            f = (1 - _ss((d - .012) / .085)) * deep
            m = np.exp(-((d - .105) / .034) ** 2) * deep
            cx, cy = r.integers(0, n, 2)
            ix, iy = (cx + np.arange(xx.shape[1]) - xx.shape[1] // 2) % n, (cy + np.arange(xx.shape[0]) - xx.shape[0] // 2) % n
            g = np.ix_(iy, ix)
            rim[g] = rim[g] * (1 - f) + m * (1 - f)
            dent[g] = np.maximum(dent[g] * (1 - .6 * np.clip(m, 0, 1)), f)
        clod = np.zeros((n, n), np.float32)
        for c in r.integers(8, n - 8, (int(tile * tile * 26), 2)):
            cv2.circle(clod, (int(c[0]), int(c[1])), max(1, int(r.uniform(.003, .016) * px)), float(r.uniform(.4, 1)), -1, cv2.LINE_AA)
        clod = cv2.GaussianBlur(clod, (0, 0), .0032 * px)
        small = T.noise(n, int(tile / .07), seed + 1, 3)
        h = h0 * .70 - .020 * T.blur(dent, .010 * px) + .007 * T.blur(rim, .012 * px) + .010 * clod + .0080 * small
        _MEMO[k] = h.astype(np.float32), dent, small, clod, big, sp
    return _MEMO[k]


def tex_snow(what="c", n=2048, seed=3, tile=4.8):
    h, ter, big, sp = _crust(n, seed)
    if what == "n":
        return _nmap(h, tile / n, 1.0)
    if what == "g":
        return _grey(cv2.resize(.97 - .10 * ter - .8 * sp, (n // 2, n // 2), interpolation=cv2.INTER_AREA))
    im = T.paint("#f4f7fc", "#dde7f7", "#ffffff", np.clip(.5 + .50 * (ter - .5) + .30 * (big - .5), 0, 1)).astype(np.float32)
    im = im + (255 - im) * (sp * .8)[..., None]
    return T.done(im)


def tex_trod(what="c", n=2048, seed=5, tile=5.2):
    h, dent, small, clod, big, sp = _trod(n, seed, tile)
    if what == "n":
        return _nmap(h, tile / n, 1.0)
    if what == "g":
        return _grey(cv2.resize(.97 - .16 * dent - .6 * sp, (n // 2, n // 2), interpolation=cv2.INTER_AREA))
    im = T.paint("#f1f5fc", "#d3e0f5", "#ffffff", np.clip(.56 - .26 * dent - .08 * small + .30 * (big - .5) + .30 * clod, 0, 1)).astype(np.float32)
    im = im + (255 - im) * (sp * .6)[..., None]
    return T.done(im)


def tex_packed(what="c", n=1024, seed=7, tile=2.4):
    """snow pressed hard and smooth by a tyre without tread: faint streaks along the run, a glazed skin"""
    st = _aniso(n, 30, seed, 12)
    big = T.noise(n, 4, seed + 1, 3)
    h = .0016 * st + .0030 * big
    if what == "n":
        return _nmap(h.astype(np.float32), tile / n, 1.3)
    if what == "g":
        return _grey(cv2.resize(.52 + .30 * st, (n // 2, n // 2), interpolation=cv2.INTER_AREA))
    return T.done(T.paint("#dbe6f6", "#b9cbea", "#f4f8ff", np.clip(.30 + .40 * big + .30 * st, 0, 1)))


def tex_churn(what="c", n=1024, seed=9, tile=1.8):
    """snow thrown up by a spinning wheel: lumps and crumbs"""
    a, b = T.noise(n, 9, seed, 3), T.noise(n, 34, seed + 1, 2)
    lum = np.clip((a - .35) * 2.2, 0, 1) ** .7 * .6 + np.clip((b - .4) * 2.4, 0, 1) * .4
    h = .05 * lum
    if what == "n":
        return _nmap(h.astype(np.float32), tile / n, 1.2)
    if what == "g":
        return _grey(cv2.resize(.9 + .1 * lum, (n // 2, n // 2), interpolation=cv2.INTER_AREA))
    return T.done(T.paint("#e6ecf8", "#b4c6ea", "#ffffff", np.clip(.16 + .90 * lum, 0, 1)))


def _shelf(n, tile):
    k = ("shelf", n)
    if k not in _MEMO:
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        s, t = (xx + .5) / n * tile, tile - (yy + .5) / n * tile
        h = .30 * _sast(s, t, tile / 6, tile / 20, 141, wrap=(6, 20), gap=.42) + .20 * _sast(s, t, tile / 9, tile / 26, 143, wrap=(9, 26), gap=.5)
        h = h + .12 * _sast(s, t, tile / 14, tile / 44, 145, wrap=(14, 44), gap=.4) + .10 * T.noise(n, 4, 17, 3) + .010 * _aniso(n, 90, 18, 5)
        _MEMO[k] = h.astype(np.float32)
    return _MEMO[k]


def tex_shelf(what="c", n=2048, tile=31.2):
    """the open shelf seen from afar: the same wind ridges, painted, so they reach to the horizon"""
    h = _shelf(n, tile)
    if what == "n":
        return _nmap(T.blur(h, 1.0), tile / n, 1.0)
    if what == "g":
        return _grey(cv2.resize(.96 - .2 * np.clip(h / .4, 0, 1), (n // 2, n // 2), interpolation=cv2.INTER_AREA))
    lo = T.blur(h, 14)
    f = np.clip(.5 + (h - lo) * 1.1 + .25 * (T.noise(n, 6, 19, 3) - .5), 0, 1)
    return T.done(T.paint("#ebf0f9", "#cbd8f0", "#ffffff", f))


def tex_wall(w=2048, hgt=1024, seed=5):
    """the cut face of the shelf: packed snow in layers at the top, blue ice below, fractures, frost"""
    r = np.random.default_rng(seed)
    v = np.linspace(1, 0, hgt)[:, None] * np.ones((1, w))                        # 1 at the top
    wob = cv2.resize(T.noise(256, 5, seed, 3), (w, hgt)) - .5
    lay = v + wob * .07
    top, mid, low, deep = (T.rgb(c) for c in ("#eef4fb", "#b9dcf2", "#6fb2e2", "#2f7fbe"))
    f = np.clip(lay, 0, 1)[..., None]
    im = np.where(f > .72, mid + (top - mid) * (f - .72) / .28, np.where(f > .30, low + (mid - low) * (f - .30) / .42, deep + (low - deep) * f / .30)).astype(np.float32)
    band = .5 + .5 * np.sin(lay * 58 + 6 * cv2.resize(T.noise(256, 3, seed + 1, 2), (w, hgt)))
    im *= (.90 + .12 * band)[..., None]
    for yb in r.uniform(.12, .95, 9):                             # thin dark lenses of clear ice between the layers
        pts = np.array([[x, (1 - yb - wob[int((1 - yb) * (hgt - 1)), x] * .07) * hgt] for x in range(0, w, 8)] + [[w, (1 - yb) * hgt]], np.int32)
        cv2.polylines(im, [pts], False, tuple(float(q) for q in deep * 1.05), int(r.integers(2, 5)), cv2.LINE_AA)
        cv2.polylines(im, [pts + [0, 4]], False, (250, 253, 255), 1, cv2.LINE_AA)
    for _ in range(70):                                           # fractures run down the face
        p = np.array([r.uniform(0, w), r.uniform(0, hgt * .7)])
        a = math.pi / 2 + r.normal(0, .25)
        q = [p.copy()]
        for _ in range(int(r.integers(4, 14))):
            a += r.normal(0, .35)
            a = float(np.clip(a, .6, 2.5))
            p = p + np.array([math.cos(a), math.sin(a)]) * r.uniform(18, 46)
            q.append(p.copy())
        for ox in (-w, 0, w):
            cv2.polylines(im, [np.int32(np.array(q) + [ox, 0])], False, (26, 84, 140), int(r.integers(2, 6)), cv2.LINE_AA)
            cv2.polylines(im, [np.int32(np.array(q) + [ox + 5, 0])], False, (232, 246, 255), 1, cv2.LINE_AA)
    frost = np.clip((cv2.resize(T.noise(512, 7, seed + 3, 4), (w, hgt)) - .56) * 5, 0, 1)[..., None] * np.clip(v * 1.6 - .2, 0, 1)[..., None]
    im = im * (1 - frost) + np.array([246, 250, 255], np.float32) * frost
    return T.done(im)


def _facets(w, h, count, seed, stretch=2.6):
    """a face broken into flat pieces: tone of every piece 0..1, how near its border, repeats sideways"""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(seed)
    p = np.stack([r.uniform(0, w, count), r.uniform(0, h, count)], 1)
    tone = r.uniform(0, 1, count)
    q = np.vstack([p, p - [w, 0], p + [w, 0]]) / [1, stretch]
    X, Y = np.meshgrid(np.arange(0, w, 2.0), np.arange(0, h, 2.0))
    wx = 26 * (cv2.resize(T.noise(256, 6, seed + 1, 3), (X.shape[1], X.shape[0])) - .5)
    d, i = cKDTree(q).query(np.stack([(X + wx).ravel(), (Y / stretch).ravel()], 1), k=2)
    up = lambda a: cv2.resize(a.reshape(X.shape).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return up(tone[i[:, 0] % count]), np.clip(up(d[:, 1] - d[:, 0]) / 6, 0, 1)


def tex_cliff(w=2048, h=1024, seed=15):
    """the high barrier far off, 60 m of it: weathered snow on top, pressed blue ice below, broken into flat upright faces whose edges catch the light, layers under the rim"""
    v = np.linspace(1, 0, h)[:, None] * np.ones((1, w), np.float32)
    wob = cv2.resize(T.noise(256, 3, seed, 3), (w, h)) - .5
    lay = v + wob * .10
    stops = [(0, "#2f86b8"), (.10, "#57a6d2"), (.28, "#86bfe2"), (.50, "#a9d0ea"), (.70, "#cfe0ee"), (.86, "#e8eef3"), (1, "#f6f6f5")]
    im = np.stack([np.interp(lay, [a for a, _ in stops], [T.rgb(c)[k] for _, c in stops]) for k in range(3)], 2).astype(np.float32)
    tone, bd = _facets(w, h, 150, seed + 2, 3.4)
    t2, b2 = _facets(w, h, 620, seed + 3, 2.2)
    im *= (.80 + .32 * tone + .12 * (t2 - .5))[..., None] * np.array([.96, 1.0, 1.03], np.float32)
    im += (T.rgb("#f2f9ff") - im) * (.50 * (1 - _ss(bd / .14)) + .16 * (1 - _ss(b2 / .14)))[..., None]
    fl = cv2.resize(T.noise(1024, 60, seed + 5, 3)[:8], (w, h), interpolation=cv2.INTER_CUBIC)
    im *= (.93 + .14 * fl)[..., None]
    r = np.random.default_rng(seed)
    for y in np.r_[r.uniform(.60, .97, 7), r.uniform(.3, .5, 1)]:
        d = (lay - y) * h
        g = _ss((cv2.resize(T.noise(256, 5, seed + int(y * 900), 3), (w, h)) - .35) / .3)
        im *= (1 - .15 * g * np.exp(-(d / 3.0) ** 2))[..., None]
        im += (T.rgb("#ffffff") - im) * (.30 * g * np.exp(-((d - 6) / 3.6) ** 2))[..., None]
    return T.done(im)


def tex_canvas(n=1024, seed=21):
    """tent cloth: weave, sewn seams with a doubled edge, weather stains"""
    wv = T.noise(n, 160, seed, 2)
    im = T.paint("#cdbb90", "#a89468", "#e6d8b2", np.clip(.5 + (wv - .5) * .5 + (T.noise(n, 4, seed + 1, 3) - .5) * .6, 0, 1)).astype(np.float32)
    for k in range(4):
        x = k * n // 4 + 20
        cv2.line(im, (x, 0), (x, n), (112, 96, 66), 5)
        cv2.line(im, (x + 7, 0), (x + 7, n), (236, 226, 196), 2)
        for y in range(0, n, 22):
            cv2.line(im, (x - 12, y), (x - 12, y + 10), (96, 82, 58), 2, cv2.LINE_AA)
    return T.done(im)


def tex_words(text, w=512, h=128, fg="#1d1d24", pad=.14):
    """stencilled letters on nothing"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    size = int(h * (1 - 2 * pad))
    f = ImageFont.truetype(FONT, size)
    while d.textlength(text, font=f) > w * .92 and size > 10:
        size -= 3
        f = ImageFont.truetype(FONT, size)
    bb = d.textbbox((0, 0), text, font=f)
    d.text(((w - bb[2] - bb[0]) / 2, (h - bb[3] - bb[1]) / 2), text, font=f, fill=fg)
    a = np.asarray(im).copy()
    cut = np.ones((h, w), np.float32)                             # the bridges of a stencil plate
    for x in range(0, w, max(18, size // 2)):
        cut[:, x:x + 3] = 0
    a[..., 3] = (a[..., 3] * cut * .86).astype(np.uint8)
    return a


_PAINTERS = (_crust, _trod, _terr, _sparks, tex_snow, tex_trod, tex_packed, tex_churn, _shelf, tex_shelf, tex_wall, tex_cliff, tex_canvas, tex_words, _nmap, _aniso, _sast)
_PAINTERS_LATE = ('tex_hull', 'tex_board')


def _tx(S, name, fn, *a):
    """paints a surface once; a new file name whenever the painting code changes, so no stale picture is ever used"""
    if "src" not in _MEMO:
        _MEMO["src"] = "".join(inspect.getsource(f) for f in _PAINTERS + tuple(globals()[k] for k in _PAINTERS_LATE))
    key = hashlib.md5((_MEMO["src"] + repr(a)).encode()).hexdigest()[:6]
    return T.get(S.texdir, f"mapice_{name}_{key}", fn, *a)


def _mat3(S, name, color, fn, uv, rough, bump, **k):
    """a surface with its own relief and gloss pictures"""
    S.mat(name, color, _tx(S, name + "_c", fn, "c"), uv, rough, **k)
    S.mats[name].update(nrm=_tx(S, name + "_n", fn, "n"), gls=_tx(S, name + "_g", fn, "g"), bump=bump)


def snow_mats(S):
    """the snow and ice surfaces alone, for a snow place of your own: ice_snow (wind-packed, seen close), ice_trod (trampled),
    ice_packed (pressed by tyres), ice_churn (thrown up), ice_shelf (open snow far away, 31 m a tile), ice_wall and ice_cliff
    (cut faces), ice_cut, ice_deep, ice_blue, ice_under, ice_icicle, ice_sea, ice_far, ice_far2, ice_rock, ice_rock2,
    ice_void, ice_cap (snow lying on things), ice_block. The pictures lie along the wind: give a mesh uv = snowkit.along(x, z)"""
    _mat3(S, "ice_snow", SNOW, tex_snow, 4.8, .62, 1.8)          # wind-packed snow, close up
    _mat3(S, "ice_trod", SNOW, tex_trod, 5.2, .62, 1.8)          # trampled snow of the camp
    _mat3(S, "ice_packed", "#c9cdd4", tex_packed, 2.4, .40, 1.4)  # pressed smooth by the tyres
    _mat3(S, "ice_churn", SNOW, tex_churn, 1.8, .75, 1.8)        # thrown up by the wheels
    _mat3(S, "ice_shelf", SNOW, tex_shelf, 31.2, .66, 1.8)       # the open shelf far away
    S.mat("ice_wall", "#e4eef8", _tx(S, "wall", tex_wall), 1.0, .22, emit=.10, bump=.9)
    S.mat("ice_cliff", "#e6eef8", _tx(S, "cliff25", tex_cliff), 1.0, .5, emit=.05, bump=.7)
    S.mat("ice_cut", "#a9cbea", rough=.35, emit=.10)             # snow cut open: the blue inside of a pit or a crack
    S.mat("ice_deep", "#3f7fb6", rough=.3, emit=.12)             # the bottom of a crack, the undercut at the water
    S.mat("ice_blue", "#9fd0ee", rough=.14, emit=.16)            # clear ice: floes, brash, blocks
    S.mat("ice_under", "#49c3cf", kind="flat", alpha=.42)        # ice seen through the water
    S.mat("ice_icicle", "#d8ecfb", rough=.12, emit=.22, alpha=.88)
    S.mat("ice_sea", "#ffffff", T.get(S.texdir, "mapice_sea", T.water, "#0b2c4e", "#164c76", "#a9dbe8"), 16.0, .12, metal=.2, bump=.55, flow=(.004, .006))
    S.mat("ice_far", "#d9dde6", rough=.9)                        # far snow slopes
    S.mat("ice_far2", "#c3cfe8", rough=.95)
    S.mat("ice_rock2", "#6c7ba6", rough=.95)
    S.mat("ice_rock", "#5f6f92", rough=.95)
    S.mat("ice_void", "#141a2c", rough=.95)
    S.mat("ice_cap", "#dfe3ea", rough=.7)                         # snow lying on things: the colour the lit ground shows
    S.mat("ice_block", "#bccae2", rough=.5, emit=.04)             # sawn snow blocks


def mats(S):
    """every material the building blocks of this file use (and those of props.py and snowkit.py they stand on):
    call it once in your own place before you use a block"""
    if "wood_grey" not in S.mats:
        P.mats(S)
    if "pine_w" not in S.mats:
        K.mats(S)
    snow_mats(S)
    S.mat("ice_canvas", "#ffffff", _tx(S, "canvas", tex_canvas), 1.6, .92, bump=.6)
    for k, c in (("r", "#a8322a"), ("g", "#4d6a4f"), ("k", "#2a2c34"), ("y", "#c79a2e")):
        S.mat("ice_drum_" + k, c, rough=.45, metal=.3)
    S.mat("ice_crate_g", "#7d8466", rough=.8)                     # cases painted grey-green
    S.mat("ice_bamboo", "#c9a24e", rough=.6)
    S.mat("ice_flag_o", "#e8641c", rough=.8)
    S.mat("ice_flag_r", "#c2261e", rough=.8)
    S.mat("ice_flag_k", "#22222a", rough=.8)
    S.mat("ice_line", "#9fb2d6", rough=.5, alpha=.55)             # the wheel lines far off
    S.mat("ice_hull", "#ffffff", _tx(S, "hull", tex_hull), 8.0, .6, bump=.5)
    S.mat("ice_white", "#e6e4dc", rough=.55)                      # the ship's white paint
    S.mat("ice_buff", "#d9ae5e", rough=.5)
    S.mat("ice_deck", "#ffffff", T.get(S.texdir, "mapice_deck", T.planks, "#a8916c", 1024, 12), 2.4, .8, bump=.6)


# ---------------------------------------------------------------- ground
def ground(S):
    """the snow in nested grids; returns them by name"""
    A = _Lv(-40, 328, -240, 240, 8.0, 0)
    B = _Lv(-40, 200, -80, 80, 2.0, 0, A)
    Cg = _Lv(-38, 112, -26, 26, .5, 1, B)
    D1 = _Lv(-36, 0, -10.5, 10.5, .125, 2, Cg, 2.5)               # the camp
    D2 = _Lv(17, 44, -7, 7, .125, 2, Cg, 2.5)                     # the trek round the parking place
    D3 = _Lv(44, 104, -6, 6, .25, 2, Cg, 2.5)                     # the grooves further on
    E1 = _Lv(-15.5, -8.5, 2.75, 5.75, .025, 3, D1)                # beside the stuck car, right: fine enough for boot prints
    E2 = _Lv(-15.5, -8.5, -5.75, -2.75, .025, 3, D1)              # and left
    E3 = _Lv(-27.0, -23.0, 1.75, 5.25, .03125, 3, D1)             # the ramp foot
    E4 = _Lv(33.5, 41.0, 3.5, 6.25, .03125, 3, D2)                # the south side of the trek, where a camera stands near the ground: prints and runner marks
    E5 = _Lv(25.0, 31.0, 3.5, 6.25, .03125, 3, D2)
    L = dict(A=A, B=B, C=Cg, D1=D1, D2=D2, D3=D3, E1=E1, E2=E2, E3=E3, E4=E4, E5=E5)
    holes = [pit_rect(k) for k in WHEELS]
    for name, g in L.items():
        V, N, Q, qx, qz = g.quads(holes if name == "D1" else ())
        if name in "AB":
            _emit(S, V, N, Q, "ice_shelf")
            continue
        d = np.abs(np.abs(qz) - TRACK)
        packed = (d < .47) & (((qx > 23.7) & (qx < 108)) | ((qx > -27.2) & (qx < -8.6)))
        trod = (_dcamp(qx, qz) < .6 + 2.4 * _vn(qx, qz, 2.6, 71)) & ~packed
        for i, (_k, ox, oz, _y, r, _h) in enumerate(CAMP):
            trod |= (np.hypot(qx - ox, qz - oz) < r + .5 + 1.2 * _vn(qx, qz, 1.7, 72)) & ~packed
        if name in ("E1", "E2", "E3"):
            trod = ~packed
        _emit(S, V, N, Q[packed], "ice_packed")
        _emit(S, V, N, Q[trod], "ice_trod")
        _emit(S, V, N, Q[~packed & ~trod], "ice_snow")
    return L


def pit_rect(k):
    """the hole cut into the camp grid for one wheel's pit: x0, x1, z0, z1 on grid lines"""
    cx, cz = WHEELS[k]
    c = .125
    x0, x1 = -36 + math.floor((cx - PIT_LEN / 2 - .06 + 36) / c) * c, -36 + math.ceil((cx + PIT_LEN / 2 + .06 + 36) / c) * c
    z0, z1 = (1.25, 2.5) if cz > 0 else (-2.5, -1.25)
    return x0, x1, z0, z1


# ---------------------------------------------------------------- sea, the ice edge
def sea(S):
    xs, zs = np.linspace(-420, EDGE_X + 2.5, 9), np.linspace(-330, 330, 12)
    X, Z = np.meshgrid(xs, zs)
    m = sheet(np.stack([X, X * 0 + SEA_Y, Z], 2), flip=True)
    m.uv = m.v[:, [0, 2]].copy()
    S.add(m, "ice_sea", shadow=False)


def _blob(h, r2, ph, seg=18):
    """a floe: a low drum with a wandering edge"""
    m = cyl(1, h, r2=r2, seg=seg)
    a = np.arctan2(m.v[:, 2], m.v[:, 0])
    kk = 1 + .20 * np.sin(2 * a + ph[0]) + .12 * np.sin(3 * a + ph[1]) + .07 * np.sin(5 * a + ph[2])
    m.v[:, 0] *= kk
    m.v[:, 2] *= kk
    return Mesh(m.v, m.i)


def shore(S):
    """the edge of the shelf: a low wall of blue-white ice with a snow lip, an undercut at the water, icicles; floes and brash in the sea"""
    r = np.random.default_rng(23)
    zs = np.unique(np.r_[np.arange(-120, -26, 2.0), np.arange(-26, 34, .5), np.arange(34, 132.1, 2.0)])
    ex = edge_x(zs)
    seg = np.floor(zs / 1.7 + .3 * np.sin(zs * .9)).astype(int)                # the face breaks into upright columns
    col = (_hash(seg, seg * 0 + 3, 5) - .5) * .30
    # profile: metres out to sea from the edge line, height
    prof = [(-.62, .012), (-.30, .05), (-.02, .07), (.10, .0), (.13, -.16), (.10, -.55), (.20, -.95), (.07, -1.32), (.0, -1.56), (-.42, -1.72), (-.72, -1.98), (-.70, SEA_Y + .02), (-.35, SEA_Y - .12), (.55, SEA_Y - .30), (1.5, SEA_Y - 1.3)]
    rows = []
    for k, (o, y) in enumerate(prof):
        face = 1.0 if 3 <= k <= 8 else .35 if k in (2, 9) else 0.0
        bulge = .10 * np.sin(zs * 2.3 + k) * face
        yy = y + (.03 * np.sin(zs * 1.9 + k * 2.0) if 4 <= k <= 10 else 0) + (height_line(ex - .62, zs) if k == 0 else 0)
        rows.append(np.stack([ex - o - (col + bulge) * face, zs * 0 + yy, zs], 1))
    G = np.array(rows)                                            # profile x along the edge x 3
    for a, b, mat in ((0, 3, "ice_snow"), (3, 9, "ice_wall"), (9, 12, "ice_deep"), (11, 14, "ice_wall")):
        m = sheet(G[a:b + 1])
        if m.n[:, 0].mean() > 0 and mat != "ice_snow" or (mat == "ice_snow" and m.n[:, 1].mean() < 0):
            m = sheet(G[a:b + 1], flip=True)
        if mat == "ice_snow":
            m.uv = np.stack(_st(m.v[:, 0], m.v[:, 2]), 1)
        else:
            m.uv = np.stack([m.v[:, 2] / 6.0, (m.v[:, 1] - (SEA_Y - .2)) / 2.35], 1)
        S.add(m, mat)
    # icicles under the overhang
    near = (zs > -30) & (zs < 40)
    sp = []
    for z0, x0 in zip(zs[near], ex[near]):
        for _ in range(int(r.integers(0, 4))):
            w = r.uniform(.7, 1.5)
            sp.append(((x0 - r.uniform(-.05, .12), -1.50 - r.uniform(0, .12), z0 + r.uniform(0, .5)), (0, r.uniform(0, 360), 0), (w, r.uniform(.14, .62), w)))
    S.add(many(lathe([(.002, -1.0), (.020, -.45), (.036, 0)], 6), sp), "ice_icicle", shadow=False)
    # the turquoise of the shelf's foot shining up through the water
    foot = np.array([np.stack([ex + .3, zs * 0 + SEA_Y + .012, zs], 1), np.stack([ex - 2.2 - .5 * np.sin(zs * .7), zs * 0 + SEA_Y + .012, zs], 1)])
    S.add(sheet(foot), "ice_under", shadow=False)
    floes(S, r)


def height_line(x, z):
    return F(np.asarray(x, float), np.asarray(z, float), 2)


def floes(S, r):
    """ice on the water: big floes with a snow cap (part `floes`), small broken brash between ship, floes and wall (part `brash`)"""
    S.node("floes", (0, 0, 0))
    S.node("brash", (0, 0, 0))
    ship_x = (SHIP_AT[0] - 4.9, SHIP_AT[0] + 4.9)
    spots = []
    while len(spots) < 150:
        x, z, q = -34 - abs(r.normal(0, 60)) - 3, r.uniform(-120, 130), r.uniform(1.2, 6.5) * r.uniform(.5, 1)
        if x < -330 or (ship_x[0] - q < x < ship_x[1] + q and -18 - q < z < 26 + q) or x + q * 1.3 > edge_x(z) - 1.2:
            continue
        if any(math.hypot(x - a, z - b) < (q + c) * 1.08 for a, b, c in spots):
            continue
        spots.append((x, z, q))
    for v in range(5):
        ph = r.uniform(0, 6.28, 3)
        body, cap, halo = [], [], []
        for x, z, q in spots[v::5]:
            a, sx, sz = r.uniform(0, 360), q * r.uniform(.8, 1.25), q * r.uniform(.8, 1.25)
            tilt = (r.normal(0, 1.4), a, r.normal(0, 1.4))
            body.append(((x, SEA_Y - .20, z), tilt, (sx, 1, sz)))
            cap.append(((x, SEA_Y + .20, z), tilt, (sx * .90, 1, sz * .90)))
            halo.append(((x, SEA_Y + .015, z), (0, a, 0), (sx * 1.28, 1, sz * 1.28)))
        S.add(many(_blob(.40, 1.0, ph), body), "ice_blue", node="floes")
        S.add(many(_blob(.10, .88, ph), cap), "ice_far", node="floes", shadow=False)
        S.add(many(_blob(.001, 1.0, ph, 14), halo), "ice_under", node="floes", shadow=False)
    # brash: thick along the wall and round the ship, thinning out to sea
    br = []
    while len(br) < 1100:
        z = r.uniform(-60, 70)
        x = edge_x(z) - .9 - abs(r.normal(0, 5.5)) if r.random() < .75 else r.uniform(-70, -36)
        if ship_x[0] + .3 < x < ship_x[1] - .3 and -15 < z < 23:
            continue
        q = r.uniform(.12, .55) * (1.6 if r.random() < .08 else 1)
        br.append(((x, SEA_Y - q * .10, z), (r.uniform(-16, 16), r.uniform(0, 360), r.uniform(-16, 16)), (q * r.uniform(.8, 1.6), q * r.uniform(.25, .6), q * r.uniform(.7, 1.3))))
    S.add(many(box(1, 1, 1, 0), br[::2]), "ice_blue", node="brash")
    S.add(many(box(1, 1, 1, 0), br[1::2]), "ice_far", node="brash")


# ---------------------------------------------------------------- far away
def _ring(S, seed, r0, r1, h, mats_, y=-3.0, arc=(-180, 180), n=260, rock=.0, cx=0.0, cz=0.0):
    """a far range of ice mountains round the place: sharp ridges, snow, a little dark rock low down"""
    r = np.random.default_rng(seed)
    a = np.radians(np.linspace(*arc, n))
    ph = r.uniform(0, 6, 9)
    ridge = sum(np.abs(np.sin(a * k * 2.6 + p)) ** .8 / k ** .8 for k, p in zip((1, 2, 3, 5, 8, 13, 21), ph)) / 2.3
    ridge = .30 + .70 * np.clip(ridge, 0, 1)
    rows = []
    for t in np.linspace(0, 1, 20):
        R = r0 + (r1 - r0) * t
        up = np.sin(math.pi * t) ** .7 * ridge * (1 + .10 * np.sin(a * 47 + t * 9))
        rows.append(np.stack([cx + np.sin(a) * R, y + h * up, cz - np.cos(a) * R], 1))
    m = sheet(np.array(rows)).outward((cx, -9999, cz))
    hy = (m.v[m.i].mean(1)[:, 1] - y) / h
    steep = np.abs(m.n[m.i].mean(1)[:, 1]) < .55
    sel = steep & (hy < rock) if rock else np.zeros(len(hy), bool)
    for name, q in ((mats_[1], sel), (mats_[0], ~sel)):
        if q.any():
            S.add(Mesh(m.v, m.i[q], m.n), name, shadow=False)


BARRIER = [(262, -196), (190, -168), (120, -150), (60, -128), (10, -116), (-40, -112), (-90, -120), (-140, -140), (-195, -175), (-250, -190), (-300, -150), (-330, -70), (-342, 0),
           (-330, 80), (-296, 150), (-245, 196), (-190, 182), (-140, 150), (-90, 128), (-40, 120), (10, 124), (60, 138), (120, 160), (190, 180), (262, 210)]


def _facing(m, c):
    """turns a surface so that it faces the point c"""
    o = m.outward(c)
    return Mesh(o.v, o.i[:, ::-1], -o.n, o.uv)


def barrier(S):
    """the high cliffs of the ice barrier round the bay (north, far west across the water, south): a face broken into upright
    columns, a drift apron at its foot where it stands on the shelf, a snow plateau on top"""
    r = np.random.default_rng(31)
    p = _smooth(BARRIER, 60)
    n = len(p)
    tg = np.gradient(p, axis=0)
    nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
    nr /= np.linalg.norm(nr, axis=1)[:, None]
    nr *= np.sign(np.sum(nr * (np.array([-40.0, 4.0]) - p), 1))[:, None]          # towards the bay
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    fade = _ss((236 - p[:, 0]) / 150)
    line = lambda cell, k: K.vnoise(arc, arc * 0 + 3.3, cell, k)
    hgt = (12.5 + 6.0 * (line(70, 1) - .5) + 3.0 * (line(17, 2) - .5)) * fade

    def blocks_(wide, depth, seed):                                                # upright blocks: each stands a little in front of or behind the next, its face turned a little
        q = np.r_[0, np.cumsum(np.random.default_rng(seed).uniform(wide * .5, wide * 1.6, int(arc[-1] / wide * 1.4)))]
        rr = np.random.default_rng(seed + 1)
        k = np.clip(np.searchsorted(q, arc) - 1, 0, len(q) - 2)
        u = (arc - q[k]) / (q[k + 1] - q[k])
        return depth * rr.uniform(-1, 1, len(q))[k] + depth * .8 * rr.uniform(-1, 1, len(q))[k] * (u - .5)
    lowb, topb, bay = blocks_(9, 1.5, 51), blocks_(6, 1.1, 61), 9.0 * (line(38, 4) - .5)
    wet = p[:, 0] < edge_x(p[:, 1]) - 4
    base = np.where(wet, 0.0, F(p[:, 0], p[:, 1], 0))
    # metres towards the bay, share of the height, how much of the lower and of the upper blocks
    prof = [(9.0, -1.0, 0, 0), (4.6, .08, 0, 0), (1.5, .16, .8, 0), (.9, .30, 1, 0), (.7, .46, 1, .1), (.2, .56, .7, .6), (.0, .70, .4, 1), (.1, .84, .3, 1), (.5, .95, .3, 1), (.4, 1.0, .3, .9), (-2.0, 1.03, .1, .3), (-8.0, 1.05, 0, 0), (-170.0, 1.30, 0, 0)]
    rows = []
    for d, yk, k0, k1 in prof:
        dd = np.where(wet & (d > 1.6), 1.0 + d * .12, d) + (lowb * k0 + topb * k1) * fade + (bay if yk > 0 else 0) * fade
        yy = base + yk * hgt if yk >= 0 else base - 3.0
        if 0 < yk < .1:
            yy = np.where(wet, yk * hgt * .2 - 2.0, yy)
        rows.append(np.stack([p[:, 0] + nr[:, 0] * dd, yy, p[:, 1] + nr[:, 1] * dd], 1))
    G = np.array(rows)
    for a, b, mat in ((0, 2, "ice_far"), (2, 9, "ice_cliff"), (9, 12, "ice_far")):
        m = sheet(G[a:b + 1])
        m = _facing(m, (-40, 400, 4))
        if mat == "ice_cliff":
            m.uv = np.stack([np.tile(arc, b - a + 1) / 60.0, np.repeat(np.array([q[1] for q in prof[a:b + 1]]), n)], 1)
        S.add(m, mat, shadow=False)


def far(S):
    barrier(S)
    K.peaks(S, 5, 288, 350, 36, "ice_far", "ice_rock", y=-3, rows=30, cell=70, bare=.40)
    K.peaks(S, 7, 336, 412, 86, "ice_far2", "ice_rock2", y=-3, cell=130, bare=.50)
    # the far pressure ridge inland: slabs of the shelf pushed up and tilted
    r = np.random.default_rng(33)
    sl = []
    for z in np.arange(-150, 150, 1.5):
        x = 168 + 18 * math.sin(z / 55) + r.normal(0, 4.5)
        q = r.uniform(2.2, 7.5) * (1.4 if r.random() < .12 else 1)
        y = float(F(np.array([x]), np.array([z]), 0)[0])
        sl.append(box(q * r.uniform(.8, 1.6), q * r.uniform(.22, .5), q * r.uniform(.6, 1.2), .12).move((x, y + q * .10, z), (r.uniform(-40, 40), r.uniform(0, 360), r.uniform(-32, 32))))
    S.add(_join(sl[::2]), "ice_blue", shadow=False)
    S.add(_join(sl[1::2]), "ice_far", shadow=False)


# ---------------------------------------------------------------- small builders
class Grp:
    """shapes built in their own metres, then stood somewhere, turned about y and tipped; or hung on a moving part"""

    def __init__(s, S, at=(0, 0, 0), yaw=0.0, tip=(0, 0), node=None):
        s.S, s.at, s.yaw, s.tip, s.node = S, tuple(float(v) for v in at), yaw, tip, node

    def add(s, m, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, **k):
        if tuple(at) != (0, 0, 0) or tuple(rot) != (0, 0, 0) or not np.isscalar(scale) or scale != 1.0:
            m = m.move(at, rot, scale)
        if s.node:
            s.S.add(m, mat, node=s.node, **k)
        else:
            s.S.add(m.move(rot=(s.tip[0], s.yaw, s.tip[1])), mat, s.at, **k)

    def world(s, p):
        a = math.radians(s.yaw)
        return (s.at[0] + p[0] * math.cos(a) + p[2] * math.sin(a), s.at[1] + p[1], s.at[2] - p[0] * math.sin(a) + p[2] * math.cos(a))


def _both(m):
    """a thin sheet seen from both sides"""
    return m + Mesh(m.v, m.i[:, ::-1], uv=m.uv)


def _words(S, text, fg="#1d1d24"):
    key = "ice_w_" + "".join(c for c in text.lower() if c.isalnum()) + fg[1:4]
    if key not in S.mats:
        S.mat(key, "#ffffff", _tx(S, key[4:], tex_words, text, 512, 128, fg), 1.0, .7, alpha=.995)
    return key


def _label(g, mat, c, w, h, face="z", flip=1):
    """painted words on a face of a box: c = middle of the label, just off the surface"""
    x, y, z = c
    if face == "z":
        V = [[x - flip * w / 2, y - h / 2, z], [x + flip * w / 2, y - h / 2, z], [x + flip * w / 2, y + h / 2, z], [x - flip * w / 2, y + h / 2, z]]
    elif face == "x":
        V = [[x, y - h / 2, z + flip * w / 2], [x, y - h / 2, z - flip * w / 2], [x, y + h / 2, z - flip * w / 2], [x, y + h / 2, z + flip * w / 2]]
    else:
        V = [[x - w / 2, y, z + h / 2], [x + w / 2, y, z + h / 2], [x + w / 2, y, z - h / 2], [x - w / 2, y, z - h / 2]]
    g.add(Mesh(V, [[0, 1, 2], [0, 2, 3]], uv=[[0, 0], [1, 0], [1, 1], [0, 1]]), mat, shadow=False)


STENCILS = ("CAMP STORES", "BASE CAMP", "PEMMICAN", "SPARES", "AERO PARTS", "KEEP DRY", "THIS SIDE UP", "RADIO", "TOOLS", "STORES")      # words on the packing cases (setting "stencils")


def crate(S, at, w=1.0, h=.6, d=.7, yaw=0, mat="pine_w", text=None, snow=0.0, tip=(0, 0), node=None):
    """a packing case w x h x d metres: boards, battens round every face, a lid with cleats, rope handles. text = stencilled
    words on both long sides and the lid, snow = metres of snow lying on it, tip = degrees it is tipped (about x, about z),
    mat = pine_w (bare wood) or ice_crate_g (painted). Returns its group; node = hang it on a moving part instead of `at`"""
    g = Grp(S, at, yaw, tip, node)
    trim = "oak_board" if mat == "pine_w" else "wood_dark"
    g.add(box(w, h, d, .012), mat)
    bt = []
    for sz in (-1, 1):
        bt += [box(w + .05, .075, .024, 0).move((0, y, sz * (d / 2 + .010))) for y in (.02, h - .095)] + [box(.075, h - .02, .024, 0).move((sx * (w / 2 - .03), .01, sz * (d / 2 + .011))) for sx in (-1, 1)]
    for sx in (-1, 1):
        bt += [box(.024, .075, d + .05, 0).move((sx * (w / 2 + .010), y, 0)) for y in (.02, h - .095)] + [box(.024, h - .02, .075, 0).move((sx * (w / 2 + .011), .01, sz * (d / 2 - .03))) for sz in (-1, 1)]
    g.add(_join(bt), trim)
    g.add(box(w + .04, .028, d + .04, .008), mat, (0, h, 0))
    g.add(_join([box(.07, .022, d + .05, 0).move((sx * w * .43, h + .028, 0)) for sx in (-1, 1)]), trim)
    g.add(_join([tube([(sx * (w / 2 + .03), h * .62, -.10), (sx * (w / 2 + .085), h * .50, 0), (sx * (w / 2 + .03), h * .62, .10)], .012, 5) for sx in (-1, 1)]), "rope_p")
    if text:
        m = _words(S, text)
        lw = min(w * .72, .9)
        _label(g, m, (0, h * .5, d / 2 + .004), lw, lw * .25)
        _label(g, m, (0, h * .5, -d / 2 - .004), lw, lw * .25, flip=-1)
        if not snow:
            _label(g, m, (0, h + .031, 0), lw, lw * .25, "y")
    if snow:
        g.add(box(w + .05, snow, d + .05, min(snow * .45, .1)), "ice_cap", (0, h + .03, 0))
    return g


DRUM = [(.0, 0), (.262, 0), (.292, .018), (.292, .275), (.306, .292), (.292, .309), (.292, .571), (.306, .588), (.292, .605), (.292, .862), (.262, .880), (.250, .862), (.0, .862)]


def drum(S, at, yaw=0, mat="ice_drum_r", lie=False, snow=0.0, tip=(0, 0)):
    """a fuel drum .88 m high and .6 across: two rolling hoops, rims, a sunk head with two bungs, a painted band.
    mat = ice_drum_r, _g, _k or _y; lie = on its side; snow = a cap of snow on its head"""
    g = Grp(S, at, yaw, tip)
    rot, off = ((0, 0, 90), (.44, .30, 0)) if lie else ((0, 0, 0), (0, 0, 0))
    g.add(lathe(DRUM, 16).move(off, rot), mat)
    g.add(lathe([(.294, .37), (.294, .50)], 16).move(off, rot), "cream_p")
    g.add(_join([cyl(.035, .03, seg=6).move((.16, .862, .05)), cyl(.02, .025, seg=6).move((-.15, .862, -.08))]).move(off, rot), "steel_lt")
    if snow and not lie:
        g.add(lump(.26, .45, 10, 5), "ice_cap", (0, .86, 0))
    return g


def _runner(L, W, sz, curl=.42, th=.022, wide=.09):
    """a ski or a sledge runner along x, its front end curled up"""
    path = [(x, .0) for x in np.linspace(-L / 2, L / 2 - curl, 5)] + [(L / 2 - curl + curl * math.sin(a), curl - curl * math.cos(a)) for a in np.radians(np.linspace(14, 80, 6))]
    return loft([np.array([[x, y, sz * W / 2 - wide / 2], [x, y, sz * W / 2 + wide / 2], [x, y + th, sz * W / 2 + wide / 2], [x, y + th, sz * W / 2 - wide / 2]]) for x, y in path]).outward(), path


def sledge(S, at, yaw=0, load=True, tip=(0, 0), L=3.3, W=.58):
    """a polar hauling sledge L long and W wide: ash runners curled up in front, bridges, rails, a trace rope lying
    before it; load = two cases under lashed canvas with snow on them (1 m high in all)"""
    g = Grp(S, at, yaw, tip)
    tips = []
    for sz in (-1, 1):
        m, path = _runner(L, W, sz)
        g.add(m, "ski_wood")
        tips.append((path[-1][0], path[-1][1], sz * W / 2))
    xs = np.linspace(-L / 2 + .2, L / 2 - .75, 5)
    g.add(_join([box(.035, .17, .035, 0).move((x, .02, sz * W / 2)) for x in xs for sz in (-1, 1)] + [box(.045, .03, W + .08, 0).move((x, .19, 0)) for x in xs]), "pine_w")
    g.add(_join([tube([(-L / 2 + .1, .225, sz * W / 2), (L / 2 - .8, .225, sz * W / 2), (tips[0][0] - .05, tips[0][1] - .02, sz * W / 2)], .016, 5) for sz in (-1, 1)]
                + [box(L - 1.0, .014, .07, 0).move((-.12, .22, z)) for z in (-.16, 0, .16)]
                + [tube([(tips[0][0], tips[0][1], -W / 2), (tips[0][0] + .10, tips[0][1] + .02, 0), (tips[0][0], tips[0][1], W / 2)], .016, 5)]), "ski_wood")
    g.add(_join([tube([(x, .04, sz * W / 2 - .03), (x, .20, sz * W / 2 + .03), (x, .04, sz * W / 2 + .03)], .006, 3, caps=False) for x in xs for sz in (-1, 1)]), "leather_p", shadow=False)
    if load:
        g.add(box(1.0, .42, .52, .02), "pine_w", (-.85, .235, 0))
        g.add(box(.8, .34, .5, .02), "oak_board", (.1, .235, 0), (0, 4, 0))
        g.add(sphere(1, 14, 8).move((-.25, .62, 0), scale=(1.25, .30, .34)), "ice_canvas")
        g.add(_join([tube([(x, .20, -W / 2 - .02), (x, .60, -.24), (x + .05, .90, 0), (x, .60, .24), (x, .20, W / 2 + .02)], .011, 4, caps=False) for x in (-1.15, -.5, .1, .45)]
                    + [tube([(-1.3, .74, .0), (-.25, .93, .03), (.5, .62, 0)], .011, 4)]), "rope_p")
        g.add(lump(.5, .32, 10, 5).move((-.3, .88, 0), scale=(1.5, 1, .6)), "ice_cap")
    g.add(tube([(tips[0][0], .3, 0), (tips[0][0] + .6, .03, .1), (tips[0][0] + 1.3, .02, -.15), (tips[0][0] + 1.9, .02, .2)], .012, 4), "rope_p")
    return g


def tent(S, at, yaw=0, w=2.3, L=3.1, h=1.8):
    """a ridge tent w wide, L long and h high: cloth that sags between pole and ground, one door flap folded back on the dark
    inside (the door end is +x), poles, guy ropes to pegs 1.5 m out, snow blocks on the skirt, a lamp burning inside"""
    g = Grp(S, at, yaw)
    us = np.linspace(-L / 2, L / 2, 9)
    for sz in (-1, 1):
        rows = []
        for t in np.linspace(0, 1, 9):
            sg = .085 * math.sin(math.pi * t) * (1 + .35 * np.sin(us * 2.3 + sz))
            rows.append(np.stack([us, h * (1 - t) - sg - .03 * np.cos(us / L * 2 * math.pi) * (1 - t), sz * (w / 2 * t - sg * .5)], 1))
        m = sheet(np.array(rows)).outward((0, .5, 0))
        m.uv = np.stack([np.tile(us, 9), np.repeat(np.linspace(0, 1, 9) * math.hypot(h, w / 2), 9)], 1)
        g.add(m, "ice_canvas")
        g.add(Mesh(m.v * [1, .985, .97], m.i[:, ::-1]), "ice_void", shadow=False)
    for sx in (-1, 1):                                            # gables
        x = sx * L / 2
        if sx < 0:
            V = [[x, 0, -w / 2], [x, 0, w / 2], [x, h, 0], [x - .06, .7, 0]]
            g.add(Mesh(V, [[0, 3, 2], [3, 1, 2], [0, 1, 3]], uv=[[v[2], v[1]] for v in V]).outward((0, .5, 0)), "ice_canvas")
        else:
            g.add(Mesh([[x - .12, 0, -w / 2 + .1], [x - .12, 0, w / 2 - .1], [x - .12, h - .1, 0]], [[0, 1, 2]]).outward((0, .5, 0)), "ice_void", shadow=False)
            V = [[x, 0, -w / 2], [x + .03, 0, -.04], [x, h, 0]]                                  # the closed half
            g.add(_both(Mesh(V, [[0, 1, 2]], uv=[[v[2], v[1]] for v in V])), "ice_canvas")
            V = [[x + .02, h, 0], [x + .05, .0, w / 2], [x + .30, .28, w / 2 + .32], [x + .14, 1.0, .42]]   # the other half thrown back over the guy rope
            g.add(_both(Mesh(V, [[0, 1, 3], [1, 2, 3]], uv=[[v[2], v[1]] for v in V])), "ice_canvas")
    g.add(_join([tube([(sx * (L / 2 + .02), -.05, 0), (sx * (L / 2 + .02), h + .14, 0)], .028, 6) for sx in (-1, 1)] + [tube([(-L / 2 - .16, h + .02, 0), (L / 2 + .16, h + .02, 0)], .024, 6)]), "pine_s")
    guys, pegs = [], []
    for sx in (-1, 1):
        for dz in (-.45, .45):
            e = (sx * (L / 2 + 1.55), .0, dz * 2.2)
            guys.append(tube(sag((sx * (L / 2 + .02), h + .08, 0), e, .05, 6), .007, 3, caps=False))
            pegs.append(e)
    for sz in (-1, 1):
        for x in (-L / 2 + .15, 0, L / 2 - .15):
            e = (x * 1.12, 0, sz * (w / 2 + .95))
            guys.append(tube(sag((x, h * .42, sz * (w / 2 * .58 - .05)), e, .03, 5), .007, 3, caps=False))
            pegs.append(e)
    g.add(_join(guys), "rope_p", shadow=False)
    g.add(_join([tube([(p[0] * 1.02, -.08, p[2] * 1.02), (p[0] * .985, .16, p[2] * .985)], .016, 4) for p in pegs]), "pine_s")
    r = np.random.default_rng(int(abs(at[0] * 7 + at[2] * 3)))
    g.add(_join([box(r.uniform(.3, .5), r.uniform(.14, .22), r.uniform(.22, .3), .04).move((x + r.uniform(-.1, .1), -.02, sz * (w / 2 + .06)), (r.uniform(-8, 8), r.uniform(-20, 20), r.uniform(-8, 8)))
                 for sz in (-1, 1) for x in np.linspace(-L / 2 + .25, L / 2 - .25, 6)]), "ice_cap")
    g.add(lump(.1, .7, 8, 5).move((L / 2 - .5, .14, .25), scale=(1, 1.2, 1)), "ember")              # a lamp burning inside
    return g


def skis(S, at, yaw=0, seed=1):
    """two to four skis (2 m) and two sticks stood up in the snow"""
    r = np.random.default_rng(seed)
    g = Grp(S, at, yaw)
    for k in range(int(r.integers(2, 5))):
        m, _ = _runner(2.05, 0, 0, curl=.22, th=.014, wide=.085)
        g.add(m.move(rot=(0, 0, 90)).move((r.uniform(-.35, .35), .92, r.uniform(-.12, .12)), (r.uniform(-7, 7), r.uniform(60, 120), r.uniform(-9, 9))), "ski_wood")
    ring = np.linspace(0, 2 * np.pi, 9)
    for k in range(2):
        p = (r.uniform(-.5, .5), 0, r.uniform(.15, .35))
        q = (r.uniform(-6, 6), r.uniform(0, 360), r.uniform(-6, 6))
        g.add(tube([(0, -.1, 0), (0, 1.42, 0)], .011, 5).move(p, q), "ice_bamboo")
        g.add(tube(np.stack([np.cos(ring) * .06, ring * 0 + .16, np.sin(ring) * .06], 1), .006, 3, caps=False).move(p, q), "leather_p", shadow=False)
    return g


def flag(S, at, h=2.5, mat="ice_flag_o", lean=(4, -3), yaw=20, seed=1):
    """a trail flag: a bamboo cane h metres high with its rings, a small cloth (.5 x .34 m) standing out in the wind, a little
    drift at its foot. mat = ice_flag_o (orange), ice_flag_r (red) or ice_flag_k (black); lean = degrees; yaw turns the cloth"""
    r = np.random.default_rng(seed)
    g = Grp(S, at, 0, lean)
    g.add(tube([(0, -.2, 0), (.01 * h, h * .5, 0), (0, h, 0)], [.017, .014, .009], 6), "ice_bamboo")
    g.add(_join([cyl(.019 - .003 * u, .012, seg=6).move((0, u * h, 0)) for u in np.linspace(.08, .92, 8)]), "ice_bamboo")
    xs, ys = np.linspace(0, .50, 8), np.linspace(0, -.34, 5)
    ph = r.uniform(0, 6)
    f = sheet(np.array([[[x, h - .04 + y - .08 * x * x * 4 * (.3 + abs(y)), .05 * math.sin(x * 14 + ph + y * 3) * x * 2.4] for x in xs] for y in ys]))
    g.add(_both(f).move(rot=(0, yaw, 0)), mat)
    g.add(lump(.16, .35, 8, 4).move(scale=(1.8, 1, 1)), "ice_cap", (-.14, -.02, .04))
    return g


def timber(S, at, yaw=0, L=4.4, seed=1):
    """a stack of heavy timbers L metres long on bearers, 1.2 m high, ends uneven, two more leaning on it, snow on top"""
    r = np.random.default_rng(seed)
    g = Grp(S, at, yaw)
    a, b = [], []
    for j in range(4):
        for i in range(5 - (j == 3) * 2):
            m = box(L * r.uniform(.86, 1.0), .2, .22, .012).move((r.uniform(-.25, .25), .14 + j * .245, (i - 2 + (j == 3)) * .245 + r.uniform(-.01, .01)), (0, r.uniform(-1.2, 1.2), 0))
            (a if (i + j) % 3 else b).append(m)
        if j < 3:
            a += [box(.08, .045, 1.3, 0).move((x, .34 + j * .245, 0)) for x in (-L * .3, L * .3)]
    g.add(_join(a), "wood")
    g.add(_join(b), "wood_dark")
    g.add(_join([box(.2, .14, 1.5, .01).move((x, 0, 0)) for x in (-L * .32, L * .32)]), "wood_dark")
    g.add(box(L * .9, .2, .22, .012).move((.3, .0, 0), (0, 0, 19)).move((.2, .05, .95), (0, 12, 0)), "wood")
    g.add(box(L * .7, .16, .2, .012), "wood_grey", (-.4, -.03, 1.35), (0, -9, 0))
    g.add(_join([tube([(x, .1, -.68), (x, 1.02, -.55), (x, 1.13, 0), (x, 1.02, .55), (x, .1, .68)], .013, 4, caps=False) for x in (-L * .2, L * .22)]), "rope_p")
    g.add(box(L * .8, .12, 1.1, .05), "ice_cap", (-.1, 1.10, 0))
    g.add(lump(.5, .3, 10, 5).move(scale=(2.2, 1, 1.2)), "ice_cap", (.5, 1.16, .1))
    return g


def coil(S, at, yaw=0):
    """rope coiled down on the snow (.7 m across), its end running off, a small case beside it"""
    a = np.linspace(0, 2 * np.pi * 6, 90)
    g = Grp(S, at, yaw)
    g.add(tube(np.stack([np.cos(a) * (.34 - .012 * a / 6.28), .03 + .013 * a / 6.28 * 2, np.sin(a) * (.34 - .012 * a / 6.28)], 1), .019, 5), "rope_p")
    g.add(tube([(.3, .03, 0), (.7, .025, .2), (1.1, .02, .05), (1.5, .02, .3)], .019, 5), "rope_p")
    g.add(box(.42, .3, .3, .012), "pine_w", (-.75, -.03, .25), (0, 25, 0))
    g.add(lump(.2, .4, 8, 4).move(scale=(1.5, 1, 1.2)), "ice_cap", (-.75, .26, .25))
    return g


def _wheel(r=.42):
    a = np.linspace(0, 2 * np.pi, 25)
    rim = tube(np.stack([np.cos(a) * r, np.sin(a) * r, a * 0], 1), .028, 6, caps=False)
    sp = _join([tube([(0, 0, 0), (math.cos(q) * r, math.sin(q) * r, 0)], .013, 4) for q in np.linspace(0, 2 * np.pi, 10, endpoint=False)])
    return rim, sp + cyl(.06, .14, seg=8).move((0, 0, -.07), (90, 0, 0))


def cart(S, at, yaw=0):
    """a two-wheeled hand cart (1.5 m bed, wheels .84 m) tipped forward on its shafts, a case and a small drum on it"""
    g = Grp(S, at, yaw, (0, -15))
    g.add(box(1.5, .05, .9, .01), "wood", (0, .50, 0))
    g.add(_join([box(1.5, .22, .03, .006).move((0, .55, sz * .45)) for sz in (-1, 1)] + [box(.03, .22, .9, .006).move((-.75, .55, 0))]), "wood_grey")
    g.add(_join([tube([(.5, .5, sz * .40), (1.9, .52, sz * .36)], .026, 6) for sz in (-1, 1)] + [tube([(1.8, .52, -.36), (1.8, .52, .36)], .02, 6)] + [tube([(-.4, .5, sz * .3), (-.55, .0, sz * .3)], .022, 5) for sz in (-1, 1)]), "pine_s")
    rim, sp = _wheel()
    for sz in (-1, 1):
        g.add(rim.move((0, .42, sz * .52)), "iron")
        g.add(sp.move((0, .42, sz * .52)), "wood_dark")
    g.add(cyl(.02, 1.1, seg=6).move((0, .42, -.55), (90, 0, 0)), "iron")
    g.add(box(.6, .36, .5, .015), "pine_w", (-.3, .55, 0), (0, 12, 0))
    g.add(lathe(DRUM, 14).move((.42, .55, 0), scale=.72), "ice_drum_g")
    return g


def tarp(S, at, yaw=0, seed=1, words=("STORES", "RADIO")):
    """stores heaped under a lashed tarpaulin (2.5 x 1.7 m, 1 m high), two cases showing at one end; words = what is
    stencilled on those two (None = nothing)"""
    g = Grp(S, at, yaw)
    m = sphere(1, 20, 10)
    a = np.arctan2(m.v[:, 2], m.v[:, 0])
    k = 1 + .10 * np.sin(a * 4 + 1) * (m.v[:, 1] < .5) + .07 * np.sin(a * 7 + m.v[:, 1] * 5)
    m = Mesh(m.v * np.stack([k * 1.25, np.where(m.v[:, 1] > 0, .95, .2), k * .85], 1), m.i)
    g.add(m, "ice_canvas")
    g.add(_join([tube([(math.cos(q) * 1.34 * c, .02, s_ * .95), (math.cos(q) * 1.0 * c, .62, s_ * .62), (math.cos(q) * .5 * c, .93, 0)], .012, 4, caps=False) for q in (.2, .9, 1.57) for c in (-1, 1) for s_ in (-1, 1)]), "rope_p")
    crate(S, g.world((1.35, -.03, .2)), .8, .5, .6, yaw + 12, text=words[0], snow=.08)
    crate(S, g.world((1.5, -.03, -.55)), .6, .4, .5, yaw - 20, "ice_crate_g", text=words[1])
    g.add(lump(.6, .22, 12, 5).move(scale=(1.4, 1, 1)), "ice_cap", (-.1, .86, 0))
    return g


def shovel(g, at, rot=(8, 0, -6)):
    """a snow shovel 1.3 m long added to the group g (g = Grp(S)); at = the lower end of its handle; with the default rot it
    stands in the snow, rot (86, yaw, 0) lays it down"""
    m = [tube([(0, .25, 0), (0, 1.25, 0)], .017, 5), tube([(-.07, 1.25, 0), (.07, 1.25, 0)], .016, 5)]
    g.add(_join(m).move(at, rot), "pine_s")
    g.add(box(.24, .32, .012, .004).move((0, -.03, .012), (6, 0, 0)).move(at, rot), "steel_lt")


def blocks(S, at, yaw=0, seed=1):
    """a curved wind wall of sawn snow blocks, 3 m long and .9 high, a shovel left beside it"""
    r = np.random.default_rng(seed)
    g = Grp(S, at, yaw)
    top, side = [], []
    for j in range(3):
        for i in range(9 - j):
            a = (i - 4 + j * .5) * .17
            m = box(.62, .30, .34, .02).move((math.sin(a) * 3.6 + r.uniform(-.02, .02), j * .30 - .03, 3.6 - math.cos(a) * 3.6), (r.uniform(-2, 2), -math.degrees(a) + r.uniform(-4, 4), r.uniform(-2, 2)))
            (top if (i + j) % 2 else side).append(m)
    g.add(_join(top), "ice_cap")
    g.add(_join(side), "ice_block")
    shovel(g, (1.2, 0, .7), (12, 40, -8))
    return g


def anchor(S, at, yaw=0):
    """an ice anchor for a ship's line: a timber sunk across the pull (1.5 m), a steel picket, turns of rope, a little drift"""
    g = Grp(S, at, yaw)
    g.add(cyl(.13, 1.5, seg=10).move((0, .02, -.75), (90, 0, 0)), "log")
    g.add(tube([(.25, -.2, 0), (.05, .85, 0)], .022, 5), "steel")
    g.add(_join([tube([(-.02, .16, z), (-.16, .03, z), (-.02, -.1, z)], .016, 4, caps=False) for z in (-.08, 0, .08)]), "rope_p")
    g.add(lump(.5, .3, 10, 5).move(scale=(1.2, 1, 1.9)), "ice_cap", (.35, -.03, 0))
    return g


def bamboo(S, at, yaw=0, seed=1):
    """seven spare canes (2.5 m) leaning together, flags rolled on some, a shovel beside them"""
    r = np.random.default_rng(seed)
    g = Grp(S, at, yaw)
    for k in range(7):
        a = k / 7 * 6.28
        p = (math.cos(a) * .32, -.1, math.sin(a) * .32)
        e = (math.cos(a + 2.6) * .07, 2.5 + r.uniform(-.2, .2), math.sin(a + 2.6) * .07)
        g.add(tube([p, e], [.016, .010], 5), "ice_bamboo")
        if k % 2 == 0:
            g.add(cyl(.028, .34, seg=6).move(tuple(np.array(p) + (np.array(e) - np.array(p)) * .8), (r.uniform(-8, 8), 0, r.uniform(-8, 8))), ("ice_flag_o", "ice_flag_r", "ice_flag_k", "ice_flag_o")[k // 2])
    g.add(tube([(0, 1.9, .0), (.1, 1.92, .05), (0, 1.94, -.05), (-.08, 1.9, 0), (0, 1.88, .06)], .012, 4), "rope_p")
    shovel(g, (.75, 0, .2), (10, 70, 9))
    g.add(lump(.3, .3, 8, 4).move(scale=(1.6, 1, 1.3)), "ice_cap", (-.3, -.02, .1))
    return g


def slabs(S, spots, seed):
    """broken slabs of wind crust lying in small heaps on this place's snow: spots = (x, z, how many, size in m)"""
    K.slabs(S, spots, seed, snow, "ice_snow", "ice_cut")


def camp(S, stencils=STENCILS, moorings=True):
    """the unloading camp both sides of the lane from the ramp to STUCK: every pile from CAMP, flags, and small things lying
    about. stencils = the words on the cases (none = bare wood); moorings = the two outer ice anchors of the ship's lines"""
    st = (lambda k: stencils[k % len(stencils)]) if stencils else (lambda k: None)
    r = np.random.default_rng(71)
    mats_ = ("ice_drum_r", "ice_drum_g", "ice_drum_k", "ice_drum_r", "ice_drum_y")
    n = 0
    for kind, x, z, yaw, rad, _h in CAMP:
        n += 1
        at = (x, -.03, z)
        g = Grp(S, at, yaw)
        if kind == "timber":
            timber(S, at, yaw, seed=n)
        elif kind == "crates":
            big = rad > 1.35
            crate(S, g.world((0, 0, 0)), 1.25, .72, .85, yaw, text=st(n), snow=0 if big else .10)
            crate(S, g.world((1.2, 0, .12)), .95, .6, .7, yaw + 9, "ice_crate_g", text=st(n + 3), snow=.09)
            crate(S, g.world((-.15, .748, .02)), .9, .5, .7, yaw - 7, text=st(n + 5), snow=.11)
            crate(S, g.world((-.95, -.04, .75)), .7, .46, .55, yaw + 38, "ice_crate_g", text=st(n + 7), tip=(0, 9))
            if big:
                crate(S, g.world((.2, 0, -.95)), 1.5, .5, .62, yaw - 4, text=st(n + 1), snow=.08)
                crate(S, g.world((1.25, .63, .1)), .7, .42, .55, yaw + 20, text=st(n + 2), snow=.09)
                crate(S, g.world((-1.25, -.02, -.5)), .8, .8, .8, yaw + 14, text=st(n + 4), snow=.12)
                drum(S, g.world((1.55, 0, -.95)), yaw, mats_[n % 5], snow=1)
        elif kind == "drums":
            k = 0
            for i in range(-1, 2):
                for j in range(2):
                    if (i, j) != (1, 1) or rad > 1.3:
                        drum(S, g.world((i * .63 + r.uniform(-.03, .03), 0, j * .62 - .3 + (i % 2) * .08)), r.uniform(0, 360), mats_[(n + k) % 5], snow=(k % 3 != 1), tip=(r.uniform(-2, 2), r.uniform(-2, 2)))
                        k += 1
            drum(S, g.world((-.2, -.06, 1.05)), yaw + 70, mats_[(n + 2) % 5], lie=True)
            if rad > 1.3:
                drum(S, g.world((1.45, -.1, .5)), yaw - 20, mats_[(n + 4) % 5], tip=(0, 14))
                g.add(tube([(-.9, .9, -.3), (-.95, 1.45, -.3), (-.7, 1.5, -.3), (-.62, 1.2, -.3)], .02, 5), "steel")        # a hand pump in the first drum
        elif kind == "tent":
            tent(S, at, yaw)
        elif kind == "sledge":
            sledge(S, at, yaw, load=z > 0)
        elif kind == "skis":
            skis(S, at, yaw, n)
        elif kind == "tarp":
            tarp(S, at, yaw, n, (st(9), st(7)))
        elif kind == "cart":
            cart(S, (x, -.02, z), yaw)
        elif kind == "blocks":
            blocks(S, at, yaw, n)
        elif kind == "coil":
            coil(S, at, yaw)
        elif kind == "anchor":
            anchor(S, at, yaw)
        elif kind == "bamboo":
            bamboo(S, at, yaw, n)
    for x, z, a in MOORINGS[1:] if moorings else ():
        anchor(S, (x, -.03, z), a)
    # flags mark the camp and the way inland
    for k, (x, z, m) in enumerate(((-33.0, -4.6, "ice_flag_r"), (-33.1, 4.7, "ice_flag_r"), (-1.0, -5.9, "ice_flag_o"), (3.5, 5.6, "ice_flag_k"), (-24.6, -13.5, "ice_flag_o"), (-9.5, -14.5, "ice_flag_k"))):
        flag(S, (x, snow(x, z), z), 2.5 + .2 * (k % 2), m, (r.uniform(-6, 6), r.uniform(-6, 6)), r.uniform(0, 40), k)
    # in front of the people, below their feet in the picture: slabs of crust, a coil of rope, a shovel left lying, tins
    slabs(S, ((-22.9, 7.3, 8, .27), (-20.0, 7.6, 7, .24), (-17.9, 5.75, 5, .15), (-16.0, 5.95, 5, .17), (-10.35, 4.95, 4, .13), (-11.75, 5.95, 5, .16), (-9.5, 7.4, 6, .22), (-30.3, 5.6, 5, .18),
              (-21.8, 11.4, 8, .40), (-17.0, 11.0, 8, .38), (-24.4, 12.9, 7, .40), (-19.2, 13.0, 6, .36)), 23)
    coil(S, (-21.35, snow(-21.35, 7.2) - .03, 7.2), 25)
    g = Grp(S, (0, 0, 0))
    shovel(g, (-19.3, snow(-19.3, 7.0) + .05, 7.0), (86, 62, 0))
    for k, (x, z) in enumerate(((-20.55, 6.75), (-20.4, 6.95), (-16.95, 5.75), (-10.9, 7.0))):
        g.add(cyl(.06, .14, seg=10), ("red_p", "steel_lt")[k % 2], (x, snow(x, z) + (.05 if k % 2 else -.02), z), (90 * (k % 2), 40 * k, 0))
    # small things: shovels, tins, a lantern
    g = Grp(S, (0, 0, 0))
    for x, z, a in ((-24.2, -5.7, 30), (-15.0, -8.4, 100), (-20.6, 7.6, 200), (-6.3, 7.9, -40), (-28.4, 6.0, 150)):
        shovel(g, (x, snow(x, z) - .25, z), (r.uniform(6, 14), a, r.uniform(-9, 9)))      # the blade is driven into the snow
    tins = [((x + r.uniform(-.3, .3), -.02, z + r.uniform(-.3, .3)), (r.uniform(-10, 10) + 90 * (k % 3 == 0), r.uniform(0, 360), 0), r.uniform(.8, 1.2)) for k, (x, z) in enumerate([(-18.0, -8.2)] * 4 + [(-11.8, -10.2)] * 3 + [(-9.2, 7.6)] * 3)]
    g.add(many(cyl(.06, .14, seg=8), tins[::2]), "steel_lt")
    g.add(many(cyl(.06, .14, seg=8), tins[1::2]), "red_p")
    g.add(lathe([(.07, 0), (.08, .02), (.03, .05), (.055, .08), (.055, .2), (.03, .23), (.02, .28)], 8), "brass_p", (-17.6, -.02, -8.7))
    g.add(cyl(.045, .11, seg=8), "ember", (-17.6, .08, -8.7))


# ---------------------------------------------------------------- the ramp
def ramp_y(xw):
    """the running surface of the ramp over a world x"""
    return RAMP_TOP[1] * (RAMP_FOOT[0] - xw) / (RAMP_FOOT[0] - RAMP_TOP[0])


def ramp(S):
    """the timber ramp from the ship's deck (RAMP_TOP) down to the ice (RAMP_FOOT), 10 m long and 5.6 wide: three lanes of thick
    cross planks on five long beams (wheels run in the middle of the outer lanes, between the beams), kerb timbers, bolts,
    cribs and raking shores under it, rope lashings. One bay of the south lane is the part `rampbreak`, which can give way."""
    r = np.random.default_rng(51)
    Lr = math.hypot(RAMP_FOOT[0] - RAMP_TOP[0], RAMP_TOP[1])
    cs = math.cos(math.radians(RAMP_DEG))
    xr = lambda xw: (xw - RAMP_TOP[0]) / cs                        # how far down the ramp a world x lies
    yw = ramp_y
    g = Grp(S, RAMP_TOP, 0, (0, RAMP_DEG))                         # ramp metres: x down the slope, y square to the planks, top of the planks = 0
    lanes = ((-2.8, -.96), (-.94, .94), (.96, 2.8))
    bay = (xr(-32.0), xr(-30.0))
    c0 = ((bay[0] + bay[1]) / 2, 0.0, 1.88)
    pl, plg, brk, bolts, bbolts = [], [], [], [], []
    for li, (z0, z1) in enumerate(lanes):
        x = .02
        while x < Lr - .06:
            w = min(r.uniform(.25, .31), Lr - x)
            xc = x + w / 2
            m = box(w - .014, .09, (z1 - z0) - r.uniform(0, .05), .012).move((xc, -.09 + r.uniform(-.006, .003), (z0 + z1) / 2 + r.uniform(-.02, .02)), (0, r.uniform(-.8, .8), 0))
            bb = [cyl(.021, .014, seg=6).move((xc, 0, zz)) for zz in (z0 + .10, z1 - .10)]
            if li == 2 and bay[0] < xc < bay[1]:
                brk.append(m.move((-c0[0], 0, -c0[2])))
                bbolts += [q.move((-c0[0], 0, -c0[2])) for q in bb]
            else:
                (pl if r.random() < .68 else plg).append(m)
                bolts += bb
            x += w
    g.add(_join(pl), "wood")
    g.add(_join(plg), "wood_grey")
    a = math.radians(RAMP_DEG)
    S.node("rampbreak", (RAMP_TOP[0] + c0[0] * math.cos(a), RAMP_TOP[1] + c0[0] * math.sin(a), c0[2]), (0, 0, RAMP_DEG))
    S.add(_join(brk), "wood", node="rampbreak")
    S.add(_join(bbolts), "iron", node="rampbreak")
    S.spot("rampbreak", (-31.0, yw(-31.0), 1.9))
    beams = (-2.66, -.95, 0, .95, 2.66)
    g.add(_join([box(Lr + .7, .34, .28, .02).move((Lr / 2 - .2, -.43, z)) for z in beams[:-1]]), "wood_dark")
    g.add(box(Lr - .5, .17, .19, .02).move((Lr / 2, 0, -2.70)), "wood_dark")
    # the near beam and its kerb are three pieces: the middle one goes down with the bay, all four ends are torn wood
    rs = np.random.default_rng(83)

    def span(a, b, y, h, z, w):
        return box(b - a, h, w, .02).move(((a + b) / 2, y, z))

    def torn(x, y, h, z, w, o, n=9):                              # long fresh splinters standing out of the end at x, towards o
        return [tube([(x - o * .05, y + h * u, z + w * v), (x + o * rs.uniform(.12, .42), y + h * u + rs.uniform(-.05, .05), z + w * v + rs.uniform(-.03, .03))], [rs.uniform(.022, .045), .004], 4)
                for u, v in zip(np.linspace(.08, .92, n), rs.uniform(-.40, .40, n))]
    b0, b1 = bay[0] + .10, bay[1] - .10
    keep_, drop, sk, sd_ = [], [], [], []
    for y, h, z, w, a0, a1 in ((-.43, .34, 2.66, .28, -.55, Lr + .15), (0, .17, 2.70, .19, .25, Lr - .25)):
        keep_ += [span(a0, b0, y, h, z, w), span(b1, a1, y, h, z, w)]
        drop.append(span(b0 + .015, b1 - .015, y, h, z, w))
        sk += torn(b0, y, h, z, w * .9, 1) + torn(b1, y, h, z, w * .9, -1)
        sd_ += torn(b0 + .015, y, h, z, w * .9, -1, 7) + torn(b1 - .015, y, h, z, w * .9, 1, 7)
    g.add(_join(keep_), "wood_dark")
    S.add(_join(drop).move((-c0[0], 0, -c0[2])), "wood_dark", node="rampbreak")
    S.node("splinters", (0, -80, 0))                              # torn ends of what stays; shown from the break on

    M_ = lambda m: m.move(rot=(0, 0, RAMP_DEG)).move(tuple(RAMP_TOP))
    S.add(M_(_join(sk)), "pine_w", node="splinters")
    S.node("splinters2", (0, 0, 0), parent="rampbreak")           # and of the piece that goes down (inside the whole beam until then)
    S.add(_join(sd_).move((-c0[0], 0, -c0[2])), "pine_w", node="splinters2")
    bolts += [box(.075, .012, .075, 0).move((x, .17, sz * 2.70), (0, 45, 0)) for sz in (-1, 1) for x in np.arange(.5, Lr - .4, .85) if sz < 0 or not bay[0] < x < bay[1]] + [cyl(.024, .03, seg=6).move((x, .17, sz * 2.70)) for sz in (-1, 1) for x in np.arange(.5, Lr - .4, .85)]
    g.add(_join(bolts), "iron")
    g.add(box(.5, .012, RAMP_W, .003).move((.22, .002, 0)), "steel")             # a steel plate where deck and ramp meet
    g.add(_join([cyl(.02, .012, seg=6).move((.22 + dx, .014, z)) for dx in (-.16, .16) for z in np.linspace(-2.5, 2.5, 9)]), "iron")
    # cribs of crossed timbers on the ice, wedges driven in under the beams
    W = Grp(S, (0, 0, 0))
    crib, wedge, lash = [], [], []
    for xw in (-33.45, -32.0, -30.75):
        under = yw(xw) - .43 - .02
        nlay = max(1, int(round((under + .05) / .2)))
        t = (under + .05) / nlay
        for k in range(nlay):
            if k % 2 == 0:
                crib.append(box(.26, t, 6.5 + r.uniform(-.2, .3), .015).move((xw + r.uniform(-.03, .03), -.05 + k * t, r.uniform(-.1, .1)), (0, r.uniform(-1.5, 1.5), 0)))
            else:
                crib += [box(1.2, t, .24, .015).move((xw, -.05 + k * t, z + r.uniform(-.05, .05)), (0, r.uniform(-3, 3), 0)) for z in (-2.4, -.9, .9, 2.4)]
        wedge += [box(.34, .05, .16, 0).move((xw + .2, under - .035, z), (0, 0, -6)) for z in beams]
        for z in beams:                                           # rope turned round beam and crib
            for dx in (-.05, 0, .05):
                q = np.linspace(0, 2 * np.pi, 11)
                m_ = tube(np.stack([xw - .22 + dx + q * 0, yw(xw - .22) - .26 + np.sin(q) * .235, z + np.cos(q) * .185], 1), .013, 4, caps=False)
                if z == 2.66 and -32.3 < xw - .22 < -30.0:        # tied round the piece that breaks: it goes down with it
                    S.add(m_.move((-S.nodes["rampbreak"]["at"][0], -S.nodes["rampbreak"]["at"][1], -S.nodes["rampbreak"]["at"][2])).move(rot=(0, 0, -RAMP_DEG)), "rope_p", node="rampbreak")
                else:
                    lash.append(m_)
    W.add(_join(crib), "wood_dark")
    W.add(_join(wedge), "pine_w")
    W.add(_join(lash), "rope_p")
    # raking shores from the ice to the beams over the water, braced across
    rk = [tube([(-33.0, .02, z), (-35.55, yw(-35.55) - .45, z)], .085, 6) for z in beams]
    rk += [tube([(-34.4, yw(-34.4) - .62, -2.9), (-34.4, yw(-34.4) - .62, 2.9)], .06, 6)]
    rk += [tube([(-33.4, .12, z0), (-35.3, yw(-35.3) - .52, z1)], .045, 5) for z0, z1 in ((-2.66, -.95), (-.95, -2.66), (.95, 2.66), (2.66, .95))]
    W.add(_join(rk), "log")
    W.add(_join([box(.6, .22, .3, .015).move((-32.95, -.05, z)) for z in beams]), "wood_dark")
    # what the carpenters left: off-cuts, a maul, a pry bar
    W.add(_join([box(r.uniform(.4, .9), .2, .22, .012).move((x, -.04, z), (0, a_, r.uniform(-4, 4))) for x, z, a_ in ((-28.6, -3.6, 20), (-29.5, 3.7, -35), (-28.2, 3.4, 70))]), "wood")
    W.add(tube([(-29.9, .0, -3.5), (-29.2, .62, -3.38)], .017, 5), "pine_s")
    W.add(box(.2, .11, .11, .01).move((-29.14, .58, -3.38), (0, 0, 40)), "steel")
    W.add(tube([(-28.0, .02, 3.9), (-29.2, .03, 4.25)], .013, 5), "steel")
    S.add(box(2.1, .02, 1.72, 0), "ice_void", (-31.0, -.045, 1.82), shadow=False)      # the dark under the bay that will break
    S.spot("ramp_top", RAMP_TOP)
    S.spot("ramp_mid", (-32.0, yw(-32.0), 0))


# ---------------------------------------------------------------- the ship
def tex_hull(n=2048, seed=31):
    """a wooden ship's side from below the water (bottom) to the rail (top): red bottom paint, a belt of grey-green sheathing
    scraped bright by the ice, black planks with their seams, a white ribbon under the rail"""
    r = np.random.default_rng(seed)
    v = np.linspace(1, 0, n)[:, None] * np.ones((1, n))
    grain = _aniso(n, 60, seed, 10)
    big = T.noise(n, 4, seed + 1, 3)
    im = np.ones((n, n, 3), np.float32) * T.rgb("#2b2d36") * (.72 + .5 * grain + .25 * (big - .5))[..., None]
    scrape = np.clip(_aniso(n, 40, seed + 2, 8).T * 1.6 - .5, 0, 1)
    sheath = T.rgb("#5d6f66") * (.75 + .4 * grain)[..., None] + (T.rgb("#b9c4be") - T.rgb("#5d6f66")) * (scrape * np.clip(1 - np.abs(v - .25) / .16, 0, 1))[..., None]
    im = np.where((v < .44)[..., None], sheath, im)
    im = np.where((v < .19)[..., None], T.rgb("#7c2c26") * (.8 + .3 * big)[..., None], im)
    for k in range(1, 40):                                        # plank seams
        y = int(k * n / 40)
        cv2.line(im, (0, y), (n, y), (10, 10, 14), 3)
        cv2.line(im, (0, y + 3), (n, y + 3), (70, 72, 82), 1)
        for _ in range(3):
            x = int(r.uniform(0, n))
            cv2.line(im, (x, y), (x, y + n // 40), (10, 10, 14), 2)
    y0, y1 = int(n * .115), int(n * .150)
    im[y0:y1] = T.rgb("#ece6d6") * (.9 + .15 * grain[y0:y1])[..., None]
    for _ in range(46):                                           # rust and salt running down from the scuppers
        x, y = int(r.uniform(0, n)), int(r.uniform(n * .1, n * .5))
        c = (150, 96, 60) if r.random() < .5 else (196, 200, 204)
        cv2.line(im, (x, y), (x + int(r.normal(0, 5)), y + int(r.uniform(60, 330))), c, int(r.integers(2, 6)), cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), .7))


def _sb(x):
    """half breadth of the ship's deck at x (bow at +20, stern at -20)"""
    u = np.clip(np.asarray(x, float) / 20.0, -1, 1)
    return 4.5 * np.where(u > 0, np.clip(1 - np.abs(u) ** 2.4, 0, 1) ** .72, np.clip(1 - np.abs(u) ** 3.4, 0, 1) ** .5)


def _sd(x):
    """height of the deck above the water: 3.5 m amidships, rising to bow and stern"""
    u = np.asarray(x, float) / 20.0
    return 3.5 + 1.5 * np.clip(u, 0, 1) ** 2.2 + .8 * np.clip(-u, 0, 1) ** 2.2


def _sx(x, y):
    """the bow rakes forward and the stern hangs over, more the higher up"""
    u = np.asarray(x, float) / 20.0
    return x + y / 5.0 * (1.9 * np.clip(u, 0, 1) ** 3 - 2.6 * np.clip(-u, 0, 1) ** 3)


def ship_world(p, at=SHIP_AT, yaw=SHIP_YAW):
    """a point of the ship (x to the bow, y above the water, z to starboard) in the place"""
    if (tuple(at), yaw) == (SHIP_AT, SHIP_YAW):
        return (SHIP_AT[0] + p[2], SHIP_AT[1] + p[1], SHIP_AT[2] - p[0])
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return (at[0] + c * p[0] + s_ * p[2], at[1] + p[1], at[2] - s_ * p[0] + c * p[2])


def ship_own(p, at=SHIP_AT, yaw=SHIP_YAW):
    """a point of the place in the ship's own metres"""
    if (tuple(at), yaw) == (SHIP_AT, SHIP_YAW):
        return (SHIP_AT[2] - p[2], p[1] - SHIP_AT[1], p[0] - SHIP_AT[0])
    c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return (c * (p[0] - at[0]) - s_ * (p[2] - at[2]), p[1] - at[1], s_ * (p[0] - at[0]) + c * (p[2] - at[2]))


def _port(r=.17):
    """a porthole at the origin looking out to +z: brass ring, dark glass"""
    ring = lathe([(r * .72, .0), (r * .78, .035), (r, .04), (r * 1.04, .0)], 12).move(rot=(90, 0, 0))
    glass = cyl(r * .74, .012, seg=12).move(rot=(90, 0, 0))
    return ring, glass


def ship(S, at=SHIP_AT, yaw=SHIP_YAW, name=SHIP_NAME, moor=MOORINGS, node="ship"):
    """a wooden polar supply ship, 40 m long and 9 m wide, deck 3.5 m above the water, mast tops 20 m: a hull with ice
    sheathing, white upper works, a buff funnel, two masts with cargo booms and rigging, boats, portholes, an anchor.
    at = the middle of its water line (y = the water), yaw 90 = bow to the north (-z). name = painted on the starboard bow
    ("" = none). moor = ice anchors (x, z, yaw) its three lines run to: bow, midships, stern as (moor[1], moor[0], moor[2]);
    () = no lines. Everything hangs on the part `node` (x to the bow, y above the water, z to starboard), so it can bob.
    The starboard bulwark has a gate from x 1.2 to 6.8. Standing points: ship_deck, ship_deck_aft, ship_bridge, ship_funnel,
    ship_bow"""
    at0, yaw0 = tuple(float(q) for q in at), yaw
    S.node(node, at0, (0, yaw0, 0))
    g = Grp(S, node=node)
    xs = np.unique(np.r_[np.linspace(-20, -14, 9), np.linspace(-14, 14, 29), np.linspace(14, 20, 11), 1.2, 6.8])
    b, d = _sb(xs), _sd(xs)
    lv = lambda y: np.interp(y, [-.9, 0, 1.2, 3.5], [.86, .93, .985, 1.0])
    vv = lambda y, dk: np.where(y <= 0, .19 + y * .1, .19 + .81 * y / (dk + 1.0))
    for sz in (-1, 1):
        rows = []
        for yk in (-.9, 0.0, 1.2, None):
            y = d if yk is None else np.full(len(xs), yk)
            rows.append(np.stack([_sx(xs, y), y, sz * b * lv(np.minimum(y, 3.5))], 1))
        m = sheet(np.array(rows)).outward((0, 1.5, 0))
        m.uv = np.stack([m.v[:, 0], vv(m.v[:, 1], np.tile(d, 4)) * 8.0], 1)
        g.add(m, "ice_hull")
        # the bulwark above the deck, with the gate where the ramp lies (starboard, x 1.2 to 6.8)
        for lo, hi in (((-20, 1.2), (6.8, 20)) if sz > 0 else ((-20, 20),)):
            q = (xs >= lo) & (xs <= hi)
            X, D, B = xs[q], d[q], b[q]
            out = np.array([np.stack([_sx(X, D + k), D + k, sz * B * (1 - .012 * k)], 1) for k in (0.0, 1.0)])
            m = sheet(out).outward((0, 4.0, 0))
            m.uv = np.stack([m.v[:, 0], vv(m.v[:, 1], np.tile(D, 2)) * 8.0], 1)
            g.add(m, "ice_hull")
            inn = np.array([np.stack([_sx(X, D + k), D + k, sz * np.maximum(B - .16, 0)], 1) for k in (0.0, 1.0)])
            g.add(_facing(sheet(inn), (0, 4.0, 0)), "ice_white")
            cap = np.stack([_sx(X, D + 1.0), D + 1.02, sz * np.maximum(B - .08, 0)], 1)
            g.add(tube(cap, .085, 5), "wood_dark")
            g.add(tube(np.stack([_sx(X, D - .08), D - .08, sz * (B + .05)], 1), .06, 4), "wood_dark")          # the rubbing strake
    # stem and stern posts
    ys = np.linspace(-.9, float(_sd(20.0)) + 1.15, 7)
    g.add(tube(np.stack([_sx(20.0, ys) + .04, ys, ys * 0], 1), .13, 6), "wood_dark")
    ys = np.linspace(-.9, float(_sd(-20.0)) + 1.05, 6)
    g.add(tube(np.stack([_sx(-20.0, ys) - .02, ys, ys * 0], 1), .11, 6), "wood_dark")
    # the deck, cambered
    zz = np.linspace(-1, 1, 7)
    dk = np.array([np.stack([_sx(xs, d), d + .07 * (1 - k * k), k * np.maximum(b - .15, 0)], 1) for k in zz])
    m = sheet(dk).outward((0, -50, 0))
    m.uv = m.v[:, [0, 2]].copy()
    g.add(m, "ice_deck")
    D0 = 3.5
    wh, gl, br, dkw, wd = [], [], [], [], []                       # white paint, glass, brass, dark wood, wood
    # the deckhouse aft of the well deck, the boat deck on it, the wheelhouse
    wh.append(box(11.0, 2.3, 5.6, .04).move((-6.5, D0, 0)))
    wd.append(box(11.7, .12, 6.5, .02).move((-6.5, D0 + 2.3, 0)))
    wh.append(box(3.3, 2.2, 4.4, .04).move((-2.9, D0 + 2.42, 0)))
    dkw.append(box(3.9, .10, 5.0, .02).move((-2.8, D0 + 4.62, 0)))
    for z in np.linspace(-1.75, 1.75, 6):                         # wheelhouse windows, front and sides
        gl.append(box(.03, .62, .5, 0).move((-1.235, D0 + 3.55, z)))
    pr, pg = _port(.16)
    for sz in (-1, 1):
        gl += [box(.5, .62, .03, 0).move((x, D0 + 3.55, sz * 2.215)) for x in (-1.9, -2.6, -3.3, -4.0)]
        dkw.append(box(.72, 1.75, .05, .01).move((-4.2, D0 + .05, sz * 2.81)))      # doors
        dkw.append(box(.72, 1.75, .05, .01).move((-9.6, D0 + .05, sz * 2.81)))
        br += [cyl(.03, .03, seg=6).move((-3.95, D0 + .9, sz * 2.84)), cyl(.03, .03, seg=6).move((-9.35, D0 + .9, sz * 2.84))]
        for x in (-11.2, -8.3, -7.1, -5.9, -2.9, -1.9):
            rot = (0, 0, 0) if sz > 0 else (0, 180, 0)
            br.append(pr.move((x, D0 + 1.45, sz * 2.81), rot))
            gl.append(pg.move((x, D0 + 1.45, sz * 2.81), rot))
        # rail round the boat deck
        st = [tube([(x, D0 + 2.42, sz * 3.15), (x, D0 + 3.32, sz * 3.15)], .022, 4) for x in np.linspace(-12.1, -4.9, 9)]
        st += [tube([(-12.2, D0 + y, sz * 3.15), (-4.8, D0 + y, sz * 3.15)], .018, 4) for y in (2.87, 3.32)]
        wh.append(_join(st))
    wh.append(_join([tube([(-12.25, D0 + 2.42, z), (-12.25, D0 + 3.32, z)], .022, 4) for z in np.linspace(-3.15, 3.15, 7)] + [tube([(-12.25, D0 + y, -3.15), (-12.25, D0 + y, 3.15)], .018, 4) for y in (2.87, 3.32)]))
    # funnel: buff, a black top, a steam pipe, raked a little aft
    F0 = (-7.4, D0 + 2.42, 0)
    g.add(lathe([(.86, 0), (.86, .25), (.80, .3), (.80, 3.55)], 20).move(F0, (0, 0, 5)), "ice_buff")
    g.add(lathe([(.80, 3.55), (.83, 3.6), (.83, 4.4), (.78, 4.45), (.70, 4.4), (.70, 3.9)], 20).move(F0, (0, 0, 5)), "black_p")
    g.add(lathe([(.815, 2.7), (.815, 2.95)], 20).move(F0, (0, 0, 5)), "ice_white")
    g.add(tube([(.95, 0, 0), (.9, 3.9, 0), (.86, 4.7, 0)], .06, 6).move(F0, (0, 0, 5)), "brass_p")
    # ventilators with red mouths
    for x, z, a in ((-5.3, 1.7, 0), (-5.3, -1.7, 0), (-10.0, 1.5, 180), (-10.0, -1.5, 180)):
        cw = tube([(0, 0, 0), (0, 1.5, 0), (.12, 1.85, 0), (.42, 1.98, 0)], [.2, .2, .25, .32], 10, caps=False)
        wh.append(cw.move((x, D0 + 2.42, z), (0, a, 0)))
        g.add(cyl(.30, .02, seg=10).move(rot=(0, 0, -90)).move((.40, 1.98, 0)).move((x, D0 + 2.42, z), (0, a, 0)), "red_p")
    # boats under canvas on chocks, davits
    for sz in (-1, 1):
        rings = []
        for u in np.linspace(-1, 1, 11):
            k = max(1 - abs(u) ** 2.6, 0) ** .6
            a = np.linspace(0, np.pi, 9)
            rings.append(np.stack([np.full(9, u * 2.7), .78 - .72 * np.sin(a) * (k * .85 + .15), np.cos(a) * .95 * k], 1))
        bo = loft(rings, close=False, caps=False).outward((0, 2, 0))
        g.add(bo.move((-9.2, D0 + 2.70, sz * 2.25)), "ice_white")
        cv = np.array([np.stack([np.full(5, u * 2.72), .80 + .16 * (1 - abs(u) ** 2) * (1 - np.linspace(-1, 1, 5) ** 2), np.linspace(-1, 1, 5) * .97 * max(1 - abs(u) ** 2.6, 0) ** .6], 1) for u in np.linspace(-1, 1, 11)])
        g.add(sheet(cv).outward((0, -9, 0)).move((-9.2, D0 + 2.70, sz * 2.25)), "ice_canvas")
        dkw += [box(.16, .3, 1.5, .01).move((-9.2 + dx, D0 + 2.44, sz * 2.25)) for dx in (-1.5, 1.5)]
        wh.append(_join([tube([(-9.2 + dx, D0 + 2.42, sz * 3.05), (-9.2 + dx, D0 + 4.1, sz * 3.1), (-9.2 + dx, D0 + 4.5, sz * 2.75), (-9.2 + dx, D0 + 4.42, sz * 2.3)], .045, 5) for dx in (-2.1, 2.1)]))
        g.add(_join([tube([(-9.2 + dx, D0 + 4.42, sz * 2.3), (-9.2 + dx * .93, D0 + 3.5, sz * 2.25)], .012, 3, caps=False) for dx in (-2.1, 2.1)]), "rope_p", shadow=False)
    # the cargo hatch of the well deck and the deck cargo left on it
    dkw.append(box(3.0, .42, 3.6, .02).move((9.3, float(_sd(9.3)), 0)))
    g.add(box(3.1, .08, 3.7, .03).move((9.3, float(_sd(9.3)) + .42, 0)), "ice_canvas")
    for x, z, w_, h_, d_, a in ((-.2, -3.0, 1.0, .7, .8, 8), (7.6, -3.1, 1.3, .8, .9, -12), (7.9, 3.2, .9, .6, .7, 20), (-.3, 3.3, .8, .9, .8, 4)):
        wd.append(box(w_, h_, d_, .012).move((x, D0 + .05, z), (0, a, 0)))
    # masts, booms, the crow's nest
    rope, wire = [], []
    for mx, mh, boom in ((11.6, 17.0, (5.4, 7.6)), (-14.6, 15.0, (-18.6, 5.2))):
        y0 = float(_sd(mx))
        dkw.append(tube([(mx, y0 - .1, 0), (mx, y0 + mh * .62, 0), (mx, y0 + mh, 0)], [.19, .15, .07], 10))
        dkw.append(tube([(mx, y0 + mh * .62, -.9), (mx, y0 + mh * .62, .9)], .05, 5))                            # the crosstree
        wh.append(cyl(.21, .5, seg=10).move((mx, y0 + .9, 0)))                                                   # the boom's band
        be = (boom[0], y0 + boom[1], 0)
        wd.append(tube([(mx + (.2 if boom[0] > mx else -.2), y0 + 1.15, 0), be], [.11, .075], 8))
        rope.append(tube(sag((mx, y0 + mh * .60, 0), be, .25, 8), .016, 3, caps=False))                          # the topping lift
        rope.append(tube([be, (be[0], be[1] - 2.2, 0)], .014, 3, caps=False))                                    # the fall and its block
        dkw.append(box(.16, .26, .1, .02).move((be[0], be[1] - 2.5, 0)))
        g.add(tube([(be[0], be[1] - 2.5, 0), (be[0], be[1] - 2.72, 0), (be[0] + .09, be[1] - 2.8, 0), (be[0] + .12, be[1] - 2.66, 0)], .02, 4), "iron")
        for sz in (-1, 1):                                        # shrouds with ratlines, guys of the boom
            bb = float(_sb(mx)) - .1
            sh = [((mx + dx, y0 + 1.0, sz * bb), (mx + dx * .12, y0 + mh * .62, sz * .1)) for dx in (-1.1, -.35, .4)]
            wire += [tube([p, q], .017, 3, caps=False) for p, q in sh]
            for t in np.linspace(.08, .9, 12):
                p0 = np.array(sh[0][0]) + (np.array(sh[0][1]) - np.array(sh[0][0])) * t
                p1 = np.array(sh[2][0]) + (np.array(sh[2][1]) - np.array(sh[2][0])) * t
                rope.append(tube([p0, p1], .009, 3, caps=False))
            rope.append(tube(sag(be, (be[0] + (1.5 if boom[0] < mx else -1.5), y0 + 1.0, sz * (float(_sb(be[0])) - .1)), .12, 6), .012, 3, caps=False))
            wire.append(tube([(mx, y0 + mh * .97, 0), (mx - 1.6 if mx > 0 else mx + 1.6, y0 + 1.0, sz * bb)], .013, 3, caps=False))   # the backstays
    y1, y2 = float(_sd(11.6)), float(_sd(-14.6))
    g.add(lathe([(.42, 0), (.46, .08), (.46, .95), (.44, 1.0), (.40, 1.0), (.40, .1)], 12).move((11.6, y1 + 11.4, 0)), "ice_white")      # the crow's nest
    wire.append(tube([(11.6, y1 + 17.0, 0), (float(_sx(20.0, _sd(20.0) + 1.1)), float(_sd(20.0)) + 1.1, 0)], .016, 3, caps=False))       # forestay
    wire.append(tube(sag((11.6, y1 + 16.8, 0), (-14.6, y2 + 14.8, 0), .5, 12), .012, 3, caps=False))                                     # the stay between the masts
    wire.append(tube(sag((11.6, y1 + 16.2, .25), (-14.6, y2 + 14.3, .25), .9, 12), .008, 3, caps=False))                                 # the radio aerial
    wire.append(tube(sag((11.6, y1 + 16.2, -.25), (-14.6, y2 + 14.3, -.25), .9, 12), .008, 3, caps=False))
    wire.append(tube([(-14.6, y2 + 15.0, 0), (float(_sx(-20.0, _sd(-20.0) + 1.0)), float(_sd(-20.0)) + 1.0, 0)], .016, 3, caps=False))   # backstay
    g.add(_join(rope), "rope_p", shadow=False)
    g.add(_join(wire), "black_p", shadow=False)
    # the bow: windlass, anchor at the hawse, the name; a staff with a plain red flag and bitts at the stern
    yb = float(_sd(16.0))
    dkw.append(cyl(.34, 1.9, seg=10).move(rot=(90, 0, 0)).move((15.2, yb + .5, -.95)))
    dkw += [box(.3, .75, .3, .02).move((15.2, yb + .05, z)) for z in (-1.15, 1.15)]
    ax, ay = 17.3, float(_sd(17.3)) - .85
    az = float(_sb(ax) * lv(ay)) + .05
    axw = float(_sx(ax, ay))
    g.add(cyl(.2, .06, seg=10).move(rot=(90, 0, 0)).move((axw, ay, az - .03)), "ice_void")
    an = [tube([(axw, ay + .05, az + .08), (axw - .05, ay - 1.25, az + .16)], .05, 6), tube([(axw - .5, ay - .95, az + .16), (axw - .28, ay - 1.25, az + .16), (axw + .2, ay - 1.25, az + .16), (axw + .42, ay - .95, az + .16)], .05, 6),
          box(.5, .05, .05, 0).move((axw, ay - .2, az + .16))]
    g.add(_join(an), "iron")
    if name:
        nm = _words(S, name, "#f2efe6")
        nx = np.array([13.2, 14.3, 15.4])
        ny = _sd(nx) - .62
        V = np.vstack([np.stack([_sx(nx, ny - .21), ny - .21, _sb(nx) * lv(ny) + .03], 1), np.stack([_sx(nx, ny + .21), ny + .21, _sb(nx) * lv(ny) + .03], 1)])
        g.add(Mesh(V, [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]], uv=[[0, 0], [.5, 0], [1, 0], [0, 1], [.5, 1], [1, 1]]), nm, shadow=False)
    ys_ = float(_sd(-19.0))
    dkw.append(tube([(-19.3, ys_, 0), (-20.3, ys_ + 3.6, 0)], [.05, .03], 5))
    fl = sheet(np.array([[[-20.25 - x, ys_ + 3.5 - y - .25 * x * x, .08 * math.sin(x * 5 + y * 3)] for x in np.linspace(0, 1.2, 7)] for y in np.linspace(0, .7, 4)]))
    g.add(_both(fl), "ice_flag_r")
    bitt = lambda x, z: _join([cyl(.09, .42, seg=8).move((x + dx, float(_sd(x)), z)) for dx in (-.22, .22)] + [box(.8, .06, .26, .01).move((x, float(_sd(x)), z))])
    BITTS = tuple((x, float(_sb(x)) - .75) for x in (16.6, -5.2, -17.4))
    g.add(_join([bitt(x, z) for x, z in BITTS]), "iron")
    # portholes along the side that faces the ice
    pr, pg = _port(.15)
    for x in np.arange(-15.4, 16.5, 2.35):
        yaw = -math.degrees(math.atan2(float(_sb(x + .3) - _sb(x - .3)), .6))
        at = (float(_sx(x, 2.35)), 2.35, float(_sb(x) * lv(2.35)) + .005)
        br.append(pr.move(at, (0, yaw, 0)))
        gl.append(pg.move(at, (0, yaw, 0)))
    g.add(_join(wh), "ice_white")
    g.add(_join(gl), "glass_p")
    g.add(_join(br), "brass_p")
    g.add(_join(dkw), "wood_dark")
    g.add(_join(wd), "wood")
    # lines to the ice anchors (they belong to the ship, so they follow it when it bobs)
    ln = []
    for (bx, bz), (mx, mz, _a) in zip(BITTS, (moor[1], moor[0], moor[2]) if len(moor) >= 3 else ()):
        p0, p1 = np.array([bx, float(_sd(bx)) + .3, bz]), np.array(ship_own((mx - .05, .12, mz), at0, yaw0))
        fair = np.array([float(_sx(bx, _sd(bx) + 1.0)), float(_sd(bx)) + 1.06, float(_sb(bx)) - .05])
        ln.append(tube(np.vstack([p0, fair, sag(fair, p1, .55, 12)[1:]]), .028, 4))
    if ln:
        g.add(_join(ln), "rope_p")
    for k, p in (("deck", (4.0, D0 + .08, 1.5)), ("deck_aft", (-.4, D0 + .08, 0)), ("bridge", (-2.9, D0 + 2.44, 0)), ("funnel", (-7.4 - .39, D0 + 2.42 + 4.5, 0)), ("bow", (17.0, float(_sd(17.0)) + .08, 0))):
        S.spot(node + "_" + k, ship_world(p, at0, yaw0))


# ---------------------------------------------------------------- the pits under the wheels
def _kind(qx, qz, fine=False):
    """which snow lies where: pressed by the tyres, trampled, or wind crust"""
    d = np.abs(np.abs(qz) - TRACK)
    packed = (d < .47) & (((qx > 23.7) & (qx < 108)) | ((qx > -27.2) & (qx < -8.6)))
    trod = (_dcamp(qx, qz) < .6 + 2.4 * _vn(qx, qz, 2.6, 71)) & ~packed
    for _k, ox, oz, _y, r, _h in CAMP:
        trod |= (np.hypot(qx - ox, qz - oz) < r + .5 + 1.2 * _vn(qx, qz, 1.7, 72)) & ~packed
    if fine:
        trod = ~packed
    return packed, trod


def _field(S, X, Z, base, h, mat, keep, cell, **k):
    """a heap of loose snow lying on the ground: only where it is thicker than a finger"""
    d1, d0 = np.gradient(base + h, cell)
    N = np.stack([-d0, np.ones_like(d0), -d1], 2)
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    idx = np.arange(X.size).reshape(X.shape)
    hq = (h[:-1, :-1] + h[:-1, 1:] + h[1:, 1:] + h[1:, :-1]) / 4
    Q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], 2)[(hq > .008) & keep]
    _emit(S, np.stack([X, base + h, Z], 2).reshape(-1, 3), N.reshape(-1, 3), Q, mat, **k)


def pits(S, L):
    """under every wheel of a car standing at STUCK a pit .9 m deep with a broken crust edge and a churned floor. `pitlid` is the
    piece of ground that covers all four (the very same snow, so nothing shows); `pitmess` (80 m down until wanted) is what
    spinning wheels threw out: heaps behind the wheels, spill along the sides, broken slabs of crust, lumps"""
    D1 = L["D1"]
    S.node("pitlid", (0, 0, 0))
    S.node("pitmess", (0, -80, 0))
    r = np.random.default_rng(61)
    c = D1.c
    X1, Z1, H1, N1 = (a[1:-1, 1:-1] for a in (D1.X, D1.Z, D1.H, D1.N))
    slabs_t, slabs_s, clods = [], [], []
    f = lambda q: np.sign(q) * np.abs(q) ** (2 / 3.4)
    for k, (cx, cz) in WHEELS.items():
        x0, x1, z0, z1 = pit_rect(k)
        xs, zs = np.arange(x0, x1 + c / 2, c), np.arange(z0, z1 + c / 2, c)
        per = np.array([(x, z0) for x in xs[:-1]] + [(x1, z) for z in zs[:-1]] + [(x, z1) for x in xs[:0:-1]] + [(x0, z) for z in zs[:0:-1]])
        n = len(per)
        mx, mz, hx, hz = (x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2
        th = np.arctan2((per[:, 1] - mz) / hz, (per[:, 0] - mx) / hx)
        rag = 1 + .035 * np.sin(th * 9 + cx) + .03 * (_hash(np.arange(n), np.arange(n) * 0 + 5, int(abs(cx * 10))) - .5)
        ox, oz = f(np.cos(th)) * PIT_LEN / 2, f(np.sin(th)) * PIT_W / 2
        rings = [np.c_[per[:, 0], D1.at(per[:, 0], per[:, 1]), per[:, 1]]]
        for sx, sz, y, rg in ((1.0, 1.0, -.022, 1), (.975, .95, -.09, 1), (1.02, 1.0, -.17, 1), (.97, .96, -.45, .5), (.84, .94, -.74, 0), (.55, .92, -.895, 0), (.10, .88, -.915, 0)):
            k_ = 1 + (rag - 1) * rg
            rings.append(np.c_[np.clip(cx + ox * sx * k_, x0 + .012, x1 - .012), np.full(n, y) + .012 * np.sin(th * 5 + y * 9) * (y < -.2), np.clip(cz + oz * sz * k_, z0 + .012, z1 - .012)])
        G = np.array([np.vstack([q, q[:1]]) for q in rings])
        for a, b, mat in ((0, 1, "ice_trod"), (1, 3, "ice_snow"), (3, 6, "ice_cut"), (6, 7, "ice_churn")):
            m = sheet(G[a:b + 1])
            flat_ = mat in ("ice_trod", "ice_churn")
            if (flat_ and m.n[:, 1].mean() < 0) or (not flat_ and np.sum(m.n[:, [0, 2]] * (np.array([cx, cz]) - m.v[:, [0, 2]])) < 0):
                m = sheet(G[a:b + 1], flip=True)
            m.uv = np.stack(_st(m.v[:, 0], m.v[:, 2] + m.v[:, 1]), 1)
            S.add(m, mat)
        last = rings[-1]
        S.add(Mesh(np.vstack([[[cx, -.918, cz]], last]), [[0, 1 + (j + 1) % n, 1 + j] for j in range(n)]).outward((cx, -5, cz)), "ice_churn")
        # the lid: the piece of the camp ground that was cut out, point for point
        i0, i1 = int(round((x0 - D1.x0) / c)), int(round((x1 - D1.x0) / c))
        j0, j1 = int(round((z0 - D1.z0) / c)), int(round((z1 - D1.z0) / c))
        sl = (slice(j0, j1 + 1), slice(i0, i1 + 1))
        X, Z, H, N = X1[sl], Z1[sl], H1[sl], N1[sl]
        idx = np.arange(X.size).reshape(X.shape)
        Q = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], 2).reshape(-1, 4)
        packed, _t = _kind((X[:-1, :-1] + c / 2).ravel(), (Z[:-1, :-1] + c / 2).ravel())
        V = np.stack([X, H, Z], 2).reshape(-1, 3)
        _emit(S, V, N.reshape(-1, 3), Q[packed], "ice_packed", node="pitlid")
        _emit(S, V, N.reshape(-1, 3), Q[~packed], "ice_trod", node="pitlid")
        # what the wheel threw out behind it, and what spilled over the sides
        cc = .05
        for a0, a1, b0, b1, kind in ((x0 - 1.75, x0 + .1, cz - 1.15, cz + 1.15, "heap"), (x0 + .1, x1 - .1, z1 - .05, z1 + .6, "side"), (x0 + .1, x1 - .1, z0 - .6, z0 + .05, "side")):
            X, Z = np.meshgrid(np.arange(a0, a1 + cc / 2, cc), np.arange(b0, b1 + cc / 2, cc))
            lum = .45 + .8 * _vn(X, Z, .22, 81) + .5 * _vn(X, Z, .09, 82)
            if kind == "heap":
                h = .34 * np.exp(-((X - (x0 - .42)) / .5) ** 2 - ((Z - cz) / .55) ** 2) * lum + .07 * np.exp(-((Z - cz) / .42) ** 2) * np.clip(1 - (x0 - X) / 1.7, 0, 1) * _vn(X, Z, .13, 83) * 2 * (X < x0)
            else:
                dz = np.minimum(np.abs(Z - z1), np.abs(Z - z0))
                h = .12 * np.exp(-((dz - .17) / .13) ** 2) * lum * np.sin(np.clip((X - x0) / (x1 - x0), 0, 1) * math.pi) ** .6
            qx, qz = X[:-1, :-1] + cc / 2, Z[:-1, :-1] + cc / 2
            _field(S, X, Z, D1.at(X, Z) + .006, h, "ice_churn", ~((qx > x0) & (qx < x1) & (qz > z0) & (qz < z1)), cc, node="pitmess")
        # slabs of crust broken off round the hole, lumps thrown back
        for j in range(15):
            a = r.uniform(0, 2 * np.pi)
            px, pz = cx + f(math.cos(a)) * (PIT_LEN / 2 + r.uniform(.05, .5)), cz + f(math.sin(a)) * (PIT_W / 2 + r.uniform(.08, .5))
            t_, s_ = _plate(r, int(r.integers(5, 8)), r.uniform(.06, .09), r.uniform(.16, .36))
            at, rot = (px, .02 + r.uniform(0, .1), pz), (r.uniform(-34, 34), r.uniform(0, 360), r.uniform(-34, 34))
            slabs_t.append(t_.move(at, rot))
            slabs_s.append(s_.move(at, rot))
        for j in range(4):                                        # some fell in
            t_, s_ = _plate(r, 6, .08, r.uniform(.2, .3))
            at, rot = (cx + (-1) ** j * (1.3 + r.uniform(0, .25)), -.6 + r.uniform(-.12, .1), cz + r.uniform(-.2, .2)), (r.uniform(30, 70), r.uniform(0, 360), r.uniform(-40, 40))
            slabs_t.append(t_.move(at, rot))
            slabs_s.append(s_.move(at, rot))
        for j in range(60):
            d = abs(r.normal(0, 1.2)) + .2
            px, pz = x0 - d, cz + r.normal(0, .25 + .28 * d)
            q = r.uniform(.03, .11) * (1 - .15 * min(d, 3))
            clods.append(((px, .0 + q * .3, pz), (r.uniform(-20, 20), r.uniform(0, 360), 0), (q * r.uniform(.8, 1.5), q * r.uniform(.6, 1.0), q)))
    S.add(_join(slabs_t), "ice_snow", node="pitmess")
    S.add(_join(slabs_s), "ice_cut", node="pitmess")
    S.add(many(lump(1, .8, 7, 4), clods), "ice_churn", node="pitmess")
    for k, (cx, cz) in WHEELS.items():
        S.spot("pit_" + k, (cx, 0, cz + (1.6 if cz > 0 else -1.6)))


# ---------------------------------------------------------------- the trek
def tex_board(text, w=512, h=256, seed=3):
    """a painted sign board: white boards with grain, black letters a little worn; text = one or two lines ("10 MILES"), "" = bare"""
    from PIL import Image, ImageDraw, ImageFont
    grain = _aniso(512, 40, seed, 10)[:h, :w] if w <= 512 else cv2.resize(_aniso(512, 40, seed, 10), (w, h))
    im = (T.rgb("#e9e2cf") * (.86 + .2 * grain)[..., None]).astype(np.float32)
    for y in (h // 2 - 1,):
        cv2.line(im, (0, y), (w, y), (120, 104, 82), 2)
    p = Image.fromarray(T.done(im))
    d = ImageDraw.Draw(p)
    words = text.split(" ", 1)                                    # the first word big, the rest under it
    sizes = (int(h * .50), int(h * .30)) if len(words) > 1 else (int(h * .5),)
    y = int(h * .06)
    for wd_, sz in zip(words, sizes):
        f = ImageFont.truetype(FONT, sz)
        while d.textlength(wd_, font=f) > w * .86:
            sz -= 3
            f = ImageFont.truetype(FONT, sz)
        bb = d.textbbox((0, 0), wd_, font=f)
        d.text(((w - bb[2] - bb[0]) / 2, y - bb[1]), wd_, font=f, fill=(26, 24, 30))
        y += int((bb[3] - bb[1]) * 1.18) + int(h * .04)
    a = np.asarray(p).astype(np.float32)
    wear = np.clip((T.noise(512, 30, seed + 1, 3)[:h, :w] - .62) * 5, 0, 1)[..., None]
    return T.done(a * (1 - wear * .5) + T.rgb("#e9e2cf") * wear * .5)


def trek(S, L, things=True, post=POST, words=("KEEP DRY", "STORES")):
    """the open shelf east of the camp: lumps of crust broken off the edges of the wheel grooves, the grooves running on as two
    pressed lines. things = trail flags beside the grooves, a lost fuel drum, and the parts `milepost` (post = the words on its
    board, "" = a bare board, None = no post), `crate` (a case to sit on), `wedge` (a wheel chock) and `pulk` (a small loaded
    hand sledge); words = what is stencilled on the pulk's case and on the crate"""
    r = np.random.default_rng(91)
    x, k = 8.0, 0
    cols = ("ice_flag_o", "ice_flag_r", "ice_flag_o", "ice_flag_k")
    while x < 205:
        for sz in (-1, 1):
            xx, zz = x + (3.5 if sz > 0 else -3.0) + r.uniform(-1, 1), sz * (5.0 + r.uniform(-.25, .25))
            if abs(xx - 27.5) < 2.5 and sz < 0:
                xx += 5.0                                         # room for the post
            if sz > 0 and 17 < xx < 46:
                zz -= 11.0                                        # cameras travel on this side: the flag stands on the far side there
                xx += 3.0
            fa = ((xx, float(F(np.array([xx]), np.array([zz]), 1)[0]), zz), 2.5 + r.uniform(-.2, .25), cols[(k + (sz > 0)) % 4], (r.uniform(-6, 6), r.uniform(-7, 7)), r.uniform(-10, 40), k * 2 + sz + 7)
            if things:
                flag(S, *fa)
        x += r.uniform(12, 15)
        k += 1
    lum_t, lum_s = [], []
    for _ in range(520):
        xx = TREK_X0 + r.uniform(0, 1) ** 1.6 * 80
        d = r.choice((-1, 1)) * (.66 + abs(r.normal(0, .16)))
        zz = r.choice((-1, 1)) * TRACK + d
        if abs(abs(zz) - TRACK) < .55:
            continue
        t_, s_ = _plate(r, int(r.integers(4, 7)), r.uniform(.04, .08), r.uniform(.07, .2))
        at, rot = (xx, float(F(np.array([xx]), np.array([zz]), 1)[0]), zz), (r.uniform(-30, 30), r.uniform(0, 360), r.uniform(-30, 30))
        lum_t.append(t_.move(at, rot))
        lum_s.append(s_.move(at, rot))
    # near a low camera on the south side: slabs of wind crust that the wheels threw out, a lost fuel drum half blown in
    r2 = np.random.default_rng(17)
    for cx, cz, n, big in ((34.75, 5.25, 9, .34), (39.3, 5.35, 8, .30), (36.9, 4.55, 4, .17), (29.95, 5.45, 8, .30), (26.0, 5.35, 8, .32), (23.4, 4.9, 7, .30), (41.8, 5.2, 7, .32), (20.4, 5.2, 7, .34), (28.2, 5.5, 3, .16)):
        for i in range(n):
            a, d = r2.uniform(0, 6.28), big * 1.9 * r2.uniform(.1, 1) ** .7
            t_, s_ = _plate(r2, int(r2.integers(4, 7)), r2.uniform(.06, .13), big * r2.uniform(.35, 1.0))
            xx, zz = cx + math.cos(a) * d, cz + math.sin(a) * d * .7
            at, rot = (xx, float(F(np.array([xx]), np.array([zz]), 2)[0]) - .02 + .05 * (i % 3), zz), (r2.uniform(-34, 34), r2.uniform(0, 360), r2.uniform(-34, 34))
            lum_t.append(t_.move(at, rot))
            lum_s.append(s_.move(at, rot))
    S.add(_join(lum_t), "ice_snow")
    S.add(_join(lum_s), "ice_cut")
    gy = lambda xx, zz: float(F(np.array([xx]), np.array([zz]), 2)[0])
    if things:
        drum(S, (37.95, gy(37.95, 5.05) - .26, 5.05), 28, "ice_drum_r", lie=True, tip=(0, 13))
    for (dx, dz, sx, sy, sz_) in ((-.10, .16, 1.5, .55, .8), (.34, -.12, 1.3, .8, .75), (-.42, -.02, .9, .5, .8)) if things else ():
        S.add(lump(.30, .5, 14, 7).move(scale=(sx, sy, sz_)).move((37.95 + dx, gy(37.95 + dx, 5.05 + dz) - .05, 5.05 + dz)), "ice_snow")      # snow blown against it
    B, Cg = L["B"], L["C"]
    for sz in (-1, 1):                                            # beyond the sculpted grooves: two pressed lines
        xs = np.arange(106, 199, 2.0)
        zz = xs * 0 + sz * TRACK
        yy = np.where(xs < 111.5, Cg.at(xs, zz), B.at(xs, zz)) + .05
        S.add(sheet(np.array([np.stack([xs, yy, zz - .5], 1), np.stack([xs, yy, zz + .5], 1)]), flip=True), "ice_line", shadow=False)
    S.spot("trek_r", (24.0, 0, 3.6))
    S.spot("trek_l", (24.0, 0, -3.6))
    S.spot("trek_far", (60.0, 0, 0))
    if not things:
        return
    if post is not None and post is not False:                    # the post: a squared post, a board nailed to it that faces +z, snow on top
        S.node("milepost", (27.5, 0, -4.4), (0, 0, 0))
        g = Grp(S, node="milepost")
        g.add(box(.13, 2.5, .13, .012).move((0, -.2, 0), (0, 0, 0)), "wood_dark")
        g.add(box(.17, .03, .17, .008), "wood_dark", (0, 2.3, 0))
        g.add(box(.86, .44, .035, .006), "pine_w", (0, 1.62, .085))
        g.add(_join([box(.03, .40, .03, .004).move((sx * .36, 1.64, .062)) for sx in (-1, 1)]), "wood_dark")
        bm = "ice_board"
        S.mat(bm, "#ffffff", _tx(S, "board", tex_board, str(post)), 1.0, .75)
        _label(g, bm, (0, 1.84, .1035), .84, .42)
        g.add(_join([cyl(.012, .008, seg=6).move(rot=(90, 0, 0)).move((sx * .36, 1.84 + sy * .15, .1025)) for sx in (-1, 1) for sy in (-1, 1)]), "iron")
        g.add(box(.9, .05, .07, .02), "ice_cap", (0, 2.055, .085))
        g.add(lump(.11, .5, 8, 4), "ice_cap", (0, 2.32, 0))
        g.add(lump(.26, .3, 10, 4).move(scale=(1.6, 1, 1.1)), "ice_cap", (-.12, -.02, .03))
        S.spot("milepost", (27.5, 0, -4.4))
    # a small loaded hand sledge that a person pulls (part `pulk`, 80 m down until wanted): its rope is tied on at (-0.86, .35, 0)
    S.node("pulk", (0, -80, 0), (0, 0, 0))
    q = Grp(S, node="pulk")
    q.add(_join([_runner(1.7, .5, sz, .3)[0] for sz in (-1, 1)]).move(rot=(0, 180, 0)), "wood")
    q.add(_join([box(.05, .20, .05, .006).move((x, .02, sz * .25)) for x in (-.5, 0, .5) for sz in (-1, 1)] + [box(1.35, .035, .09, .006).move((0, .22, z)) for z in (-.22, -.07, .07, .22)]), "wood")
    crate(S, (.12, .255, 0), .62, .34, .44, 0, text=words[0], snow=.03, node="pulk")
    crate(S, (-.42, .255, .02), .34, .26, .40, 0, text=None, node="pulk")
    q.add(tube([(-.05, .26, -.25), (-.05, .61, -.2), (-.05, .62, .2), (-.05, .26, .25)], .012, 5), "rope_p")
    q.add(tube([(-.62, .24, -.2), (-.86, .35, 0), (-.62, .24, .2)], .012, 5), "rope_p")
    # a supply case to sit on, and a wheel chock
    S.node("crate", (27.2, 0, 3.1), (0, 8, 0))
    crate(S, (0, 0, 0), .6, .42, .5, 0, text=words[1], node="crate")
    S.node("wedge", (29.0, 0, 3.0), (0, -20, 0))
    wv = extrude([(-.225, 0), (.225, 0), (.225, .035), (-.19, .22), (-.225, .22)], .3)
    S.add(wv, "wood", node="wedge")
    S.add(_join([box(.02, .012, .30, 0).move((x, .215 - (x + .19) * .446, 0), (0, 0, -24)) for x in (-.1, .02, .14)]), "wood_dark", node="wedge")
    S.add(tube([(-.225, .13, -.08), (-.38, .05, -.03), (-.5, .012, .1), (-.62, .012, .02)], .01, 4), "rope_p", node="wedge")
    S.spot("crate", (27.2, 0, 3.1))
    S.spot("wedge", (29.0, 0, 3.0))


# ---------------------------------------------------------------- the car
def car(S):
    """the giant snow car (snowcar.py) at STUCK with its snow and frost on, the open porch of its shelter and one loose spare
    tyre; a red box on wheels stands in when snowcar.py is missing or fails"""
    if C is not None:
        try:
            C.mats(S)
            pts = C.snowcar(S, "sc", STUCK, 0)
            porch(S)                                              # needs the car's timber colours
            if "sc_snow" in S.nodes:                              # in this place the car carries its snow and frost
                S.nodes["sc_snow"]["at"] = [0.0, 0.0, 0.0]
            C.spare(S, "spare", (0, -80, 0))                      # a loose spare tyre (parts `spare`, `spare_roll`), 80 m down until wanted
            return pts
        except Exception as e:                                    # noqa: BLE001
            print("iceshelf: snowcar.py failed, a red box stands in:", repr(e))
            for k in [k for k in S.nodes if k in ("sc", "porch", "spare") or k.startswith(("sc_", "spare_"))]:
                del S.nodes[k]
            for k in [k for k in S.parts if k[0] and (k[0] in ("sc", "porch", "spare") or k[0].startswith(("sc_", "spare_")))]:
                del S.parts[k]
    S.mat("ice_standin", "#c8352b", rough=.4)
    S.mat("ice_standin_t", "#1f1d26", rough=.8)
    S.node("sc", STUCK, (0, 0, 0))
    S.add(box(13.6, 2.6, 4.8, .3), "ice_standin", (0, 1.0, 0), node="sc")
    S.add(box(4.2, 1.1, 3.6, .2), "ice_standin", (3.6, 3.6, 0), node="sc")
    for n, sx, sz in (("FR", 1, 1), ("FL", 1, -1), ("RR", -1, 1), ("RL", -1, -1)):
        S.node("sc_w" + n, (sx * AXLE, 1.5, sz * TRACK), parent="sc")
        S.add(cyl(1.5, 1.0, seg=28).move((0, 0, -.5), (90, 0, 0)), "ice_standin_t", node="sc_w" + n)
    return {}


# ---------------------------------------------------------------- the place
def iceshelf(S):
    """the place `iceshelf`; what it has and its settings are listed at the top of this file"""
    o = getattr(S, "opt", None) or {}
    on = lambda k: o.get(k, True) not in (False, None, 0, "no")
    with_ship = on("ship")
    with_ramp = with_ship and on("ramp")
    S.room = [-78, 150, .3, 70, -70, 70]
    S.land = "icecamp.height" if with_ramp else "icecamp.snow"
    P.mats(S)
    K.mats(S)
    for k in LOOKS:
        looks.dome(S, k)
    mats(S)
    st = o.get("stencils", STENCILS)
    st = STENCILS if st is True else tuple(st or ())
    L = ground(S)
    sea(S)
    shore(S)
    far(S)
    if with_ramp:
        ramp(S)
    if with_ship:
        ship(S, name=str(o.get("ship_name", SHIP_NAME) or ""))
    if on("camp"):
        camp(S, st, with_ship)
    elif with_ship:
        for x, z, a in MOORINGS:                                  # the ship's lines still need their anchors
            anchor(S, (x, -.03, z), a)
    pits(S, L)
    trek(S, L, on("trek"), o.get("post", POST), ((st[5 % len(st)], st[9 % len(st)]) if st else (None, None)))
    if on("car"):
        car(S)
    K.clouds(S, 12, ((380, 11, 8, 66), (420, 22, 6, 80)))
    for k, (x, z) in (("camp_ramp", (-26, 0)), ("camp_south", (-12, 6.6)), ("camp_north", (-19.5, -5.2)), ("camp_east", (-5, -4))):
        S.spot(k, (x, 0, z))
    for k, p in SPOTS.items():
        S.spot(k, p)
    for k, c in (o.get("colors") or {}).items():                  # {"material": "#hex"}: flags, drums, cases, the ship's paint...
        if k not in S.mats:
            raise SystemExit(f"iceshelf: no material called {k}; those that can be recoloured: " + ", ".join(sorted(q for q in S.mats if q.startswith("ice_"))))
        S.mats[k]["color"] = c


ice = iceshelf                                                    # the older name of the place function
PLACES = {"iceshelf": iceshelf}
_ICICLE = lathe([(.002, -1.0), (.02, -.45), (.036, 0)], 5)


def porch(S):
    """the open side of the timber shelter at the car's door (part `porch`, 80 m down until wanted; put it at the parked car's
    middle): two posts, the eave beam, rafters and roof boards seen from below, snow on the edge, icicles. The same timber,
    height and slope as the car's own closed shelter (its part sc_cover), whose materials it uses."""
    S.node("porch", (0, -80, 0))
    A = lambda m, mat, **k: S.add(m, mat, node="porch", **k)
    r = np.random.default_rng(77)
    two = lambda m: m + Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    zp, hp, hr = 3.95, 3.9, 5.35
    tn = (hr - hp) / zp
    sl = math.degrees(math.atan(tn))
    ry = lambda z: hr - abs(z) * tn
    x0, x1 = -3.2, 3.6
    for x in (-1.02, 1.62):
        A(box(.17, hp + .25, .17, .02).move((x, -.25, zp), (0, 4 * x, .5 * x)), "sc_timber")
        A(tube([(x, hp - .75, zp), (x + (.62 if x < 0 else -.62), hp - .10, zp)], .055, 6), "sc_timber")
    A(box(x1 - x0, .16, .20, .02).move(((x0 + x1) / 2, hp - .06, zp)), "sc_timber")
    for x in np.arange(x0 + .25, x1, .85):
        L = 2.0 / math.cos(math.radians(sl))
        A(box(.12, .16, L, .02).move((0, 0, 0)).move(rot=(sl, 0, 0)).move((x, float(ry(3.42)) - .17, 3.42)), "sc_timber")
    for k in range(7):
        z = 2.62 + .285 * k
        cut = r.uniform(x0 + 1.2, x1 - 1.2)
        for a, b in ((x0, cut), (cut, x1)):
            A(box(b - a - .02, .036, .275, .008).move(rot=(sl + r.normal(0, .6), 0, 0)).move(((a + b) / 2, float(ry(z)) + .02, z)), "sc_plank" if r.random() < .6 else "sc_plank2")
    X = np.linspace(x0, x1, 70)
    a = np.linspace(-.25 * np.pi, 1.12 * np.pi, 12)
    edge = np.stack([np.stack([X, ry(4.30) + .06 + np.sin(q) * (.17 + .06 * np.sin(X * 2.3 + 1) + .03 * np.sin(X * 5.1)), 4.30 + np.cos(q) * (.20 + .04 * np.sin(X * 3.1))], 1) for q in a])
    A(two(sheet(edge)), "sc_snow")
    A(_join([_ICICLE.move((x, float(ry(4.38)) - .02, 4.40 + r.uniform(-.03, .03)), (0, r.uniform(0, 360), 0), (1, r.uniform(.25, .72), 1)) for x in np.sort(r.uniform(x0, x1, 26))]), "sc_ice", shadow=False)
