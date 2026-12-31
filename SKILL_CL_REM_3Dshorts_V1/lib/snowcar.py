"""A giant snow car, a small cabin biplane that rides on its roof, and a loose spare wheel, built part by part. Original, made by code.

BUILDING BLOCKS (each makes a moving part `name` and returns its key points, a dict of (x, y, z) in the part's own metres, times size)
snowcar(S, name="sc", at=(0, 0, 0), yaw=0, body="#d63c1e", band="#d9d3c0", roof="#e9e0c8", lettering=(), ink="#a3261a", tyre_text=None, shown=(), stowed=(), size=1.0)
    the car, nose towards +x: 13.6 m long, 4.8 wide over the tyres, 3.6 to the deck, 4.7 to the cabin top, 7.9 to the mast top; four smooth tyres 3.0 across
    and 1.0 wide; the belly is 1.0 above the ground and sweeps up to 2.3 at nose and tail.
    body, band, roof    the three paints (red, pale grey, cream by default); everything in that paint follows, darker and lighter tones too
    lettering           one or two lines painted on the band beside the nose, both sides, in the colour ink; none by default
    tyre_text           up to four short texts moulded on the tyre walls (default: plain size and pressure markings)
    shown               which of "spares", "chains", "cover", "snow" are in view from the start (they wait 80 m down otherwise)
    stowed              which of "steps", "exhaust", "aerial", "frost" are put away from the start
    size                1 = full size; key points and all parts shrink with it
biplane(S, name="plane", at=(0, 0, 0), yaw=0, parent=None, body="#e8dec4", trim="#c9341f", mark="", ink="#2a2420", size=1.0)
    a cabin biplane, nose towards +x, standing tail down on its wheels: span 7.4 m, 6.0 long, 2.5 high. Its zero is on the ground under it:
    main wheels at x = +1.25, z = +-1.0, tail wheel at x = -2.79. body, trim = its two paints; mark = letters on both sides behind the cabin (none by default).
    Key points: hub, nose, tail, top, wheelR, wheelL, tailwheel, door (on the ground beside the cabin door, +z side), rider (see WHERE PEOPLE GO).
spare(S, name="spare", at=(0, 0, 0), yaw=0, parent=None, body="#d63c1e", tyre_text=None, size=1.0)
    one loose wheel with its tyre, standing upright on the ground, axle along its own z. Key points: hub, top, faceR, faceL, front, back, pushR, pushL
    (pushR/L = where two people stand to push it towards +x).
mats(S)     the materials; their names start with "sc_". Called by the blocks themselves.
DIM         the sizes as a table: length, width, tyre_d, tyre_w, axle_x, wheel_z, wheel_y, belly, sweep, deck, cabin_top, hull_half, arch_r, pad_top, pad_x,
            pad_half, mast_top, spare_out, cover, plane_span, plane_len, plane_high, plane_pitch, plane_wheels

THE CAR'S OWN AXES: +x is the nose, y up, +z its right side, zero on the ground under the middle. A child part's keys are in its parent's metres.
MOVING PARTS (for name = "sc")
  sc                  the whole car. pos in world metres, rot [roll, yaw, pitch]: pitch -20 = nose down, roll +10 = leaning to its right
  sc_wFR sc_wFL sc_wRR sc_wRL   the wheels (front right, front left, rear right, rear left), hubs at (+-2.8, 1.5, +-1.9), radius 1.5.
                      rot [0, steer, roll]: roll turns the wheel about its axle, steer turns it left or right
  sc_spFR sc_spFL     a spare wheel bolted outside each front wheel (child of that wheel, turns with it): waits at pos [0, -80, 0], shown at [0, 0, 0]
  sc_chRR sc_chRL     snow chains round each rear tyre (child of that wheel): waits at [0, -80, 0], shown at [0, 0, 0]
  sc_door             the side door on the right, hinge on its front edge at (0.92, 1.12, 2.30): shut at rot [0, 0, 0], wide open at [0, 126, 0]
  sc_steps            the folding steps under the door: down at pos [0, 0, 0], put away at [0, -80, 0]
  sc_steer            the steering wheel (46 cm across): rest rot [-38, -90, 0], turned by a degrees to the driver's right with [-38, -90, -a]
  sc_crank            the winch crank on the roof at (1.25, 4.55, 0.50): turns with rot [0, 0, a]; a falling = winding in
  sc_aerial sc_exh    the radio aerial with its wires, the exhaust pipe on the roof: put away at [0, -80, 0] when they cross a close picture
  sc_cover            a timber shelter built over the parked car (13.2 m long, 8.6 wide, ridge 5.6 high): waits at [0, -80, 0], shown at [0, 0, 0]
  sc_snow             snow lying on the car, with sc_frost (frost on the glass) as its child: waits at [0, -80, 0], shown at [0, 0, 0]
The biplane: `plane` (the whole machine), `plane_hub` (fixed), `plane_prop` (child of the hub, the propeller: spins with "spin": [a, 0, 0], degrees a second).
The spare: `spare` (stands on the ground) and `spare_roll` (child at the hub (0, 1.5, 0)): rolls with rot [0, 0, a].

KEY POINTS OF THE CAR (returned by snowcar(); own metres)
  nose (6.8, 2.78, 0)  tail (-6.8, 2.92, 0)  hubFR hubFL hubRR hubRL (+-2.8, 1.5, +-2.445: the outer face of each hub)  lampR lampL  tow_front tow_rear
  door (0.52, 0, 3.75: on the ground in front of the steps)  step, step0 to step3 (the treads)  sill (0.52, 1.06, 2.05: feet of a person in the open door)
  ladder (-0.715, 0, 2.78: foot of the rungs on the side)  roof_edge  seat (4.2, 3.08, 0)  seat2 (3.32, 3.08, -0.72)  steer  cabin (3.75, 4.1, 0)
  pad (-2.4, 3.68, 0: the plane's place on the roof)  crank  winch  crank_stand (0.66, 3.6, 0.62: feet of the person who turns the crank)
  mast_top  aerial_post  skid_top skid_topR skid_topL skid_foot (where a loading ramp meets the tail, and its foot on the ground)  exhaust

HOW IT MOVES (keys of a shot's "nodes" in plan.json; all numbers tested in pictures)
  Rolling     one metre of travel is 38.2 degrees of wheel turn (360 / (2 * pi * 1.5)). Nose first (+x): the wheels' rot z falls; tail first: it rises.
              Key the car and all four wheels over the same time with ease "linear": car pos x from x0 to x1, each wheel rot [0, 0, a0 - 38.2 * (x1 - x0)].
              At 2.2 m a second that is 84 degrees a second. Start the four wheels at different angles (0, 40, 80, 120) so that their marks do not turn alike.
  Stopping    ease "out" on the car and on the wheels, same length of time. Moving off: ease "in" on both.
  Steering    front wheels rot [0, s, roll], s up to 12 degrees either way (tested; the tyres then just clear the wheel arches). s negative turns
              the nose to its right. Turn the steering wheel sc_steer the same way at the same time (to the right: rot [-38, -90, -a], a rising).
              While it steers, the car's own yaw must change as it travels: the axles are 5.6 m apart, so at s = 12 that is 2.2 degrees for each
              metre with the front wheels alone, 4.4 with the rear wheels turned the other way by as much.
  Spinning    stuck wheels: "spin": [0, 0, -560] on a wheel (degrees a second) while the car's pos does not move.
  Sinking     in soft ground the car goes straight down: pos y -0.35 as it breaks in, -0.6 after 0.9 s (ease "smooth"), never below -0.75:
              the belly is 1.0 above the ground; at -0.6 the tyres stand 0.6 m deep and the hubs are 0.9 above the ground. A little tilt reads
              well: rot [0, 0, -1.6] is nose down.
  Driving out pos from [x, -0.6, 0] to [x - 1.6, -0.05, 0] in 0.9 s, ease "in", the wheels turning 210 degrees in 1.4 s.
  Door        sc_door rot [0, 126, 0] over 0.36 s, ease "smooth". A person steps from `sill` down the steps to `door`.
  Steps       put sc_steps away (pos [0, -80, 0]) in every shot in which the car drives or sinks: they reach down to the ground.
  Spares, chains, cover, snow      show them from the start of a shot with pos [0, 0, 0]; they do not fade in.
  The plane on the roof           it stands on `pad`: key the plane to pos [-2.4, 3.68, 0] measured from the car (build it with parent="sc"), or to the car's
              pad point in world metres. Put sc_exh and sc_aerial away for a close picture of it. Its wingtips reach 3.7 m to each side: wider than the car.
  Winching    see works.skids() and works.skid_pos(): the plane climbs the ramp only while sc_crank turns; 4.4 turns of the crank for 3.4 m of rope.

WHERE PEOPLE GO (a car seen close needs a person in it)
  The driver sits in the glass cabin: person at [4.03, 3.15, 0.28] with "ride": "sc" and "scale": 0.78; a second person at [3.27, 3.17, -0.45].
  Their feet are hidden below the window line; head and shoulders show through the glass from the front and both sides.
  A rider follows the car's place and yaw, not its tilt: when the car is pitched by p degrees, move the seat by hand:
  x' = x * cos(p) - y * sin(p), y' = x * sin(p) + y * cos(p) (p negative = nose down).
  In the open door: [0.42, 1.12, 2.05], scale 0.83. At the crank on the roof: [0.70, 3.6, 0.74], full size.
  The biplane's cabin glass is dark, nobody shows inside it. Show the pilot standing at its `door` point, or let them ride the part at [-1.4, 1.42, 0]
  ("ride": "plane"): they stand hidden to the hips in the body behind the cabin roof, as in an open cockpit.
  A spare wheel is pushed towards its +x by two people standing at pushR and pushL; spare_roll then turns -38.2 degrees for each metre.

MATERIALS TO RECOLOUR (a shot's "paint", or peek.py --paint): sc_red (plain red parts), sc_cream, sc_steel, sc_bright, sc_seat, sc_rope, sc_canvas, sc_snow;
the painted body, band, roof and tyres carry pictures: change them with the body, band, roof and tyre_text settings instead.

GOOD CAMERA POSITIONS (car at the zero, nose +x; camera x, y, z, then look-at x, y, z, then lens angle; all tested)
CAMERAS
"""
import hashlib
import math

import cv2
import numpy as np

import tex as T
from kit import Mesh, box, cyl, extrude, lathe, sag, sheet, sphere, tube

TV = "b"                                                          # raise after changing a painted surface, so it is painted again
RED, BAND, CREAM = "#d63c1e", "#d9d3c0", "#e9e0c8"
WH, RW, XC, ZW, WZ = 2.30, 1.72, 2.8, 1.30, 1.9                   # half width of the hull, arch radius, axle x, inner wall of the wells, wheel z
DECK, YN, YT = 3.6, 2.78, 2.92                                    # roof deck, height of the nose tip and the tail tip
BAND0, BAND1 = 2.30, 2.96                                         # the silver band
Y0, VH, UT = 1.0, 2.6, 2.4                                        # the painted side: from this height, this tall, one tile this long
PADX, PAD_TOP = -2.4, 3.68
CABX = 3.75
DIM = dict(length=13.6, width=4.8, tyre_d=3.0, tyre_w=1.0, axle_x=XC, wheel_z=WZ, wheel_y=1.5, belly=1.0, sweep=2.3, deck=DECK, cabin_top=4.7,
           hull_half=WH, arch_r=RW, pad_top=PAD_TOP, pad_x=(-5.35, .55), pad_half=1.5, mast_top=7.9, spare_out=3.42,
           cover=dict(x=(-7.3, 5.9), half=4.3, ridge=5.6), plane_span=7.4, plane_len=6.0, plane_high=2.5, plane_pitch=10.7, plane_wheels=(1.25, -2.79, 1.0))


# ---------------------------------------------------------------- small helpers
def _join(ms):
    ms = [m for m in ms if m is not None and len(m.v)]
    off = np.cumsum([0] + [len(m.v) for m in ms[:-1]])
    return Mesh(np.vstack([m.v for m in ms]), np.vstack([m.i + k for m, k in zip(ms, off)]), np.vstack([m.n for m in ms]), np.vstack([m.uv for m in ms]), [e for m in ms for e in m.e])


def _flip(m):
    return Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)


def _both(m):
    return _join([m, _flip(m)])


def _inward(m, c):
    return _flip(m.outward(c))


def Zx(m):
    """turns a shape built along y so that it points along +z"""
    return m.move(rot=(90, 0, 0))


def Xx(m):
    """turns a shape built along y so that it points along +x"""
    return m.move(rot=(0, 0, -90))


def _rz(p, c, deg):
    """points turned about the z axis through c"""
    p = np.asarray(p, float)
    a = math.radians(deg)
    d = p - np.asarray(c, float)
    return np.asarray(c, float) + np.stack([d[..., 0] * math.cos(a) - d[..., 1] * math.sin(a), d[..., 0] * math.sin(a) + d[..., 1] * math.cos(a), d[..., 2]], -1)


def loft(rings, close=True):
    """surface through rings of points (each n x 3, same n); a closed ring is shaded without a seam"""
    R = [np.asarray(r, float) for r in rings]
    if close:
        R = [np.vstack([r, r[:1]]) for r in R]
    m = sheet(np.array(R))
    n = len(R[0])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array([r.mean(0) for r in R]), axis=0), axis=1))]
    G = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R[len(R) // 2], axis=0), axis=1))]
    m.uv = np.stack([np.repeat(G[None, :], len(R), 0), np.repeat(L[:, None], n, 1)], 2).reshape(-1, 2)
    if close:
        N = m.n.reshape(len(R), n, 3).copy()
        q = N[:, 0] + N[:, -1]
        q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12
        N[:, 0] = N[:, -1] = q
        m.n = N.reshape(-1, 3)
    return m


def sring(x, w, y0, y1, p=3.4, n=28):
    """rounded-box ring standing across the x axis: half width w, from y0 to y1"""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    f = lambda q: np.sign(q) * np.abs(q) ** (2 / p)
    return np.stack([np.full(n, x), (y0 + y1) / 2 + (y1 - y0) / 2 * f(s), w * f(c)], 1)


def foil_ring(le, chord, thick, n=18, camber=.22):
    """wing section in x (leading edge at le, pointing back) and y; n x 2"""
    s = (1 - np.cos(np.linspace(0, np.pi, n // 2 + 1))) / 2
    t = thick * (1.48 * np.sqrt(s) * (1 - s) ** .9 + .02)
    up = np.stack([le - chord * s, t * (1 + camber)], 1)
    lo = np.stack([le - chord * s[::-1], -t[::-1] * (1 - camber)], 1)
    return np.vstack([up, lo[1:-1]])


def _frames(n):
    """one turning matrix per direction: its middle column (the shape's own y) is that direction"""
    n = np.asarray(n, float).reshape(-1, 3)
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    a = np.where(np.abs(n[:, 1:2]) < .9, [[0., 1., 0.]], [[1., 0., 0.]])
    x = np.cross(a, n)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return np.stack([x, n, np.cross(x, n)], 2)


def _place(mesh, pts, R, s=1.0):
    """copies of a mesh at pts, each turned by its own 3 x 3 matrix"""
    pts = np.asarray(pts, float).reshape(-1, 3)
    if not len(pts):
        return None
    s = np.broadcast_to(np.asarray(s, float), (len(pts),))
    V = np.einsum("kij,vj->kvi", R, mesh.v) * s[:, None, None] + pts[:, None, :]
    N = np.einsum("kij,vj->kvi", R, mesh.n)
    I = mesh.i[None] + (np.arange(len(pts)) * len(mesh.v))[:, None, None]
    return Mesh(V.reshape(-1, 3), I.reshape(-1, 3), N.reshape(-1, 3), np.tile(mesh.uv, (len(pts), 1)))


def _inst(mesh, pts, nrm, s=1.0):
    """copies of a mesh (built pointing along y) at pts, each pointing along its own direction"""
    pts = np.asarray(pts, float).reshape(-1, 3)
    if not len(pts):
        return None
    return _place(mesh, pts, _frames(np.broadcast_to(np.asarray(nrm, float), pts.shape)), s)


def _grid(V, c):
    """surface through a grid of points, turned to face away from c; its triangles stay in grid order (all first halves, then all second halves)"""
    m = sheet(np.asarray(V, float))
    a, b, d = (m.v[m.i[:, k]] for k in range(3))
    if np.sum(np.cross(b - a, d - a) * ((a + b + d) / 3 - np.asarray(c, float))) < 0:
        m = Mesh(m.v, m.i[:, ::-1], -m.n, m.uv)
    return m


def _sub(m, quads, uv=None):
    """the chosen squares of a grid surface as their own mesh, keeping the smooth shading of the whole"""
    q = np.asarray(quads, bool).ravel()
    t = m.i[np.r_[q, q]]
    if not len(t):
        return None
    ids, inv = np.unique(t, return_inverse=True)
    return Mesh(m.v[ids], inv.reshape(-1, 3), m.n[ids], (m.uv if uv is None else np.asarray(uv, float).reshape(-1, 2))[ids])


def _bar(p, q, w, t, bevel=.01):
    """a flat bar from p to q: w wide (along x when it stands upright), t thick"""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = float(np.linalg.norm(d))
    return box(w, L, t, bevel).move(tuple(p), (math.degrees(math.atan2(d[2], d[1])), 0, -math.degrees(math.asin(np.clip(d[0] / L, -1, 1)))))


def _loop(c, r, n=14, axis="z"):
    """points of a ring round c"""
    a = np.linspace(0, 2 * np.pi, n + 1)
    o = {"z": (np.cos(a), np.sin(a), a * 0), "x": (a * 0, np.cos(a), np.sin(a)), "y": (np.cos(a), a * 0, np.sin(a))}[axis]
    return np.asarray(c, float) + np.stack(o, 1) * r


def _tone(base, c, ref):
    """a colour that was chosen to go with the standard paint `ref`, carried over to the paint `base`: as much darker or lighter than it"""
    if base == ref:
        return tuple(float(v) for v in c)
    b, k = T.rgb(base).astype(float), float(np.mean(c)) / float(T.rgb(ref).mean())
    q = b * k if k <= 1 else b + (255 - b) * min(1.0, (k - 1) / max(255 / float(T.rgb(ref).mean()) - 1, 1e-6))
    return tuple(float(v) for v in np.clip(q, 0, 255))


def _hex(c):
    return "#%02x%02x%02x" % tuple(int(round(min(255, max(0, v)))) for v in c)


RIV = lathe([(1, 0), (.72, .6), (.02, .9)], 5)                    # a rivet head, one unit wide
NUT = cyl(.03, .035, seg=6)
LUMP = sphere(1, 16, 9)


# ---------------------------------------------------------------- the hull's shape
def _f(u, p):
    u = np.clip(u, 0, 1)
    return (1 - u ** p) ** (1 / p)


def hw(x):
    """half width of the hull's side wall at x: straight between the wheels, closing round at nose and tail"""
    x = np.asarray(x, float)
    return WH * _f((x - 4.4) / 2.4, 2.4) * _f((-x - 4.2) / 2.6, 2.2)


def top(x):
    x = np.asarray(x, float)
    return np.where(x >= 0, YN + (DECK - YN) * _f((x - 5.2) / 1.6, 2.3), YT + (DECK - YT) * _f((-x - 5.6) / 1.2, 2.2))


def belly(x):
    """the underside: 1.0 between the axles, sweeping up like a sledge runner to about 2.3 at both ends"""
    x = np.asarray(x, float)
    a = np.abs(x)
    b = 1.0 + 1.3 * np.clip((a - 3.2) / 3.4, 0, 1) ** 1.7
    tip = np.where(x >= 0, YN, YT)
    return tip - (tip - b) * _f((a - 6.0) / .8, 2.0)


def arch(x):
    d = np.abs(np.abs(np.asarray(x, float)) - XC)
    return 1.5 + np.sqrt(np.maximum(RW ** 2 - d ** 2, 0))


def low(x):
    """lower edge of the side skin: the belly line, or the wheel arch"""
    x = np.asarray(x, float)
    return np.where(np.abs(np.abs(x) - XC) < RW, arch(x), belly(x))


def _radii(x, lo):
    """how round the shoulder and the lower edge are at x"""
    w, h = hw(x), top(x) - lo
    rt = np.minimum(np.minimum(.50, .92 * w), .55 * h)
    rb = np.minimum(np.minimum(.12 + .45 * np.clip((np.abs(x) - 5.0) / 1.5, 0, 1), .5 * w), .40 * h)
    return rt, rb


_XS = np.linspace(-6.8, 6.8, 5441)
_SS = np.r_[0, np.cumsum(np.hypot(np.diff(_XS), np.diff(hw(_XS))))]
_SS = _SS - np.interp(0, _XS, _SS)


def s_of(x):
    """metres along the side skin, measured from the middle (the painted panels are laid out in this)"""
    return np.interp(x, _XS, _SS)


def x_of(s):
    return np.interp(s, _SS, _XS)


def side(x, y, sd, off=0.0):
    """points on the side wall (sd = 1 right, -1 left), pushed out by off; and the way the wall faces there"""
    x = np.atleast_1d(np.asarray(x, float))
    y = np.broadcast_to(np.asarray(y, float), x.shape)
    dw = (hw(x + .01) - hw(x - .01)) / .02
    n = np.stack([-dw, np.zeros_like(x), np.ones_like(x)], 1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    p = np.stack([x, y, hw(x)], 1) + n * off
    p[:, 2] *= sd
    n[:, 2] *= sd
    return p, n


def _yaw(n):
    return math.degrees(math.atan2(n[0], n[2]))


def roof_y(x, z):
    """height of the hull's top surface (deck and rounded shoulder) over a point"""
    x, z = np.asarray(x, float), np.abs(np.asarray(z, float))
    rt, _ = _radii(x, low(x))
    d = np.clip(z - (hw(x) - rt), 0, None)
    return top(x) - rt + np.sqrt(np.maximum(rt ** 2 - np.minimum(d, rt) ** 2, 0))


# ---------------------------------------------------------------- painted surfaces
SEAM_Y = (1.55, 3.10)
RIV_Y = ((1.18, 0), (1.47, 0), (1.63, 0), (2.22, 0), (2.375, 1), (2.885, 1), (3.03, 0))      # rows of rivets: height, 1 = on the band
RIV_STEP = .15


def tex_hull(n=2048, seed=3, base=RED):
    """the painted side, one tile 2.4 m long and 2.6 m high (from the sill to the roof): sheets with joints, marks round every rivet, weather runs, road dirt low down"""
    r = np.random.default_rng(seed)
    red = T.rgb(base)
    tn = lambda *c: _tone(base, c, RED)
    hgt = (Y0 + (1 - (np.arange(n) + .5) / n) * VH)[:, None]
    Yp = lambda y: int(np.clip(round((1 - (y - Y0) / VH) * n), 0, n))
    Xp = lambda s: int(round(s / UT * n))
    im = np.ones((n, n, 3), np.float32) * red * (.90 + .18 * T.noise(n, 5, seed, 4))[..., None]
    for k in range(2):                                             # every sheet has its own tone
        for ya, yb in ((1.0, 1.55), (1.55, 3.10), (3.10, 3.62)):
            im[Yp(yb):Yp(ya), Xp(k * 1.2):Xp((k + 1) * 1.2)] *= r.uniform(.93, 1.06)
    im *= (1 + .07 * np.clip((hgt - 2.9) / .7, 0, 1))[..., None]   # faded by the sun near the roof
    runs = T.rust_runs(n, 46, seed + 2, 12, 460)[..., None]
    im = im * (1 - .34 * runs) + np.array(tn(74, 30, 22), np.float32) * .34 * runs
    lt = T.rust_runs(n, 30, seed + 5, 9, 380)[..., None]
    im = im * (1 - .15 * lt) + np.array(tn(255, 176, 146), np.float32) * .15 * lt
    halo, drip = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    spots = [(.075 + RIV_STEP * j, y) for y, _ in RIV_Y for j in range(16)]
    spots += [(k * 1.2 + o, y) for k in range(2) for o in (-.05, .05) for y in np.arange(1.2, 3.06, RIV_STEP)]
    for s, y in spots:
        c = (Xp(s) % n, Yp(y))
        cv2.circle(halo, c, 15, 1.0, -1, cv2.LINE_AA)
        if r.random() < .34:
            L = int(r.integers(30, 210))
            cv2.line(drip, c, (c[0] + int(r.integers(-3, 4)), min(n - 1, c[1] + L)), float(r.uniform(.4, 1)), int(r.integers(3, 7)), cv2.LINE_AA)
    halo, drip = cv2.GaussianBlur(halo, (0, 0), 4), cv2.GaussianBlur(drip, (0, 0), 2.2)
    im = im * (1 - .34 * halo[..., None]) * (1 - .30 * drip[..., None])
    g = np.clip(np.clip((1.9 - hgt) / .9, 0, 1) ** 1.4 * (.40 + 1.0 * T.noise(n, 9, seed + 4, 4)), 0, 1)[..., None]
    im = im * (1 - .64 * g) + np.array([70, 56, 50], np.float32) * .64 * g          # road dirt and oil low down
    im = np.ascontiguousarray(im, np.float32)
    for _ in range(1300):                                          # spatter thrown up by the wheels
        y = Yp(1.0 + abs(r.normal(0, .34)))
        cv2.circle(im, (int(r.integers(0, n)), min(n - 1, y)), int(r.integers(1, 5)), (62, 46, 42), -1, cv2.LINE_AA)
    dk, hi = tn(88, 18, 10), tn(255, 132, 100)
    for y in SEAM_Y:
        cv2.line(im, (0, Yp(y)), (n, Yp(y)), dk, 6)
        cv2.line(im, (0, Yp(y) + 5), (n, Yp(y) + 5), hi, 2)
    for k in range(3):
        x = min(Xp(k * 1.2), n - 3)
        cv2.line(im, (x, 0), (x, n), dk, 6)
        cv2.line(im, (x + 5, 0), (x + 5, n), hi, 2)
    for _ in range(70):                                            # scratches
        p, a, L = r.uniform(0, n, 2), r.normal(0, .5), r.uniform(20, 150)
        cv2.line(im, (int(p[0]), int(p[1])), (int(p[0] + math.cos(a) * L), int(p[1] + math.sin(a) * L)), tn(250, 150, 120), 1, cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), .7))


def tex_band(w=2048, h=512, seed=5, base=BAND):
    """the band along the side, one tile 2.4 m long and as high as the band: sheet joints, rivet marks, grey runs from the upper edge"""
    r = np.random.default_rng(seed)
    b = T.rgb(base)
    tn = lambda *c: _tone(base, c, BAND)
    im = np.ones((h, w, 3), np.float32) * b * (.90 + .14 * T.noise(h, 4, seed, 4, w=w))[..., None]
    Yp = lambda y: int(round((1 - (y - BAND0) / (BAND1 - BAND0)) * h))
    Xp = lambda s: int(round(s / UT * w))
    for k in range(2):
        im[:, Xp(k * 1.2):Xp((k + 1) * 1.2)] *= r.uniform(.95, 1.04)
    halo, drip = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    spots = [(.075 + RIV_STEP * j, y) for y, bd in RIV_Y if bd for j in range(16)]
    spots += [(k * 1.2 + o, y) for k in range(2) for o in (-.05, .05) for y in np.arange(1.2, 3.06, RIV_STEP) if BAND0 < y < BAND1]
    for s, y in spots:
        c = (Xp(s) % w, Yp(y))
        cv2.circle(halo, c, 13, 1.0, -1, cv2.LINE_AA)
        if r.random() < .5:
            cv2.line(drip, c, (c[0] + int(r.integers(-3, 4)), c[1] + int(r.integers(30, 260))), float(r.uniform(.4, 1)), int(r.integers(3, 8)), cv2.LINE_AA)
    for _ in range(26):                                            # runs from the joint above
        x = int(r.integers(0, w))
        cv2.line(drip, (x, 0), (x + int(r.integers(-4, 5)), int(r.integers(60, 330))), float(r.uniform(.3, .8)), int(r.integers(4, 12)), cv2.LINE_AA)
    halo, drip = cv2.GaussianBlur(halo, (0, 0), 4), cv2.GaussianBlur(drip, (0, 0), 3)
    im = im * (1 - .26 * halo[..., None])
    im = im * (1 - .30 * drip[..., None]) + np.array(tn(120, 104, 92), np.float32) * .30 * drip[..., None]
    im = np.ascontiguousarray(im, np.float32)
    dk, hi = tn(112, 104, 92), tn(255, 252, 240)
    for k in range(3):
        x = min(Xp(k * 1.2), w - 3)
        cv2.line(im, (x, 0), (x, h), dk, 6)
        cv2.line(im, (x + 5, 0), (x + 5, h), hi, 2)
    for y in (5, h - 6):
        cv2.line(im, (0, y), (w, y), dk, 9)
    for _ in range(40):
        p, a, L = r.uniform(0, w, 2), r.normal(0, .4), r.uniform(20, 140)
        cv2.line(im, (int(p[0]), int(p[1] * h / w)), (int(p[0] + math.cos(a) * L), int(p[1] * h / w + math.sin(a) * L)), tn(250, 248, 240), 1, cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), .7))


def tex_plate(base=RED, n=1024, seed=7, grime=.25):
    """painted sheet metal, one tile 1.2 m: a joint along two edges and across the middle, rivets with a lit side, runs"""
    b = T.rgb(base)
    im = np.ones((n, n, 3), np.float32) * b * (.90 + .16 * T.noise(n, 5, seed, 4))[..., None]
    runs = T.rust_runs(n, 22, seed + 2, 9, 300)[..., None]
    im = np.ascontiguousarray(im * (1 - grime * runs) + b * .35 * grime * runs, np.float32)
    dk, hi = tuple(float(v) * .44 for v in b), tuple(min(255., float(v) * 1.25 + 26) for v in b)
    for q in (0, n // 2):
        cv2.line(im, (0, q + 3), (n, q + 3), dk, 5)
        cv2.line(im, (0, q + 7), (n, q + 7), hi, 2)
    cv2.line(im, (3, 0), (3, n), dk, 5)
    cv2.line(im, (7, 0), (7, n), hi, 2)
    step = n // 8
    for j in range(8):
        for c in ((j * step + step // 2, 34), (j * step + step // 2, n // 2 + 34), (34, j * step + step // 2)):
            cv2.circle(im, (c[0] + 2, c[1] + 4), 10, dk, -1, cv2.LINE_AA)
            cv2.circle(im, c, 8, tuple(float(v) for v in np.minimum(b * 1.04, 255)), -1, cv2.LINE_AA)
            cv2.circle(im, (c[0] - 2, c[1] - 3), 3, hi, -1, cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), .6))


def tex_roof(n=1024, seed=11, base=CREAM):
    """the deck, one tile 2.4 m: matt paint over sheets, joints with rivets, boot scuffs, dirt in patches, rust rings"""
    r = np.random.default_rng(seed)
    b = T.rgb(base)
    f = T.noise(n, 6, seed, 4)
    im = np.ones((n, n, 3), np.float32) * b * (.86 + .18 * f)[..., None]
    d = np.clip((T.noise(n, 9, seed + 1, 4) - .56) * 4, 0, 1)[..., None]
    im = np.ascontiguousarray(im * (1 - .30 * d) + np.array([128, 112, 92], np.float32) * .30 * d, np.float32)
    dk, hi = _tone(base, (140, 128, 106), CREAM), _tone(base, (255, 250, 232), CREAM)
    for k in range(2):
        x = k * n // 2
        cv2.line(im, (x + 3, 0), (x + 3, n), dk, 5)
        cv2.line(im, (x + 7, 0), (x + 7, n), hi, 2)
    for k in range(3):
        y = k * n // 3
        cv2.line(im, (0, y + 3), (n, y + 3), dk, 5)
        cv2.line(im, (0, y + 7), (n, y + 7), hi, 2)
        for j in range(16):
            c = (j * n // 16 + n // 32, y + 26)
            cv2.circle(im, (c[0] + 2, c[1] + 3), 7, dk, -1, cv2.LINE_AA)
            cv2.circle(im, c, 5, hi, -1, cv2.LINE_AA)
    for _ in range(90):                                            # boot scuffs
        p, a, L = r.uniform(0, n, 2), r.uniform(0, 3.14), r.uniform(10, 46)
        cv2.line(im, (int(p[0]), int(p[1])), (int(p[0] + math.cos(a) * L), int(p[1] + math.sin(a) * L)), (120, 112, 104), int(r.integers(2, 6)), cv2.LINE_AA)
    for _ in range(9):
        c = tuple(int(q) for q in r.integers(40, n - 40, 2))
        cv2.circle(im, c, int(r.integers(10, 26)), (168, 112, 70), 3, cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), 1.0))


def tex_under(n=1024, seed=13):
    """the dark underside: steel sheets under old oil and thrown mud"""
    r = np.random.default_rng(seed)
    im = np.ascontiguousarray(T.paint("#4a4440", "#2a2624", "#6e6258", np.clip(T.noise(n, 5, seed, 5) * .8 + T.noise(n, 30, seed + 1, 3) * .3, 0, 1)), np.float32)
    for k in range(2):
        cv2.line(im, (k * n // 2 + 3, 0), (k * n // 2 + 3, n), (24, 22, 22), 6)
        cv2.line(im, (0, k * n // 2 + 3), (n, k * n // 2 + 3), (24, 22, 22), 6)
        for j in range(8):
            cv2.circle(im, (j * n // 8 + n // 16, k * n // 2 + 30), 7, (104, 96, 90), -1, cv2.LINE_AA)
    for _ in range(500):
        cv2.circle(im, tuple(int(q) for q in r.integers(0, n, 2)), int(r.integers(2, 9)), tuple(float(v) for v in np.array([112, 96, 80]) * r.uniform(.7, 1.1)), -1, cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), 1.2))


_TY = [(.80, .355), (.815, .385), (.86, .425), (.93, .46), (1.02, .485), (1.10, .497), (1.16, .50), (1.185, .50), (1.20, .515), (1.225, .515), (1.24, .50),
       (1.30, .492), (1.36, .47), (1.415, .43), (1.455, .37), (1.48, .29), (1.493, .19), (1.499, .09), (1.50, 0)]     # half the tyre: radius, half width; smooth, no tread


def _tyre_profile():
    return np.array([(r, -a) for r, a in _TY] + [(r, a) for r, a in _TY[-2::-1]])


def _tyre_v(rad):
    """how far across the painted tyre (0 = inner bead, 1 = outer bead) the outer side wall has this radius"""
    p = _tyre_profile()
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    k = len(_TY) - 1
    return float(np.interp(rad, p[k:, 0][::-1], (L[k:] / L[-1])[::-1]))


TYRE_WORDS = ("LOW  PRESSURE", "120 x 33.5 - 66   12 PLY", "HEAVY  DUTY", "HEAVY  DUTY")


def tex_tyre(w=4096, h=1024, seed=9, words=TYRE_WORDS):
    """smooth black rubber, wrapped once round the tyre: no tread at all; moulded rings and small raised letters on the side wall
    (words = up to four short texts, spread round it), a yellow fitter's dot, a chalk line and a dusty scuff, so that a turning wheel can be seen to turn"""
    from PIL import Image, ImageDraw, ImageFont
    p = _tyre_profile()
    Ltot = float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
    im = np.ones((h, w, 3), np.float32) * np.array([46, 44, 50], np.float32) * (.84 + .30 * T.noise(h, 5, seed, 4, w=w))[..., None]
    row = lambda rad: int(round((1 - _tyre_v(rad)) * h))
    dust = T.noise(h, 8, seed + 1, 4, w=w)
    a, b = row(1.33), h // 2
    im[a:b] += (np.linspace(0, 1, b - a)[:, None] ** .7 * (8 + 16 * dust[a:b]))[..., None]           # dust towards the shoulder and on the running face
    im[:row(.87)] *= 1.16                                                                          # the bead, rubbed by the rim
    im = np.ascontiguousarray(im, np.float32)
    for rad, kind in ((.95, 0), (1.2125, 1), (1.33, 0)):
        y = row(rad)
        if kind:
            cv2.line(im, (0, y), (w, y), (82, 80, 88), 7)
            cv2.line(im, (0, y - 6), (w, y - 6), (20, 19, 23), 3)
            cv2.line(im, (0, y + 6), (w, y + 6), (20, 19, 23), 3)
        else:
            cv2.line(im, (0, y), (w, y), (20, 19, 23), 4)
            cv2.line(im, (0, y + 4), (w, y + 4), (78, 76, 84), 2)
    rm = 1.085
    ku, kv = w / (2 * math.pi * rm), h / Ltot
    for text, u0 in zip(words, (.25, .75, .0, .5)):
        if not text:
            continue
        fs = int(.105 * ku)
        f = ImageFont.truetype(T.FONT, fs)
        tw = int(f.getlength(text)) + 12
        st = Image.new("L", (tw, int(fs * 1.4)), 0)
        ImageDraw.Draw(st).text((6, int(fs * .12)), text, font=f, fill=255)
        q = cv2.resize(np.asarray(st, np.float32) / 255, (tw, max(6, int(st.size[1] * kv / ku))), interpolation=cv2.INTER_AREA)[::-1, ::-1]
        y0 = row(rm) - q.shape[0] // 2
        xs = (np.arange(tw) + int(u0 * w) - tw // 2) % w
        for dy, dx, col in ((3, 3, (16, 15, 19)), (0, 0, (96, 94, 104))):
            reg = im[y0 + dy:y0 + dy + q.shape[0]][:, (xs + dx) % w]
            im[y0 + dy:y0 + dy + q.shape[0], (xs + dx) % w] = reg * (1 - q[..., None]) + np.array(col, np.float32) * q[..., None]
    cv2.ellipse(im, (int(.06 * w), row(1.30)), (int(.05 * w / (2 * math.pi * 1.3)), int(.05 * kv)), 0, 0, 360, (226, 186, 44), -1, cv2.LINE_AA)
    x = int(.44 * w)                                               # a fitter's painted bar across the side wall
    cv2.line(im, (x, row(1.24)), (x, row(1.42)), (222, 216, 200), 34, cv2.LINE_AA)
    sc = np.zeros((h, w), np.float32)                              # a dusty scuff across side wall and shoulder
    cv2.ellipse(sc, (int(.63 * w), row(1.28)), (int(.055 * w), int(.34 * abs(b - row(1.0)))), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    sc = cv2.GaussianBlur(sc, (0, 0), 22) * (.35 + .9 * T.noise(h, 40, seed + 2, 3, w=w))
    im += (np.clip(sc, 0, 1) * 70)[..., None]
    im[h // 2:] = im[:h - h // 2][::-1]                            # the side that faces the hull
    return T.done(cv2.GaussianBlur(im, (0, 0), .8))


def tex_fabric(base="#e6dcc2", n=1024, seed=17, ribs=2):
    """doped fabric over wing ribs: the cloth sags a little between them, a wide tape lies over each; ribs run up the picture"""
    r = np.random.default_rng(seed)
    b = T.rgb(base)
    u = (np.arange(n) / n * ribs) % 1
    d = np.minimum(u, 1 - u)                                       # 0 on a rib, .5 between
    sh = 1.0 - .10 * np.sin(np.clip(d / .5, 0, 1) * np.pi / 2) ** 1.5 + .09 * np.exp(-(d / .045) ** 2)
    tape = (d < .085)
    im = np.ones((n, n, 3), np.float32) * b * (sh * np.where(tape, 1.035, 1.0))[None, :, None]
    im = np.ascontiguousarray(im * (.93 + .12 * T.noise(n, 5, seed, 4))[..., None], np.float32)
    for k in range(ribs):
        for o in (-.085, .085):
            x = int(((k + o) / ribs % 1) * n)
            cv2.line(im, (x, 0), (x, n), tuple(float(v) * .80 for v in b), 2, cv2.LINE_AA)
    for _ in range(14):
        c = tuple(int(q) for q in r.integers(0, n, 2))
        cv2.ellipse(im, c, (int(r.integers(8, 30)), int(r.integers(20, 90))), 0, 0, 360, tuple(float(v) * .90 for v in b), -1, cv2.LINE_AA)
    return T.done(cv2.GaussianBlur(im, (0, 0), 2.0))


def tex_grain(base="#b98c58", n=1024, seed=19):
    """sawn timber: long grain along the picture, a few knots and checks, grey weather in streaks"""
    r = np.random.default_rng(seed)
    b = T.rgb(base)
    a = cv2.resize(np.asarray(T.noise(n, 60, seed, 3), np.float32)[:, :max(8, n // 16)], (n, n), interpolation=cv2.INTER_CUBIC)
    c = cv2.resize(np.asarray(T.noise(n, 180, seed + 1, 2), np.float32)[:, :max(8, n // 40)], (n, n), interpolation=cv2.INTER_CUBIC)
    st = np.clip(a * .6 + c * .4, 0, 1)[..., None]
    im = b * .62 * (1 - st) + np.minimum(b * 1.28, 255) * st
    g = np.clip((T.noise(n, 4, seed + 2, 3) - .5) * 3, 0, 1)[..., None]
    im = np.ascontiguousarray(im * (1 - .35 * g) + np.array([150, 146, 140], np.float32) * .35 * g, np.float32)
    for _ in range(5):
        c = tuple(int(q) for q in r.integers(60, n - 60, 2))
        for q in range(4, 0, -1):
            cv2.ellipse(im, c, (q * 10, q * 4), 0, 0, 360, tuple(float(v) * (1.0 - q * .08) for v in b * .7), 2, cv2.LINE_AA)
    for _ in range(12):
        c = r.integers(0, n, 2)
        cv2.line(im, (int(c[0]), int(c[1])), (int(c[0] + r.integers(60, 260)), int(c[1] + r.integers(-4, 5))), (58, 38, 24), 2, cv2.LINE_AA)
    return T.done(im)


def tex_words(lines, w=1024, h=448, fg="#a3261a"):
    """letters painted on the band (one or two lines): colour on nothing"""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    hh = h / len(lines)
    for k, t in enumerate(lines):
        size = int(hh * .86)
        f = ImageFont.truetype(T.FONT, size)
        while f.getlength(t) > w * .96 and size > 10:
            size -= 3
            f = ImageFont.truetype(T.FONT, size)
        d.text((w / 2, hh * (k + .5)), t, font=f, fill=fg, anchor="mm")
    return np.asarray(im).copy()


def tex_dial(n=256):
    """an instrument face: white with a scale, a red zone and a needle"""
    im = np.ones((n, n, 3), np.float32) * np.array([238, 232, 214], np.float32)
    c = (n // 2, n // 2)
    cv2.ellipse(im, c, (int(n * .40), int(n * .40)), 0, 300, 350, (200, 44, 30), int(n * .08), cv2.LINE_AA)
    for k in range(11):
        a = math.radians(140 + k * 26)
        cv2.line(im, (int(c[0] + math.cos(a) * n * .32), int(c[1] + math.sin(a) * n * .32)), (int(c[0] + math.cos(a) * n * .44), int(c[1] + math.sin(a) * n * .44)), (30, 28, 30), max(2, n // 60), cv2.LINE_AA)
    cv2.line(im, c, (int(c[0] + n * .30), int(c[1] - n * .22)), (30, 28, 30), max(3, n // 40), cv2.LINE_AA)
    cv2.circle(im, c, n // 14, (30, 28, 30), -1, cv2.LINE_AA)
    return T.done(im)


# ---------------------------------------------------------------- materials
def mats(S):
    if "sc_hull" in S.mats:
        return
    g = lambda name, fn, *a, **k: T.get(S.texdir, f"sc_{name}_{TV}", fn, *a, **k)
    S.mat("sc_hull", "#ffffff", g("hull", tex_hull), 1.0, .30, metal=.05, bump=.8)
    S.mat("sc_band", "#ffffff", g("band", tex_band), 1.0, .32, metal=.55, bump=.7)
    S.mat("sc_redplate", "#ffffff", g("redplate", tex_plate, RED), 1.2, .30, metal=.05, bump=.8)
    S.mat("sc_creamplate", "#ffffff", g("creamplate", tex_plate, CREAM, 1024, 8, .35), 1.2, .5, bump=.7)
    S.mat("sc_red", RED, rough=.26, metal=.05)
    S.mat("sc_red_dk", "#9c2a17", rough=.45)
    S.mat("sc_roof", "#ffffff", g("roof", tex_roof), 2.4, .80, bump=.7)
    S.mat("sc_cream", CREAM, rough=.5)
    S.mat("sc_under", "#ffffff", g("under", tex_under), 2.4, .85, bump=.6)
    S.mat("sc_tyre", "#ffffff", g("tyre", tex_tyre), 1.0, .50, bump=.55)
    S.mat("sc_rubber", "#2a2830", rough=.6)
    S.mat("sc_steel", "#5c6370", rough=.34, metal=.6)
    S.mat("sc_bright", "#bcc4ce", rough=.2, metal=.8)
    S.mat("sc_iron", "#2f3038", rough=.5, metal=.4)
    S.mat("sc_brass", "#d9a640", rough=.28, metal=.6)
    S.mat("sc_soot", "#1d1b22", rough=.9)
    S.mat("sc_glass", "#cfe8f4", rough=.08, alpha=.09)
    S.mat("sc_glint", "#ffffff", rough=.4, emit=.25, alpha=.24)
    S.mat("sc_ceil", "#c79a62", rough=.8)
    S.mat("sc_rib", "#7a4a2a", rough=.6)
    S.mat("sc_flame", "#ffd070", rough=.4, emit=.9)
    S.mat("sc_glass_d", "#5f8fb4", rough=.06, metal=.3, emit=.10, alpha=.70)
    S.mat("sc_lens", "#fff1c4", rough=.1, emit=.55)
    S.mat("sc_lens_r", "#d8261c", rough=.15, emit=.35)
    S.mat("sc_inside", "#3a3f4a", rough=.9)
    S.mat("sc_in_warm", "#5a4636", rough=.9)
    S.mat("sc_in_wall", "#74857a", rough=.8)
    S.mat("sc_lino", "#4c3d36", rough=.7)
    S.mat("sc_seat", "#70421f", rough=.5)
    S.mat("sc_dash", "#2c3238", rough=.45)
    S.mat("sc_dial", "#ffffff", T.get(S.texdir, "sc_dial_" + TV, tex_dial), 1.0, .4, emit=.12)
    S.mat("sc_white", "#e6e2d6", rough=.7)
    S.mat("sc_plank", "#ffffff", g("plank", tex_grain, "#b98c58", 1024, 19), 1.3, .8, bump=.6)
    S.mat("sc_plank2", "#ffffff", g("plank2", tex_grain, "#9c7a52", 1024, 23), 1.1, .85, bump=.6)
    S.mat("sc_timber", "#a47c4e", rough=.85)
    S.mat("sc_canvas", "#b3a482", rough=.95)
    S.mat("sc_rope", "#c2a06a", rough=.9)
    S.mat("sc_snow", "#dfe3ea", rough=.72)
    S.mat("sc_drift", "#c8c9ce", rough=.75)
    S.mat("sc_frost", "#eef3fa", rough=.8, alpha=.62)
    S.mat("sc_ice", "#d8ecfb", rough=.12, emit=.2, alpha=.86)
    S.mat("sc_chain", "#787e88", rough=.36, metal=.7)
    S.mat("sc_riv_r", "#e8573a", rough=.3)                        # rivet heads catch the light: a shade lighter than the paint under them
    S.mat("sc_riv_b", "#f1ecde", rough=.3, metal=.3)
    S.mat("sc_fab", "#ffffff", g("fab", tex_fabric, "#e6dcc2"), .56, .5, bump=.5)
    S.mat("sc_fab_r", "#ffffff", g("fabr", tex_fabric, "#c9341f", 1024, 18), .56, .45, bump=.5)
    S.mat("sc_bcream", "#e8dec4", rough=.34)
    S.mat("sc_bred", "#c9341f", rough=.28)
    S.mat("sc_bglass", "#2a4a66", rough=.05, metal=.4, emit=.06)
    S.mat("sc_alu", "#cdd2d9", rough=.22, metal=.8)
    S.mat("sc_prop", "#5c3520", rough=.22)


def _tag(*a):
    return hashlib.md5(repr(a).encode()).hexdigest()[:6]


def _repaint(S, nodes, body=RED, band=BAND, roof=CREAM, tyre_text=None):
    """a car, wheel or tyre that is not in the standard paint: everything on these parts that has a standard material takes an own one in the wanted colour"""
    used = {k[1] for k in S.parts if k[0] in nodes}
    sw = {}
    g = lambda name, t, fn, *a, **k: T.get(S.texdir, f"sc_{name}_{t}_{TV}", fn, *a, **k)

    def new(old, t, color, tex=None, *a, **k):
        if old in used:
            sw[old] = S.mat(f"{old}_{t}", color, tex() if tex else None, *a, **k)
    if body != RED:
        t = _tag(body)
        new("sc_hull", t, "#ffffff", lambda: g("hull", t, tex_hull, 2048, 3, body), 1.0, .30, metal=.05, bump=.8)
        new("sc_redplate", t, "#ffffff", lambda: g("redplate", t, tex_plate, body), 1.2, .30, metal=.05, bump=.8)
        new("sc_red", t, body, rough=.26, metal=.05)
        new("sc_red_dk", t, _hex(_tone(body, T.rgb("#9c2a17"), RED)), rough=.45)
        new("sc_riv_r", t, _hex(_tone(body, T.rgb("#e8573a"), RED)), rough=.3)
    if band != BAND:
        t = _tag(band)
        new("sc_band", t, "#ffffff", lambda: g("band", t, tex_band, 2048, 512, 5, band), 1.0, .32, metal=.55, bump=.7)
        new("sc_riv_b", t, _hex(_tone(band, T.rgb("#f1ecde"), BAND)), rough=.3, metal=.3)
    if roof != CREAM:
        t = _tag(roof)
        new("sc_roof", t, "#ffffff", lambda: g("roof", t, tex_roof, 1024, 11, roof), 2.4, .80, bump=.7)
        new("sc_creamplate", t, "#ffffff", lambda: g("creamplate", t, tex_plate, roof, 1024, 8, .35), 1.2, .5, bump=.7)
        new("sc_cream", t, roof, rough=.5)
    if tyre_text is not None and tuple(tyre_text) != TYRE_WORDS:
        t = _tag(tuple(tyre_text))
        new("sc_tyre", t, "#ffffff", lambda: g("tyre", t, tex_tyre, 4096, 1024, 9, tuple(tyre_text)), 1.0, .50, bump=.55)
    for key in [k for k in S.parts if k[0] in nodes and k[1] in sw]:
        S.parts.setdefault((key[0], sw[key[1]], key[2]), []).extend(S.parts.pop(key))


def _sized(kp, size):
    """key points in the thing's own metres, as far from its zero as they are at this size"""
    return kp if size == 1 else {k: tuple(round(float(v) * size, 4) for v in p) for k, p in kp.items()}


# ---------------------------------------------------------------- hull
def _stations():
    """where the skin has a ring: (x, in a wheel arch); close together round the arches and at both tips"""
    tip = [6.8 - (6.8 - (XC + RW)) * (1 - u) ** 1.7 for u in np.linspace(0, 1, 16)]
    th = np.linspace(np.pi, 0, 25)
    st = [(-x, False) for x in tip[::-1]]
    st += [(-XC + RW * math.cos(t), True) for t in th]
    st += [(x, False) for x in (-(XC - RW), -.92, -.5, 0., .12, .52, .92, XC - RW)]
    st += [(XC + RW * math.cos(t), True) for t in th]
    st += [(x, False) for x in tip]
    return st


def _ring(x, lo):
    """the right half of one ring, from the lower edge over the shoulder to the middle of the roof: 15 points (z, y) and the height each has on the painted side"""
    w, t = float(hw(x)), float(top(x))
    rt, rb = (float(q) for q in _radii(x, lo))
    y2, y5 = lo + rb, t - rt
    P = [(w - rb, lo), (w - rb * .2929, lo + rb * .2929), (w, y2), (w, min(max(BAND0, y2), y5)), (w, min(max(BAND1, y2), y5))]
    yy = [max(lo, Y0 + .012), max(lo + rb * .3, Y0 + .012), max(y2, Y0 + .012), P[3][1], P[4][1]]
    for k in range(6):
        a = math.radians(18 * k)
        P.append((w - rt + rt * math.cos(a), y5 + rt * math.sin(a)))
        yy.append(y5 + rt * a)
    zf = w - rt
    for j in (1, 2, 3, 4):
        P.append((zf * (1 - j / 4), t))
        yy.append(t)
    return np.array(P), np.array(yy)


def _hull(S, name):
    A = lambda m, mat, **k: S.add(m, mat, node=name, **k) if m is not None else None
    st = _stations()
    V, UH, UB, UR = [], [], [], []
    for x, well in st:
        lo = float(arch(x)) if well else float(belly(x))
        P, yy = _ring(x, lo)
        z = np.r_[P[:, 0], -P[13::-1, 0]]
        y = np.r_[P[:, 1], P[13::-1, 1]]
        yt = np.r_[yy, yy[13::-1]]
        V.append(np.stack([np.full(29, x), y, z], 1))
        s = float(s_of(x))
        UH.append(np.stack([np.full(29, s / UT), (yt - Y0) / VH], 1))
        UB.append(np.stack([np.full(29, s / UT), (y - BAND0) / (BAND1 - BAND0)], 1))
        UR.append(np.stack([np.full(29, x), z], 1))
    V = np.array(V)
    m = _grid(V, (0, 2.3, 0))
    R = len(st)
    xs = np.array([q[0] for q in st])
    rj = np.minimum(np.arange(28), 27 - np.arange(28))             # which strip of the ring a square belongs to, the same on both sides
    kind = np.where(rj == 3, 1, np.where(rj >= 7, 2, 0))[None, :] * np.ones((R - 1, 1), int)
    indoor = ((xs[:-1] > .11) & (xs[1:] < .93))[:, None]
    kind[indoor & ((np.arange(28) == 2) | (np.arange(28) == 3))[None, :]] = -1                       # the doorway
    A(_sub(m, kind == 0, np.array(UH)), "sc_hull")
    A(_sub(m, kind == 1, np.array(UB)), "sc_band")
    A(_sub(m, kind == 2, np.array(UR)), "sc_roof")
    # belly: full width, but only between the wells where the wheels are
    B = []
    for x, well in st:
        lo = float(belly(x))
        _, rb = _radii(x, lo)
        bw = ZW if well else float(hw(x)) - float(rb)
        B.append([(x, lo, bw * q) for q in (1, .5, 0, -.5, -1)])
    A(_grid(B, (0, 2.3, 0)), "sc_under")
    for sx in (-1, 1):                                            # the four wells: ceiling, inner wall, end walls
        for sd in (-1, 1):
            c = (sx * XC, 1.5, sd * WZ)
            xa = sx * XC + RW * np.cos(np.linspace(np.pi, 0, 25))
            ya = arch(xa)
            wa = hw(xa) - .12
            A(_inward(sheet(np.stack([np.stack([xa, ya, sd * wa], 1), np.stack([xa, ya, np.full(25, sd * ZW)], 1)], 1)), c), "sc_under")
            A(_inward(sheet(np.stack([np.stack([xa, belly(xa), np.full(25, sd * ZW)], 1), np.stack([xa, ya, np.full(25, sd * ZW)], 1)], 1)), c), "sc_under")
            for xe in (sx * XC - RW, sx * XC + RW):
                by, we = float(belly(xe)), float(hw(xe)) - .12
                A(_inward(Mesh([[xe, by, sd * ZW], [xe, by, sd * we], [xe, 1.5, sd * we], [xe, 1.5, sd * ZW]], [[0, 1, 2], [0, 2, 3]]), c), "sc_under")
            ang = np.linspace(np.pi, 0, 33)                       # a rolled lip round the arch
            xt = sx * XC + RW * np.cos(ang)
            lip = np.stack([xt, arch(xt) + .10, sd * (hw(xt) + .004)], 1)
            lip = np.vstack([[lip[0, 0], float(belly(lip[0, 0])) + .1, lip[0, 2]], lip, [lip[-1, 0], float(belly(lip[-1, 0])) + .1, lip[-1, 2]]])
            A(tube(lip, .034, 6), "sc_red")
            A(Zx(cyl(.22, .30, seg=14)).move((sx * XC, 1.5, sd * ZW if sd > 0 else sd * ZW - .30)), "sc_iron")     # stub axle
    for col in (7, 21):                                           # a drip rail where the red meets the cream
        pts = V[:, col][np.abs(xs) < 6.3]
        keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-4]
        A(tube(pts[keep] + [0, .004, 0], .024, 5), "sc_cream")
    # a bright moulding along both edges of the band, broken by the arches
    xq = np.linspace(-6.25, 6.25, 501)
    lo = low(xq)
    rt, rb = _radii(xq, lo)
    for sd in (-1, 1):
        for y in (BAND0, BAND1):
            ok = (y > lo + rb + .015) & (y < top(xq) - rt + .001)
            if sd > 0 and y == BAND0:
                ok &= ~((xq > .10) & (xq < .94))
            run = []
            for k in range(len(xq) + 1):
                if k < len(xq) and ok[k]:
                    run.append(xq[k])
                else:
                    if len(run) > 2:
                        A(tube(side(np.array(run), y, sd, .004)[0], .017, 5), "sc_bright")
                    run = []
    # bright strip down the middle of the nose, over the tip and back under the chin
    xa = np.r_[np.linspace(5.3, 6.6, 12), 6.8 - .2 * (1 - np.linspace(0, 1, 6)[1:]) ** 2]
    xb = xa[::-1][1:10]
    A(tube(np.vstack([np.stack([xa, top(xa) + .004, xa * 0], 1), np.stack([xb, belly(xb) - .004, xb * 0], 1)]), .022, 6), "sc_bright")
    return V, xs


def _rivets(S, name, wins):
    """rows of real rivet heads that sit on the painted joints: along the band, the sheet joints, the sill"""
    R_, B_ = [], []
    for sd in (-1, 1):
        rows = [(x_of(np.arange(-52, 53) * RIV_STEP + .075), np.full(105, y), bd) for y, bd in RIV_Y]
        for k in range(-6, 7):
            for o in (-.05, .05):
                yv = np.arange(1.2, 3.06, RIV_STEP)
                rows.append((np.full(len(yv), float(x_of(k * 1.2 + o))), yv, None))
        for x, y, bd in rows:
            lo = low(x)
            rt, rb = _radii(x, lo)
            ok = (np.abs(x) < 6.4) & (y > lo + rb + .045) & (y < top(x) - rt - .012)
            if sd > 0:
                ok &= ~((x > .05) & (x < .99) & (y < 3.0) & (y > 1.1))
                ok &= ~((x > -1.0) & (x < -.43) & (y > 1.25))      # the ladder
            for wx, wy, ws, ww, wh_ in wins:
                if ws == sd:
                    ok &= ~((np.abs(x - wx) < ww / 2 + .10) & (np.abs(y - wy) < wh_ / 2 + .10))
            if not ok.any():
                continue
            p, n = side(x[ok], y[ok], sd, -.002)
            onb = (y[ok] > BAND0) & (y[ok] < BAND1) if bd is None else np.full(int(ok.sum()), bool(bd))
            for sel, out in ((onb, B_), (~onb, R_)):
                if sel.any():
                    out.append(_inst(RIV, p[sel], n[sel], .021))
    S.add(_join(R_), "sc_riv_r", node=name, shadow=False)
    S.add(_join(B_), "sc_riv_b", node=name, shadow=False)


# ---------------------------------------------------------------- wheels
def _tyre_mesh(seg=48):
    p = _tyre_profile()
    m = lathe(p, seg)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    m.uv = np.stack([m.uv[:, 0] / (p[:, 0].max() * 2 * np.pi), m.uv[:, 1] / L[-1]], 1)
    return Zx(m)


def _wheel_parts(both=False):
    """one wheel in its own space: the axle is z, +z is the outer face. List of (mesh, material).
    both = the disc, hub and nuts on both faces (a loose wheel that is seen from both sides)"""
    if both:
        face = _wheel_parts()[1:]
        back = [(m.move(rot=(0, 180, 0)), mat) for m, mat in face if mat != "sc_iron" or len(m.v) < 40]
        return [(_tyre_mesh(), "sc_tyre")] + [q for q in face if q[1] != "sc_iron" or len(q[0].v) < 40] + back
    out = [(_tyre_mesh(), "sc_tyre")]
    disc = [(.835, .33), (.80, .375), (.765, .365), (.74, .31), (.70, .285), (.62, .285), (.58, .30), (.44, .30), (.40, .33), (.33, .37), (.27, .39), (.25, .39)]
    out.append((Zx(lathe(disc, 40)), "sc_red"))
    out.append((Zx(lathe([(.25, .39), (.245, .43), (.22, .48), (.16, .52), (.08, .54), (.001, .545)], 24)), "sc_bright"))
    out.append((Zx(lathe([(.001, -.30), (.835, -.30)], 24)), "sc_iron"))           # the plain back plate, towards the hull
    out.append((sphere(.05, 10, 6).move((0, 0, .545)), "sc_red"))
    a = np.radians(np.arange(10) * 36 + 18)
    out.append((_inst(NUT, np.stack([.51 * np.cos(a), .51 * np.sin(a), np.full(10, .30)], 1), (0, 0, 1)), "sc_bright"))
    a = np.radians(np.arange(24) * 15)
    out.append((_inst(NUT, np.stack([.66 * np.cos(a), .66 * np.sin(a), np.full(24, .285)], 1), (0, 0, 1), .55), "sc_riv_r"))
    a = np.radians(np.arange(5) * 72 + 54)                        # five shallow hand holes
    out.append((_inst(lathe([(.055, 0), (.045, .004), (.001, .005)], 12), np.stack([.335 * np.cos(a), .335 * np.sin(a), np.full(5, .366)], 1), (0, .16, 1)), "sc_soot"))
    out.append((box(.20, .05, .012, .003, base=False).move((.63, 0, .297)).move(rot=(0, 0, 55)), "sc_white"))            # a painted mark
    v = math.radians(205)
    out.append((Zx(cyl(.015, .085, seg=6)).move((.775 * math.cos(v), .775 * math.sin(v), .35)), "sc_brass"))             # the valve
    out.append((Zx(cyl(.021, .02, seg=6)).move((.775 * math.cos(v), .775 * math.sin(v), .435)), "sc_iron"))
    return out


def _spare_parts():
    """a second wheel bolted on outside the first, on a drum with long studs"""
    out = [(m.move((0, 0, 1.03)), mat) for m, mat in _wheel_parts()]
    out.append((Zx(cyl(.31, .37, seg=20)).move((0, 0, .37)), "sc_red_dk"))
    a = np.radians(np.arange(8) * 45)
    out.append((_inst(cyl(.02, .40, seg=6), np.stack([.37 * np.cos(a), .37 * np.sin(a), np.full(8, .36)], 1), (0, 0, 1)), "sc_bright"))
    return out


def _link(L=.118, w=.060, t=.0115):
    """one chain link lying in the x (long) and z (wide) plane"""
    p = [(L / 2, 0, 0), (L / 4, 0, w / 2), (-L / 4, 0, w / 2), (-L / 2, 0, 0), (-L / 4, 0, -w / 2), (L / 4, 0, -w / 2), (L / 2, 0, 0)]
    return tube(p, t, 3, caps=False)


def _chain(path, nrm, step=.092):
    """links along a bent line, every second one turned on edge; nrm = the way the surface under the chain faces"""
    path, nrm = np.asarray(path, float), np.asarray(nrm, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    n = max(2, int(round(L[-1] / step)))
    q = np.linspace(0, L[-1], n)
    P = np.stack([np.interp(q, L, path[:, k]) for k in range(3)], 1)
    N = np.stack([np.interp(q, L, nrm[:, k]) for k in range(3)], 1)
    tg = np.gradient(P, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-12
    N = N - tg * np.sum(N * tg, axis=1, keepdims=True)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    W = np.cross(tg, N)
    odd = (np.arange(n) % 2 == 1)[:, None]
    Y, Z = np.where(odd, W, N), np.where(odd, -N, W)
    return _place(_link(), P + N * .012, np.stack([tg, Y, Z], 2))


def _chain_parts():
    """snow chains round a tyre: two rings on the side walls and cross chains over the smooth running face"""
    p = _tyre_profile()
    k = [i for i in range(len(p)) if p[i, 0] >= 1.155]
    q = p[k]
    d = np.gradient(q, axis=0)
    nn = np.stack([d[:, 1], -d[:, 0]], 1)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    q = q + nn * .014
    out = []
    for a in np.radians(np.arange(16) * 22.5 + 7):
        c, s = math.cos(a), math.sin(a)
        out.append(_chain(np.stack([q[:, 0] * c, q[:, 0] * s, q[:, 1]], 1), np.stack([nn[:, 0] * c, nn[:, 0] * s, nn[:, 1]], 1)))
    a = np.linspace(0, 2 * np.pi, 97)
    for sd in (-1, 1):
        out.append(_chain(np.stack([1.165 * np.cos(a), 1.165 * np.sin(a), np.full(97, sd * .515)], 1), np.tile([[0, 0, float(sd)]], (97, 1))))
    return [(_join(out), "sc_chain")]


def _wheels(S, name):
    wp, sp, cp = _wheel_parts(), _spare_parts(), _chain_parts()
    for key, sx, sd in (("FR", 1, 1), ("FL", 1, -1), ("RR", -1, 1), ("RL", -1, -1)):
        w = f"{name}_w{key}"
        S.node(w, (sx * XC, 1.5, sd * WZ), (0, 0, 0), parent=name)
        turn = (lambda m: m) if sd > 0 else (lambda m: m.move(rot=(0, 180, 0)))
        for m, mat in wp:
            S.add(turn(m), mat, node=w)
        if sx > 0:
            S.node(f"{name}_sp{key}", (0, -80, 0), (0, 0, 0), parent=w)
            for m, mat in sp:
                S.add(turn(m), mat, node=f"{name}_sp{key}")
        else:
            S.node(f"{name}_ch{key}", (0, -80, 0), (0, 0, 0), parent=w)
            for m, mat in cp:
                S.add(turn(m), mat, node=f"{name}_ch{key}", shadow=False)


# ---------------------------------------------------------------- side fittings
WINS = [(-.55, 2.63, -1, .52, .40), (.55, 2.63, -1, .52, .40), (-4.98, 2.63, 1, .50, .40), (-5.64, 2.63, 1, .46, .40), (-4.98, 2.63, -1, .50, .40), (-5.64, 2.63, -1, .46, .40)]


def _window(A, x, y, sd, w, h, rivB, lit=False):
    """a small window standing proud of the skin: red frame, drip sill, glass over a dark inside with a curtain"""
    p, n = side(x, y, sd)
    p, n = p[0], n[0]
    yw = _yaw(n)
    t = np.cross([0, 1, 0], n)
    up = np.array([0, 1., 0])
    A(box(w + .02, h + .02, .012, .003, base=False), "sc_in_warm" if lit else "sc_inside", tuple(p + n * .005), (0, yw, 0))
    A(box(.15, h - .03, .008, .002, base=False), "sc_white", tuple(p + n * .014 - t * (w / 2 - .09)), (0, yw, 0))
    if lit:
        A(sphere(.035, 8, 5), "sc_lens", tuple(p + n * .02 + t * .08 + up * .06))
    A(box(w - .02, h - .02, .010, .002, base=False), "sc_glass_d", tuple(p + n * .036), (0, yw, 0), shadow=False)
    for q in (-1, 1):
        A(box(w + .13, .065, .075, .014, base=False), "sc_red", tuple(p + n * .03 + up * q * (h / 2 + .012)), (0, yw, 0))
        A(box(.065, h + .02, .075, .014, base=False), "sc_red", tuple(p + n * .03 + t * q * (w / 2 + .012)), (0, yw, 0))
    A(box(w + .18, .022, .11, .006, base=False), "sc_bright", tuple(p + n * .05 - up * (h / 2 + .055)), (0, yw, 0))
    for a, b in ((-1, -1), (0, -1), (1, -1), (-1, 1), (0, 1), (1, 1), (-1, 0), (1, 0)):
        rivB.append((p + n * .066 + t * a * (w / 2 + .012) + up * b * (h / 2 + .012), n))


def _fittings(S, name, kp, words=None):
    """words = the material with the lettering for the band, or None for a plain band"""
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m, mat, p, r, node=name, **k)
    rivB = []
    for k, (x, y, sd, w, h) in enumerate(WINS):
        _window(A, x, y, sd, w, h, rivB, lit=k in (1, 2))
    for sd in (-1, 1):
        # louvres of the engine room, low on the rear overhang
        p, n = side(-4.95, 2.02, sd)
        p, n = p[0], n[0]
        yw, t = _yaw(n), np.cross([0, 1, 0], n)
        A(box(.62, .40, .02, .004, base=False), "sc_soot", tuple(p + n * .006), (0, yw, 0))
        for q in np.linspace(-.15, .15, 5):
            A(box(.58, .012, .075, .003, base=False), "sc_red", tuple(p + n * .035 + [0, q, 0]), (38, yw, 0))
        for q in (-1, 1):
            A(box(.70, .045, .06, .01, base=False), "sc_red", tuple(p + n * .028 + [0, q * .215, 0]), (0, yw, 0))
            A(box(.045, .43, .06, .01, base=False), "sc_red", tuple(p + n * .028 + t * q * .33), (0, yw, 0))
        # lettering on the band, on the front overhang
        s0 = float(s_of(4.60))
        ss = np.linspace(s0, s0 + 1.34, 13)
        P0, _ = side(x_of(ss), 2.37, sd, .013)
        P1, _ = side(x_of(ss), 2.89, sd, .013)
        m = sheet(np.stack([P0, P1], 0))
        u = (ss - s0) / 1.34
        m.uv = np.vstack([np.stack([u if sd > 0 else 1 - u, np.zeros(13)], 1), np.stack([u if sd > 0 else 1 - u, np.ones(13)], 1)])   # reads left to right from outside on both sides
        if words:
            A(m.outward((0, 2.6, 0)), words, shadow=False)
        # headlight: a bucket let into the nose, bright rim, glass
        z = sd * 1.02
        A(Xx(lathe([(.16, 0), (.205, .05), (.215, .34), (.20, .37)], 18)), "sc_red", (6.33, 2.86, z))
        A(Xx(lathe([(.20, 0), (.228, .012), (.228, .04), (.19, .052)], 18)), "sc_bright", (6.69, 2.86, z))
        A(Xx(lathe([(.19, 0), (.15, .03), (.08, .047), (.001, .052)], 16)), "sc_lens", (6.725, 2.86, z))
        kp["lampR" if sd > 0 else "lampL"] = (6.78, 2.86, z)
        # tail lamp and a side marker lamp
        xr = np.linspace(-6.8, -5.0, 200)
        xt = float(np.interp(.95, hw(xr), xr))
        p, n = side(xt, 3.02, sd, .0)
        S.add(_inst(lathe([(.085, 0), (.085, .03), (.068, .035)], 12), p, n), "sc_bright", node=name)
        S.add(_inst(lathe([(.068, .03), (.05, .07), (.001, .085)], 10), p, n), "sc_lens_r", node=name)
        p, n = side(4.75, 3.03, sd, 0)
        S.add(_inst(lathe([(.05, 0), (.05, .02), (.035, .05), (.001, .06)], 10), p, n), "sc_brass", node=name)
        # filler cap on the front overhang, low
        p, n = side(4.86, 2.02, sd, 0)
        S.add(_inst(lathe([(.09, 0), (.09, .025), (.07, .04), (.03, .045), (.03, .07), (.001, .075)], 12), p, n), "sc_bright", node=name)
    # tow rings at nose and tail
    for x, y, key in ((6.83, 2.70, "tow_front"), (-6.83, 2.84, "tow_rear")):
        sg = 1 if x > 0 else -1
        A(box(.16, .12, .14, .02, base=False), "sc_steel", (x - sg * .06, y, 0))
        A(tube(_loop((x + sg * .07, y - .02, 0), .085, 14, "y"), .022, 6), "sc_steel")
        kp[key] = (x + sg * .15, y - .02, 0.)
    # ladder rungs up the right side, and two hoops to hold on to at the roof edge
    xa, xb = -.93, -.50
    for y in np.arange(1.35, 3.0, .30):
        A(tube([(xa, y, WH - .01), (xa, y, WH + .11), (xb, y, WH + .11), (xb, y, WH - .01)], .017, 6), "sc_bright")
    for a in (14, 46):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        z0, y0 = WH - .5 + .5 * c, 3.1 + .5 * s
        A(tube([(xa, y0 - s * .01, z0 - c * .01), (xa, y0 + s * .11, z0 + c * .11), (xb, y0 + s * .11, z0 + c * .11), (xb, y0 - s * .01, z0 - c * .01)], .017, 6), "sc_bright")
    for x in (xa - .04, xb + .04):
        A(tube([(x, DECK - .02, 1.86), (x, DECK + .42, 1.84), (x, DECK + .50, 1.70), (x, DECK + .50, 1.36), (x, DECK - .01, 1.30)], .02, 6), "sc_bright")
    # grab rail beside the door
    A(tube([(.04, 1.72, WH - .01), (.04, 1.72, WH + .075), (.04, 2.22, WH + .075), (.04, 2.22, WH - .01)], .016, 6), "sc_bright")
    S.node(name + "_steps", (0, 0, 0), (0, 0, 0), parent=name)     # hidden at [0, -80, 0] while the car drives
    AS = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m, mat, p, r, node=name + "_steps", **k)
    # steps under the door: two stringers, four treads, hand rails
    zt, zf = WH + .05, WH + .80
    for x in (.18, .86):
        AS(_bar((x, .03, zf), (x, 1.10, zt), .03, .11, .008), "sc_steel")
        AS(tube([(x, 1.98, WH - .01), (x, 2.0, WH + .09), (x, 1.90, WH + .22), (x, .96, zf + .06), (x, .04, zf + .06)], .017, 6), "sc_bright")
    treads = []
    for u in (.14, .38, .62, .86):
        y, z = 1.10 - (1.10 - .03) * u, zt + (zf - zt) * u
        AS(box(.66, .03, .24, .006), "sc_steel", (.52, y, z))
        AS(box(.66, .012, .03, .003), "sc_bright", (.52, y + .03, z + .10))
        treads.append((.52, y + .03, z))
    kp["step"] = tuple(round(float(q), 3) for q in treads[2])
    for k, t in enumerate(treads):                                 # every key point is one (x, y, z)
        kp[f"step{k}"] = tuple(round(float(q), 3) for q in t)
    # the doorway: a dark lobby behind the door, a lamp, a hand rail, a steel sill
    A(_flip(box(.80, 1.84, .66, 0)), "sc_in_warm", (.52, 1.12, WH - .33))
    A(box(.80, .025, .62, .005), "sc_steel", (.52, 1.12, WH - .33))
    A(box(.56, 1.0, .02, .004), "sc_in_wall", (.52, 1.5, WH - .645))
    A(tube([(.24, 1.3, WH - .62), (.24, 2.6, WH - .62)], .016, 6), "sc_brass")
    A(sphere(.06, 10, 6), "sc_lens", (.52, 2.78, WH - .50))
    A(box(.86, .03, .07, .008), "sc_bright", (.52, 2.975, WH + .02))                                    # rain gutter over the door
    S.add(_inst(RIV, [p for p, _ in rivB], [n for _, n in rivB], .017), "sc_riv_r", node=name, shadow=False)
    kp["door"] = (.52, 0., 3.75)
    kp["sill"] = (.52, 1.06, 2.05)                                 # feet of a person standing in the open door (the opening is 1.84 m high: the soles are hidden behind the sill)
    kp["ladder"] = (-.715, 0., WH + .48)
    kp["roof_edge"] = (-.715, DECK, 1.62)


def _door(S, name):
    """the side door as its own part: its zero is the lower end of the hinge line on its front edge"""
    d = name + "_door"
    hx_, hy = .92, 1.12
    S.node(d, (hx_, hy, WH), (0, 0, 0), parent=name)
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m, mat, p, r, node=d, **k)
    xs, ys = np.array([.126, .52, .914]), np.array([1.126, BAND0, 2.954])
    X, Y = np.meshgrid(xs, ys)
    V = np.stack([X - hx_, Y - hy, np.zeros_like(X)], 2)
    m = _grid(V, (-.4, .9, -5))
    A(_sub(m, [[1, 1], [0, 0]], np.stack([s_of(X) / UT, (Y - Y0) / VH], 2)), "sc_hull")
    A(_sub(m, [[0, 0], [1, 1]], np.stack([s_of(X) / UT, (Y - BAND0) / (BAND1 - BAND0)], 2)), "sc_band")
    A(box(.788, 1.828, .05, .008), "sc_cream", (-.4, .006, -.028))
    A(tube([(-.794, BAND0 - hy, .004), (-.006, BAND0 - hy, .004)], .017, 5), "sc_bright")
    # little window in the band part
    A(box(.34, .30, .012, .003, base=False), "sc_inside", (-.4, 1.52, .005))
    A(box(.30, .26, .010, .002, base=False), "sc_glass_d", (-.4, 1.52, .034), shadow=False)
    for q in (-1, 1):
        A(box(.44, .055, .07, .012, base=False), "sc_red", (-.4, 1.52 + q * .165, .03))
        A(box(.055, .30, .07, .012, base=False), "sc_red", (-.4 + q * .185, 1.52, .03))
    # handle, lock plate, hinges, kick plate
    A(box(.11, .20, .014, .004, base=False), "sc_bright", (-.70, .98, .008))
    A(Zx(cyl(.022, .06, seg=8)), "sc_bright", (-.70, 1.0, 0))
    A(box(.17, .034, .03, .008, base=False), "sc_bright", (-.64, 1.0, .07))
    for y in (.30, 1.46):
        A(cyl(.024, .16, seg=8), "sc_bright", (-.004, y, .014))
        A(box(.16, .07, .012, .003, base=False), "sc_bright", (-.09, y + .08, .007))
    A(box(.62, .30, .008, .003, base=False), "sc_bright", (-.4, .19, .005))
    pts = [(x, y) for x in np.linspace(-.74, -.06, 6) for y in (.06, 1.80)] + [(x, y) for y in np.linspace(.36, 1.6, 6) for x in (-.745, -.045)]
    red = [(x, y, .0) for x, y in pts if y + hy < BAND0 and not (.02 < y < .36)]
    bnd = [(x, y, .0) for x, y in pts if y + hy > BAND0]
    S.add(_inst(RIV, red, (0, 0, 1), .019), "sc_riv_r", node=d, shadow=False)
    S.add(_inst(RIV, bnd, (0, 0, 1), .019), "sc_riv_b", node=d, shadow=False)


# ---------------------------------------------------------------- cabin
CAB = dict(base=(3.56, 1.80, 1.70, CABX), sill=(3.70, 1.78, 1.68, CABX), head=(4.50, 1.56, 1.46, 3.70), fas=(4.58, 1.58, 1.48, 3.70))


def _cring(lv, n=64, k=1.0, a=None, dy=0.0):
    """the cabin's outline at one level: (height, half length, half width, middle x); angle 0 is straight ahead, 90 the right side"""
    y, ax, az, cx = CAB[lv] if isinstance(lv, str) else lv
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) if a is None else np.asarray(a, float)
    g = lambda q: np.sign(q) * np.abs(q) ** (2 / 2.8)
    return np.stack([cx + ax * k * g(np.cos(a)), np.full(a.shape, y + dy), az * k * g(np.sin(a))], 1)


def _cabin(S, name, kp):
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m, mat, p, r, node=name, **k)
    c = (CABX, 4.1, 0)
    A(loft([_cring("base"), _cring("sill")]).outward(c), "sc_redplate")
    A(_inward(loft([_cring("base", k=.985), _cring("sill", k=.985)]), c), "sc_in_wall")
    A(loft([_cring("head"), _cring("fas")]).outward(c), "sc_cream")
    A(_inward(loft([_cring("head", k=.985), _cring("fas", k=.985)]), c), "sc_in_wall")
    A(loft([_cring("fas", k=1.025), _cring((4.645, 1.44, 1.34, 3.70)), _cring((4.688, 1.05, .95, 3.70)), _cring((4.70, .5, .45, 3.70)), _cring((4.70, .02, .02, 3.70))]).outward(c), "sc_creamplate")
    top = (4.66, .01, .01, 3.70)
    A(loft([_cring("head", k=.99), _cring((4.60, .80, .74, 3.70)), _cring(top)]).outward((CABX, 9, 0)), "sc_ceil")           # ceiling: bent wood
    for q in np.radians(np.arange(0, 360, 22.5) + 11.25):
        A(tube([_cring("head", a=[q], k=.985)[0], _cring((4.585, .80, .74, 3.70), a=[q])[0], _cring((4.64, .16, .16, 3.70), a=[q])[0]], .022, 6), "sc_rib")
    A(tube(np.vstack([_cring((4.578, .80, .74, 3.70), 40), _cring((4.578, .80, .74, 3.70), 40)[:1]]), .016, 6, caps=False), "sc_rib")
    A(lathe([(.17, 0), (.17, -.03), (.13, -.05)], 18).move((3.70, 4.645, 0)), "sc_brass")
    A(sphere(.12, 16, 8, .55).move((3.70, 4.595, 0)), "sc_lens")
    rail = _cring((4.395, 1.34, 1.24, 3.70), a=np.radians(np.linspace(196, 344, 26)))                               # a brass rail along the far windows, and what hangs on it
    A(tube(rail, .014, 6), "sc_brass")
    for q in rail[[1, 9, 17, 24]]:
        A(tube([q, q + [0, .10, -.05]], .008, 5), "sc_brass")
    p = rail[8]
    A(tube([p, p - [0, .07, 0]], .006, 4), "sc_iron")                                                             # a storm lamp
    A(lathe([(.0, 0), (.055, 0), (.055, .02), (.035, .035), (.035, .12), (.05, .13), (.03, .16), (.0, .17)], 12).move(p - [0, .24, 0]), "sc_iron")
    A(cyl(.042, .085, seg=12).move(p - [0, .205, 0]), "sc_flame", shadow=False)
    p = rail[15]
    A(tube([p + [-.05, 0, 0], p + [-.03, -.14, .01], p + [.03, -.14, .01], p + [.05, 0, 0]], .010, 5), "sc_seat")       # field glasses on a strap
    A(_join([Zx(cyl(.030, .09, seg=10)).move(p + [q, -.17, -.02]) for q in (-.036, .036)]), "sc_iron")
    p = rail[20]
    A(tube([p + [.03 * math.cos(q), -.10 + .09 * math.sin(q), 0] for q in np.linspace(0, 14, 40)], .011, 5), "sc_rope")  # a coil of cord
    A(loft([_cring((3.615, 1.76, 1.66, CABX)), _cring((3.615, .01, .01, CABX))]).outward((CABX, 0, 0)), "sc_lino")   # floor
    closed = lambda r: np.vstack([r, r[:1]])
    A(tube(closed(_cring("sill", 72)), .034, 6, caps=False), "sc_red")
    A(tube(closed(_cring("head", 72)), .030, 6, caps=False), "sc_red")
    A(tube(closed(_cring("fas", 72, k=1.03)), .028, 6, caps=False), "sc_cream")
    A(tube(closed(_cring("base", 72, k=1.004, dy=.05)), .024, 6, caps=False), "sc_bright")
    post = np.radians(11.25 + 22.5 * np.arange(17))
    for k in range(16):                                           # sixteen panes of slanted glass between posts
        A(tube([_cring("sill", a=[post[k]])[0], _cring("head", a=[post[k]])[0]], .034, 6), "sc_red")
        a = np.linspace(post[k], post[k + 1], 6)
        V = np.stack([_cring("sill", a=a, k=.992), _cring("head", a=a, k=.990)], 0)
        if k == 7:                                                # the pane at the back is a steel hatch with a round window
            A(_both(sheet(V).outward(c)), "sc_redplate")
            pm = V.mean((0, 1))
            A(Xx(lathe([(.17, 0), (.20, .012), (.20, .04), (.15, .05)], 16)).move(rot=(0, 180, 0)), "sc_bright", tuple(pm + [-.01, 0, 0]))
            A(Xx(cyl(.15, .012, seg=16)).move(rot=(0, 180, 0)), "sc_glass_d", tuple(pm + [-.045, 0, 0]))
        else:
            A(sheet(V).outward(c), "sc_glass", shadow=False)
            if k % 2 == 0 or k in (1, 11):                       # drawn glints: two slanted bars
                for u0, wd in ((.16 + .05 * (k % 3), .16), (.40 + .05 * (k % 3), .05)):
                    pt = lambda u, h: (lambda A0, B0: A0 + (B0 - A0) * h)(_cring("sill", a=[post[k] + (post[k + 1] - post[k]) * u], k=1.004)[0], _cring("head", a=[post[k] + (post[k + 1] - post[k]) * u], k=1.004)[0])
                    A(sheet(np.array([[pt(u0, .06), pt(u0 + wd, .06)], [pt(u0 + .15, .5), pt(u0 + wd + .15, .5)], [pt(u0 + .30, .94), pt(u0 + wd + .30, .94)]])).outward(c), "sc_glint", shadow=False)
    for a0, sg in ((math.radians(22.5), 1), (math.radians(-22.5), -1)):                                 # wipers on the two panes beside the middle one
        p0, p1 = _cring("head", a=[a0 - .05 * sg], k=1.004, dy=-.03)[0], _cring("sill", a=[a0 + .14 * sg], k=1.008, dy=.16)[0]
        A(tube([p0, p1], .009, 4), "sc_iron")
        A(sphere(.022, 6, 4), "sc_bright", tuple(p0))
    rr = _cring((3.63, 1.79, 1.69, CABX), 78)
    S.add(_inst(RIV, rr, (rr - [CABX, 3.63, 0]) * [1, 0, 1], .019), "sc_riv_r", node=name, shadow=False)
    rr = _cring((4.54, 1.572, 1.472, 3.70), 64)
    S.add(_inst(RIV, rr, (rr - [3.70, 4.54, 0]) * [1, 0, 1], .017), "sc_riv_b", node=name, shadow=False)
    # inside: seat backs, dashboard with dials, levers, a chart table and the radio
    A(box(.10, .44, .52, .035), "sc_seat", (3.88, DECK, 0), (0, 0, 6))
    A(box(.10, .38, .46, .035), "sc_seat", (3.02, DECK, -.72), (0, 0, 5))
    for bx, bz, bh, bw, ba in ((3.88, 0, .44, .52, 6), (3.02, -.72, .38, .46, 5)):                                    # steel frame, cushion rolls, buttons
        e = lambda x, y, z: (bx + x - (y - 0) * math.sin(math.radians(ba)), DECK + y, bz + z)
        A(tube([e(-.03, 0, -bw / 2 - .012), e(-.03, bh - .08, -bw / 2 - .012), e(-.03, bh + .015, -bw / 2 + .07), e(-.03, bh + .015, bw / 2 - .07), e(-.03, bh - .08, bw / 2 + .012), e(-.03, 0, bw / 2 + .012)], .016, 6), "sc_bright")
        for q in (.30, .52, .74, .93):
            A(tube([e(.052, bh * q, -bw / 2 + .03), e(.062, bh * q, 0), e(.052, bh * q, bw / 2 - .03)], .028, 6), "sc_seat")
    A(extrude([(4.92, 3.6), (5.30, 3.6), (5.30, 3.86), (5.12, 3.96), (4.92, 3.84)], 1.5), "sc_dash")
    dn = np.array([-.515, .857, 0])
    gp = np.array([(5.02, 3.902, z) for z in (-.56, -.33, .33, .56)])
    S.add(_inst(lathe([(.066, 0), (.070, .014), (.058, .022)], 14), gp, dn), "sc_brass", node=name)
    d = cyl(.057, .016, seg=14)
    d.uv = np.stack([d.v[:, 0] / .114 + .5, d.v[:, 2] / .114 + .5], 1)
    S.add(_inst(d, gp, dn), "sc_dial", node=name)
    S.add(_inst(sphere(.016, 6, 4), [(5.06, 3.926, z) for z in np.linspace(-.18, .18, 5) if abs(z) > .05] + [(4.97, 3.872, z) for z in (-.18, -.09, .09, .18)], dn), "sc_brass", node=name)
    for z, lean in ((-.40, 10), (-.52, -8)):
        A(tube([(4.50, DECK, z), (4.50 + lean * .012, 4.02, z)], .014, 5), "sc_bright")
        A(sphere(.035, 8, 5), "sc_iron" if lean > 0 else "sc_red", (4.50 + lean * .012, 4.04, z))
    # a padded side panel between the men and the near windows: wood rail, steel front, dials, a map pocket
    x0, x1, zp = 2.62, 4.86, .74
    A(box(x1 - x0, .235, .05, .012), "sc_in_wall", ((x0 + x1) / 2, DECK, zp))
    A(box(x1 - x0 + .05, .035, .12, .014), "sc_rib", ((x0 + x1) / 2, DECK + .235, zp))
    A(tube([(x0 + .05, DECK + .275, zp), (x1 - .05, DECK + .275, zp)], .022, 8), "sc_seat")
    xs = np.arange(x0 + .08, x1, .16)
    S.add(_inst(RIV, np.stack([xs, np.full(xs.shape, DECK + .20), np.full(xs.shape, zp + .025)], 1), (0, 0, 1), .013), "sc_brass", node=name, shadow=False)
    A(box(.30, .50, .52, .02), "sc_dash", (2.50, DECK, -.98), (0, 22, 0))
    rp = [(2.66, 3.95 + q, -.86 - k * .13) for q in (0, .12) for k in range(3)]
    S.add(_inst(lathe([(.045, 0), (.045, .012), (.03, .02)], 10), rp, (.93, 0, .37)), "sc_brass", node=name)
    # the steering wheel: its own part on a fixed column
    st = (4.80, 3.93, 0.)
    tl = math.radians(38)
    S.node(name + "_steer", st, (-38, -90, 0), parent=name)
    A(tube([st, (st[0] + .52 * math.cos(tl), st[1] - .52 * math.sin(tl), 0)], .022, 6), "sc_iron")
    w = name + "_steer"
    S.add(tube(_loop((0, 0, 0), .23, 22, "z"), .017, 6, caps=False), "sc_iron", node=w)
    for a in (90, 210, 330):
        S.add(tube([(0, 0, -.03), (.225 * math.cos(math.radians(a)), .225 * math.sin(math.radians(a)), 0)], .011, 4), "sc_bright", node=w)
    S.add(Zx(cyl(.04, .05, seg=10)).move((0, 0, -.04)), "sc_brass", node=w)
    # on the cabin roof: a searchlight on a yoke, a horn
    A(tube([(4.98, 4.69, -.17), (4.98, 4.86, -.17)], .014, 5), "sc_bright")
    A(tube([(4.98, 4.69, .17), (4.98, 4.86, .17)], .014, 5), "sc_bright")
    A(Xx(lathe([(.09, 0), (.14, .05), (.155, .22), (.14, .25)], 14)), "sc_red", (4.86, 4.86, 0))
    A(Xx(lathe([(.14, 0), (.11, .02), (.05, .035), (.001, .04)], 12)), "sc_lens", (5.105, 4.86, 0))
    A(Xx(lathe([(.14, 0), (.162, .01), (.162, .03), (.14, .035)], 14)), "sc_bright", (5.09, 4.86, 0))
    A(Xx(lathe([(.02, 0), (.024, .22), (.05, .32), (.095, .38)], 10)), "sc_brass", (4.45, 4.76, -.72), (0, 0, 4))
    A(box(.05, .08, .05, .01), "sc_iron", (4.55, 4.685, -.72))
    kp["seat"] = (4.2, 3.08, 0.)                                   # the driver's "ground": he sits (sit 1) facing +x, his legs under the deck, his head in the glass
    kp["seat2"] = (3.32, 3.08, -.72)                               # a passenger behind him on the left, facing +x
    kp["steer"] = st
    kp["cabin"] = (CABX, 4.1, 0.)


# ---------------------------------------------------------------- roof: pad, winch, rails, mast, exhaust
def _roof(S, name, kp):
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m, mat, p, r, node=name, **k)
    r = np.random.default_rng(5)
    px0, px1, pz = DIM["pad_x"][0], DIM["pad_x"][1], DIM["pad_half"]
    for x in np.linspace(px0 + .15, px1 - .15, 8):                 # the pad: planks on cross bearers, steel edge, two wheel guides
        A(box(.11, .05, 2 * pz, .01), "sc_timber", (x, DECK - .005, 0))
    for k in range(12):
        z = -pz + .125 + k * .25
        cut = r.uniform(px0 + 1.4, px1 - 1.4)
        for a, b in ((px0, cut - .006), (cut + .006, px1)):
            A(box(b - a, .036, .238, .008), "sc_plank" if (k + (a == px0)) % 3 else "sc_plank2", ((a + b) / 2, DECK + .044, z))
    for sd in (-1, 1):
        A(box(px1 - px0 + .06, .05, .04, .008), "sc_steel", ((px0 + px1) / 2, DECK + .04, sd * (pz + .02)))
        for q in (-.17, .17):
            A(box(px1 - px0 - .3, .03, .03, .006), "sc_steel", ((px0 + px1) / 2, PAD_TOP, sd * 1.0 + q))
    for x in (px0 - .02, px1 + .02):
        A(box(.04, .05, 2 * pz + .08, .008), "sc_steel", (x, DECK + .04, 0))
    nails = [(x, PAD_TOP + .001, -pz + .125 + k * .25 + q) for x in np.linspace(px0 + .15, px1 - .15, 8) for k in range(12) for q in (-.06, .06)]
    S.add(_inst(RIV, nails, (0, 1, 0), .011), "sc_iron", node=name, shadow=False)
    for x in (px0 + .3, (px0 + px1) / 2, px1 - .3):               # tie-down rings
        for sd in (-1, 1):
            A(box(.16, .016, .16, .004), "sc_steel", (x, PAD_TOP, sd * (pz - .16)))
            A(tube(_loop((x, PAD_TOP + .06, sd * (pz - .16)), .062, 12, "z"), .013, 5, caps=False), "sc_bright")
    xw, xt = PADX + DIM["plane_wheels"][0], PADX + DIM["plane_wheels"][1]
    for sd in (-1, 1):                                            # chocks where the biplane's wheels stand
        for q in (-1, 1):
            A(extrude([(q * .275, 0), (q * .30, .16), (q * .56, 0)], .24), "sc_plank2", (xw, PAD_TOP, sd * 1.0))
            A(tube(sag((xw + q * .44, PAD_TOP + .07, sd * 1.0 - .12), (xw + q * .44, PAD_TOP + .07, sd * 1.0 + .12), -.10, 8), .012, 4), "sc_rope")
    A(extrude([(-.13, 0), (-.15, .08), (-.34, 0)], .14), "sc_plank2", (xt, PAD_TOP, 0))
    kp["pad"] = (PADX, PAD_TOP, 0.)
    # the hand winch at the pad's front: an A frame, a drum with rope, a gear, a crank on the right
    wx, wy = 1.25, DECK + .95
    A(box(.84, .045, .92, .01), "sc_steel", (wx, DECK, 0))
    S.add(_inst(NUT, [(wx + a * .36, DECK + .045, b * .40) for a in (-1, 1) for b in (-1, 1)], (0, 1, 0), .9), "sc_bright", node=name)
    for sd in (-1, 1):
        z = sd * .31
        for q in (-1, 1):
            A(_bar((wx + q * .34, DECK + .04, z), (wx + q * .03, wy + .08, z), .07, .035, .008), "sc_red")
        A(_bar((wx - .21, DECK + .40, z), (wx + .21, DECK + .40, z), .05, .03, .006), "sc_red")
        A(Zx(cyl(.07, .05, seg=10)), "sc_iron", (wx, wy, z - .025))
        A(Zx(cyl(.21, .022, seg=22)), "sc_steel", (wx, wy, sd * .245 - .011))
    A(Zx(cyl(.12, .49, seg=16)), "sc_steel", (wx, wy, -.245))
    A(Zx(lathe([(.125 + .014 * (k % 2), .02 * k) for k in range(20)], 14)), "sc_rope", (wx, wy, -.19))
    A(Zx(cyl(.025, .98, seg=8)), "sc_bright", (wx, wy, -.46))
    A(Zx(cyl(.25, .03, seg=26)), "sc_iron", (wx, wy, -.42))
    ang = np.radians(np.arange(22) * 360 / 22)
    S.add(_place(box(.04, .045, .03, .004, base=False), np.stack([wx + .265 * np.cos(ang), wy + .265 * np.sin(ang), np.full(22, -.405)], 1),
                 np.stack([np.stack([-np.sin(ang), np.cos(ang), ang * 0], 1), np.stack([np.cos(ang), np.sin(ang), ang * 0], 1), np.tile([[0, 0, -1.]], (22, 1))], 2)), "sc_iron", node=name)
    A(Zx(cyl(.07, .04, seg=10)), "sc_brass", (wx - .30, wy - .13, -.425))
    A(_bar((wx - .30, wy - .13, -.40), (wx - .16, wy + .14, -.40), .03, .02, .004), "sc_bright")                    # pawl
    A(tube([(wx - .10, wy - .09, 0), (wx - .62, DECK + .17, 0), (wx - .72, DECK + .13, 0), (.30, PAD_TOP + .02, 0), (-.05, PAD_TOP + .02, .05)], .012, 5), "sc_iron")   # cable to the pad
    A(Zx(cyl(.07, .10, seg=10)), "sc_bright", (wx - .66, DECK + .11, -.05))
    A(box(.16, .12, .14, .01), "sc_steel", (wx - .66, DECK, 0))
    A(tube([(-.05, PAD_TOP + .02, .05), (-.16, PAD_TOP + .03, .07), (-.20, PAD_TOP + .03, .02), (-.14, PAD_TOP + .03, -.02)], .016, 5), "sc_bright")                 # hook
    c = name + "_crank"
    S.node(c, (wx, wy, .50), (0, 0, 0), parent=name)
    S.add(box(.055, .32, .024, .006).move((0, -.03, .015)), "sc_bright", node=c)
    S.add(Zx(cyl(.04, .05, seg=8)).move((0, 0, -.01)), "sc_iron", node=c)
    S.add(Zx(cyl(.024, .17, seg=8)).move((0, .27, .03)), "sc_plank2", node=c)
    S.add(sphere(.03, 8, 5).move((0, .27, .205)), "sc_bright", node=c)
    kp["crank"] = (wx, round(wy + .27, 3), .62)
    kp["winch"] = (wx, wy, 0.)
    kp["crank_stand"] = (.66, DECK, .62)
    # rails along both roof edges, open at the tail and at the ladder
    zr = 1.74
    for sd in (-1, 1):
        runs = [(-5.3, 1.75)] if sd < 0 else [(-5.3, -1.12), (-.30, 1.75)]
        for a, b in runs:
            n = max(2, int(round((b - a) / 1.0)) + 1)
            for x in np.linspace(a, b, n):
                A(tube([(x, DECK - .02, sd * zr), (x, DECK + .46, sd * zr)], .019, 6), "sc_bright")
                A(lathe([(.045, 0), (.045, .012), (.022, .03)], 8), "sc_bright", (x, DECK, sd * zr))
            A(tube([(a, DECK + .46, sd * zr), (b, DECK + .46, sd * zr)], .021, 6), "sc_bright")
            A(tube([(a, DECK + .24, sd * zr), (b, DECK + .24, sd * zr)], .013, 5), "sc_bright")
    # a hatch and two mushroom vents on the deck
    A(box(.66, .07, .66, .02), "sc_creamplate", (.95, DECK, -1.02))
    A(tube([(.80, DECK + .07, -1.02), (.80, DECK + .13, -1.02), (1.10, DECK + .13, -1.02), (1.10, DECK + .07, -1.02)], .014, 5), "sc_bright")
    for z in (-.82, -1.22):
        A(box(.10, .03, .09, .006), "sc_bright", (1.28, DECK + .05, z))
    for x, z in ((.30, 1.42), (-5.72, .0)):
        A(lathe([(.10, 0), (.10, .03), (.07, .05), (.07, .24), (.17, .25), (.19, .29), (.12, .35), (.001, .37)], 14), "sc_cream", (x, float(top(x)) - .01, z))
    # the radio mast with stays, and its wire to a post at the tail
    mx, mz = 1.72, -1.42
    A(lathe([(.12, 0), (.12, .03), (.075, .10), (.065, .30)], 12), "sc_steel", (mx, DECK - .01, mz))
    A(lathe([(.058, 0), (.042, 2.0), (.022, DIM["mast_top"] - DECK), (.001, DIM["mast_top"] - DECK + .01)], 8), "sc_cream", (mx, DECK, mz))
    A(tube([(mx, 7.25, mz - .46), (mx, 7.25, mz + .46)], .016, 5), "sc_cream")
    for z in (mz - .46, mz + .46):
        A(cyl(.026, .09, seg=8), "sc_white", (mx, 7.26, z))
    A(sphere(.045, 8, 6), "sc_brass", (mx, DIM["mast_top"] + .02, mz))
    for q in ((.55, DECK + .02, -1.70), (2.55, 4.60, -1.05), (.95, DECK + .02, -.62)):
        A(tube([(mx, 6.3, mz), q], .007, 4), "sc_iron", shadow=False)
    # the aerial: a post at the tail's left edge and the wire to it. Its own part, because the biplane's wings sweep
    # through it while the plane is winched up the skids: hide it (pos [0, -80, 0]) for those shots
    ae = name + "_aerial"
    S.node(ae, (0, 0, 0), (0, 0, 0), parent=name)
    AE = lambda m, mat, p=(0, 0, 0), **k: S.add(m, mat, p, node=ae, **k)
    tp_ = (-6.05, 5.45, -1.62)
    yb = float(roof_y(tp_[0], tp_[2]))
    AE(lathe([(.075, 0), (.075, .03), (.04, .07)], 8), "sc_steel", (tp_[0], yb - .01, tp_[2]))
    AE(lathe([(.032, 0), (.020, tp_[1] - yb), (.001, tp_[1] - yb + .01)], 6), "sc_cream", (tp_[0], yb, tp_[2]))
    AE(tube([(tp_[0] + .62, float(roof_y(tp_[0] + .62, tp_[2])), tp_[2] + .1), (tp_[0], 4.6, tp_[2])], .010, 4), "sc_iron")
    AE(tube([(tp_[0], float(roof_y(tp_[0], -1.0)), -1.0), (tp_[0], 4.6, tp_[2])], .010, 4), "sc_iron")
    w = np.asarray(sag((mx, DIM["mast_top"] - .06, mz), tp_, .30, 18), float)
    AE(tube(w, .0075, 4), "sc_iron", shadow=False)
    for k in (1, 2, len(w) - 3, len(w) - 2):
        AE(sphere(.035, 6, 4).move(scale=(1, 1.6, 1)), "sc_white", tuple(w[k]))
    AE(tube([tuple(w[3]), (2.25, 4.66, -.95)], .006, 4), "sc_iron", shadow=False)                        # lead-in to the cabin
    kp["mast_top"] = (mx, DIM["mast_top"], mz)
    kp["aerial_post"] = tp_
    # two loading runners from the pad's rear edge out over the rounded tail, where the yard's skids meet the car
    xr0, xr1, yr0, yr1 = px0 - .02, -6.95, PAD_TOP, 3.60
    for sd in (-1, 1):
        z = sd * .93
        A(_bar((xr0, yr0 - .025, z), (xr1, yr1 - .025, z), .05, .50, .008), "sc_plank")
        for q in (-.27, .27):
            A(_bar((xr0, yr0 - .02, z + q), (xr1, yr1 - .02, z + q), .07, .05, .006), "sc_steel")
        for x in (-5.75, -6.35, -6.85):
            yt = yr0 + (yr1 - yr0) * (x - xr0) / (xr1 - xr0) - .06
            yb = float(roof_y(x, z)) - .02 if x > -6.78 else float(top(-6.78)) - .02
            xb = max(x, -6.74)
            A(tube([(xb, yb, z - .2), (x, yt, z - .2)], .03, 6), "sc_steel")
            A(tube([(xb, yb, z + .2), (x, yt, z + .2)], .03, 6), "sc_steel")
            A(box(.07, .06, .62, .01), "sc_steel", (x, yt - .05, z))
    A(tube([(-6.6, 3.52, -.93), (-6.6, 3.52, .93)], .022, 6), "sc_steel")
    kp["skid_top"] = (xr1, yr1, 0.)
    kp["skid_topR"], kp["skid_topL"] = (xr1, yr1, .93), (xr1, yr1, -.93)
    kp["skid_foot"] = (-16.2, 0., 0.)
    S.node(name + "_exh", (0, 0, 0), (0, 0, 0), parent=name)
    E = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0): S.add(m, mat, p, r, node=name + "_exh")
    # exhaust stack with a silencer and a rain flap
    ex, ez = 1.72, 1.42
    E(lathe([(.11, 0), (.11, .025), (.075, .05)], 12), "sc_steel", (ex, DECK - .005, ez))
    E(cyl(.062, 1.12, seg=12), "sc_iron", (ex, DECK, ez))
    E(lathe([(.062, 0), (.115, .04), (.115, .42), (.062, .46)], 14), "sc_steel", (ex, DECK + .24, ez))
    E(cyl(.066, .14, seg=12), "sc_soot", (ex, DECK + 1.0, ez))
    E(cyl(.085, .012, seg=12), "sc_iron", (ex - .03, DECK + 1.15, ez), (0, 0, 32))
    E(_bar((ex, DECK + .78, ez), (2.2, DECK + .78, 1.30), .03, .012, .003), "sc_steel")
    kp["exhaust"] = (ex, DECK + 1.18, ez)


# ---------------------------------------------------------------- the timber shelter
ICICLE = lathe([(.002, -1.0), (.02, -.45), (.036, 0)], 5)


def _cover(S, name):
    """a shelter built over the parked car: posts, rafters, boards with gaps, a canvas, a stove pipe, snow lying on it"""
    n = name + "_cover"
    S.node(n, (0, -80, 0), (0, 0, 0), parent=name)
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m, mat, p, r, node=n, **k)
    r = np.random.default_rng(41)
    x0, x1, zp, hp, hr = -7.3, 5.9, 3.95, 3.9, 5.35
    sl = math.degrees(math.atan2(hr - hp, zp))
    tn, cs = math.tan(math.radians(sl)), math.cos(math.radians(sl))
    Ls = (zp + .40) / cs
    mid, L = (x0 + x1) / 2, x1 - x0
    ry = lambda z: hr - np.abs(z) * tn                            # top of the rafters over z
    xs = np.linspace(x0, x1, 12)
    for sd in (-1, 1):
        for k, x in enumerate(xs):
            A(box(.17, hp, .17, .02), "sc_timber", (x, 0, sd * zp), (r.normal(0, 1.0), r.uniform(-8, 8), r.normal(0, 1.0)))
            A(_bar((x, hr - .08, 0), (x, float(ry(zp + .40)) - .08, sd * (zp + .40)), .12, .16, .02), "sc_timber")
        A(box(L + .5, .16, .20, .02), "sc_timber", (mid, hp - .06, sd * zp))
        for k in (1, 5, 9):                                       # braces
            A(_bar((xs[k], .5, sd * (zp + .02)), (xs[k + 1], hp - .3, sd * (zp + .02)), .14, .05, .01), "sc_timber")
        for k in range(15):                                       # roof boards, some missing
            q = .16 + .272 * k
            cuts = sorted(r.uniform(x0 + 1.5, x1 - 1.5, 2))
            ends = [x0 - .35 + r.uniform(-.2, .1), *cuts, x1 + .35 + r.uniform(-.1, .25)]
            for a, b in zip(ends[:-1], ends[1:]):
                if b - a < .8 or (r.random() < .10 and 2 < k < 13):
                    continue
                A(box(b - a - .02, .036, .25, .008), "sc_plank" if r.random() < .6 else "sc_plank2", ((a + b) / 2, float(ry(q * cs)) + .085 + r.uniform(0, .012), sd * q * cs), (sd * sl + r.normal(0, .8), r.normal(0, .5), 0))
        for k in range(12):                                       # wall boards with gaps the red car shows through
            y = .22 + .30 * k + r.uniform(-.02, .02)
            cuts = sorted(r.uniform(x0 + 1.5, x1 - 1.5, 3))
            ends = [x0 - .15, *cuts, x1 + .15]
            for a, b in zip(ends[:-1], ends[1:]):
                if b - a < .9 or r.random() < (.34 if 3 < k < 10 else .12):
                    continue
                A(box(b - a - .03, .23, .036, .008), "sc_plank2" if r.random() < .6 else "sc_plank", ((a + b) / 2, y, sd * (zp + .105)), (0, r.normal(0, .3), r.normal(0, .5)))
    A(box(L + .8, .20, .15, .02), "sc_timber", (mid, hr - .13, 0))
    for z in np.arange(-zp + .2, zp, .31):                         # the end wall at the tail: upright boards
        if r.random() < .16:
            continue
        A(box(.036, float(ry(z)) - .12 + r.uniform(-.25, 0), .26, .008), "sc_plank2" if r.random() < .5 else "sc_plank", (x0 - .10, .04, z), (0, 0, r.normal(0, .6)))
    # canvas: a curtain over the left half of the open front, and a sheet lashed over the roof at the front right
    zz, tt = np.linspace(-zp, -.5, 14), np.linspace(0, 1, 8)
    V = np.array([[[x1 + .14 + .07 * math.sin(z * 5.2 + t * 2) * (1 - t * .5), .12 + (float(ry(z)) - .22) * t, z + .05 * math.sin(t * 7)] for z in zz] for t in tt])
    A(_both(sheet(V)), "sc_canvas")
    qq, xx = np.linspace(.3, Ls + .55, 12), np.linspace(2.4, 5.75, 12)
    V = []
    for q in qq:
        row = []
        for x in xx:
            w = .025 * math.sin(x * 4.1 + q * 2.3) + .02 * math.sin(q * 6.0)
            if q <= Ls:
                row.append((x, float(ry(q * cs)) + .15 + w, q * cs))
            else:
                row.append((x, float(ry(Ls * cs)) + .15 - (q - Ls) + w * .3, Ls * cs + .04 + w))
        V.append(row)
    A(_both(sheet(np.array(V))), "sc_canvas")
    for x in (2.6, 4.1, 5.6):
        A(tube([(x, float(ry(.35 * cs)) + .19, .35 * cs), (x, float(ry(Ls * cs)) + .19, Ls * cs + .02), (x, hp - .7, zp + .5)], .012, 4), "sc_rope")
    # stove pipe through the left slope
    A(cyl(.075, 1.5, seg=10), "sc_iron", (-1.2, float(ry(1.6)) - .2, -1.6))
    A(lathe([(.16, 0), (.02, .14)], 10), "sc_iron", (-1.2, float(ry(1.6)) + 1.30, -1.6))
    A(lathe([(.19, 0), (.10, .06)], 10), "sc_steel", (-1.2, float(ry(1.6)) + .12, -1.6))
    # snow lying on the roof, thick at the eaves; drifts blown against the walls
    for sd in (-1, 1):
        xe = 2.2 if sd > 0 else x1 + .3
        gx, gq = np.arange(x0 - .3, xe + .01, .22), np.arange(.0, Ls + .16, .2)
        X, Q = np.meshgrid(gx, gq)
        ph = r.uniform(0, 6.28, 5)
        edge = np.minimum(np.minimum(X - gx[0], gx[-1] - X), np.minimum(Q + .25, gq[-1] - Q))
        mk = np.clip((edge + .10 * np.sin(X * 3.1 + ph[0]) + .08 * np.sin(Q * 4 + ph[1])) / .32, 0, 1)
        h = (.15 + .08 * np.sin(X * 1.7 + ph[2]) * np.sin(Q * 2.3 + ph[3]) + .12 * np.clip(Q / Ls - .55, 0, 1)) * mk ** .6
        Y = ry(Q * cs) + .125 + h
        A(_grid(np.stack([X, Y, sd * Q * cs], 2), (mid, 0, 0)), "sc_snow")
        ice = [((x, float(ry(Ls * cs)) + .10, sd * Ls * cs), (0, r.uniform(0, 360), 0), (1, r.uniform(.25, .75), 1)) for x in r.uniform(x0, xe, 46)]
        A(_join([ICICLE.move(*q) for q in ice]), "sc_ice", shadow=False)
        gx, gz = np.arange(x0 - .8, x1 + .81, .12), np.linspace(-.45, 1.75, 26)
        p1, p2, p3 = r.uniform(0, 6.28, 3)
        X, Z = np.meshgrid(gx, gz)
        hh = .30 + .16 * np.sin(X * .9 + p1) + .10 * np.sin(X * 2.3 + p2)                       # the wind heaps it unevenly along the wall
        top = .10 + .18 * np.sin(X * 1.3 + p3)                                                    # where its crest runs
        sec = np.where(Z < top, np.exp(-((Z - top) / .55) ** 2), np.exp(-((Z - top) / .62) ** 2))
        rip = .018 * np.sin((X * .5 + Z) * 13 + 2 * np.sin(X * 1.7)) * sec
        ends = np.clip(np.minimum(X - gx[0], gx[-1] - X) / .9, 0, 1) ** .7
        A(_grid(np.stack([X, (hh * sec + rip) * ends - .045, sd * (zp + Z)], 2), (mid, -2, 0)), "sc_drift")
    gz, gx = np.arange(-zp - .6, zp + .61, .12), np.linspace(-1.75, .45, 26)
    Z, X = np.meshgrid(gz, gx)
    sec = np.exp(-((X + .15 + .15 * np.sin(Z * 1.4)) / .60) ** 2)
    ends = np.clip(np.minimum(Z - gz[0], gz[-1] - Z) / .8, 0, 1) ** .7
    A(_grid(np.stack([x0 + X, (.36 + .14 * np.sin(Z * 1.1 + 1)) * sec * ends - .045, Z], 2), (x0, -2, 0)), "sc_drift")


# ---------------------------------------------------------------- snow lying on the car
def _snow(S, name):
    n = name + "_snow"
    S.node(n, (0, -80, 0), (0, 0, 0), parent=name)
    A = lambda m, mat, p=(0, 0, 0), r=(0, 0, 0), **k: S.add(m, mat, p, r, node=n, **k) if m is not None else None
    r = np.random.default_rng(57)

    def blanket(x0, x1, z0, z1, thick, seed, base=roof_y, cell=.16, bare=.0):
        x, z = np.meshgrid(np.arange(x0, x1 + cell * .5, cell), np.arange(z0, z1 + cell * .5, cell))
        ph = np.random.default_rng(seed).uniform(0, 6.28, 8)
        edge = np.minimum(np.minimum(x - x0, x1 - x), np.minimum(z - z0, z1 - z))
        wob = .20 * np.sin(x * 2.1 + ph[0]) * np.sin(z * 2.7 + ph[1]) + .12 * np.sin(x * 4.3 + ph[2] + z * 1.9)
        mk = np.clip((edge - .03 + wob) / .40, 0, 1)
        if bare:
            mk = mk * np.clip((np.sin(x * 1.15 + ph[3]) * np.sin(z * 1.6 + ph[4]) + .45 * np.sin(x * 2.9 + ph[5]) + 1 - bare * 2) * 2.2, 0, 1)
        h = thick * mk ** .6 * (1 + .40 * np.sin(x * 3.1 + ph[6]) * np.sin(z * 3.7 + ph[7]))
        m = _grid(np.stack([x, base(x, z) + h + .004, z], 2), ((x0 + x1) / 2, -30, (z0 + z1) / 2))
        return _sub(m, (h[:-1, :-1] + h[:-1, 1:] + h[1:, 1:] + h[1:, :-1]) > .03)

    pad_y = lambda x, z: np.where((x > DIM["pad_x"][0]) & (x < DIM["pad_x"][1]) & (np.abs(z) < DIM["pad_half"]), PAD_TOP, roof_y(x, z))
    A(blanket(-6.5, 1.85, -2.05, 2.05, .13, 1, pad_y, bare=.30), "sc_snow")
    A(blanket(5.45, 6.62, -1.5, 1.5, .11, 2), "sc_snow")                                               # on the nose
    A(blanket(1.9, 5.5, 1.74, 2.16, .09, 3), "sc_snow")                                                # the shoulders beside the cabin
    A(blanket(1.9, 5.5, -2.16, -1.74, .09, 4), "sc_snow")
    c = (CABX, 0, 0)                                                                                   # a cap on the cabin roof
    A(loft([_cring((4.60, 1.50, 1.40, 3.70), 40), _cring((4.70, 1.40, 1.30, 3.70), 40), _cring((4.78, 1.0, .9, 3.72), 40), _cring((4.82, .5, .42, 3.75), 40), _cring((4.82, .02, .02, 3.75), 40)]).outward(c), "sc_snow")
    lumps, bank = [], []

    def drift(P, h, d, nn=(0, 0, 1)):
        """a bank of snow lying along the line P: a flat foot, a soft uneven back, thin ends; h high, d wide to each side (nn = the way "wide" runs)"""
        P, nn = np.asarray(P, float), np.asarray(nn, float)
        k = len(P)
        t = np.linspace(0, 1, k)
        w = np.convolve(np.pad(r.uniform(.45, 1.15, k), 2, "edge"), np.ones(5) / 5, "valid") * np.minimum(1, 5 * np.minimum(t, 1 - t) + .02) ** .55
        a = np.radians([-14, 8, 34, 62, 90, 118, 146, 172, 194])
        V = P[:, None, :] + (np.cos(a)[None, :] * w[:, None] * d)[..., None] * nn[None, None, :]
        V[..., 1] += np.sin(a)[None, :] * w[:, None] * h
        bank.append(_grid(V, P.mean(0) - [0, .02, 0]))
    for x, y, sd, w, h in WINS:                                   # on every window: a wedge on the sill, a cap on the upper frame
        for dy, hh in ((-h / 2 - .045, .095), (h / 2 + .035, .075)):
            p, nn = side(np.linspace(x - w / 2 - .05, x + w / 2 + .05, 13), y + dy, sd, .055)
            drift(p, hh, .075, nn.mean(0) / np.linalg.norm(nn.mean(0)))
    for sd in (-1, 1):
        lumps.append(((6.50, 3.07, sd * 1.02), (0, 0, 0), (.20, .07, .17)))                            # on the headlights
        x = -6.1
        while x < 5.9:                                                                                 # caught on the drip rail: a broken line of banks
            L = r.uniform(.5, 1.7)
            q = np.linspace(x, min(x + L, 6.1), max(9, int(L / .07)))
            drift(np.stack([q, roof_y(q, hw(q) - .12) - .01, sd * (hw(q) - .12)], 1), r.uniform(.07, .13), r.uniform(.10, .15))
            x += L + r.uniform(-.05, .55)
    for _ in range(4):                                             # (snow on the steps looked like loose ovals on the hull once the steps are put away; the draws are kept so the rest stays as it was)
        r.uniform(0, 360)
    lumps += [((1.25, DECK + 1.1, 0), (0, 0, 0), (.16, .06, .26)), ((1.25, DECK + .06, .3), (0, 30, 0), (.4, .10, .3)), ((4.9, 5.03, 0), (0, 0, 0), (.16, .05, .15)), ((1.72, DECK + .12, -1.42), (0, 0, 0), (.3, .1, .3))]
    A(_join(bank), "sc_snow")
    A(_join([LUMP.move(*q) for q in lumps]), "sc_snow")
    post = np.radians(11.25 + 22.5 * np.arange(17))               # frost creeping up the cabin glass from the sill
    fr = []
    for k in range(16):                                           # frost: feathers of ice that grow out of the lower corners and along the sill
        if k == 7:
            continue
        P0 = lambda u, h: (lambda A0, B0: A0 + (B0 - A0) * h)(_cring("sill", a=[post[k] + (post[k + 1] - post[k]) * u], k=1.002)[0], _cring("head", a=[post[k] + (post[k + 1] - post[k]) * u], k=1.002)[0])
        for q in range(34):
            lft = r.random() < .5
            c0 = abs(r.normal(0, .17))
            u = c0 if lft else 1 - c0
            L = (.30 * math.exp(-c0 * 5) + .05) * r.uniform(.5, 1.15)
            b0 = (1 if lft else -1) * r.uniform(.0, 1.2) + r.normal(0, .25)
            du, dh = math.sin(b0) * L * .55, math.cos(b0) * L
            wu, wh = math.cos(b0) * .024, -math.sin(b0) * .036
            cl = lambda x: min(max(x, .03), .97)
            V = np.array([P0(cl(u - wu), cl(.03 - wh)), P0(cl(u + wu), cl(.03 + wh)), P0(cl(u + du * .55 + wu * .8), cl(.03 + dh * .55 + wh * .8)), P0(cl(u + du), cl(.03 + dh)), P0(cl(u + du * .55 - wu * .8), cl(.03 + dh * .55 - wh * .8))])
            fr.append(Mesh(V, [[0, 1, 2], [0, 2, 4], [4, 2, 3]]).outward((CABX, 4.1, 0)))
    S.node(name + "_frost", (0, 0, 0), (0, 0, 0), parent=n)       # its own part: a shot through the glass can put it away
    S.add(_join(fr), "sc_frost", node=name + "_frost", shadow=False)
    ice = []
    for sd in (-1, 1):                                            # icicles under the drip rail and round the cabin's eave
        for x in r.uniform(-5.8, 5.6, 40):
            w = float(hw(x)) + .02
            ice.append(((x, float(roof_y(x, w - .145)) - .01, sd * (w - .145 + .03)), (0, r.uniform(0, 360), 0), (.8, r.uniform(.10, .34), .8)))
    for a in r.uniform(0, 6.28, 34):
        p = _cring("fas", a=[a], k=1.04)[0]
        ice.append((tuple(p - [0, .02, 0]), (0, r.uniform(0, 360), 0), (.7, r.uniform(.08, .26), .7)))
    A(_join([ICICLE.move(*q) for q in ice]), "sc_ice", shadow=False)


# ---------------------------------------------------------------- the car
SHOWN = dict(spares=("spFR", "spFL"), chains=("chRR", "chRL"), cover=("cover",), snow=("snow",))      # parts that wait 80 m down
STOWED = dict(steps=("steps",), exhaust=("exh",), aerial=("aerial",), frost=("frost",))                # parts that are in view


def snowcar(S, name="sc", at=(0, 0, 0), yaw=0, body=RED, band=BAND, roof=CREAM, lettering=(), ink="#a3261a", tyre_text=None, shown=(), stowed=(), size=1.0):
    """the giant snow car, nose towards +x of its part `name`; returns its key points in the car's own metres (times size).
    body, band, roof = the three paints. lettering = one or two lines painted on the band of the front overhang, both sides (none by default), in the colour ink.
    tyre_text = up to four short texts moulded on the tyre walls. shown = which of "spares", "chains", "cover", "snow" are in view from the start;
    stowed = which of "steps", "exhaust", "aerial", "frost" are put away from the start (a shot can still key them). size = 1 is 13.6 m long"""
    mats(S)
    before = set(S.nodes)
    S.node(name, at, (0, yaw, 0), scale=size)
    kp = dict(nose=(6.8, YN, 0.), tail=(-6.8, YT, 0.))
    for key, sx, sd in (("FR", 1, 1), ("FL", 1, -1), ("RR", -1, 1), ("RL", -1, -1)):
        kp["hub" + key] = (sx * XC, 1.5, sd * (WZ + .545))
    words = None
    if [t for t in lettering if t]:
        words = "sc_words_" + _tag(tuple(lettering), ink)
        S.mat(words, "#ffffff", T.get(S.texdir, f"{words}_{TV}", tex_words, tuple(lettering), 1024, 448, ink), 1.0, .5, alpha=.995)
    _hull(S, name)
    _rivets(S, name, WINS)
    _wheels(S, name)
    _fittings(S, name, kp, words)
    _door(S, name)
    _cabin(S, name, kp)
    _roof(S, name, kp)
    _cover(S, name)
    _snow(S, name)
    _repaint(S, set(S.nodes) - before, body, band, roof, tyre_text)
    for k in shown:
        for n in SHOWN[k]:
            S.nodes[f"{name}_{n}"]["at"] = [0.0, 0.0, 0.0]
    for k in stowed:
        for n in STOWED[k]:
            S.nodes[f"{name}_{n}"]["at"] = [0.0, -80.0, 0.0]
    return _sized(kp, size)


def spare(S, name="spare", at=(0, 0, 0), yaw=0, parent=None, body=RED, tyre_text=None, size=1.0):
    """one loose spare tyre on its rim, standing upright, made of the same pieces as the car's wheels (3.0 m across, 1.0 wide).
    Its zero is on the ground under it and the axle lies along z; the child part `name_roll` at the hub (0, 1.5, 0)
    carries the tyre and rolls with rot [0, 0, a]. body = the paint of the disc. Returns its key points in its own metres (times size)"""
    mats(S)
    before = set(S.nodes)
    S.node(name, at, (0, yaw, 0), parent=parent, scale=size)
    r = name + "_roll"
    S.node(r, (0, 1.5, 0), (0, 0, 0), parent=name)
    for m, mat in _wheel_parts(both=True):
        S.add(m, mat, node=r)
    _repaint(S, set(S.nodes) - before, body, tyre_text=tyre_text)
    return _sized(dict(hub=(0., 1.5, 0.), top=(0., 3.0, 0.), faceR=(0., 1.5, .545), faceL=(0., 1.5, -.545), front=(1.5, 1.5, 0.), back=(-1.5, 1.5, 0.), pushR=(-1.25, 0., .95), pushL=(-1.25, 0., -.95)), size)


# ---------------------------------------------------------------- the biplane
def _blade(R=1.02, r0=.10, r1=None, n=10, m=12):
    """one propeller blade along +y, the shaft along x"""
    r1 = R if r1 is None else r1
    rings = []
    for rr in r0 + (r1 - r0) * (1 - np.cos(np.linspace(0, np.pi, n))) / 2:
        u = rr / R
        ch = (.07 + .15 * math.sin(math.pi * min(1, u) ** .8) ** 1.1) * (1 if u < .97 else .6)
        th = .05 - .036 * u
        be = math.radians(62 - 42 * u ** .8)
        q = np.linspace(0, 2 * np.pi, m, endpoint=False)
        a, b = np.cos(q) * ch / 2, np.sin(q) * th / 2
        rings.append(np.stack([a * math.sin(be) + b * math.cos(be), np.full(m, rr), a * math.cos(be) - b * math.sin(be)], 1))
    return loft(rings).outward((0, (r0 + r1) / 2, 0))


PLANE_BODY, PLANE_TRIM = "#e8dec4", "#c9341f"


def biplane(S, name="plane", at=(0, 0, 0), yaw=0, parent=None, body=PLANE_BODY, trim=PLANE_TRIM, mark="", ink="#2a2420", size=1.0):
    """a small cabin biplane with the lower wing ahead of the upper one, cartoon size: span 7.4, length 6.0, 2.5 high.
    Nose towards +x; it stands on its wheels with the tail down, and its zero is on the ground: main wheels at x = +1.25, z = +-1.0, tail wheel at x = -2.79.
    body, trim = its two paints. mark = letters or numbers painted on both sides of the body behind the cabin (none by default), in the colour ink.
    Returns its key points in its own metres (times size)"""
    mats(S)
    before = set(S.nodes)
    S.node(name, at, (0, yaw, 0), parent=parent, scale=size)
    PIT, XW = DIM["plane_pitch"], 1.25
    PV = (XW, 0, 0)
    park = lambda m: m.move((-XW, 0, 0)).move(PV, (0, 0, PIT))
    tp = lambda p: tuple(float(q) for q in _rz(p, PV, PIT))

    def A(m, mat, p=(0, 0, 0), r=(0, 0, 0), **k):
        if m is not None:
            S.add(park(m.move(p, r)), mat, node=name, **k)
    TY = 1.39                                                     # height of the engine's shaft when the plane flies level
    # body: nine frames; the glass, the cream cloth and the red line are cut out of one smooth skin
    F = [(1.45, .58, .82, 1.96, 2.2), (1.02, .61, .78, 2.00, 2.4), (.55, .62, .76, 2.24, 2.6), (.10, .62, .77, 2.24, 2.6), (-.35, .60, .79, 2.22, 2.6),
         (-1.0, .50, .88, 2.04, 2.5), (-1.8, .36, 1.02, 1.86, 2.4), (-2.6, .20, 1.16, 1.72, 2.3), (-3.15, .04, 1.28, 1.64, 2.2)]
    rings = [sring(*q) for q in F]
    m = loft(rings).outward((-.5, 1.5, 0))
    kind = np.zeros((len(F) - 1, 28), int)
    kind[:, [27, 0, 13, 14]] = 1
    kind[1, 2:12] = 2
    kind[2:4, 1:4] = 2
    kind[2:4, 10:13] = 2
    A(_sub(m, kind == 0), "sc_bcream")
    A(_sub(m, kind == 1), "sc_bred")
    A(_sub(m, kind == 2), "sc_bglass")
    fr = [rings[1][2:13], rings[2][1:14], [rings[1][7], rings[2][7]]]
    for a, b in ((1, 5), (10, 14)):
        fr += [rings[3][a:b], rings[4][a:b], [rings[2][a], rings[3][a], rings[4][a]], [rings[2][b - 1], rings[3][b - 1], rings[4][b - 1]]]
    for q in fr:
        q = np.asarray(q, float)
        A(tube((q - [0, 1.5, 0]) * [1, 1.008, 1.012] + [0, 1.5, 0], .017, 5), "sc_bred")
    A(_inward(Mesh(np.vstack([[1.45, TY, 0], rings[0]]), [[0, 1 + k, 1 + (k + 1) % 28] for k in range(28)]), (0, TY, 0)), "sc_iron")
    for sd in (-1, 1):                                            # door line and handle, a step
        S.line([[tp(q) for q in ((.08, 1.0, sd * .628), (.08, 2.0, sd * .60), (-.33, 2.0, sd * .585), (-.33, 1.0, sd * .61), (.08, 1.0, sd * .628))]], .008, node=name)
        A(box(.09, .025, .025, .006, base=False), "sc_bright", (-.24, 1.36, sd * .615))
        A(box(.22, .02, .10, .005, base=False), "sc_steel", (-.1, .80, sd * .56))
    # engine: round cowl with a red lip, seven finned cylinders round the crankcase, push rods, exhaust stubs
    A(Xx(lathe([(.60, 0), (.685, .12), (.715, .42), (.705, .70)], 28)), "sc_bcream", (1.42, TY, 0))
    A(Xx(lathe([(.705, .70), (.66, .87), (.59, .945), (.54, .935), (.525, .87)], 28)), "sc_bred", (1.42, TY, 0))
    A(Xx(cyl(.69, .02, seg=20)), "sc_soot", (1.95, TY, 0))
    A(Xx(lathe([(.23, 0), (.23, .30), (.15, .42), (.10, .52)], 14)), "sc_steel", (1.96, TY, 0))
    fins = [(.07, .20)]
    for j in range(8):
        y = .25 + .041 * j
        fins += [(.075, y), (.102, y + .008), (.102, y + .024), (.075, y + .032)]
    fins += [(.09, .585), (.06, .615), (.001, .62)]
    cy = lathe(fins, 9)
    bl = sphere(1, 8, 5)
    for k in range(7):
        a = k * 360 / 7 + 90
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        A(cy.move(rot=(a - 90, 0, 0)), "sc_iron", (2.14, TY, 0))
        A(tube([(2.38, TY + .17 * c, .17 * s), (2.24, TY + .57 * c, .57 * s)], .012, 4), "sc_bright")
        A(box(.16, .05, .10, .012, base=False).move((0, .60, 0)).move(rot=(a - 90, 0, 0)), "sc_steel", (2.14, TY, 0))
        A(bl.move(scale=(.17, .045, .07)).move((0, .70, 0)).move(rot=(a - 90, 0, 0)), "sc_bcream", (2.0, TY, 0))                # rocker blisters on the cowl
    for sd in (-1, 1):
        A(tube([(1.62, .80, sd * .26), (1.40, .74, sd * .30), (1.15, .72, sd * .32)], .045, 7), "sc_iron")
    # wings: the lower one ahead of the upper one, cloth over ribs, red tips
    def wing(le0, y0, c0, c1, half, dih, th, z0, sweep=.10, mat=("sc_fab", "sc_fab_r")):
        for sd in (-1, 1):
            secs = []
            for u in (0, .3, .55, .78, .88, .94, .975, .995, 1.0):
                z = z0 + (half - z0) * u
                tf = 1.0 if u < .86 else math.sqrt(max(1 - ((u - .86) / .14) ** 2, 0.0)) * .92 + .08
                cf = c0 + (c1 - c0) * u
                f = foil_ring(le0 - sweep * u - cf * (1 - tf) * .35, cf * tf, th * tf * cf / c0)
                secs.append(np.stack([f[:, 0], y0 + z * math.tan(math.radians(dih)) + f[:, 1], np.full(len(f), sd * z)], 1))
            for part, mt in ((secs[:5], mat[0]), (secs[4:], mat[1])):
                w = loft(part).outward(np.mean([q.mean(0) for q in part], 0))
                w.uv = np.stack([w.v[:, 2], w.v[:, 0]], 1)
                A(w, mt)
    wing(1.42, .93, 1.30, 1.0, 3.5, 3.0, .15, .40)
    wing(.80, 2.27, 1.36, 1.05, 3.7, 1.5, .15, .0)
    yl = lambda z: .93 + z * math.tan(math.radians(3.0))
    yu = lambda z: 2.27 + z * math.tan(math.radians(1.5))
    for sd in (-1, 1):
        z = 2.55
        A(_bar((.82, yl(z) + .05, sd * z), (.22, yu(z) - .06, sd * z), .24, .05, .02), "sc_bred")                 # the strut
        for q, yy in ((.82, yl(z) + .06), (.22, yu(z) - .08)):
            A(box(.36, .05, .09, .02, base=False), "sc_bcream", (q, yy, sd * z))
        for a, b in (((.95, yl(.62) + .08, sd * .62), (.30, yu(z) - .08, sd * (z - .12))), ((.45, yu(.3) - .09, sd * .3), (.78, yl(z) + .08, sd * (z - .12))),
                     ((.40, yl(.62) + .06, sd * .62), (-.15, yu(z) - .08, sd * (z - .12))), ((-.10, yu(.3) - .09, sd * .3), (.30, yl(z) + .08, sd * (z - .12)))):
            A(tube([a, b], .008, 4), "sc_steel", shadow=False)
        S.line([[tp((.80 - 1.36 * .72 + .03 * k, yu(1.9 + k * 1.5) + .03, sd * (1.9 + k * 1.5))) for k in (0, 1)]], .007, node=name)                # aileron
        A(sphere(.035, 8, 5), "sc_lens_r" if sd < 0 else "sc_bglass", (.45, yu(3.66), sd * 3.68))
    # tail: plane, fin and a red rudder, two wires a side
    wing(-2.28, 1.66, .82, .50, 1.35, 0, .075, .0, .14)
    A(extrude([(-2.22, 1.70), (-2.50, 2.10), (-2.78, 2.40), (-2.90, 2.44), (-2.90, 1.60)], .07), "sc_bcream")
    A(extrude([(-2.90, 1.34), (-2.90, 2.44), (-3.10, 2.46), (-3.27, 2.30), (-3.34, 1.95), (-3.30, 1.55), (-3.16, 1.34)], .075), "sc_bred")
    for sd in (-1, 1):
        A(tube([(-2.84, 2.36, sd * .04), (-2.78, 1.70, sd * 1.15)], .007, 4), "sc_steel", shadow=False)
        A(tube([(-2.70, 1.22, sd * .15), (-2.74, 1.63, sd * 1.15)], .007, 4), "sc_steel", shadow=False)
    # wheels in red spats on short legs, and a small tail wheel
    tyre = Zx(lathe([(.16, -.07), (.24, -.088), (.29, -.062), (.30, 0), (.29, .062), (.24, .088), (.16, .07)], 18))
    for sd in (-1, 1):
        A(_bar((XW + .04, .98, sd * .78), (XW, .40, sd * 1.0), .20, .07, .02), "sc_bcream")
        A(tyre, "sc_rubber", (XW, .30, sd * 1.0))
        A(Zx(cyl(.165, .15, seg=14)), "sc_bcream", (XW, .30, sd * 1.0 - .075))
        A(sphere(.05, 8, 5), "sc_bred", (XW, .30, sd * 1.08))
        A(sphere(1, 14, 8).move(scale=(.50, .25, .135)), "sc_bred", (XW - .06, .49, sd * 1.0))
    A(tube([(XW, .52, -.9), (XW, .52, .9)], .022, 6), "sc_steel")
    A(Zx(lathe([(.05, -.03), (.10, -.035), (.11, 0), (.10, .035), (.05, .03)], 12)), "sc_rubber", (-2.70, .86, 0))
    A(tube([(-2.60, 1.17, 0), (-2.66, 1.0, .05), (-2.70, .86, .05)], .016, 5), "sc_steel")
    # a wire aerial from the cabin roof to the fin, and a pitot under the wing
    A(tube([(.1, 2.42, 0), (.1, 2.62, 0)], .012, 4), "sc_steel")
    A(tube([(.1, 2.62, 0), (-2.86, 2.44, 0)], .005, 3), "sc_iron", shadow=False)
    A(tube([(1.0, yl(2.9) - .05, 2.9), (1.25, yl(2.9) - .07, 2.9)], .010, 4), "sc_bright")
    # the propeller on its hub
    h = name + "_hub"
    S.node(h, tp((2.46, TY, 0)), (0, 0, PIT), parent=name)
    p = name + "_prop"
    S.node(p, (0, 0, 0), (0, 0, 0), parent=h)
    b = _blade()
    S.add(b, "sc_prop", node=p)
    S.add(b.move(rot=(180, 0, 0)), "sc_prop", node=p)
    tip = _blade(r0=.86, n=5)
    S.add(tip.move(scale=1.02), "sc_brass", node=p)
    S.add(tip.move(scale=1.02).move(rot=(180, 0, 0)), "sc_brass", node=p)
    S.add(Xx(lathe([(.12, 0), (.115, .08), (.07, .17), (.001, .215)], 12)), "sc_alu", node=p)
    S.add(Xx(cyl(.10, .06, seg=10)).move((-.06, 0, 0)), "sc_steel", node=p)
    if mark:                                                      # letters on the cloth behind the cabin, above the coloured line, read from outside on both sides
        key = "sc_mark_" + _tag(mark, ink)
        S.mat(key, "#ffffff", T.get(S.texdir, f"{key}_{TV}", tex_words, (mark,), 1024, 256, ink), 1.0, .5, alpha=.995)
        xs = np.linspace(-1.0, -2.1, 8)
        fx = [q[0] for q in F[::-1]]
        w_, y0, y1, pw = (np.interp(xs, fx, [q[k] for q in F[::-1]]) for k in (1, 2, 3, 4))
        for sd in (-1, 1):
            rows = [[(x, (a_ + b_) / 2 + f * (b_ - a_) / 2, sd * (w * (1 - f ** e) ** (1 / e) + .012)) for x, w, a_, b_, e in zip(xs, w_, y0, y1, pw)] for f in (.34, .51, .68)]
            m = sheet(np.array(rows))
            u = np.linspace(1, 0, 8) if sd > 0 else np.linspace(0, 1, 8)
            m.uv = np.vstack([np.stack([u, np.full(8, v)], 1) for v in (0, .5, 1)])
            A(m.outward((-1.6, 1.45, 0)), key, shadow=False)
    nodes, sw = set(S.nodes) - before, {}
    if body != PLANE_BODY:
        t = _tag(body)
        sw["sc_bcream"] = S.mat("sc_bcream_" + t, body, rough=.34)
        sw["sc_fab"] = S.mat("sc_fab_" + t, "#ffffff", T.get(S.texdir, f"sc_fab_{t}_{TV}", tex_fabric, _hex(_tone(body, T.rgb("#e6dcc2"), PLANE_BODY))), .56, .5, bump=.5)
    if trim != PLANE_TRIM:
        t = _tag(trim)
        sw["sc_bred"] = S.mat("sc_bred_" + t, trim, rough=.28)
        sw["sc_fab_r"] = S.mat("sc_fab_r_" + t, "#ffffff", T.get(S.texdir, f"sc_fabr_{t}_{TV}", tex_fabric, trim, 1024, 18), .56, .45, bump=.5)
    for key in [k for k in S.parts if k[0] in nodes and k[1] in sw]:
        S.parts.setdefault((key[0], sw[key[1]], key[2]), []).extend(S.parts.pop(key))
    return _sized(dict(hub=tp((2.46, TY, 0)), nose=tp((2.675, TY, 0)), tail=tp((-3.34, 1.9, 0)), top=tp((.6, 2.42, 0)), wheelR=(XW, 0., 1.0), wheelL=(XW, 0., -1.0), tailwheel=tp((-2.70, .75, 0)), door=(.0, 0., 1.6),
                       rider=(-1.4, 1.42, 0.)), size)
