"""World kit: builds geometry with numpy and writes one scene file that both renderers read.

Units are metres, y is up, ground is y=0, the default camera looks towards -z.
Everything that shares a moving node and a material is merged, so a full set is only a few dozen draws.
"""
import json
import math
import os
import numpy as np
import tex as T
import style as ST


class Mesh:
    """v: n x 3 points, n: n x 3 normals, uv: n x 2 in metres, i: m x 3 triangles"""

    def __init__(s, v, i, n=None, uv=None, e=()):
        s.e = list(e)                                            # inner edges that get a thin ink line: lists of points
        s.v = np.asarray(v, np.float64).reshape(-1, 3)
        s.i = np.asarray(i, np.int64).reshape(-1, 3)
        s.n = s.normals() if n is None else np.asarray(n, float)
        s.uv = s.boxuv() if uv is None else np.asarray(uv, float)

    def normals(s):
        a, b, c = (s.v[s.i[:, k]] for k in range(3))
        f = np.cross(b - a, c - a)
        n, w = np.zeros_like(s.v), np.zeros((len(s.v), 1))
        for k in range(3):
            np.add.at(n, s.i[:, k], f)
            np.add.at(w, s.i[:, k], np.linalg.norm(f, axis=1, keepdims=True))
        L = np.linalg.norm(n, axis=1, keepdims=True)
        return np.where(L > 1e-5 * w, n / (L + 1e-12), [0., 1., 0.])     # the two sides of a thin leaf cancel out: it faces up

    def boxuv(s):
        a = np.abs(s.n)
        k = np.argmax(a, 1)
        x, y, z = s.v.T
        return np.stack([np.where(k == 0, z, x), np.where(k == 1, z, y)], 1)

    def flat(s):
        """split every triangle so it shades as a flat facet"""
        v = s.v[s.i.ravel()]
        return Mesh(v, np.arange(len(v)), e=s.e)

    def move(s, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
        m = trs(at, rot, scale)
        r = m[:3, :3]
        nr = np.linalg.inv(r).T
        n = s.n @ nr.T
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        i = s.i[:, ::-1] if np.linalg.det(r) < 0 else s.i
        return Mesh(s.v @ r.T + m[:3, 3], i, n, s.uv * np.mean(np.abs(np.asarray(scale))), [np.asarray(q) @ r.T + m[:3, 3] for q in s.e])

    def __add__(s, o):
        return Mesh(np.vstack([s.v, o.v]), np.vstack([s.i, o.i + len(s.v)]), np.vstack([s.n, o.n]), np.vstack([s.uv, o.uv]), s.e + o.e)

    def outward(s, c=None):
        """turns the surface so that it faces away from c (default: its middle); a picture of an object must never show its inside"""
        c = s.v.mean(0) if c is None else np.asarray(c, float)
        a, b, d = (s.v[s.i[:, k]] for k in range(3))
        f = np.cross(b - a, d - a)
        if np.sum(f * ((a + b + d) / 3 - c)) < 0:
            return Mesh(s.v, s.i[:, ::-1], -s.n, s.uv, s.e)
        return s

    def shell(s, w):
        """ink shell: pushed out along welded normals and turned inside out, so only its far side shows"""
        key = np.round(s.v, 4)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        a, b, c = (s.v[s.i[:, k]] for k in range(3))
        f = np.cross(b - a, c - a)
        f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-12
        acc = np.zeros((inv.max() + 1, 3))
        for k in range(3):
            np.add.at(acc, inv[s.i[:, k]], f)
        n = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12)
        n = n[inv]
        return Mesh(s.v + n * w, s.i[:, ::-1], n, s.uv)


def lines(paths, w):
    """thin ink lines along lists of points: three-sided ribs, cheap enough for thousands"""
    A, B = [], []
    for p in paths:
        p = np.asarray(p, float)
        A.append(p[:-1])
        B.append(p[1:])
    A, B = np.vstack(A), np.vstack(B)
    d = B - A
    L = np.linalg.norm(d, axis=1, keepdims=True)
    k = L[:, 0] > 1e-6
    A, B, d = A[k], B[k], d[k] / L[k]
    ref = np.where(np.abs(d[:, 1:2]) < .8, [[0, 1, 0]], [[1, 0, 0]])
    u = np.cross(ref, d)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    q = np.cross(d, u)
    V = []
    for a in (0, 2.0944, 4.18879):
        o = (math.cos(a) * u + math.sin(a) * q) * w
        V += [A + o - d * w * .5, B + o + d * w * .5]
    V = np.stack(V, 1).reshape(-1, 3)
    o = np.arange(len(A))[:, None] * 6
    T_ = np.vstack([np.hstack([o + a, o + b, o + c]) for a, b, c in ((0, 2, 1), (1, 2, 3), (2, 4, 3), (3, 4, 5), (4, 0, 5), (5, 0, 1))])
    return Mesh(V, T_[:, ::-1])


def trs(at=(0, 0, 0), rot=(0, 0, 0), scale=1.0):
    """4x4 from position, degrees (x then y then z applied as Ry*Rx*Rz) and scale"""
    x, y, z = (math.radians(a) for a in rot)
    X = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    Y = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Z = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = Y @ X @ Z @ np.diag(np.broadcast_to(np.asarray(scale, float), 3))
    m[:3, 3] = at
    return m


# ---------------------------------------------------------------- shapes
def box(w, h, d, bevel=.03, base=True):
    """box with chamfered edges; base=True puts its bottom on y=0"""
    b = min(bevel, w * .45, h * .45, d * .45)
    H = np.array([w, h, d]) / 2
    sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    P = {}
    V = []
    for c, s_ in enumerate(sg):
        for ax in range(3):
            q = s_ * (H - b)
            q[ax] = s_[ax] * H[ax]
            P[c, ax] = len(V)
            V.append(q)
    V = np.array(V)
    T = []

    def face(ids):
        ids = list(ids)
        c = V[ids].mean(0)
        n = np.cross(V[ids[1]] - V[ids[0]], V[ids[2]] - V[ids[0]])
        if n @ c < 0:
            ids = ids[::-1]
        T.extend([[ids[0], ids[k], ids[k + 1]] for k in range(1, len(ids) - 1)])
    idx = lambda s_: int((s_[0] > 0) * 4 + (s_[1] > 0) * 2 + (s_[2] > 0))
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for s0 in (-1, 1):
            q = []
            for p_, r_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                s_ = np.zeros(3)
                s_[ax], s_[o[0]], s_[o[1]] = s0, p_, r_
                q.append(P[idx(s_), ax])
            face(q)
        if b > 0:
            for p_ in (-1, 1):
                for r_ in (-1, 1):
                    e = []
                    for t in (-1, 1):
                        s_ = np.zeros(3)
                        s_[ax], s_[o[0]], s_[o[1]] = t, p_, r_
                        c = idx(s_)
                        e.append((P[c, o[0]], P[c, o[1]]))
                    face([e[0][0], e[1][0], e[1][1], e[0][1]])
    if b > 0:
        for c in range(8):
            face([P[c, 0], P[c, 1], P[c, 2]])
    e = []
    for ax in range(3):
        o = [a for a in range(3) if a != ax]
        for p_ in (-1, 1):
            for r_ in (-1, 1):
                q = np.zeros((2, 3))
                q[:, ax] = [-(H[ax] - b * .6), H[ax] - b * .6]
                q[:, o[0]], q[:, o[1]] = p_ * (H[o[0]] - b * .5), r_ * (H[o[1]] - b * .5)
                e.append(q)
    if base:
        V = V + [0, H[1], 0]
        e = [q + [0, H[1], 0] for q in e]
    return Mesh(V, T, e=e).flat()


def lathe(profile, seg=24, smooth=True, arc=360):
    """spin (radius, height) pairs round the y axis"""
    p = np.asarray(profile, float)
    a = np.linspace(0, math.radians(arc), seg + 1)
    V = np.stack([np.outer(p[:, 0], np.cos(a)), np.repeat(p[:, 1:2], seg + 1, 1), -np.outer(p[:, 0], np.sin(a))], 2)
    m = sheet(V)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    m.uv = np.stack([np.outer(np.full(len(p), max(p[:, 0].max(), .01)), a), np.repeat(L[:, None], seg + 1, 1)], 2).reshape(-1, 2)
    return m if smooth else m.flat()


def cyl(r, h, r2=None, seg=20, cap=True):
    r2 = r if r2 is None else r2
    b = min(r, r2, h) * .08
    m = lathe([(r, 0), (r2, h)], seg)
    if cap:
        for y, q, up in ((h, r2, 1), (0, r, -1)):
            a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
            V = np.vstack([[[0, y, 0]], np.stack([np.cos(a) * q, np.full(seg, y), -np.sin(a) * q], 1)])
            T = [[0, 1 + k, 1 + (k + 1) % seg] for k in range(seg)]
            if up < 0:
                T = [t[::-1] for t in T]
            m = m + Mesh(V, T, e=[np.vstack([V[1:], V[1:2]])])
    return m


def sphere(r, seg=20, rings=12, squash=1.0):
    t = np.linspace(-np.pi / 2, np.pi / 2, rings + 1)
    return lathe(np.stack([np.maximum(np.cos(t) * r, 1e-5), np.sin(t) * r * squash], 1), seg)


def sheet(V, flip=False):
    """surface through a grid of points, shape rows x cols x 3"""
    V = np.asarray(V, float)
    R, C = V.shape[:2]
    q = np.arange(R * C).reshape(R, C)
    a, b, c, d = q[:-1, :-1].ravel(), q[:-1, 1:].ravel(), q[1:, 1:].ravel(), q[1:, :-1].ravel()
    T = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return Mesh(V.reshape(-1, 3), T[:, ::-1] if flip else T)


def ground(w, d, n=1, height=None, y=0.0):
    """flat or bumpy ground centred on 0; height = function(x, z) -> y"""
    x, z = np.meshgrid(np.linspace(-w / 2, w / 2, n + 1), np.linspace(-d / 2, d / 2, n + 1))
    h = np.full_like(x, y) if height is None else height(x, z) + y
    return sheet(np.stack([x, h, z], 2), flip=True)


def extrude(poly, depth):
    """2D polygon (x, y) given thickness along z, centred; must not cross itself"""
    import cv2  # noqa: F401  (only needed by users of holes)
    p = np.asarray(poly, float)
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        p = p[::-1]
    T = earclip(p)
    n = len(p)
    f = np.c_[p, np.full(n, depth / 2)]
    b = np.c_[p, np.full(n, -depth / 2)]
    e = [np.vstack([f, f[:1]]), np.vstack([b, b[:1]])]
    for k in range(n):                                            # a line across the thickness at every real corner
        u, v = p[k] - p[k - 1], p[(k + 1) % n] - p[k]
        if abs(u[0] * v[1] - u[1] * v[0]) > .35 * np.hypot(*u) * np.hypot(*v):
            e.append(np.vstack([b[k], f[k]]))
    m = Mesh(f, T, e=e) + Mesh(b, [t[::-1] for t in T])
    for k in range(n):
        j = (k + 1) % n
        m = m + Mesh([b[k], b[j], f[j], f[k]], [[0, 1, 2], [0, 2, 3]])
    return m


def earclip(p):
    idx, T = list(range(len(p))), []
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    guard = 0
    while len(idx) > 3 and guard < 9999:
        guard += 1
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cr(p[a], p[b], p[c]) <= 1e-12:
                continue
            if any(cr(p[a], p[b], p[q]) >= 0 and cr(p[b], p[c], p[q]) >= 0 and cr(p[c], p[a], p[q]) >= 0 for q in idx if q not in (a, b, c)):
                continue
            T.append([a, b, c])
            idx.pop(k)
            break
        else:
            break
    T.append(idx[:3])
    return T


def tube(path, r, seg=8, caps=True):
    """round pipe along a list of points"""
    p = np.asarray(path, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    ref = np.array([0, 1, 0]) if abs(t[:, 1]).mean() < .8 else np.array([1, 0, 0])
    a = np.linspace(0, 2 * np.pi, seg + 1)
    rr = np.broadcast_to(np.asarray(r, float), len(p))
    V, u = [], np.cross(ref, t[0])
    if np.linalg.norm(u) < .05:
        u = np.cross([0, 0, 1] if abs(t[0][2]) < .8 else [1, 0, 0], t[0])
    for q, d, k in zip(p, t, rr):                                 # carry the ring along the bend so the pipe never pinches
        u = u - d * (u @ d)
        u /= np.linalg.norm(u) + 1e-12
        w = np.cross(d, u)
        V.append(q + (np.outer(np.cos(a), u) + np.outer(np.sin(a), w)) * k)
    m = sheet(V)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    m.uv = np.stack([np.repeat(L[:, None], seg + 1, 1), np.outer(np.full(len(p), rr.mean()), a)], 2).reshape(-1, 2)
    if caps:
        for k, up in ((0, False), (-1, True)):
            c = np.vstack([p[k], V[k][:-1]])
            T = [[0, 1 + j, 1 + (j + 1) % seg] for j in range(seg)]
            m = m + Mesh(c, T if up else [x[::-1] for x in T])
    return m


def sag(a, b, drop, n=16):
    """hanging line between two points"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.linspace(0, 1, n)[:, None]
    p = a + (b - a) * t
    p[:, 1] -= (4 * t * (1 - t))[:, 0] * drop
    return p


def many(mesh, spots):
    """copies of a mesh: spots = list of (at, rot, scale)"""
    out = [mesh.move(*s) for s in spots]
    n = np.cumsum([0] + [len(m.v) for m in out])
    return Mesh(np.vstack([m.v for m in out]), np.vstack([m.i + k for m, k in zip(out, n)]), np.vstack([m.n for m in out]), np.vstack([m.uv for m in out]), [e for m in out for e in m.e])


# ---------------------------------------------------------------- scene
class Scene:
    def __init__(s, name, texdir):
        s.name, s.texdir = name, texdir
        s.mats, s.parts, s.nodes, s.spots, s.tex = {}, {}, {}, {}, {}
        s.rng = np.random.default_rng(abs(hash_(name)) % 2**32)
        s.room = [-60, 60, .25, 60, -80, 40]                      # the camera stays inside: x0 x1 y0 y1 z0 z1
        s.into = None                                            # default node for everything added
        s.mat("ink", "#1b1420", kind="flat")

    def mat(s, name, color="#ffffff", tex=None, uv=1.0, rough=.8, metal=0.0, emit=0.0, bump=0.0, kind="std", alpha=1.0, flow=None, wind=0.0, root=False, leafy=False):
        """kind: std (lit), flat (unlit colour), glow (unlit, adds light), sky. uv: metres covered by one texture tile.
        tex: file name in the texture folder. bump: 0..1, how strongly its drawn joints and grain catch the light. flow: (u, v) tiles per second for moving textures.
        leafy: seen from both sides, lit like a soft crown, light shines through. wind: metres of sway; root=True keeps the points with uv v=0 still (grass)."""
        s.mats[name] = dict(color=color, tex=tex, uv=uv, rough=rough, metal=metal, emit=emit, bump=bump, kind=kind, alpha=alpha, flow=flow, wind=wind, root=root, leafy=leafy)
        if bump and tex and kind == "std":
            s.mats[name]["nrm"], s.mats[name]["gls"] = T.relief(s.texdir, tex)
        return name

    def node(s, name, at=(0, 0, 0), rot=(0, 0, 0), parent=None, scale=1.0):
        """a moving group; shots can animate it by name (pos, rot, scale). Parts added to it use its local space."""
        s.nodes[name] = dict(at=list(at), rot=list(rot), parent=parent, scale=[float(q) for q in np.broadcast_to(np.asarray(scale, float), 3)])
        return name

    def scatter(s, mesh, mat, at, rot=None, scale=1.0, color=None, node=None, shadow=True, up=None, spin=None):
        """thousands of copies of one small mesh for the price of one: grass blades, leaf clusters, flowers, cobbles.
        at: n x 3 places. Turn each copy either by rot (n x 3 degrees, like add) or by up (n x 3: where its own +y points) with spin (n degrees round it).
        scale: number, n, or n x 3. color: n x 3 linear multipliers of the material's colour (about .6 to 1.3), or None."""
        if mat not in s.mats:
            raise KeyError("unknown material " + mat)
        at = np.asarray(at, float).reshape(-1, 3)
        n = len(at)
        if not n:
            return
        sc = np.asarray(scale, float)
        sc = np.broadcast_to(sc[:, None] if sc.ndim == 1 and len(sc) == n and n != 3 else sc, (n, 3))
        if up is not None:
            y = np.asarray(up, float).reshape(-1, 3)
            y = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-12)
            ref = np.where(np.abs(y[:, :1]) < .9, [[1., 0, 0]], [[0, 0, 1.]])
            z = np.cross(ref, y)
            z /= np.linalg.norm(z, axis=1, keepdims=True)
            x = np.cross(y, z)
            a = np.radians(np.zeros(n) if spin is None else np.broadcast_to(np.asarray(spin, float), n))[:, None]
            x, z = x * np.cos(a) + z * np.sin(a), z * np.cos(a) - x * np.sin(a)
            R = np.stack([x, y, z], 2)
        else:
            r = np.radians(np.broadcast_to(np.zeros(3) if rot is None else np.asarray(rot, float), (n, 3)))
            cx, sx, cy, sy, cz, sz = np.cos(r[:, 0]), np.sin(r[:, 0]), np.cos(r[:, 1]), np.sin(r[:, 1]), np.cos(r[:, 2]), np.sin(r[:, 2])
            o, e = np.zeros(n), np.ones(n)
            f = lambda *q: np.stack(q, 1).reshape(n, 3, 3)
            R = f(cy, o, sy, o, e, o, -sy, o, cy) @ f(e, o, o, o, cx, -sx, o, sx, cx) @ f(cz, -sz, o, sz, cz, o, o, o, e)
        M = np.zeros((n, 4, 4))
        M[:, :3, :3] = R * sc[:, None, :]
        M[:, :3, 3] = at
        M[:, 3, 3] = 1
        c = None if color is None else np.broadcast_to(np.asarray(color, float), (n, 3)).astype("<f4")
        if not hasattr(s, "inst"):
            s.inst = []
        s.inst.append(dict(node=node or s.into, mat=mat, shadow=bool(shadow), mesh=mesh, m=M.transpose(0, 2, 1).astype("<f4"), c=c))

    def lamp(s, at, color="#ffc27a", k=6.0, range=9.0, looks=("night", "dusk", "indoor", "firenight", "tent", "shop", "stormy")):
        """a light the place carries: a street lamp, a ceiling bulb, a lit window. It shines in the listed looks and throws a warm pool round itself."""
        if not hasattr(s, "lamps"):
            s.lamps = []
        s.lamps.append(dict(at=[float(q) for q in at], color=color, k=float(k), range=float(range), looks=list(looks)))

    def spot(s, name, at, yaw=0):
        """a named place for characters and cameras"""
        s.spots[name] = dict(at=[float(q) for q in at], yaw=yaw)

    def add(s, mesh, mat, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, ink=0.0, node=None, shadow=True, edge=None, keep_ink=False):
        """ink: width of the dark outline. edge: width of the thin lines on inner corners (default: a third of ink, 0 = none)"""
        if mat not in s.mats:
            raise KeyError("unknown material " + mat)
        node = node or s.into
        m = mesh.move(at, rot, scale)
        if not ST.INK and not keep_ink:                           # the lit look models with light instead of lines
            ink, edge = 0.0, 0
        s.parts.setdefault((node, mat, bool(shadow)), []).append(m)
        if ink:
            s.parts.setdefault((node, "ink", False), []).append(m.shell(ink))
        w = min(.045, ink * .30) if edge is None else edge
        if w and m.e:
            s.parts.setdefault((node, "ink", False), []).append(lines(m.e, w))

    def line(s, paths, w=.008, at=(0, 0, 0), rot=(0, 0, 0), scale=1.0, node=None, mat="ink"):
        """drawn lines lying on a surface: door gaps, panel joints, stitching. paths = lists of points"""
        if not ST.INK and mat == "ink":
            w *= .45
        s.parts.setdefault((node or s.into, mat, False), []).append(lines([np.asarray(p, float) for p in paths], w).move(at, rot, scale))

    def land_ref(s):
        """S.land = the height of uneven ground, f(x, z) -> y: a function defined at the top level of a module, or "module.function".
        People given as "at": [x, z] then stand on it, and walking people follow it. Saved as a name, so a kept place still knows it."""
        f = getattr(s, "land", None)
        if f is None or isinstance(f, str):
            return f
        import inspect
        if callable(f) and getattr(f, "__qualname__", "<") == getattr(f, "__name__", ""):
            return [os.path.abspath(inspect.getsourcefile(f)), f.__name__]
        return None

    def save(s, folder):
        os.makedirs(folder, exist_ok=True)
        blob, parts, off = [], [], 0

        def put(a):
            nonlocal off
            b = a.tobytes()
            blob.append(b)
            off += len(b)
            return off - len(b)
        tri = 0
        for (node, mat, sh), ms in s.parts.items():
            k = np.cumsum([0] + [len(m.v) for m in ms])
            v = np.vstack([m.v for m in ms]).astype("<f4")
            n = np.vstack([m.n for m in ms]).astype("<f4")
            uv = (np.vstack([m.uv for m in ms]) / s.mats[mat]["uv"]).astype("<f4")
            i = np.vstack([m.i + q for m, q in zip(ms, k)]).astype("<u4")
            tri += len(i)
            parts.append(dict(node=node, mat=mat, shadow=sh, nv=len(v), ni=int(i.size), v=put(v), n=put(n), uv=put(uv), i=put(i)))
        for q in getattr(s, "inst", []):
            m, k = q["mesh"], len(q["m"])
            v, n_, uv, i = m.v.astype("<f4"), m.n.astype("<f4"), (m.uv / s.mats[q["mat"]]["uv"]).astype("<f4"), m.i.astype("<u4")
            tri += len(i) * k
            parts.append(dict(node=q["node"], mat=q["mat"], shadow=q["shadow"], nv=len(v), ni=int(i.size), v=put(v), n=put(n_), uv=put(uv), i=put(i), inst=k, m=put(q["m"]), c=None if q["c"] is None else put(q["c"])))
        open(os.path.join(folder, s.name + ".bin"), "wb").write(b"".join(blob))
        json.dump(dict(name=s.name, room=s.room, mats=s.mats, nodes=s.nodes, spots=s.spots, lamps=getattr(s, "lamps", []), land=s.land_ref(), parts=parts), open(os.path.join(folder, s.name + ".json"), "w"))
        return dict(parts=len(parts), triangles=tri)


def hash_(t):
    h = 5381
    for c in t:
        h = (h * 33 + ord(c)) & 0xffffffff
    return h
