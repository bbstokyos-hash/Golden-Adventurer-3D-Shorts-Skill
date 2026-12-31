"""Layout of the street corner of town.py: heights and edges of ground, street and lane. One layout for every time, so that a picture of one time can blend into the same
picture of another.

x to the right, y up, z towards the viewer. The round plot with its eight posts is centred on (0, 0, 0), posts at 2.44 m from the middle.
A street climbs from the viewer (+z) to the crest, squeezes past the plot on its left side (x -5.7 to -2.8) and meets a cross street behind (z about -13).
"""
import math

import numpy as np

from kit import sheet

R = 2.44
KERB_R = 2.86                                                     # the plot is a round island of soil this wide


def _s(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def H(x, z):
    """height of the ground: flat round the plot, the street falls away towards the viewer and gently behind; the left bank and the right gardens lie a little higher"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    y = -1.55 * _s((z - 4.5) / 22) - .07 * np.maximum(z - 26, 0) - .9 * _s((-z - 15) / 30)
    y = y + .75 * _s((-x - 7.0) / 5) + .28 * _s((x - 4.4) / 4)
    return y


# edges of the street, viewer to back: (z, left x, right x)
EDGE = np.array([(60, -4.3, 3.6), (30, -4.3, 3.6), (14, -4.4, 3.5), (9, -4.7, 3.0), (6.4, -5.2, 1.2), (4.6, -5.55, -.9), (3.0, -5.75, -2.35), (1.5, -5.8, -2.9), (0, -5.8, -3.02), (-1.5, -5.8, -2.9), (-3.0, -5.7, -2.35),
                 (-4.6, -5.5, -.9), (-6.4, -5.1, 1.2), (-9, -4.7, 2.4), (-11.4, -4.6, 2.6)], float)
CROSS = (-11.2, -16.6)                                            # the cross street behind


def edge(z, side):
    q = EDGE[np.argsort(EDGE[:, 0])]
    return np.interp(z, q[:, 0], q[:, 1 if side < 0 else 2])


def on_road(x, z, pad=0.0):
    x, z = np.asarray(x, float), np.asarray(z, float)
    a = (x > edge(z, -1) - pad) & (x < edge(z, 1) + pad) & (z > CROSS[0] - .5)
    b = (z < CROSS[0] + pad) & (z > CROSS[1] - pad)
    return a | b


LANE = [(-.8, 40), (-1.0, 26), (-1.2, 15), (-1.9, 9.5), (-3.2, 6.0), (-4.35, 3.2), (-4.62, 0), (-4.35, -3.2), (-3.2, -6.6), (-1.9, -10.0), (-1.6, -12.6)]      # middle of the old clay road, viewer to back
LANE_W = 3.1


def lane_x(z):
    q = np.array(LANE)[::-1]
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(q[:, 1], q[:, 0])(np.clip(z, -12.6, 40))


def on_lane(x, z, pad=0.0):
    x, z = np.asarray(x, float), np.asarray(z, float)
    a = (np.abs(x - lane_x(z)) < LANE_W / 2 + pad) & (z > -13.2)
    return a | ((z < -12.4 + pad) & (z > -15.6 - pad))


def lane_path(z0, z1, n=24):
    """the lane between two places, viewer to back"""
    return [(float(lane_x(z)), float(z)) for z in np.linspace(z0, z1, n)]


def turf_old(x, z):
    return ~on_lane(x, z, .02) & ~on_plot(x, z, .10)


def on_plot(x, z, pad=0.0):
    return np.hypot(x, z) < KERB_R + pad


def turf(x, z):
    """where grass grows on the corner"""
    return ~on_road(x, z, .28) & ~on_plot(x, z, .20)


def road_sheet(S, mat, y=.025, z0=-11.4, z1=60.0, tile=7.0, crown=.05, n=9, node=None, cross=True, grow=0.0):
    """the street surface with its narrow waist; follows the hill. grow widens it a little (for a lower layer that shows at the edge)"""
    zs = np.r_[np.arange(z0, min(z1, 16), .4), np.arange(16, z1 + .1, 1.6)] if z1 > 16 else np.arange(z0, z1 + .01, .4)
    u = np.linspace(0, 1, n)
    a, b = edge(zs, -1) - grow, edge(zs, 1) + grow
    X = a[:, None] + (b - a)[:, None] * u[None]
    Z = np.repeat(zs[:, None], n, 1)
    V = np.stack([X, H(X, Z) + y + crown * (1 - (2 * u - 1) ** 2)[None], Z], 2)
    m = sheet(V).outward((0, -999, 0))
    m.uv = np.stack([((X - ((a + b) / 2)[:, None]) / tile + .5).ravel(), Z.ravel() / tile], 1)      # wheel tracks run along the middle of the lane
    S.add(m, mat, shadow=False, node=node)
    if cross:
        xs = np.arange(-60, 60.1, 1.5)
        k = np.linspace(CROSS[1], CROSS[0] + .25, n)
        X, Z = np.meshgrid(xs, k, indexing="ij")
        V = np.stack([X, H(X * 0, Z) + _side(X) + y - .012 + crown * (1 - np.linspace(-1, 1, n) ** 2)[None], Z], 2)
        m = sheet(V).outward((0, -999, 0))
        m.uv = np.stack([((Z - (CROSS[0] + CROSS[1]) / 2) / tile + .5).ravel(), X.ravel() / tile], 1)
        S.add(m, mat, shadow=False, node=node)


def _side(x):
    x = np.asarray(x, float)
    return .75 * _s((-x - 7.0) / 5) + .28 * _s((x - 4.4) / 4)


def side_line(side, z0, z1, off=0.0, n=60):
    """points along one edge of the street as (x, z), off = metres outwards"""
    zs = np.linspace(z0, z1, n)
    return [(float(edge(z, side) + side * off), float(z)) for z in zs]


def arc(r, a0, a1, n=40):
    return [(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))) for a in np.linspace(a0, a1, n)]


def _soil(x, z, y):
    """the soil of the round plot is a little higher than the grass round it"""
    q = np.hypot(x, z) / KERB_R
    return np.where(q < 1, H(x, z) + .03 + .05 * (1 - q * q), y)


def street_y(x, z):
    """what people stand on at the corner of today: asphalt, stone setts, grass or soil"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    a, b = edge(z, -1), edge(z, 1)
    u = np.clip(2 * (x - a) / (b - a) - 1, -1, 1)
    y = np.where((x > a) & (x < b) & (z > CROSS[0]) & (z < 6.8), H(x, z) + .04 + .05 * (1 - u * u), H(x, z))
    k = np.abs(2 * (x + .45) / 7.9)
    y = np.where((z >= 6.8) & (z < 26) & (k < 1), H(x, z) + .03 + .03 * (1 - k * k), y)
    v = np.clip(2 * (z - CROSS[1]) / (CROSS[0] - CROSS[1]) - 1, -1, 1)
    y = np.where((z <= CROSS[0]) & (z > CROSS[1]), H(x * 0, z) + _side(x) + .028 + .05 * (1 - v * v), y)
    return _soil(x, z, y)


def lane_y(x, z):
    """what people stand on at the older corners: the clay lane (its ruts lie .05 m lower), grass or soil"""
    x, z = np.asarray(x, float), np.asarray(z, float)
    u = np.abs(x - lane_x(z)) / (LANE_W / 2)
    y = np.where((u < 1) & (z > -12.6), H(x, z) + .07 * np.clip((1 - u) * 4, 0, 1), H(x, z))
    v = np.abs(z + 14) / 1.6                                      # the lane that crosses behind
    y = np.where((v < 1) & (z <= -12.4), H(x * 0, z) + _side(x) + .07 * np.clip((1 - v) * 4, 0, 1), y)
    return _soil(x, z, y)
