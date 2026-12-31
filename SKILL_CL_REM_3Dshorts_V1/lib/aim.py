"""The camera's sums for planning: where a point of the world lands in the picture, and where a person has to put a hand to cover it.
(In plan.json you rarely need this: the hand channels `rt` / `lt` aim by themselves. It is for planning scripts and for checks.)

    c = shot["cam"]                                  needs "on": [x, y, z] and "span"
    pix(c, (x, y, z), t)                             (% from the left, % from the top) at t seconds after the cut
    on(c, at, (x, y, z), t)                          [metres along the stage, height] for rw / lw / rf / lf of somebody standing at `at`
    ground(c, X, Y, t)                               the point of the ground (y = 0) seen at X %, Y % of the picture
    head(c, at, t, scale)                            head height as a share of the picture (.31 of the WIDTH is typical, see references/shots.md)
"""
import math

import numpy as np

HEAD_M = .60


def solve(c, t=0.0):
    """eye, forward, right, up, tan(half the vertical angle) of a camera t seconds after its cut"""
    tf = math.tan(math.radians(c.get("fov", 34)) / 2)
    d = c["span"] * 16 / 9 / (2 * tf) * math.exp(-c.get("push", 0) / 100 * t)
    az, el = math.radians(c.get("az", 0)), math.radians(c.get("el", 4))
    fw = -np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    rt = np.array([math.cos(az), 0, -math.sin(az)])
    up = np.cross(rt, fw)
    w = 2 * d * tf * 9 / 16
    on_ = np.array(c["on"], float) + np.array(c.get("off", [0, 0, 0]), float)
    tgt = on_ + rt * w * ((.5 - c.get("x", .5)) + c.get("pan", 0) / 100 * t) + up * 2 * d * tf * (c.get("y", .46) - .5)
    return tgt - fw * d, fw, rt, up, tf


def pix(c, p, t=0.0):
    e, fw, rt, up, tf = solve(c, t)
    q = np.array(p, float) - e
    z = q @ fw
    return round(50 + 50 * (q @ rt) / z / tf * 16 / 9, 1), round(50 - 50 * (q @ up) / z / tf, 1)


def on(c, at, p, t=0.0, az=None, scale=1.0):
    a = math.radians(c.get("az", 0) if az is None else az)
    X, n = np.array([math.cos(a), 0, -math.sin(a)]), np.array([math.sin(a), 0, math.cos(a)])
    e = solve(c, t)[0]
    at, d = np.array(at, float), np.array(p, float) - e
    q = e + d * (((at - e) @ n) / (d @ n)) - at
    return [round(float(q @ X) / scale, 4), round(float(q[1]) / scale, 4)]


def ground(c, X, Y, t=0.0):
    e, fw, rt, up, tf = solve(c, t)
    d = fw + rt * ((X - 50) / 50 * tf * 9 / 16) + up * ((50 - Y) / 50 * tf)
    return (e + d * (-e[1] / d[1])).round(3).tolist() if d[1] < 0 else None


def head(c, at, t=0.0, scale=1.0):
    e, fw, rt, up, tf = solve(c, t)
    z = (np.array(at, float) + [0, 1.5 * scale, 0] - e) @ fw
    return HEAD_M * scale / (2 * z * tf)
