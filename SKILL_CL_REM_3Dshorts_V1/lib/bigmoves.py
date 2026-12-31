"""More ready movements, with the whole body in them: stumbles, falls, leaps, big talk, guards, work on wheels and valves. actions.py loads them; use them like all others:
"do": [{"at": 1.2, "move": "stumble"}]. They were made to be read in a second: feet, hips, back, head and arms all have their part.
"""
import math

from actions import *                                              # noqa
from actions import move, body, step, free, base


@move("stumble", "a toe catches: pitches forward, two saving steps, swings back over one leg, squashes, stands; keeps what is in the arms")
def stumble(a, t, far=.52, face="shock"):
    x, y = base(a)
    f = a.foot
    a.key(t, face=face)
    a.to(t, t + .10, "out", rf=[x + .10, y + .07], lean=.12)                                  # the toe hangs
    a.to(t + .08, t + .24, "in", lean=.40, hip=[-.02, -.04], arch=.05, tilt=.12, look=[.6, .8, -.6])      # the body goes on without it
    a.to(t + .10, t + .27, "s", rf=[x + .46, y + .10]).to(t + .27, t + .31, "in", rf=[x + .52, y])
    a.mark(t + .31, "step", x + .52, y, gain=-9)
    a.to(t + .10, t + .56, "s", root=[x + far, y])
    a.to(t + .31, t + .46, "s", lf=[x + far + .02, y + .13]).to(t + .46, t + .52, "in", lf=[x + far + .30, y])
    a.mark(t + .52, "step", x + far + .30, y, gain=-7)
    a.to(t + .24, t + .40, "out", lean=.34).to(t + .52, t + .60, "out", hip=[.05, -.15], stretch=-.09, crouch=.18)     # both knees take it: squash
    a.to(t + .60, t + .86, "s", lean=-.30, hip=[.14, -.01], stretch=.05, crouch=0.0, arch=-.05, tilt=-.14, look=[.2, .3, .3])  # too far back, over one leg
    a.to(t + .62, t + .84, "out", rf=[x + far + .50, y + .30])
    a.key(t + .62, knee=[1, 1])
    a.to(t + .86, t + .98, "s", lean=-.24, rf=[x + far + .56, y + .24]).to(t + .98, t + 1.12, "s", lean=-.33, rf=[x + far + .48, y + .34])    # hangs there, fighting
    return t + 1.12


@move("sit_crash", "from hanging backwards: the standing foot slides away, down on the seat, legs up, squash, rocks")
def sit_crash(a, t, face="shock"):
    x, y = base(a)
    a.key(t, face=face)
    lf = a.c["lf"][0]
    free(a, t, t + .16, "out", rh=[.60, .50], lh=[-.60, .56])
    free(a, t + .34, t + .60, "s", rh=[.46, .44], lh=[-.46, .46])
    a.to(t, t + .16, "s", lf=[lf + .16, y + .10])
    a.to(t + .02, t + .30, "in", root=[x - .16, y], sit=.93, hip=[0, 0], lean=-.20, stretch=.03)
    a.to(t + .16, t + .30, "s", rf=[x + .52, y + .42], lf=[x + .34, y + .36])
    a.mark(t + .30, "thud", x - .16, y)
    a.to(t + .30, t + .36, "out", stretch=-.12)
    a.to(t + .36, t + .58, "back", stretch=0.0, lean=-.05)
    a.to(t + .30, t + .46, "in", rf=[x + .50, y + .03], lf=[x + .30, y + .02])
    return t + .60


@move("still_sit", "sits and breathes, looks up")
def still_sit(a, t, dur=1.0):
    a.to(t, t + .15, look=[.1, .1, .8])
    a.to(t + .1, t + dur, "s", lean=.02, tilt=.05)
    return t + dur


@move("clap_low", "claps before the belly: the arms stay open, no elbow jumps (the ready clap folds them)")
def clap_low(a, t, times=5, per=.24, face="happy"):
    a.key(t, face=face)
    free(a, t, t + .14, rh=[.24, .16], lh=[-.24, .16])
    t += .14
    for i in range(times):
        p = per * (1.0, .88, 1.1, .94, 1.05)[i % 5]
        free(a, t, t + p * .4, "in", rh=[.03, .13], lh=[-.03, .11])
        a.mark(t + p * .4, "pat", base(a)[0], 1.0, gain=-15)
        a.to(t + p * .4, t + p * .55, "out", stretch=-.02, hip=[0, -.02]).to(t + p * .55, t + p, "s", stretch=0.0, hip=[0, 0])
        free(a, t + p * .4, t + p, "out", rh=[.22, .18], lh=[-.22, .18])
        t += p
    return rest(a, t, t + .24)


@move("tell", "talks with open hands beside the body, one beat a phrase (the ready talk folds an arm)")
def tell(a, t, until=None, per=.46):
    e, i = end_of(a, until, t), 0
    P_ = ([.46, .26], [-.30, .04]), ([.34, .06], [-.46, .24]), ([.48, .18], [-.48, .18]), ([.40, .32], [-.28, .0])
    while t < e - .2:
        p, (r, l) = per * (1, .84, 1.12, .92)[i % 4], P_[i % 4]
        s = 1 if r[1] >= l[1] else -1
        free(a, t, t + .14, "back", rh=r, lh=l)
        a.to(t, t + .14, "out", lean=.06 * s, hip=[.03 * s, -.03], tilt=.05 * s).to(t + .14, t + p, "s", hip=[.01 * s, 0])
        t, i = t + p, i + 1
    return rest(a, t, t + .24)


@move("wave_out", "the arm swings up on the outside, then waves; use it after running or carrying")
def wave_out(a, t, times=3, face="happy"):
    a.to(t, t + .10, "out", lean=-.05, hip=[-.02, -.02])
    free(a, t, t + .12, "in", rh=[.60, .20])
    free(a, t + .12, t + .24, "out", rh=[.56, .92])
    t += .24
    a.key(t, face=face)
    for i in range(times):
        free(a, t, t + .13, "s", rh=[.66, .84])
        a.to(t, t + .13, "s", lean=.05)
        free(a, t + .13, t + .27, "s", rh=[.44, .96])
        a.to(t + .13, t + .27, "s", lean=-.04)
        t += .27
    free(a, t, t + .14, "s", rh=[.58, .30])
    return rest(a, t + .14, t + .36)


@move("toss", "holds a heavy thing before the belly, winds up away from that side and heaves it over there; it leaves the hands .33 s after the start")
def toss(a, t, face="strain", after="happy"):
    x, y = base(a)
    f = a.foot
    a.key(t, face=face)
    a.to(t, t + .20, "out", hip=[-.12, -.15], lean=-.20, stretch=-.08, crouch=.16, tilt=-.06)
    a.to(t + .20, t + .33, "in", hip=[.12, .04], lean=.24, stretch=.07, crouch=0.0, tilt=.10)
    a.to(t + .16, t + .28, "s", rf=[x + f + .10, y + .09]).to(t + .28, t + .36, "in", rf=[x + f + .22, y])
    a.mark(t + .36, "step", x + f + .22, y, gain=-12)
    free(a, t + .33, t + .44, "out", rh=[.62, .60], lh=[.10, .56])
    a.to(t + .33, t + .44, "out", hip=[.15, .0], lean=.32)
    a.key(t + .48, face=after)
    a.to(t + .44, t + .78, "back", hip=[0, 0], lean=0.0, stretch=0.0, tilt=0.0)
    free(a, t + .50, t + .84, "s", rh=[.28, 0], lh=[-.28, 0])
    a.to(t + .50, t + .64, "s", rf=[x + f + .1, y + .06]).to(t + .64, t + .72, "in", rf=[x + f, y])
    return t + .84


@move("catch", "something heavy flies in from that side: arms out, it hits .27 s after the start, knees and back take it, one saving step")
def catch(a, t, face="strain", hit=1.0, ready="worry"):
    x, y = base(a)
    f = a.foot
    a.key(t, face=ready)
    free(a, t, t + .20, "out", rh=[.60, .50], lh=[-.05, .50])
    a.to(t, t + .22, "s", hip=[.09, .01], lean=.14, stretch=.04)
    c = t + .27
    a.key(c, face=face)
    a.to(c, c + .11, "out", hip=[-.13 * hit, -.20 * hit], lean=-.24 * hit, stretch=-.11 * hit, crouch=.14 * hit, tilt=-.10)
    a.to(c + .01, c + .11, "out", lf=[x - f - .12, y + .06]).to(c + .11, c + .20, "in", lf=[x - f - .22, y])
    a.mark(c + .20, "step", x - f - .22, y, gain=-10)
    a.to(c + .13, c + .36, "s", hip=[.05, .02], lean=.09, stretch=.03, crouch=0.0, tilt=.05)
    a.to(c + .36, c + .54, "s", hip=[0, 0], lean=0.0, stretch=0.0, tilt=0.0)
    a.to(c + .34, c + .44, "s", lf=[x - f - .1, y + .05]).to(c + .44, c + .52, "in", lf=[x - f, y])
    return c + .54


@move("lift", "bends to a heavy thing on the ground, it does not move, a strain, then it comes up; grips it .22 s after the start, up from .45 to .80")
def lift(a, t, wait=.22, face="strain"):
    a.to(t, t + .20, "s", crouch=.95, lean=.16, hip=[0, -.05])
    a.key(t + .20, face=face)
    u = t + .22 + wait
    for i in range(3):
        q = t + .24 + i * wait / 3
        a.to(q, q + wait / 6, "s", stretch=.05, tilt=.06).to(q + wait / 6, q + wait / 3, "s", stretch=.0, tilt=-.05)
    a.to(u, u + .33, "back", crouch=0.0, lean=-.10, hip=[-.03, 0], stretch=.03, tilt=0.0)
    a.to(u + .33, u + .55, "s", lean=0.0, hip=[0, 0], stretch=0.0)
    return u + .4


@move("sneak_lid", "leans in on bent knees and puts a finger on something at on=; pulls twice")
def sneak_lid(a, t, on=None, pull=.34):
    a.key(t, face="smug")
    a.to(t, t + .26, "s", crouch=.42, lean=.30, hip=[.04, -.06], look=[.7, -.5, .3])
    hand(a, t + .02, t + .26, "r", on, "out")
    free(a, t, t + .24, "s", lh=[-.34, .20])
    a.to(t + pull, t + pull + .05, "out", hip=[-.02, -.02], lean=.22, tilt=-.08).to(t + pull + .05, t + pull + .10, "in", hip=[.05, -.06], lean=.32, tilt=.05)
    return t + pull + .10


@move("blown_back", "sees something awful in front: arms fly out, thrown backwards off the feet, lands on the seat")
def blown_back(a, t, far=.42, face="shock"):
    x, y = base(a)
    a.key(t, face=face)
    a.key(t, rk=0.0)
    free(a, t, t + .17, "s", rh=[.62, .50], lh=[-.62, .52])
    a.to(t, t + .09, "out", lean=-.26, hip=[-.10, .06], stretch=.12, crouch=0.0, tilt=-.16, look=[.5, -.2, .5])
    a.to(t + .05, t + .20, "out", root=[x - far * .6, y + .16], rf=[x + .22, y + .34], lf=[x - .05, y + .30])
    a.to(t + .20, t + .34, "in", root=[x - far, y], sit=.93, rf=[x + .18, y + .30], lf=[x - .02, y + .26], hip=[0, 0], lean=-.18)
    a.mark(t + .34, "thud", x - far, y)
    a.to(t + .34, t + .40, "out", stretch=-.14)
    a.to(t + .36, t + .48, "in", rf=[x + .14, y + .02], lf=[x - .06, y + .02])
    a.to(t + .40, t + .62, "back", stretch=0.0, lean=-.06, tilt=0.0)
    free(a, t + .40, t + .66, "s", rh=[.46, .10], lh=[-.46, .10])
    return t + .66


@move("scold", "leans over somebody low on that side and stabs a finger at them, one stab a word")
def scold(a, t, times=3, per=.24, face="shout"):
    a.key(t, face=face)
    a.to(t, t + .12, "out", lean=-.10, hip=[-.06, 0], look=[.8, -.5, .1])
    free(a, t, t + .12, "out", rh=[.30, .74], lh=[-.36, .16])
    t += .12
    for i in range(times):
        p = per * (1, .86, 1.12)[i % 3]
        free(a, t, t + p * .5, "s", rh=[.70, .26])
        a.to(t, t + p * .5, "in", lean=.24, hip=[.08, -.03], stretch=-.03)
        free(a, t + p * .5, t + p, "s", rh=[.56, .48])
        a.to(t + p * .5, t + p, "s", lean=.08, hip=[.03, 0], stretch=.02)
        t += p
    return t


@move("proud_walk", "walks like a statue: chest out, high knees, slow; no arm work", tool=None)
def proud_walk(a, t, to=1.0, per=.30, stride=.42, face="proud"):
    x0, y = base(a)
    f, i, x = a.foot, 0, x0
    a.key(t, face=face)
    a.to(t, t + .14, "s", lean=-.10, arch=-.08, stretch=.04, look=[.5, .25, .3])
    free(a, t, t + .16, "s", rh=[.30, .10], lh=[-.30, .10])
    n = max(1, int(round(to / stride)))
    for i in range(n):
        ft, x1 = ("rf", "lf")[i % 2], x + to / n
        s = 1 if ft == "rf" else -1
        a.to(t, t + per, "s", root=[x1, y])
        fx = x1 + s * f * .5 + stride * .45
        a.to(t, t + per * .55, "out", **{ft: [fx - .10, y + .24]}).to(t + per * .55, t + per * .9, "in", **{ft: [fx, y]})
        a.mark(t + per * .9, "step", fx, y, gain=-8)
        a.to(t, t + per * .5, "out", hip=[0, .035], tilt=.04 * s).to(t + per * .5, t + per, "in", hip=[0, -.02], tilt=0.0)
        a.to(t, t + per, "s", rh=[.30 + .10 * s, .06], lh=[-.30 + .10 * s, .06])
        t, x = t + per, x1
    return t


@move("back_goes", "in the middle of the step the back gives up: folds with a jerk, stays bent, one hand on the back, small shakes")
def back_goes(a, t, face="strain", until=None):
    x, y = base(a)
    a.key(t, face="shock")
    a.to(t, t + .07, "out", stretch=.10, hip=[0, .05], lean=-.16)
    a.to(t + .07, t + .15, "in", lean=.62, hip=[-.16, -.12], stretch=-.10, crouch=.30, tilt=.20, look=[.4, -.5, .5])
    free(a, t + .07, t + .20, "out", rh=[.44, -.16], lh=[-.30, .16])
    a.to(t + .07, t + .15, "in", rf=[x + a.foot + .12, y], lf=[x - a.foot - .10, y])
    a.to(t + .15, t + .27, "back", lean=.50, hip=[-.12, -.08], stretch=0.0)
    a.key(t + .26, face=face)
    e, u, i = end_of(a, until, t + .3), t + .30, 0
    while u < e - .02:
        a.to(u, u + .05, "s", tilt=.20 + .05 * (-1) ** i, hip=[-.12 + .012 * (-1) ** i, -.08])
        u, i = u + .05, i + 1
    return e


@move("duck", "drops behind cover and peeps: sink = metres he is lower, then eyes left, right, and gone")
def duck(a, t, sink=.52, gone=.95, t_gone=.5):
    x, y = base(a)
    a.key(t, face="worry")
    a.to(t, t + .17, "s", root=[x, y - sink], stretch=-.08)
    a.to(t + .17, t + .26, "back", stretch=0.0)
    a.to(t + .17, t + .23, "s", look=[-.95, .1, .2], tilt=-.10, hip=[-.05, 0])
    a.to(t + .34, t + .40, "s", look=[.95, .1, .2], tilt=.10, hip=[.06, 0])
    a.key(t + t_gone, face="shock")
    a.to(t + t_gone, t + t_gone + .14, "s", root=[x, y - gone], tilt=0.0)
    return t + t_gone + .12


@move("peer", "looks far out over something with a hand over the eyes")
def peer(a, t, hold=.6, face="calm"):
    a.key(t, face=face)
    a.to(t, t + .16, "s", lean=.10, stretch=.05, look=[.9, .2, .1], hip=[.04, .01])
    free(a, t, t + .16, "out", rh=[.40, .86], lh=[-.32, .06])
    a.to(t + .16, t + hold, "s", hip=[.0, .0], lean=.05)
    return t + hold


@move("bounce", "a small person wants to be seen: hops with both arms up, again and again")
def bounce(a, t, times=3, per=.27, h=.26, face="shout"):
    x, y = base(a)
    f = a.foot
    a.key(t, face=face)
    for i in range(times):
        a.to(t, t + .07, "s", stretch=-.10, hip=[0, -.05])
        free(a, t, t + .07, "s", rh=[.50, .10], lh=[-.50, .10])
        g = h * (1, 1.2, .9)[i % 3]
        a.to(t + .07, t + .07 + per * .4, "out", root=[x, y + g], rf=[x + f + .05, y + g + .02], lf=[x - f - .05, y + g + .02], stretch=.10, hip=[0, 0])
        free(a, t + .05, t + .20, "s", rh=[.58, .74], lh=[-.58, .74])
        a.to(t + .07 + per * .4, t + .05 + per * .8, "in", root=[x, y], rf=[x + f, y], lf=[x - f, y])
        a.mark(t + .05 + per * .8, "step", x, y, gain=-8)
        a.to(t + .05 + per * .8, t + .07 + per, "out", stretch=-.06)
        t += .07 + per
    a.to(t, t + .12, "s", stretch=0.0)
    return t + .12


@move("look_down", "searches straight ahead, then the head tips down, finds somebody small; a start")
def look_down(a, t, face="doubt"):
    a.to(t, t + .10, "s", look=[.6, .2, .2])
    a.key(t + .14, face="shock")
    a.to(t + .12, t + .22, "out", look=[.8, -.8, .2], lean=.24, tilt=.16, hip=[-.05, -.02], stretch=-.03)
    a.key(t + .34, face=face)
    a.to(t + .22, t + .40, "back", lean=.17, tilt=.10)
    return t + .42


# ---------------------------------------------------------------- second half of the film
@move("hotfoot", "snakes round the feet: lifts one foot after the other high off the floor, arms out, eyes on the floor; to = metres he drifts")
def hotfoot(a, t, until=None, per=.24, to=0.0, face="shock", hold=1.5, h=.30):
    x, y = base(a)
    f, e, i = a.foot, end_of(a, until, t + hold), 0
    a.key(t, face=face)
    free(a, t, t + .16, "s", rh=[.56, .46], lh=[-.56, .46])
    n = max(1, int((e - t) / per)); x0 = x
    for i in range(n):
        s = 1 if i % 2 == 0 else -1
        ft, x1 = ("rf" if s > 0 else "lf"), x0 + to * (i + 1) / n
        fx = x1 + s * f * 1.3
        a.to(t, t + per * .45, "out", **{ft: [fx + s * .06, y + h]}, root=[x1, y + .05], hip=[-.05 * s, .02], lean=-.12 * s, tilt=.12 * s, stretch=.05)
        a.to(t + per * .45, t + per * .95, "in", **{ft: [fx, y]}, root=[x1, y], hip=[0, -.03], stretch=-.04)
        a.to(t, t + per * .9, "s", rh=[.56, .46 + .16 * s], lh=[-.56, .46 - .16 * s], look=[.5 * s, -.8, .3])
        a.mark(t + per * .95, "step", fx, y, gain=-9)
        t += per
    return t


@move("leap_up", "one frightened jump onto something: dx along the picture, dy = its height; lands crouched, arms swing")
def leap_up(a, t, dx=.6, dy=.6, T=.36, face="shock"):
    x, y = base(a)
    f = a.foot
    a.key(t, face=face)
    a.to(t, t + .13, "s", hip=[0, -.13], stretch=-.08, crouch=.2)
    free(a, t, t + .13, "s", rh=[.44, -.10], lh=[-.44, -.10])
    u, g = t + .13, dy + .22
    a.to(u, u + T * .62, "out", root=[x + dx * .66, y + g], rf=[x + dx * .7 + f + .06, y + g + .10], lf=[x + dx * .6 - f, y + g + .04], stretch=.08, hip=[0, 0], crouch=0.0)
    free(a, u, u + .16, "s", rh=[.56, .62], lh=[-.56, .62])
    a.to(u + T * .62, u + T, "in", root=[x + dx, y + dy], rf=[x + dx + f, y + dy], lf=[x + dx - f, y + dy])
    a.mark(u + T, "thud", x + dx, y + dy, gain=-12)
    a.to(u + T, u + T + .08, "out", stretch=-.10, hip=[0, -.12], crouch=.2).to(u + T + .08, u + T + .30, "back", stretch=0.0, hip=[0, -.03], crouch=.08)
    return u + T + .30


@move("wobble", "stands on something narrow: arms swing for balance, eyes on the floor below")
def wobble(a, t, until=None, per=.42, face="shock"):
    e, i = end_of(a, until, t + 1.0), 0
    a.key(t, face=face)
    while t < e - .1:
        s = 1 if i % 2 == 0 else -1
        a.to(t, t + per, "s", lean=.13 * s, hip=[-.06 * s, -.03], tilt=-.10 * s, look=[.4 * s, -.9, .3])
        free(a, t, t + per, "s", rh=[.54, .34 + .22 * s], lh=[-.54, .34 - .22 * s])
        t, i = t + per, i + 1
    return t


@move("rowing", "sits and rows: swings forward, pulls back with the whole back; per = seconds a stroke", tool=None)
def rowing(a, t, until=None, per=1.0, h=.72, face="strain"):
    e, i = end_of(a, until, t + 3), 0
    a.key(t, face=face, sit=h)
    while t < e:
        a.to(t, t + per * .45, "s", lean=.26, hip=[.05, -.02], tilt=.06, stretch=-.03)
        a.to(t + per * .45, t + per, "s", lean=-.20, hip=[-.06, .02], tilt=-.08, stretch=.04)
        t += per
    return t


@move("hold_high", "keeps the thing in that hand up in the air, the arm wavers, the knees give with the boat")
def hold_high(a, t, until=None, per=.62, face="worry", up=.92):
    e, i = end_of(a, until, t + 2), 0
    a.key(t, face=face)
    free(a, t, t + .16, "s", rh=[.40, up], lh=[-.52, .34])
    t += .16
    while t < e:
        s = 1 if i % 2 == 0 else -1
        a.to(t, t + per, "s", lean=.09 * s, hip=[-.05 * s, -.04 + .03 * s], tilt=-.07 * s, rh=[.40 + .05 * s, up - .02 * s], lh=[-.52, .34 + .14 * s])
        t, i = t + per, i + 1
    return t


@move("rage", "swells, then stamps with one foot after the other and shakes both fists")
def rage(a, t, until=None, per=.26, face="shout", fists=True, first="angry"):
    x, y = base(a)
    f, i = a.foot, 0
    a.key(t, face=first)
    a.to(t, t + .22, "s", stretch=.10, lean=-.08, hip=[0, .02])
    if fists: free(a, t, t + .20, "s", rh=[.46, .58], lh=[-.46, .58])
    t += .22
    a.key(t, face=face)
    e = end_of(a, until, t + 1.0)
    while t < e - per * .5:
        s = 1 if i % 2 == 0 else -1
        ft = "rf" if s > 0 else "lf"
        a.to(t, t + per * .5, "out", **{ft: [x + s * f * 1.2, y + .20]}, lean=-.09 * s, stretch=.05).to(t + per * .5, t + per * .85, "in", **{ft: [x + s * f, y]}, stretch=-.07)
        a.mark(t + per * .85, "step", x + s * f, y, gain=-5)
        if fists: a.to(t, t + per * .85, "s", rh=[.48, .60 + .13 * s], lh=[-.48, .60 - .13 * s])
        t, i = t + per, i + 1
    a.to(t, t + .15, "s", stretch=0.0, lean=0.0)
    return t + .15


@move("freeze", "stops dead in the middle of a movement and trembles; keeps the pose")
def freeze(a, t, until=None, face="shock", amp=1.0):
    e, i = end_of(a, until, t + .6), 0
    a.key(t, face=face)
    a.to(t, t + .06, "out", stretch=.06, look=[.7, -.1, .3])
    t += .06
    while t < e - .01:
        a.to(t, t + .05, "s", tilt=.022 * amp * (-1) ** i, hip=[.007 * amp * (-1) ** i, 0])
        t, i = t + .05, i + 1
    return e


@move("tiptoe", "walks as if on eggs: knees bent, one toe searches far ahead, the weight follows, a stop; hands stay as they are")
def tiptoe(a, t, to=1.0, per=.42, stride=.34, face="worry"):
    x, y = base(a)
    f = a.foot
    n = max(1, int(round(to / stride)))
    a.key(t, face=face)
    a.to(t, t + .18, "s", crouch=.16, lean=-.12, hip=[-.05, -.05])
    for i in range(n):
        s = 1 if i % 2 == 0 else -1
        ft, x1 = ("rf" if s > 0 else "lf"), x + to / n
        fx = x1 + s * f * .4 + stride * .42
        a.to(t, t + per * .34, "out", **{ft: [fx - .10, y + .27]}).to(t + per * .34, t + per * .66, "s", **{ft: [fx, y]})
        a.mark(t + per * .66, "step", fx, y, gain=-18)
        a.to(t + per * .30, t + per, "s", root=[x1, y])
        a.to(t, t + per * .5, "s", hip=[-.07, -.02], tilt=.05 * s).to(t + per * .5, t + per, "s", hip=[-.02, -.07], tilt=0.0)
        t, x = t + per, x1
    q = "lf" if n % 2 == 1 else "rf"                               # the last foot comes up beside the other
    a.to(t, t + per * .22, "out", **{q: [x + (-f if q == "lf" else f) , y + .10]}).to(t + per * .22, t + per * .40, "in", **{q: [x + (-f if q == "lf" else f), y]})
    return t


@move("lunge", "a hero with a blade: a long step forward and a thrust, back, and again; the blade follows the hand of that side")
def lunge(a, t, times=2, per=.44, face="angry"):
    x, y = base(a)
    f = a.foot
    a.key(t, face=face)
    free(a, t, t + .14, "s", lh=[-.44, .40])
    for i in range(times):
        free(a, t, t + per * .30, "s", rh=[.24, .30])
        a.to(t, t + per * .30, "s", lean=-.12, hip=[-.08, -.03], rf=[x + f + .02, y + .10])
        free(a, t + per * .30, t + per * .50, "in", rh=[.58, .20])
        a.to(t + per * .30, t + per * .50, "in", lean=.26, hip=[.16, -.12], rf=[x + f + .34, y], stretch=.04)
        a.mark(t + per * .5, "step", x + f + .34, y, gain=-6)
        a.to(t + per * .62, t + per, "s", lean=.04, hip=[.06, -.05], stretch=0.0)
        t += per
    return t


@move("roll_laugh", "already on the seat: rocks with laughter, both feet kick, one hand slaps the floor")
def roll_laugh(a, t, until=None, per=.30, face="laugh"):
    x, y = base(a)
    e, i = end_of(a, until, t + 1.4), 0
    a.key(t, face=face)
    while t < e - .05:
        s = 1 if i % 2 == 0 else -1
        a.to(t, t + per, "s", lean=-.14 + .16 * s, tilt=.10 * s, stretch=.03 * s, rf=[x + .48, y + (.24 if s > 0 else .02)], lf=[x + .30, y + (.02 if s > 0 else .24)])
        free(a, t, t + per, "s", rh=[.40, .24 if s > 0 else .02], lh=[-.42, .10])
        if s < 0: a.mark(t + per, "pat", x + .3, y, gain=-14)
        t, i = t + per, i + 1
    return t


@move("shake_out", "holds a sack high with both hands and shakes it empty")
def shake_out(a, t, until=None, per=.17, face="strain"):
    e, i = end_of(a, until, t + 1), 0
    a.key(t, face=face)
    while t < e - .02:
        s = 1 if i % 2 == 0 else -1
        a.to(t, t + per, "s", stretch=.05 * s, lean=-.10 + .03 * s, hip=[-.04, .02 * s], tilt=-.12 + .04 * s)
        t, i = t + per, i + 1
    return t


@move("still", "breathes; the other movement of the picture belongs to somebody else")
def still(a, t, until=None, dur=.4, look=(.3, 0, .5), face=None):
    e = end_of(a, until, t + dur)
    if face: a.key(t, face=face)
    a.to(t, t + .14, "s", look=list(look))
    a.to(t, (t + e) / 2, "s", stretch=.025).to((t + e) / 2, e, "s", stretch=0.0)
    return e


@move("gulp", "sitting: swallows hard, looks down at what stopped before him, then breathes out with a crooked grin")
def gulp(a, t):
    a.to(t, t + .10, "out", stretch=.05, tilt=-.04).to(t + .10, t + .22, "in", stretch=-.05, tilt=.05).to(t + .22, t + .36, "s", stretch=0.0, tilt=0.0)
    a.key(t + .20, face="worry")
    a.to(t + .22, t + .34, "s", look=[-.9, .2, .1])
    a.key(t + .52, face="grin")
    a.to(t + .50, t + .66, "back", stretch=.03, tilt=-.06)
    return t + .7


@move("thrown", "already in the air at h metres, tumbles sideways off a wagon, hits the ground on the seat, slides, sits up and sees what comes")
def thrown(a, t, dx=1.0, h=1.6, T=.62, face="shock"):
    x, y = base(a)
    x1 = x + dx
    s = 1 if dx > 0 else -1
    a.key(t, face=face, rk=0.0, lk=0.0)
    n = 9
    for i in range(n + 1):                                        # a true throw: up a little, then down
        u = i / n
        yy = h * (1 - u) + 1.15 * u * (1 - u)
        q = t + T * u
        kx, ph = x + dx * .8 * u, u * 5.5
        kw = dict(root=[kx, y + yy], rf=[kx + .30 * s + .16 * math.sin(ph), y + yy + .26 + .10 * math.cos(ph)], lf=[kx - .02 * s - .16 * math.sin(ph), y + yy + .20 - .10 * math.cos(ph)], lean=-s * (.15 + .42 * u), sit=.5 + .43 * u, hip=[0, 0],
                  rh=[.52 + .08 * math.sin(ph * 1.7), .55 + .25 * math.sin(ph)], lh=[-.52, .60 + .22 * math.cos(ph)])
        if i == 0: a.key(t, **kw)
        else: a.to(t + T * (i - 1) / n, q, "lin", **kw)
    b = t + T
    a.mark(b, "thud", x1 - .2 * dx, y)
    a.to(b, b + .07, "out", stretch=-.16, lean=-s * .50)
    a.to(b, b + .30, "out", root=[x1, y], rf=[x1 + .46 * s, y + .22], lf=[x1 + .26 * s, y + .12])
    a.to(b + .18, b + .34, "in", rf=[x1 + .46 * s, y + .02], lf=[x1 + .22 * s, y + .02])
    a.to(b + .07, b + .40, "back", stretch=0.0, lean=-s * .16)
    free(a, b, b + .16, "out", rh=[.50, .06], lh=[-.50, .06])
    return b + .42


@move("scoot", "sits on the ground and pushes away backwards with the heels, eyes on the danger")
def scoot(a, t, to=-.6, times=3, per=.34, face="shock"):
    x, y = base(a)
    s = 1 if to > 0 else -1
    a.key(t, face=face, look=[-.8 * s, .2, .2], sit=.93)
    d = to / times
    for i in range(times):
        a.to(t, t + per * .45, "s", lean=s * .10, rh=[.46, .10], lh=[-.46, .10])
        a.to(t + per * .35, t + per * .85, "out", root=[x + d, y], lean=s * .22, stretch=.04)
        a.to(t + per * .5, t + per, "s", rf=[x + d - s * (.34 if i % 2 else .50), y + .02], lf=[x + d - s * (.52 if i % 2 else .30), y + .02], stretch=0.0)
        a.mark(t + per * .6, "step", x + d, y, gain=-14)
        t, x = t + per, x + d
    return t


@move("leap", "runs off an edge and jumps dx metres: push, long flight with split legs, lands on one foot, squash, one saving step")
def leap(a, t, dx=-1.9, h=.42, T=.46, face="strain"):
    x, y = base(a)
    f, s = a.foot, 1 if dx > 0 else -1
    lead, trail = ("rf", "lf") if s > 0 else ("lf", "rf")
    a.key(t, face=face, knee=[s, s], toe=[s, s])
    a.to(t, t + .09, "out", hip=[-.03 * s, -.13], lean=.26 * s, stretch=-.06)
    p, n = t + .09, 8
    for i in range(1, n + 1):
        u = i / n
        yy = 4 * h * u * (1 - u)
        cx = x + dx * u
        a.to(p + T * (i - 1) / n, p + T * u, "lin", root=[cx, y + yy], hip=[0, .02], lean=s * (.24 - .30 * u), stretch=.07 * (1 - u),
             **{lead: [cx + s * (.20 + .34 * math.sin(math.pi * min(1, u * 1.15))) if u < .9 else cx + s * .16, y + yy + .20 * math.sin(math.pi * u)],
                trail: [cx - s * (.46 - .28 * u), y + yy + .30 * math.sin(math.pi * u)]})
    free(a, t, t + .2, "out", rh=[.56, .72], lh=[-.56, .72])
    b, x1 = p + T, x + dx
    a.mark(b, "stomp", x1 + s * .16, y)
    a.to(b, b + .09, "out", hip=[.02 * s, -.24], stretch=-.12, crouch=.26, lean=.22 * s)
    a.to(b, b + .20, "s", root=[x1 + .16 * s, y], **{trail: [x1 + .16 * s - s * f * 1.0, y + .08]})
    a.to(b + .20, b + .28, "in", **{trail: [x1 + .16 * s - s * f, y], lead: [x1 + .16 * s + s * f, y]})
    a.mark(b + .28, "step", x1, y, gain=-9)
    body(a, b + .10, b + .34, "back")
    free(a, b + .06, b + .30, "s", rh=[.40, .34], lh=[-.40, .34])
    return b + .34


@move("heave", "turns a flat brake wheel in front of the belly: the whole body winds, pulls and lets go; the hands are on the wheel by grip=")
def heave(a, t, times=3, per=.52, face="strain", side_=1):
    x, y = base(a)
    f = a.foot
    a.key(t, face=face)
    a.to(t, t + .10, "s", look=[.1, -.7, .5], rf=[x + f + .08, y], lf=[x - f - .08, y], rh=[.40, .34], lh=[-.40, .34])
    for i in range(times):
        a.to(t, t + per * .30, "s", hip=[-.03, -.02], lean=-.08, tilt=-.10, crouch=.06)
        a.to(t + per * .30, t + per * .74, "in", hip=[.03, -.11], lean=.09, tilt=.13, crouch=.26, stretch=-.07)
        a.mark(t + per * .5, "creak", x, y + .9, gain=-6)
        a.to(t + per * .74, t + per, "s", hip=[0, -.02], lean=.02, tilt=0.0, crouch=.04, stretch=0.0)
        t += per
    return t


@move("slide_off", "a foot shoots away on the ice, down on the seat, slides over the edge and is gone; dx = metres to the edge, drop = metres down")
def slide_off(a, t, dx=1.2, drop=3.2, face="shock"):
    x, y = base(a)
    s = 1 if dx > 0 else -1
    lead, trail = ("rf", "lf") if s > 0 else ("lf", "rf")
    a.key(t, face=face)
    a.mark(t, "slip", x + .3 * s, y)
    a.to(t, t + .13, "out", hip=[-.12 * s, -.04], lean=-.40 * s, **{lead: [x + .55 * s, y + .30]})
    free(a, t, t + .12, "out", rh=[.58, .84], lh=[-.58, .84])
    a.to(t + .10, t + .26, "in", root=[x + .18 * s, y], sit=.93, hip=[0, 0], lean=-.30 * s, **{lead: [x + .72 * s, y + .30], trail: [x + .50 * s, y + .22]})
    a.mark(t + .26, "thud", x, y)
    g, n = t + .26, 10
    for i in range(1, n + 1):                                     # slides faster and faster along the roof, then falls
        u = i / n
        cx = x + .18 * s + (dx - .18 * s) * min(1, u / .62) ** 1.5 + s * .5 * max(0, u - .62) / .38
        dy = -.16 * min(1, u / .62) ** 2 - drop * max(0, (u - .62) / .38) ** 2
        ph = u * 9
        a.to(g + .62 * (i - 1) / n, g + .62 * u, "lin", root=[cx, y + dy], lean=-s * (.26 - .5 * max(0, u - .6)),
             **{lead: [cx + .52 * s, y + dy + .20 + .10 * math.sin(ph)], trail: [cx + .36 * s, y + dy + .16 - .10 * math.sin(ph)]},
             rh=[.56, .70 + .2 * math.sin(ph * 1.3)], lh=[-.56, .70 - .2 * math.sin(ph * 1.3)])
    return g + .62


@move("pull_valve", "grabs a tall handle beside him and hauls it back with the whole body; the hand is on it by grip=")
def pull_valve(a, t, wait=.18, face="shout"):
    x, y = base(a)
    f = a.foot
    a.key(t, face="shock")
    a.to(t, t + wait, "out", lean=.20, hip=[.06, -.03], stretch=.04, look=[.8, .1, .2])
    a.key(t + wait, face=face)
    a.to(t + wait, t + wait + .20, "in", lean=-.36, hip=[-.16, -.10], crouch=.16, stretch=-.05, lf=[x - f - .20, y])
    a.mark(t + wait + .18, "clunk", x + .3, y + 1.0)
    a.to(t + wait + .20, t + wait + .42, "back", lean=-.26, hip=[-.12, -.06], crouch=.10, stretch=0.0)
    return t + wait + .42


@move("guffaw", "roars with laughter behind a desk: head back, falls forward, the flat hand slaps the desk at on=, once per slap time (seconds after the start)")
def guffaw(a, t, on=None, slaps=(.5, 1.0), until=2.0):
    a.key(t, face="laugh")
    a.c.setdefault("rt", "")
    a.to(t, t + .18, "out", lean=-.20, tilt=-.16, stretch=.03)
    free(a, t, t + .18, "out", rh=[.40, .36], lh=[-.30, .16])
    e, q, i = t + until, t + .18, 0
    hits = [t + s for s in slaps]
    for h in hits:
        a.to(h - .24, h - .08, "s", lean=-.12, tilt=-.10)
        free(a, h - .24, h - .10, "out", rh=[.44, .62])
        hand(a, h - .10, h, "r", list(on), "in")
        a.to(h - .08, h, "in", lean=.20, tilt=.10, hip=[.03, -.05])
        a.mark(h, "thud", base(a)[0] + .4, .9, gain=-6)
        a.to(h, h + .08, "out", stretch=-.05).to(h + .08, h + .22, "back", stretch=0.0, lean=.10, hip=[0, 0])
    while q < e:                                                  # the belly shakes all the time
        if not any(h - .28 < q < h + .22 for h in hits):
            a.to(q, q + .07, "out", stretch=.028).to(q + .07, q + .14, "in", stretch=-.022)
        q += .15
    return e


@move("loom", "leans far over something towards that side; stab = seconds of jabs with the finger; blow = second at which he blows across his open palm")
def loom(a, t, stab=(.4, .9), blow=1.7, face="shout", lean=.24):
    a.key(t, face=face)
    a.to(t, t + .22, "out", lean=lean, hip=[.10, -.04], look=[.35, -.5, -.2])
    free(a, t, t + .20, "out", lh=[-.34, .10])
    for s in stab:
        free(a, t + s - .16, t + s - .05, "out", rh=[.34, .40])
        a.to(t + s - .05, t + s + .03, "in", rh=[.60, .34], lean=lean + .06)
        a.to(t + s + .03, t + s + .20, "s", rh=[.46, .38], lean=lean)
    b = t + blow
    a.to(b - .42, b - .16, "s", rh=[.40, .50], lean=lean - .14, stretch=.03)
    a.key(b - .20, face="awe")
    a.to(b - .10, b + .08, "in", lean=lean + .08, stretch=-.02)
    a.to(b + .30, b + .46, "s", lean=lean, rh=[.48, .44])
    a.key(b + .34, face="smug")
    return b + .46


@move("cycle", "rides a bicycle: xs = metres along the stage for every frame, ang = angle of the crank in degrees, tilt = degrees the bike is tipped; seat, crank, r = places of the bike in metres")
def cycle(a, t, xs=(), ang=(), tilt=(), seat=(-.19, .80), crank=(-.05, .23), r=.125, z0=0.0, face="grin", hip=.72, faces=()):
    a.key(t, face=face, knee=[1, 1], toe=[1, 1])
    for f, name in faces: a.key(t + f, face=name)
    for i, x in enumerate(xs):
        q = t + i / 30
        b = math.radians(tilt[i] if tilt else 0)
        rot = lambda p: [x + p[0] * math.cos(b) - p[1] * math.sin(b), z0 + p[0] * math.sin(b) + p[1] * math.cos(b)]
        s = rot(seat)
        A = math.radians(ang[i])
        kw = dict(root=[s[0], s[1] - hip], lean=.20 - b * .8,
                  rf=rot([crank[0] + r * math.cos(A) + .03, crank[1] + r * math.sin(A)]), lf=rot([crank[0] - r * math.cos(A) + .03, crank[1] - r * math.sin(A)]))
        a.key(q, **kw) if not i else a.to(q - 1 / 30, q, "lin", **kw)
    return t + len(xs) / 30


@move("turn_sheet", "holds a corner of a turning sheet (part of the scene) with the hand of that side, follows it until off=, then lets go with a swing of the arm")
def turn_sheet(a, t, on=None, off=.8, face="smug"):
    a.c.setdefault("rt", ""); a.c.setdefault("lt", "")
    a.key(t, face=face)
    hand(a, t, t + .12, "l", list(on))
    a.to(t + off * .5, t + off, "s", lean=-.10, stretch=.02)
    free(a, t + off, t + off + .22, "out", lh=[-.44, .52])
    a.to(t + off + .02, t + off + .20, "back", lean=.04, stretch=0.0)
    free(a, t + off + .24, t + off + .44, "s", lh=[-.26, .02])
    return t + off + .44


@move("smash", "swings a sledge in both hands like a pendulum at a low stone in a wall: back behind the legs, forward into the stone, the head jumps back; xs = stage x of the stone's face for every blow (he steps after it), y = height", tool="tool")
def smash(a, t, times=2, x=1.15, xs=None, y=.55, tool="mason_sledge", per=1.12, face="calm", hit="strain"):
    """returns the end; the head meets the stone SMASH_HIT(per) seconds after the start, then every `per` seconds. The hands stay under the shoulders: no arm ever crosses the face"""
    x0, y0 = base(a)
    xs = list(xs or [x] * times)
    L, HF, dh, gap = .86, .225, 321.0, .30                         # haft from the top-end hand to the middle of the head; half the head; direction of the haft at the hit (48 degrees down)
    r = math.radians(dh)

    def low(xr, xf, d, k=0.0):                                     # the top-end hand when the head's face is k metres short of the stone at stage x xf
        cx, cy = x0 + xf - HF * -math.sin(r) - k, y0 + y - HF * math.cos(r) + .4 * k
        return (cx - L * math.cos(math.radians(d)), cy - L * math.sin(math.radians(d)))
    have(a, t, tool)
    a.key(t, knee=[1, -1], toe=[1, -1], face=face)
    step(a, t, "rf", x0 + .26, .14, .05)
    step(a, t + .02, "lf", x0 - .22, .14, .05, mark=None)
    a.grip(t, low(0, xs[0], dh - 4, .04), dh - 4, gap)
    a.to(t, t + .12, rk=1.0, lk=1.0)
    a.to(t, t + .14, look=[.6, .8, -.5], hip=[.05, -.08], lean=.16)
    t += .14
    xr = 0.0
    ts = t                                                         # the second the sledge starts back: after the first blow straight out of the rebound, it never waits on the stone
    for i in range(times):
        k = VARY[i % 6]
        u = per * .45
        adv = xs[i] - xs[0] - xr                                   # the stone has gone deeper: he follows it with two steps while the sledge goes back
        if abs(adv) > .02:
            step(a, t + .02, "rf", x0 + xr + adv + .26, .20, .13)
            a.to(t + .02, t + .32, "s", root=[x0 + xr + adv, y0])
            step(a, t + .24, "lf", x0 + xr + adv - .22, .19, .12)
            xr += adv
        e_ = "out" if ts == t else "s"
        a.swing(ts, t + u, (x0 + xr - .18, y0 + .98), 195 - 4 * k, e_)                     # back like a pendulum: the head hangs behind the legs, the weight on the back foot
        a.to(ts, t + u, e_, hip=[-.10, -.03], lean=-.20 * k, tilt=-.06, stretch=.04, look=[.6, .8, -.4])
        b = t + u + .03
        a.key(b, face=hit)
        a.swing(b, b + .18, low(xr, xs[i], dh), dh, "in")                                  # forward and up into the stone: five frames, faster and faster
        a.to(b, b + .18, "in", hip=[.12, -.13], lean=.23, tilt=.07, stretch=-.10)
        c = b + .18
        a.swing(c, c + .07, low(xr, xs[i], dh - 14, .17), dh - 14, "out")                  # the head jumps back off the stone, the body with it
        a.to(c, c + .08, "out", hip=[.07, -.10], lean=.15, stretch=.06)
        a.key(c + .14, face=face)
        if i < times - 1:
            ts, t = c + .08, t + per
            continue
        a.swing(c + .07, c + .22, low(xr, xs[i], dh - 4, .04), dh - 4, "s")                # after the last blow it hangs ready
        a.to(c + .08, c + .26, "s", hip=[.05, -.08], lean=.16, stretch=0.0, tilt=0.0)
        t = max(c + .26, t + per)
    return t


SMASH_HIT = lambda per: .14 + per * .45 + .03 + .18


@move("march", "marches on the spot (seen from the front on something that carries him): knees up in turn, the body rocks", tool=None)
def march(a, t, until=None, per=.50, lift=.13, face=None):
    x, y = base(a)
    f, i = a.foot, 0
    if face: a.key(t, face=face)
    e = end_of(a, until, t + 2.0)
    while t < e - per * .5:
        s = 1 if i % 2 == 0 else -1
        ft = "rf" if s > 0 else "lf"
        a.to(t, t + per * .45, "out", **{ft: [x + s * f, y + lift]}, hip=[-.012 * s, .018], tilt=.02 * s).to(t + per * .45, t + per * .9, "in", **{ft: [x + s * f, y]}, hip=[0, -.012], tilt=0.0)
        t, i = t + per, i + 1
    return t


@move("stab", "out of spread arms: the right hand pulls back a hand's breadth and shoots out to point (no wind-up across the chest), a jab on every beat (seconds); he looks at the one he shouts at")
def stab(a, t, hold=.6, up=-.12, face=None, beats=(), look=(-.7, -1.0, 0)):
    if face:
        a.key(t, face=face)
    y = .60 + up * .7
    a.key(t + .04, finger=[0])
    a.to(t, t + .06, "out", rh=[.52, y + .07]).to(t + .06, t + .14, "in", rh=[.74 - .25 * abs(up), y])
    a.to(t, t + .14, "in", lean=-.07, hip=[-.03, -.03], look=list(look), stretch=.04)
    e = t + .14 + hold
    for q in beats:
        if t + .18 < q < e - .12:
            a.to(q - .07, q, "out", rh=[.64 - .25 * abs(up), y + .06], stretch=.07).to(q, q + .07, "in", rh=[.76 - .25 * abs(up), y - .01], stretch=-.03)
    a.key(e + .04, finger=[])
    return e


@move("bar_way", "plants himself in front of something with both arms spread wide, chin up; until = how long")
def bar_way(a, t, until=None, face="angry"):
    e = end_of(a, until, t + 1.0)
    a.key(t, face=face)
    a.to(t, t + .10, "out", stretch=-.05, hip=[0, -.05])
    free(a, t, t + .16, "out", rh=[.56, .62], lh=[-.56, .62])
    a.to(t + .10, t + .24, "back", stretch=.07, hip=[0, .01], lean=0.0)
    q, i = t + .3, 0
    while q < e - .2:
        a.to(q, q + .2, "s", rh=[.58, .60 + .03 * (-1) ** i], lh=[-.58, .60 - .03 * (-1) ** i], stretch=.05 + .02 * (-1) ** i)
        q, i = q + .2, i + 1
    return e


@move("peek_out", "bends the knees and looks out through an opening in front, calm; sink = metres the head comes down; until = how long")
def peek_out(a, t, until=None, sink=.24, face="calm", look=(0, 0, -.15), scan=(), then=None):
    """scan = ((seconds after the start, side -1..1, eyes up), ...): the eyes, and a little of the head, go over what lies outside"""
    e = end_of(a, until, t + 1.2)
    a.key(t, face=face)
    a.to(t, t + .30, "s", crouch=round(sink / .26, 3), hip=[0, -sink * .15], lean=0.0, look=list(look))
    a.to(t + .30, t + .42, "back", stretch=.02)
    if scan:
        for dt, sd, up in scan:
            a.to(t + dt, t + dt + .11, "s", look=[look[0] + .22 * sd, .95 * sd, up], hip=[.02 * sd, -sink * .15])
        if then:                                                   # what he has seen shows on his face
            a.key(t + scan[-1][0] + .16, face=then)
            a.to(t + scan[-1][0] + .12, t + scan[-1][0] + .26, "back", stretch=.035)
    else:
        a.to(t + .55, t + .75, "s", look=[look[0] + .25, .3, look[2]])
        a.to(t + .95, t + 1.15, "s", look=[look[0] - .15, .2, look[2] + .1])
    return e


@move("spot_below", "at a parapet: bends over it and stares down at something at the foot of the wall (dx = how far to our right it lies, -1..1); then the head whips to the comrade (mate = 1: on our right, -1: on our left), he calls and waves him over with the free hand; then he stares down again")
def spot_below(a, t, hold=.55, call=.55, until=None, face="shock", mate=-1, dx=-.2):
    dn = dict(look=[.5 * dx, .9 * dx, -1.0], tilt=.20, hip=[.03 * dx, -.10], stretch=-.04, lean=.05 * dx)
    hand = "lh" if mate < 0 else "rh"
    a.to(t, t + .07, "out", look=[a.c["look"][0], .9 * dx, -1.0])                      # the eyes go first
    a.to(t + .06, t + .22, "s", **dn)
    a.key(t + .15, face=face)
    e = t + .22 + hold
    a.to(e - .10, e, "in", stretch=-.06)                                              # a dip before the turn
    a.to(e, e + .12, "out", look=[.50 * mate, .95 * mate, .05], tilt=-.05, lean=.04 * mate, hip=[.02 * mate, .0], stretch=.05)   # a small turn of the head, the eyes do the rest: the gap he stands in is narrow
    a.key(e + .05, face="shout")
    free_ = hand not in a.held()
    if free_:
        free(a, e, e + .06, "out", **{hand: [.66 * mate, .38]})                        # out first, then up: the hand never passes the cheek
        a.to(e + .06, e + .15, "s", **{hand: [.60 * mate, 1.02]})                       # the arm goes up over the stone beside him: it must be seen
        q = e + .15
        while q < e + .12 + call - .20:                                               # come here, come here
            a.to(q, q + .10, "in", **{hand: [.44 * mate, .88]}).to(q + .10, q + .22, "out", **{hand: [.60 * mate, 1.02]})
            q += .24
    e2 = e + .12 + call
    a.to(e2, e2 + .16, "s", **dn)
    a.key(e2 + .08, face=face)
    if free_:
        free(a, e2, e2 + .18, "s", **{hand: [.30 * mate, .32]})
    return end_of(a, until, e2 + .18)


@move("see_far", "something huge shows far out in front: a dip, then the head snaps to the front, the body pulls up and back and the eyes go wide; he stays so and sinks slowly, one swallow; until = how long")
def see_far(a, t, until=None, face="shock", up=.10, gulp=.55):
    e = end_of(a, until, t + 1.0)
    a.to(t, t + .05, "in", stretch=-.05, hip=[0, -.04])
    a.to(t + .05, t + .13, "out", look=[0, 0, up], tilt=0.0, lean=0.0, hip=[0, .035], stretch=.09)
    a.key(t + .08, face=face)
    for h, sx in (("lh", -1), ("rh", 1)):
        if h not in a.held():
            free(a, t + .05, t + .16, "out", **{h: [.40 * sx, .46]})                   # the free hand comes up, open
            a.to(t + .30, t + .55, "s", **{h: [.33 * sx, .34]})                        # and comes down on the parapet
    a.to(t + .13, t + .32, "back", stretch=.04, hip=[0, .012])
    q = t + gulp
    if q + .3 < e:                                                                    # he swallows
        a.to(q, q + .09, "in", stretch=.0, hip=[0, -.02], look=[0, 0, up - .12]).to(q + .09, q + .26, "s", stretch=.03, hip=[0, .008], look=[0, 0, up])
        q += .26
    if q < e - .05:
        a.to(q, e, "s", stretch=.015, hip=[0, -.012])                                 # he sinks behind the stone, slowly
    return e


@move("keys", "own keys in order of time: ks = [(from, to, ease, {channel: value}), ...] in seconds of the scene; a face in the dict is set when its key arrives")
def keys(a, t, ks=()):
    e = t
    for t0, t1, ease, ch in ks:
        ch = dict(ch)
        f, b = ch.pop("face", None), ch.pop("bend", None)
        if b: a.key(t0, bend=b)
        if ch: a.to(t0, t1, ease, **ch)
        if f: a.key(t1, face=f)
        e = max(e, t1)
    return e


@move("long_step", "one long step towards our right (d > 0) or left with the whole body behind it; the other foot is drawn after")
def long_step(a, t, d=.37, dur=.20):
    x, y = base(a)
    s = 1 if d > 0 else -1
    lead, trail = ("rf", "lf") if s > 0 else ("lf", "rf")
    t1 = step(a, t, lead, x + d + s * a.foot, dur, .08, gain=-7)
    a.to(t + .02, t1 + .04, "out", root=[x + d, y])
    return step(a, t1 + .06, trail, x + d - s * a.foot, .17, .05, gain=-12)


@move("heave_pipe", "grips the end of a pipe that lies beside him at belly height (it passes behind him) with both fists and heaves it up twice with his whole body, feet planted; then it is pressed down again: it jerks him down, he lets go and shakes his stung hands. part = its name, r / l = points on it for the fist on our right / left; h1, h2 = when he heaves, snap = when it is pressed down (seconds of the scene); side = -1: it is on our left of him. No knee bend and no sunk hips: he wears a long robe, its hem would go into the ground")
def heave_pipe(a, t, part="", r=(0, .02, 0), l=(-.17, .02, 0), h1=.2, h2=.7, snap=1.25, side=-1):
    a.key(t, face="angry")
    a.to(t, t + .12, "out", look=[.5 * side, .8 * side, -.6], tilt=.10, stretch=-.04, lean=.05 * side)                    # down to it
    a.key(t, bend=[3, 3])                                                                                                  # elbows down and out, whatever the height of the pipe
    hand(a, t, t + .13, "r", [part, *r], "out")
    hand(a, t + .02, t + .15, "l", [part, *l], "out")
    for i, h in enumerate((h1, h2)):
        a.to(h - .13, h, "in", stretch=-.08, tilt=.14, lean=.06 * side)                                                    # he gathers himself over it
        a.key(h + .02, face="strain")
        a.to(h, h + .28, "out", hip=[.01 * side, .03 + .02 * i], stretch=.08 + .04 * i, tilt=-.10, lean=.02 * side, look=[.2 * side, .3 * side, .5])      # and up with all he has, on his toes, the head back
        if not i:
            a.to(h + .30, h + .44, "s", hip=[0, 0], stretch=-.02, tilt=.05, lean=.05 * side)                               # a breath
    a.to(snap - .16, snap, "s", stretch=.14, tilt=-.12)
    a.key(snap + .02, face="shock")
    a.to(snap, snap + .08, "in", hip=[0, 0], stretch=-.10, tilt=.15, lean=.08 * side, look=[.5 * side, .8 * side, -.8])    # it goes down and takes him along
    free(a, snap + .11, snap + .19, "out", rh=[.42, .30], lh=[-.50, .34])                                                  # he lets go: out first, then up, so that no hand crosses his face
    a.to(snap + .19, snap + .27, "s", rh=[.46, .74], lh=[-.46, .72])
    a.to(snap + .11, snap + .30, "back", stretch=.05, tilt=-.04, lean=-.03 * side)
    q = snap + .28
    for k in range(3):                                                                                                      # the hands sting: he shakes them
        a.to(q, q + .07, "s", rh=[.52, .62], lh=[-.40, .82]).to(q + .07, q + .14, "s", rh=[.42, .84], lh=[-.52, .60])
        q += .14
    a.to(q, q + .10, "s", stretch=0.0, lean=0.0, tilt=0.0, look=[.6 * side, .9 * side, 0])
    a.key(q + .10, bend=[1, 1])
    return q + .10


@move("hop", "a jump of rage in a long robe: he gathers himself without sinking (no knee bend: the hem would go into the ground), goes up with both fists over his head and lands")
def hop(a, t, h=.14, face="shout"):
    x, y = base(a)
    f = a.foot
    a.key(t, face="angry")
    a.to(t, t + .10, "in", stretch=-.09, tilt=.08)
    free(a, t, t + .12, "s", rh=[.46, .50], lh=[-.46, .50])
    up, top, dn = t + .10, t + .26, t + .40
    a.key(up + .02, face=face)
    a.to(up, top, "out", root=[x, y + h], stretch=.08, tilt=-.08, rf=[x + f + .03, y + h + .05], lf=[x - f - .03, y + h + .05])
    a.to(t + .12, top, "out", rh=[.48, .98], lh=[-.48, .98])
    a.to(top, dn, "in", root=[x, y], stretch=0.0, rf=[x + f, y], lf=[x - f, y])
    a.mark(dn, "step", x, y, gain=-8)
    a.to(dn, dn + .07, "out", stretch=-.07, tilt=.06, rh=[.46, .62], lh=[-.46, .62])
    a.to(dn + .07, dn + .20, "back", stretch=0.0, tilt=0.0)
    return dn + .20


@move("grab", "one hand or both go to points of a moving thing and stay on them; r / l = [part, x, y, z]; until = when they let go (None = never)")
def grab(a, t, r=None, l=None, dur=.14, until=None, face=None, low=.10):
    if face: a.key(t, face=face)
    a.key(t, bend=[4, 4])
    if r: hand(a, t, t + dur, "r", list(r), "out")
    if l: hand(a, t + .02, t + .02 + dur, "l", list(l), "out")
    if until is None: return t + dur + .02
    e = end_of(a, until, until)
    a.key(e, bend=[1, 1])
    if r: free(a, e, e + .16, "s", rh=[.40, .18 + low])
    if l: free(a, e, e + .16, "s", lh=[-.40, .18 + low])
    return e + .16


@move("refuse", "folds his arms before his chest, turns the head away and lifts the chin; until = how long")
def refuse(a, t, until=None, side=-1, face="deadpan"):
    e = end_of(a, until, t + 1.0)
    a.to(t, t + .10, "in", stretch=-.05, tilt=.04)
    free(a, t, t + .10, "s", rh=[.42, .22], lh=[-.42, .22])
    a.to(t + .10, t + .24, "out", rh=[-.16, .30], lh=[.16, .24], stretch=.05)
    a.to(t + .12, t + .30, "back", look=[.55 * side, .95 * side, .25], tilt=-.05 * side, lean=.03 * side)
    a.key(t + .14, face=face)
    if t + .9 < e: a.to(t + .60, e, "s", stretch=.02)
    return e


@move("whisper", "leans over to the man on that side, a hand beside the mouth, and says something short; at = the lean, until = how long")
def whisper(a, t, until=None, side=1, face="smug"):
    e = end_of(a, until, t + 1.4)
    h, sx = ("rh", 1) if side > 0 else ("lh", -1)
    a.to(t, t + .10, "in", stretch=-.03)
    free(a, t, t + .14, "s", **{h: [.50 * sx, .40]})
    a.to(t + .06, t + .34, "s", lean=.24 * sx, hip=[.10 * sx, -.02], look=[.6 * sx, .9 * sx, .05], tilt=.05 * sx)
    a.to(t + .14, t + .34, "out", **{h: [.44 * sx, .82]})
    q, i = t + .40, 0
    while q < e - .10:
        a.key(q, face=("shout", face)[i % 2] if i < 5 else face)
        a.to(q, q + .13, "s", tilt=(.05 + (.03 if i % 2 == 0 else 0)) * sx)
        q, i = q + .13, i + 1
    a.key(e, face=face)
    return e
