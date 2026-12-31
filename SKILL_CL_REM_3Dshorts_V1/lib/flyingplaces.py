"""Places of a flying story: the sky with two fighters, the airfield, the test shed, the race track, the coaster at the sea and the inside of an engine.

highsky     inside heaped clouds over a green coast, summer: fighter "fighter" at the origin, nose to +x, "raider" behind it, far ones f0.. and r0.. parked at y -400. Looks highday, highmorn
highgold    the same with other clouds and another land. Look highgold
engineshed  a tilting test stand with a V12, instruments, bench, tool bag, a motorbike "bike". Look indoor
bankedtrack a banked race track with stands, paddock, speed board, bikes "bike", rival0, rival1. Look field
fighterfield a grass airfield: six bays for fighters along z -4..-8, a service track, a country lane, a wood, a gate. Looks field, fieldmorn, fieldgold, fieldgrey
seacoaster  a wooden roller coaster over a funfair and the sea. Look pier
engineinside a cutaway carburettor as big as a room; the fuel is a real fluid film. Look indoor

Settings ("setup" of the place): fighterfield: only = list of "line", "open", "wood", "gate" (builds only the near things of these parts, faster), planes = {"2": "fighter"} which bays hold a detailed plane and its
node name, cowls = [2] bays whose plane has its engine open, bike = true, board = the two words on the sign at the gate. highsky: far = [3, 2] raiders and fighters far off.
Flying: the planes stay near the origin and the land and the clouds move (parts land, cl_near, cl_mid, cl_far, cl_low, cl_wall, cl_wisps). Things near the lens should cross about half the picture
width a second, or the flight looks like standing still. The plane is never quite still: small roll and pitch, and it answers to its engine: a cough = a nod of 2 to 4 degrees and a drop.
The propeller: <node>_disc is the running disc, _blur1 and _blur2 the steps down to standing blades. Exhaust flames: warbirds.fire_keys and burst_keys; keep the long flame's shape and change its length a little.
"""
import bankedtrack as TK
import engineinside as CB
import engineshed as SH
import racebike as RB
import warbirds as WB


def _planes(S, far):
    WB.fighter(S, node="fighter", hood="open")
    WB.raider(S, at=(13, 2.2, 5), node="raider")
    for i in range(far[0]):
        WB.raider(S, at=(0, -400 - 20 * i, 0), node=f"r{i}", far=True)
    for i in range(far[1]):
        WB.fighter(S, at=(0, -400 - 20 * i, 40), node=f"f{i}", far=True)


def highsky(S):
    import skyland
    skyland.sky(S)
    _planes(S, S.opt.get("far", (3, 2)))


def highgold(S):
    import skyland
    skyland.sky_golden(S)
    _planes(S, S.opt.get("far", (0, 0)))


def engineshed(S):
    SH.engineshed(S)
    RB.racebike(S, (5.45, 0, 1.05), 0, "bike", bags=True)
    CB.thimble(S, (0, -60, 0), (0, 0, 0), .115, "thim")               # drawn bigger than life, so that the hole can be seen


def bankedtrack(S):
    TK.bankedtrack(S)
    RB.racebike(S, (-3, 0, -17), 0, "bike", stand=True)
    S.node("spanner", (0, -60, 0), (0, 0, 0))                          # for a hand: grip at its own zero
    for m, _ in SH._spanner(.34, .031):
        S.add(m.move((0, .205, 0), scale=(1, 1, 1.35)), "nt_steel", node="spanner")
    RB.racebike(S, (0, -60, 0), 0, "rival0", far=True, number="3", color="#2f6f9f")
    RB.racebike(S, (0, -60, 0), 0, "rival1", far=True, number="12", color="#2f7f4a")


def fighterfield(S):
    import fighterfield as F
    real = {int(k): v for k, v in S.opt.get("planes", {"2": "fighter"}).items()}
    only = S.opt.get("only") or ("line", "open", "wood", "gate")
    F.fighterfield(S)
    if "line" in only:
        for k in range(6):
            if k in real:
                WB.parked(S, S.spots[f"bay{k}"]["at"], F.BAY_YAW, real[k], cowl="open" if k in S.opt.get("cowls", ()) else "shut", hood="open")
            else:
                F.stand_in(S, k)
    if S.opt.get("bike", True):
        RB.racebike(S, (0, 0, 12.25), 0, "bike", bags=True)


def seacoaster(S):
    import coaster
    coaster.seacoaster(S)


def engineinside(S):
    CB.engineinside(S)
