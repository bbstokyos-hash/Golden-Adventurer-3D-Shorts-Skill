"""A dig site in deep snow with a buried snow car, and a frozen living room by lamp light (snowpit.py)."""
PLACES = {'snowpit': 'snowpit.snowpit', 'snowcabin': 'snowpit.snowcabin'}
ABOUT = {
    'snowpit': "a pit 10 m wide and 7 m deep cut into a polar snow plain by a bulldozer: layered snow walls, a ramp, a giant snow car buried in the end wall, tools, "
               "a loaded sledge and a tracked carrier on the rim, far mountains. Looks: polarclear (its own), and every outdoor look such as polar, polargold, polargrey. "
               "Moving parts: dozer (+ dozer_blade, dozer_sprocket, dozer_idler, dozer_lv1, dozer_lv2, dozer_flap), heap, slab, crust0..3, crustmess, frost_u0..8, frost_l0..8, flag, "
               "the car sc with its own parts. Ground: snowpit.ground. Settings: car (false = a plain dig site), dozer, dozer_color, dozer_number, dozer_fuel, stores, flags, marker, flag, trail_flag, carrier, far, clouds",
    'snowcabin': "the living room inside a big old vehicle, frozen as it was left: curved riveted steel walls, bunks, a table with magazines, cards and mugs, a stove, shelves of tins, "
                 "coats and boots, round windows packed with snow, an open door with daylight, frost and icicles on everything. Looks: cabinlamp (cold blue room), indoor. "
                 "Moving parts: magazine, stool_r, stool_l. Settings: leave_out, print (every printed word), wall, lantern",
}
UNDERFOOT = {'snowpit': 'snow'}
THINGS = {
    "snowpit.pit(S, depth=7.0, half=5.0, z0=-7.0, z1=7.0, ramp=28.0, heaps=None, bay=None, groove=None)": "the whole ground of a dig site: a pit cut into deep snow (layered walls, churned floor, a ramp up to the surface) and the snow plain round it; floor y = 0, surface y = depth",
    "snowpit.pit_height(x, z, depth=7.0, half=5.0, z0=-7.0, z1=7.0, ramp=28.0, heaps=None)": "the height of that ground at any point; wrap it in a function of your places.py and give that to S.land",
    "snowpit.bulldozer(S, name='dozer', at=(0, 0, 0), yaw=0, snow=True, color=None, number='No 4', fuel='DIESEL')": "an old crawler bulldozer with a glazed cab, 5.7 m long, 3.7 m wide, 3.2 m high; moving blade, wheels, levers and exhaust lid; a driver rides on it",
    "snowpit.carrier(S, at=(0, 0, 0), yaw=0, name=None, mat='lt_orange')": "a small tracked snow carrier with a canvas top, 3.6 m long, 2.2 m wide, 1.8 m high; for the middle distance",
    "snowpit.sledge(S, L=3.2, w=.62, load=True, at=(0, 0, 0), yaw=0)": "a hand-hauled wooden sledge, loaded with three fuel drums and a crate under lashings (or empty)",
    "snowpit.drum(S, at, rot=(0, 0, 0), mat='lt_red', band='lt_frost')": "a 200 litre fuel drum 0.88 m tall with a painted band; rot = (90, yaw, 0) lays it down",
    "snowpit.jerrycan(S, at, yaw=0, mat='lt_olive')": "a fuel can with spout and handle, 0.54 m tall",
    "snowpit.shovel(S, at, rot=(0, 0, 0))": "a shovel 1.3 m long standing with its blade in the snow",
    "snowpit.ladder(S, at, h=7.7, yaw=0, lean=-11.5)": "a wooden ladder h metres long leaning against a wall",
    "snowpit.bamboo(S, a, b, r=.028, mat='lt_bamboo')": "a bamboo pole with its knots between two points",
    "snowpit.trail_flag(S, at, h=2.5, lean=(4, 0, -5), seed=1, mat='lt_flag')": "a small flag on a bamboo stick, as they mark a trail over snow",
    "snowpit.blocks(S, pts, seed=1, size=(.2, .7), mat='lt_block', node=None, flat=.6)": "broken slabs and blocks of hard snow lying on the given points",
    "snowpit.slab(S, poly, w, at=(0, 0, 0), rot=(0, 0, 0), seed=1, node=None, mat='lt_strata')": "one slab of old layered snow with chipped edges; hang it on a moving part to let it break off",
    "snowpit.icicles(S, a, b, n, seed=1, long=(.10, .40), w=1.0, mat='icicle')": "a row of n icicles hanging between two points",
    "snowpit.rime(S, pts, seed=1, size=(.012, .035), mat='lt_frost')": "frost crystals standing on the given points",
    "snowpit.bunks(S, at=(0, 0, 0), yaw=0, magazine=None)": "two frozen bunks one above the other, 2.05 m long, 0.9 deep, 1.65 high, with blankets, a ladder and a trunk; magazine = name of a magazine to lift",
    "snowpit.table(S, at=(0, 0, 0), yaw=0, things=True, stools=('stool_r', 'stool_l'), lit=False)": "a table 1.10 x 0.68 x 0.75 m as it was left: magazines, mugs, lantern, ashtray, cards; two stools as moving parts",
    "snowpit.stool(S, at=(0, 0, 0), yaw=0, name=None)": "a round wooden stool on iron legs, 0.49 m high",
    "snowpit.stove(S, at=(0, 0, 0), yaw=0, pipe=2.3)": "a round cast-iron stove with kettle, pipe up to the ceiling, coal bucket and poker, all cold and frosted",
    "snowpit.shelf(S, at=(0, 0, 0), yaw=0, row=0)": "a wall shelf 0.64 m wide with tins (row 0) or tins, a jar and books (row 1)",
    "snowpit.lantern(S, at=(0, 0, 0), yaw=0, lit=False)": "a storm lantern 0.36 m tall; lit = it burns and lights 4.5 m round itself",
    "snowpit.mug(S, at=(0, 0, 0), yaw=0, mat='lt_enamel', full=True)": "an enamel mug with frozen coffee",
    "snowpit.tin(S, at=(0, 0, 0), label=0, turn=0)": "a food tin with one of eight paper labels",
    "snowpit.magazine(S, at=(0, 0, 0), yaw=0, cover=0, name=None)": "a closed magazine lying cover up (three covers); name = a moving part a hand can lift",
    "snowpit.open_magazine(S, at=(0, 0, 0), yaw=0, pages=0)": "a magazine lying open (two spreads)",
    "snowpit.parka(S, at=(0, 0, 0), yaw=0, mat='lt_parka_a', seed=1)": "a fur-edged parka hanging from a hook at `at`",
    "snowpit.boot(S, at=(0, 0, 0), yaw=0, lie=False)": "one fur-topped leather boot, standing or fallen over",
    "snowpit.porthole(S, at=(0, 0, 0), yaw=0, lean=0, seed=1, light=True)": "a round brass window 0.46 m across, packed with snow outside, glowing blue",
}


def looks(add, derive):
    # a clear polar day: the sun stands 32 degrees high behind the camera and a little to its right, so it shines down the length of the pit; deep blue sky, no cloud
    add("polarclear", dict(sun=(169, 32), sunc="#ffe4bc", key=3.0, fill=.82, shade="#a6b6dc", pshade="#97a6da", people=(.26, .36), haze=("#cbdaf0", .0016), figure="#fbfaf6", glare=.18,
                                 sky=dict(top="#1650b4", mid="#5a98de", low="#dfe8f2", cloud="#fff4e6", shade="#a8b2ce", cover=.0),
                                 grade=dict(contrast=1.10, sat=1.20, warm=.012, vignette=.50, bloom=.22, clarity=.24, sharp=.40, lo="#14204a", hi="#ffecc8", tone=.10)), 0)
    # a dark blue cold room: cold daylight falls in through a door or window; a warm lamp is added by a shot's "key" or "lights", or by a lit lantern
    add("cabinlamp", dict(sun=(-104, 33), sunc="#d6e6ff", key=2.3, fill=.70, shade="#6f8ee0", pshade="#6a78c8", people=(.55, .5), haze=("#1e2c58", .010), figure="#e6ecff", glare=.08,
                                sky=dict(top="#16306a", mid="#3a62a4", low="#b8cdea", cover=.0),
                                grade=dict(contrast=1.08, sat=1.16, warm=.0, vignette=.56, bloom=.55, clarity=.22, sharp=.40, lo="#0c1652", hi="#ffd294", tone=.14)), 0)
