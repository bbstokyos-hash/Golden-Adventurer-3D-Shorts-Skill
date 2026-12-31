"""The light list of the old one-rail railway (railcountry, stationbog, seasideend, monorail, raildress) and of the solid animals: read without loading them."""

PLACES = {"hillstation": "railcountry.hillstation", "bog": "railcountry.bog", "cowline": "railcountry.cowline", "seasidehalt": "railcountry.seasidehalt"}

ABOUT = {
    "hillstation": "a small country station on a one-rail railway: planked platform, stone house, goods shed, water tower, cobbled yard, thatched cottage behind a gate, town and church behind. "
                   "Look railmorning. Setting sign = the name on the boards",
    "bog": "the open line through a peat bog: turf banks, dark pools, heather, gorse, a road with a double drawbridge at x = 20, two panniers for a pack animal. Look railnoon",
    "cowline": "the bog line with eleven flat wagons wg0..10 in a row, for a long joke with many animals. Look railnoon",
    "seasidehalt": "the end of the line at the sea: platform, engine shed, headland with a ruined castle, beach with bathing boxes, deckchairs, breaking waves. Look seabright or seagold. Setting sign",
}

UNDERFOOT = {}

THINGS = {
    'monorail.line(S, x0, x1, detail=None)': "the rail on its A-shaped trestles; after monorail.mats(S)",
    'monorail.engine(S, name="en", x=0, dirn=1)': "a steam engine that sits astride the rail with two boilers; monorail.run(name, keys) writes keys that turn wheels and rods",
    'monorail.coach(S, name, x)': "a coach with two rows of seats back to back; monorail.passenger(who, side, k) = place and pose of a passenger",
    'monorail.flat(S, name="wg", x=0, hay=True)': "a flat wagon with a bay on each side of the rail; monorail.lean_keys(name, keys) = a lean that settles",
    'monorail.piano(S, name="pn", at=(0, 0, 0), yaw=0, parent=None, w=1.04)': "an upright piano with keys, candle holders and straps",
    'raildress.dress_flat(S, name="wg", full=True)': "worn paint, lanterns, chains and springs for the flat wagon; raildress.dress_coach(S) for the coach; raildress.paint(S) after monorail.mats(S)",
    'stationbog.cottage(S, at, yaw=0, w=7.4, d=4.4, h=2.25, seed=1)': "a thatched white cottage; after stationbog.mats(S)",
    'stationbog.town_house(S, at, yaw=0, w=7, d=6, floors=2, col="#efe0c2", seed=1)': "a painted town house with slate roof",
    'stationbog.church(S, at, yaw=0, k=1.0)': "a small stone church with tower",
    'stationbog.cart(S, at, yaw=0, load="turf", node=None, tilt=0)': "a two-wheeled farm cart, loaded",
    'stationbog.turf_stack(S, at, yaw=0, L_=3.0, w=1.3, h=1.35, seed=1)': "a stack of cut peat",
    'stationbog.haystack(S, at, r0=1.5, h=2.4, seed=1)': "a round haystack",
    'stationbog.drywall(S, path, h=1.05, w=.52, seed=1)': "a dry stone wall along a path, mossy",
    'stationbog.gorse(S, at, a=1.0, seed=1)': "a gorse bush in flower",
    'stationbog.bridge(S, x=20)': "a double drawbridge over the rail; stationbog.bridge_keys(moves) opens and shuts it",
    'stationbog.basket(S, at, r=.27, seed=1)': "a hanging flower basket; also lamp, churn, trunk, trolley",
    'seasideend.bathing_box(S, at, yaw, c1, c2="white", door=1)': "a striped bathing box on wheels; after seasideend.mats(S)",
    'seasideend.tent(S, at, c1, c2="white", r0=1.45, h=2.7)': "a round striped beach tent; also deckchair, parasol",
    'seasideend.castle(S, at, yaw=14)': "a ruined tower on a headland",
}


def looks(add, derive):
    derive("railmorning", "day", sky=dict(top="#1a5fc4", mid="#58a6ee", low="#e6eee8", cloud="#fffaf0", tall=.80, wisps=.6, cover=.32, belly="#c9a8d2"),
           grade=dict(sat=1.14, warm=.020), sun=(222, 45), sunc="#ffecc8", key=3.75, fill=.98, shade="#8aa6f2", haze=("#dfe4e0", .0030))
    derive("railnoon", "day", sky=dict(top="#0d4cc0", mid="#3f97ee", low="#d6ebf4", tall=.92, wisps=.7, cover=.42, belly="#b3a6dc"),
           grade=dict(sat=1.14, warm=.010), sun=(208, 47), sunc="#fff1d2", key=3.7, haze=("#c6dff0", .0034))
    derive("seabright", "day", sky=dict(top="#0d4cc2", mid="#3d95ee", low="#d9eef5", tall=.62, wisps=.6, cover=.36, cloud="#efeae0", belly="#b3a8de"), grade=dict(sat=1.17, warm=.016),
           sun=(142, 43), sunc="#fff0d0", key=3.35, haze=("#c6e2f0", .0030))
    derive("seagold", "sunset", sky=dict(top="#4a74c4", mid="#dda6b0", low="#ffc890", cloud="#ffdcc0", shade="#a97fb0", glow="#ffe0ae", cover=.42, wisps=.7), grade=dict(sat=1.14, warm=.008),
           sun=(38, 17), sunc="#ffdcae", key=4.3, fill=2.35, shade="#c3b6e4", haze=("#f8cc9c", .0032), glare=.26, lamps=.5)
