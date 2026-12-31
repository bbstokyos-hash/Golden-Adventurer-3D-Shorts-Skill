"""The light list of what tradingpost.py and skiplane.py offer: read without loading them."""

PLACES = {"tradingpost": "tradingpost.tradingpost", "gallery": "tradingpost.gallery"}

ABOUT = {
    "tradingpost": "a snowy trading post in the far north: log post with icicles, two ribbed metal ski planes, an open workshop where a wooden propeller is made, a glue fire, spruce forest, a frozen river with a "
                   "stern-wheel boat in the ice (or broken floes in the thaw). Looks northday, northgold, northgrey. Settings: sign, planes, without",
    "gallery": "a quiet gallery wall with a propeller on brass brackets, a rope, frames and a bench. Look indoor. Settings: exhibit, plaque",
}

UNDERFOOT = {"tradingpost": "snow"}

THINGS = {
    # ---- planes (skiplane.py; its top tells how they move)
    'skiplane.skiplane(S, node="plane", at=(0, 0, 0), yaw=0, pitch=11, trim="blue", name="", reg="", prop="F")': "a ribbed metal ski plane, span 11.1 m, open cockpit, engine with copper pipes; propeller, skis and the whole plane move; trim blue or red, your letters on it",
    'skiplane.propeller("handmade")': "a propeller, 2.8 m: handmade (pale glued oak) or factory (dark, brass tips); hang it on a part with skiplane.put(S, parts, node, at, rot)",
    'skiplane.ski(S, node)': "one wooden plane ski with trestle and cords",
    # ---- buildings and boat (after tradingpost.mats(S))
    'tradingpost.log_house(S, at, yaw, w=9, d=6, h=3, door=0, wins=(-2.7, 2.7), porch=True, chimney=True, seed=1)': "a log building with a snow-loaded roof, icicles, a plank door, lit windows; returns the group and its heights",
    'tradingpost.church(S, at, yaw=0)': "a small white church for the distance",
    'tradingpost.steamer(S, at, yaw=0, L=27)': "a stern-wheel river boat frozen in: two decks, wheelhouse, two funnels, paddle wheel, ice pushed up round the hull",
    'tradingpost.workshop(S, at, yaw)': "two sawhorses and every stage of a wooden propeller: boards, glued block in clamps, drawn outline, hewn, finished, heaps of shavings; bench_keys() shows them",
    'tradingpost.tools(S)': "loose tools as moving parts: carpenter's plane, wrench, pencil, brush, ladle, account book; strokes() moves the plane",
    'tradingpost.glue_fire(S, at, yaw=0)': "a cooking fire with a tripod, a black pot of glue, hides and hooves beside it",
    'tradingpost.balance(S, at, yaw=0)': "a stand with a steel rod on which a propeller shows its heavier blade",
    'tradingpost.stand(S, "standA")': "two crates and a plank to stand on at a plane's nose",
    # ---- things in a yard: the first setting is a group, g = tradingpost.Grp(S, at, yaw)
    'tradingpost.Grp(S, at, yaw=0, node=None)': "a group of shapes built in its own metres and then stood somewhere, or hung on a moving part; g.world(p) gives a point in the world",
    'tradingpost.barrel(g, at, s=1.0, snow=True)': "a barrel with a cap of snow",
    'tradingpost.firewood(g, at, rows=4, cols=9, L=.8)': "stacked split logs under snow",
    'tradingpost.bales(g, at, n=3)': "corded bales of fur",
    'tradingpost.snowshoes(g, at, rot)': "a pair of snowshoes to hang on a wall",
    'tradingpost.toboggan(g, at, rot, L=2.6)': "a freight toboggan of thin oak boards",
    'tradingpost.board_stack(g, at, n=9, L=3.0)': "a stack of sawn oak boards on two bearers",
    'tradingpost.hide_frame(g, at, yaw=0)': "a hide laced into a pole frame to dry",
    'tradingpost.antlers(g, at, s=1.0, rot=(0, 0, 0))': "broad antlers for a wall",
    'tradingpost.sign(g, at, "WORDS", w=2.8, h=.62)': "a solid painted board on two posts, lettered on both faces, snow on top",
    'tradingpost.icicles(g, a, b, n)': "a row of icicles between two points",
    'tradingpost.snowcap(g, w, d, at, th=.22)': "a pillow of snow on something flat",
    'tradingpost.mounds(S, pts, seed)': "broad, low snow drifts that run into the ground without a step",
}


def looks(add, derive):
    # a cold, clear day: warm sun from the right, blue shadows on snow that is darker than white, so the sun has room
    add("northday", dict(sun=(118, 29), sunc="#ffe6c0", key=3.0, fill=.78, shade="#a8b4d2", pshade="#97a6da", people=(.26, .36), haze=("#d6deea", .0034), figure="#fbfaf6", glare=.22,
                         sky=dict(top="#1b56b4", mid="#5a96dc", low="#dfe7f0", cloud="#fff6ea", shade="#a8b2ce", cover=.36),
                         grade=dict(contrast=1.10, sat=1.21, warm=.014, vignette=.52, bloom=.24, clarity=.24, sharp=.40, lo="#141f44", hi="#ffecc8", tone=.10)), 0)
    # an early morning in gold
    add("northgold", dict(sun=(128, 17), sunc="#ffd09a", key=3.1, fill=.80, shade="#9a9fd6", pshade="#9a98dc", people=(.34, .40), haze=("#f0d6c2", .0038), figure="#fff4e6", glare=.30,
                          sky=dict(top="#2a58b6", mid="#7aa8e2", low="#ffdcae", cloud="#ffecd2", shade="#b4a4d0", cover=.38, glow="#ffe2a8"),
                          grade=dict(contrast=1.10, sat=1.22, warm=.02, vignette=.54, bloom=.32, clarity=.24, sharp=.40, lo="#1c2052", hi="#ffe0a8", tone=.12)), 0)
    # flat grey light for bad news
    add("northgrey", dict(sun=(140, 34), sunc="#f2ece2", key=2.3, fill=.98, shade="#a6b2cc", pshade="#a2b0d6", people=(.2, .3), haze=("#c8d2de", .0058), figure="#f4f4f6", glare=.14,
                          sky=dict(top="#5c7ca8", mid="#96aec8", low="#dde3e8", cloud="#eef0f2", shade="#8494ae", cover=.74),
                          grade=dict(contrast=1.10, sat=1.16, warm=.002, vignette=.54, bloom=.22, clarity=.22, sharp=.38, lo="#16243e", hi="#fff0da", tone=.10)), 0)
