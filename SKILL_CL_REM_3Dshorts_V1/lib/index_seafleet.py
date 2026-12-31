"""The light list of the old sea war (seafleet, wargalley, galleydeck, claypots, oldharbour, calmpaint): read without loading them."""

PLACES = {"galleydeck": "seafleet.galleydeck", "foedeck": "seafleet.foedeck", "bayhills": "seafleet.bayhills"}

ABOUT = {
    "galleydeck": "the deck of an oared war galley in the middle of its fleet, red and cream sails all round, the blue enemy fleet ahead; pots, sacks, a rowing boat and lanterns wait. Look noon or seanight",
    "foedeck": "the blue ship on the other side: throne, sword, whole and broken clay pots, snakes that slither. Look noon",
    "bayhills": "a path on a stony ridge with olives and cypresses, the fleet in the bay far below. Look noon",
}

UNDERFOOT = {}

THINGS = {
    'wargalley.galley(S, node, team="red", at=(0, 0, 0), rot=(0, 0, 0), full=True, crew=0, seed=1)': "an oared warship 26 m long; team red, blue or king (violet, gold); full=False = a light one for the fleet. "
        "wargalley.row(node) = keys that make the oars pull together",
    'galleydeck.dress(S, node="h0")': "tower, screens, awning, tackle and stores on the deck of a full galley",
    'claypots.pot(S, node, at=(0, 0, 0), lid=True)': "a sealed clay pot on a moving part; claypots.broken(S, node, seed=1) = what is left of it; claypots.heap(S, spots) = a stack; after claypots.mats(S)",
    'claypots.snake(S, node, size=1.0)': "a snake of linked parts; claypots.crawl(node, path, start) = keys that let it follow a path; claypots.coiled(S, at) = one lying coiled",
    'claypots.letter(S, node)': "an unrolled papyrus with a rude drawing; claypots.roll(S, node) = rolled up with a ribbon",
    'seafleet.rowboat(S, node="rb")': "a rowing boat with its wake; also seafleet.throne, seafleet.sword, seafleet.sack, seafleet.bundle",
    'oldharbour.shore(S, node="port", jetty="jetty")': "a harbour jetty with houses climbing a hill; after oldharbour.mats(S). Also house, cypress, olives",
    'moveit.fly(a, b, T, spin=0.0)': "for plan scripts: a true throw from a to b in T seconds; also held (a thing stays in moving hands), tumble (bounces and rolls), rattle, dust, flag and waves",
}


def looks(add, derive):
    add("noon", dict(sun=(212, 44), sunc="#fff0d0", key=3.5, fill=1.30, shade="#9fb6e2", pshade="#7fc4ea", people=(.3, .4), haze=("#a9d6ee", .0042), figure="#ffffff", glare=.16,
                     sky=dict(top="#1a3a96", mid="#3a78cc", low="#a6d8ee", shade="#9fb4e2", cover=.4),
                     grade=dict(contrast=1.07, sat=1.12, warm=.012, vignette=.32, bloom=.22, clarity=.10, sharp=.28, lo="#10234f", hi="#ffedc4", tone=.09)), 0.0)
    add("seanight", dict(sun=(205, 50), sunc="#b4c8ff", key=1.55, fill=.80, shade="#5468c8", pshade="#5b74d0", people=(.4, .5), haze=("#22347a", .0060), figure="#c2cdf2", glare=.10,
                         sky=dict(top="#0a1236", mid="#1b3076", low="#4560a0", cloud="#5f74b4", shade="#232f66", cover=.36, glow="#dfe8ff"),
                         grade=dict(contrast=1.07, sat=1.14, warm=-.01, vignette=.42, bloom=.55, clarity=.10, sharp=.28, lo="#0c1450", hi="#ffe2b0", tone=.10)), 1.5)
