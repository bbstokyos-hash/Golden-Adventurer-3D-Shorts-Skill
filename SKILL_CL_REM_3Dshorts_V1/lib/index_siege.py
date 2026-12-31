"""The light list of the old siege (siegeplaces, citywall, greektown, siegetower, greekdress): read without loading them."""

PLACES = {k: "siegeplaces." + k for k in ("siegewall", "siegefield", "wallwork", "greeksquare", "towersquare", "sailhome", "mudlorry")}

ABOUT = {
    "siegewall": "a walled Greek town: street, houses, scaffold and stairs inside; the siege field, the enemy camp and a 40 m siege tower outside; a hole in the wall that opens. Look greekday, outside greekout",
    "siegefield": "the field before the wall with the rolling siege tower, wet mud it can sink in, stone balls. Look greekday or greekout",
    "wallwork": "at the hole in the wall: clay pipes, trough, jars that pour, six jets outside, torches. Look greekday or greeknight",
    "greeksquare": "a market square with a temple, stalls and a toy crane on a marble table. Look greekday",
    "towersquare": "the same square with the captured siege tower and a stone that gets its words line by line. Look greekday",
    "sailhome": "a king's galley and its fleet leave the coast, the tower stays behind on the field. Look greekday",
    "mudlorry": "today: a loaded lorry sunk in a wet field between hedges and farms. Look warmday",
}

UNDERFOOT = {"siegewall": "dust", "siegefield": "dust", "greeksquare": "dust", "towersquare": "dust"}

THINGS = {
    'citywall.wall(S)': "a city wall 140 m long with towers and a hole that six loose blocks close; after citywall.base(S). citywall.outside(S) = the siege field and the camp",
    'greektown.inside(S)': "the Greek town behind the wall; greektown.House(S, at, yaw, w, d, h, wall) = one house (then door, window, balcony, gable or flat); after greektown.mats(S)",
    'greektown.pot(F, kind)': "amphora, hydria, pithos, jug and other clay pots on a frame greektown.Fr(S, at, yaw); also basket, sack, cypress, olive, vine, washing, pigeon, column",
    'siegetower.siege_tower(S, at=(70, 0, 0), yaw=180, node="tower")': "a nine-storey siege tower on eight wheels, with shutters, capstan, bridge and push bars; for plan scripts roll_keys, shutter_keys, push_world, push_grip",
    'siegeplaces.temple(S, at, yaw=0)': "a marble temple with six columns in front; siegeplaces.stall = a market stall; after greektown.mats(S)",
    'siegeplaces.patch(S, node, x0, x1, half)': "churned wet mud with puddles; siegeplaces.ridge(S, node, places) = earth squeezed up round wheels or feet",
    'siegeplaces.jar(S, node, kind=0)': "a two-handled jar (0) or a wooden bucket (1) full of brown water; siegeplaces.trough(S) = a trough on trestles; siegeplaces.torch(S, x, z) = a standing torch with its light",
    'siegeplaces.toycrane(S)': "a marble table with a toy wall and a crane that turns and lifts; siegeplaces.toytower(S) = a wooden model of the tower; siegeplaces.bag(S) = a leather bag of gold",
}


def looks(add, derive):
    for name, sun in (("greekday", (200, 50)), ("greekout", (132, 42))):       # the same day; greekout: the sun stands on the side of the field and lights the outer face of the wall
        add(name, dict(sun=sun, sunc="#fff0d0", key=3.5, fill=1.40, shade="#bcb2d0", pshade="#8fb8ea", people=(.3, .4), haze=("#b3d4ec", .0030), figure="#ffffff", glare=.16,
                       sky=dict(top="#1a3a96", mid="#3a78cc", low="#a6d8ee", shade="#9fb4e2", cover=.4),
                       grade=dict(contrast=1.07, sat=1.14, warm=.014, vignette=.30, bloom=.22, clarity=.10, sharp=.28, lo="#10234f", hi="#ffedc4", tone=.09)), 0.0)
    add("greeknight", dict(sun=(140, 50), sunc="#b4c8ff", key=1.6, fill=.86, shade="#5468c8", pshade="#a9b2dc", people=(.6, .4), haze=("#22347a", .0050), figure="#ccd4f2", glare=.10,
                              sky=dict(top="#0a1236", mid="#1b3076", low="#4560a0", cloud="#5f74b4", shade="#232f66", cover=.36, glow="#dfe8ff"),
                              grade=dict(contrast=1.07, sat=1.14, warm=-.005, vignette=.38, bloom=.50, clarity=.10, sharp=.28, lo="#0c1450", hi="#ffe2b0", tone=.10)), 1.5)
