"""The light list of what oldvillage.py offers: read without loading it."""

PLACES = {k: "oldvillage." + k for k in ("mountainvillage", "boulderbend", "forgesquare")}

ABOUT = {
    "mountainvillage": "an old mountain village in autumn: tiled halls, pagoda, gate, bamboo, red maples, lanterns, a paved road that bends at a hillside, a valley. "
                       "Looks day, morning, sunset, moonnight. Setting with: rock, house_frame, and cart or forges",
    "boulderbend": "the same village with a big mossy rock on the road, a long bamboo lever (its two arms can light up), a loaded rice cart and a timber house being built. Looks day, morning, sunset, moonnight",
    "forgesquare": "the same village with two open-air sword forges on the square: hearths, anvils, quench troughs, blades that bend and break, a straw post for a test cut. Looks day, morning, sunset, moonnight",
}

UNDERFOOT = {k: "dust" for k in PLACES}

THINGS = {
    # after O._base(S, looks, box) of outdoors.py and oldvillage.mats(S)
    'oldvillage.village(S, things=("rock",))': "the whole village, to build your own things into; things = rock, cart, house_frame, forges",
    'oldvillage.hall(S, at, yaw=0, w=9, d=6, h=3, wall="ov_plaster", post="ov_verm", roofm="ov_tile", bays=5, rh=2.4)': "a wooden hall with paper windows on a stone base under a wide curved roof; roofm ov_thatch = a farmhouse, post ov_beamwood = brown posts",
    'oldvillage.roof(S, at, w, d, h, yaw=0, over=.9)': "a hipped roof with a hollow slope and corners that turn up, for a house of your own",
    'oldvillage.pagoda(S, at, levels=5, w=5.4, yaw=12)': "a pagoda with 3 to 7 roofs",
    'oldvillage.gate(S, at, yaw=0)': "a big red gate with two cross beams",
    'oldvillage.wall(S, (x0, z0), (x1, z1), h=2.1)': "a white wall with a tiled top between two points",
    'oldvillage.stone_lantern(S, at, s=1.0)': "a lit stone lantern, 1.7 m high",
    'oldvillage.lanterns(S, a, b, n=7, drop=.6)': "paper lanterns on a cord between two points",
    'oldvillage.grove(S, (x, z), n, radius, h=8.0)': "a stand of n bamboos with rings and leaves",
    'oldvillage.maple(S, at, h, kind="ov_mr")': "an autumn maple: ov_mr red, ov_mo orange, ov_my yellow",
    'oldvillage.boulder(S)': "a mossy rock 2.3 m wide that tilts, rolls and takes a rope; rock_keys() and roll_keys() write its keys",
    'oldvillage.lever(S)': "a bamboo pole over a small stone, with painted arms and green arrows that show how a lever works; lever_keys()",
    'oldvillage.bamboo_bar(S, node, x0, x1)': "a bamboo pole on a moving part",
    'oldvillage.cart(S, at, yaw=0, node="cart")': "a two-wheeled cart loaded with straw bales; both wheels turn",
    'oldvillage.bale(S, at, yaw=0, node=None)': "one straw rice bale with its cords",
    'oldvillage.frame_house(S, at)': "an open timber frame with a roof beam that is lifted by a pole; beam_keys()",
    'oldvillage.hearth(S, at, yaw=0)': "a brick forge with glowing coal, hood and chimney; put a \"camp\" flame at y = .98",
    'oldvillage.anvil(S, at, yaw=0)': "an anvil on its block, top at .93",
    'oldvillage.trough(S, at)': "a quench trough, water at .62",
    'oldvillage.bucket(S, at, mat="ov_mud")': "a wooden bucket of wet clay, or of water with ov_quench",
    'oldvillage.rack(S, at)': "four finished blades on a wooden stand",
    'oldvillage.blade(S, name, back="ov_steel_b", edge="ov_steel_e", bend=0, handle=False, hs=1.0)': "a blade made of twelve links that bends in the shot; steel, glowing (ov_hot_b, ov_hot_e) or with clay on its back (ov_claycoat); blade_keys(), bend_keys()",
    'oldvillage.straw_post(S)': "a rolled straw mat on a stand whose upper part slides off along the cut",
    'oldvillage.hide(S)': "a plank screen for people who spy",
}


def looks(add, derive):
    # a bright blue night under a high moon: faces and places stay readable
    add("moonnight", dict(sun=(140, 46), sunc="#b9d0ff", key=2.5, fill=1.05, shade="#5a6ae0", pshade="#5a62d0", people=(.34, .44), haze=("#2b4494", .0046), figure="#cdd8fb", glare=.2,
                          sky=dict(top="#0c1a54", mid="#2546a0", low="#6f8fd8", cloud="#8fa4e0", shade="#33458c", cover=.40, glow="#eaf0ff"),
                          grade=dict(contrast=1.06, sat=1.16, warm=-.02, vignette=.40, bloom=.62, clarity=.26, sharp=.50, lo="#101a60", hi="#dce8ff", tone=.12, lift=.12)), 1.5)
