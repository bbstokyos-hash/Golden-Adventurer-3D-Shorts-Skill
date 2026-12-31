"""The light list of what the desert kingdom modules offer (haulroad, stonegiant, nilekit, sandtemple, paintedtomb, labroom, pourwater): read without loading them."""

PLACES = {"haulroad": "haulroad.haulroad", "paintedtomb": "paintedtomb.paintedtomb", "labroom": "labroom.labroom"}

ABOUT = {
    "haulroad": "an old kingdom's haul road through the desert: quarry yard, two lanes with a stone giant on a sledge each, mud-brick houses, palms, river and pyramids far off, "
                "a temple front with obelisks at the end; wet road, mud, vats, cups and footprints wait as moving parts. Look sand. Setting signs = the two numbers on the stones",
    "paintedtomb": "a painted tomb room lit from the door and by two lamps, with a raised picture of men hauling a statue on the back wall. Look tomb",
    "labroom": "a small modern physics lab: a tray of sand, a toy sledge with weights, a pull tester with a big dial, a beaker. Look indoor",
}

UNDERFOOT = {"haulroad": "dust"}

THINGS = {
    'stonegiant.giant(S, node, at, stone="alabaster", ropes=(-.75, .75), rope_len=7.5, fan=0.0, yaw=0)': "a seated stone giant 6 m high on a wooden sledge with tow ropes; after stonegiant.mats(S). stone alabaster or granite; "
        "stonegiant.hauler(i, line) = place and grips of a man on a rope",
    'stonegiant.wet_road(S)': "the dark wet strip that grows in front of a sledge, as moving parts",
    'stonegiant.jug(S, node)': "a big clay water jug on a moving part",
    'pourwater.pour(S, kit, parent, name, h, r0, flat=1.0, vx=1.15)': "poured water that really falls: 12 pictures that run in a loop, a start and an end; pourwater.stream_keys() writes its keys",
    'pourwater.landing(S, kit, parent, name, x, z, k=1.0)': "the splash crown and ripples where the water lands",
    'nilekit.stele(S, text, at, yaw=0, h=2.6)': "a round-topped stone with a raised red number",
    'nilekit.jar_stand(S, at, yaw=0, n=4)': "clay water jars in a wooden rack; nilekit.water_jar(S, at, r=.3) = one",
    'nilekit.hut(S, at, yaw=0, w=5, d=4, h=3, seed=1)': "a mud-brick house with stair and awning",
    'nilekit.palm_grove(S, at, n=5, r=4, seed=1)': "date palms with undergrowth",
    'nilekit.blocks(S, at, n=6, r=3, seed=1)': "quarried stone blocks with wedges and chips",
    'nilekit.work_gear(S, at, yaw=0, seed=1)': "levers, rollers, mallets, ropes, baskets, a hand sledge",
    'nilekit.shade(S, at, yaw=0, w=3.2, d=2.6, color="#b8442e")': "a striped canopy on four poles with a low dais",
    'nilekit.chair(S, node, at, yaw=0, color="#b8442e", gold=False)': "a carrying chair for a rich person, with pole ends for the bearers (CHAIR_GRIP)",
    'nilekit.vat_cart(S, node, at, yaw=0)': "a sledge with three water vats that tip one by one",
    'nilekit.quarry(S, at, yaw=0, w=60, h=14, seed=1)': "a cut stone wall with benches",
    'nilekit.nile(S, z, x0=-120, x1=120)': "a far river with green banks, cliffs and two boats",
    'nilekit.pyramids(S, [(x, z, size)])': "far pyramids",
    'nilekit.banner(S, at, h=4, color="#b8442e")': "a pole with a long streamer",
    'nilekit.scatter(S, x0, x1, z0, z1, clear=None, seed=1)': "stones, pebbles, dry grass, bones and sherds over a stretch of sand; clear(x, z) True = keep free",
    'sandtemple.build(S, x0, z0)': "the temple front, avenue, gate and court; after sandtemple.mats(S). Flags are tm_flag0..3",
}


def looks(add, derive):
    add("sand", dict(sun=(128, 50), sunc="#fff0cf", key=3.55, fill=.80, shade="#7f9df2", pshade="#8c8fe0", people=(.16, .34), haze=("#f3d9a8", .0022), figure="#ffffff", glare=.34,
                     sky=dict(top="#0a47c4", mid="#2f8ff0", low="#ffe9bf", shade="#93a6ee", cover=.26),
                     grade=dict(contrast=1.10, sat=1.20, warm=.012, vignette=.30, bloom=.34, clarity=.26, sharp=.50, lo="#1a1d62", hi="#ffe3a8", tone=.12)), 0.0)
    derive("sand", "sand", grade=dict(gamma=1.25, lift=.05, sat=.94))                    # sunlit sand stays bright without burning out
    # a dark room: the key light comes in from the doorway behind the camera, lamps add warm pools
    add("tomb", dict(sun=(222, 40), sunc="#ffe9c8", key=2.25, fill=.78, shade="#8a84c6", pshade="#7f6ab8", people=(.60, .46), haze=("#3a2a24", .010), figure="#ffeeda", glare=.08, rays=.2,
                     sky=dict(top="#2f7fe0", mid="#8cc4f2", low="#ffeccb", cover=.2),
                     grade=dict(contrast=1.10, sat=1.14, warm=.010, vignette=.80, bloom=.50, clarity=.26, sharp=.50, lo="#241446", hi="#ffdc9c", tone=.12)), 1.0)
