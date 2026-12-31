"""Ready places in and around a small town (town.py): a street corner in three times, a porch in the evening, a hilltop, a garden, a record room."""
PLACES = {k: "town." + k for k in ("corner", "oldcorner", "emptycorner", "porchevening", "hilltop", "garden", "recordroom")}
ABOUT = {
    "corner": "a street corner today: tall old tree on a round plot with stone posts, asphalt and stone setts, coloured houses, cars. Looks clearday, day",
    "oldcorner": "the same corner in the days of the first cars: clay road, wide old tree, wooden houses, mule cart. Looks warmday, frostday",
    "emptycorner": "the same corner a generation later, the round plot empty; a lorry with a log, old cars. Looks warmday, frostday, clearday",
    "porchevening": "the same corner on an evening, seen from a porch across the street; the tree can fall. Look warmdusk",
    "hilltop": "a grassy hill with one huge old tree, cart track, stump, far woods and hills. Looks highday, day",
    "garden": "a garden behind a wooden house: gate, washing line, vegetable beds, pump, shed, a small tree. Looks warmday, day",
    "recordroom": "a room full of drawers with a desk, a green lamp, a ladder and a huge book. Look indoor",
}
UNDERFOOT = {"corner": "grass", "oldcorner": "dust", "emptycorner": "dust", "porchevening": "grass", "hilltop": "grass", "garden": "grass"}
THINGS = {"town.paper(S, at, yaw=-14, node='paper')": "a sealed paper with curled ends and brown writing, .46 x .36 m, to lie on a table or a stump"}


def looks(add, derive):
    derive("clearday", "day", sky=dict(top="#0a45c4", mid="#2f8df0", low="#cfe9f8", tall=.81, wisps=.6, cover=.34, belly="#b7a6e0"), grade=dict(sat=1.20), sun=(136, 47), key=3.7, haze=("#bfe0f4", .0024))
    derive("warmday", "day", sky=dict(top="#1656be", mid="#4c9df0", low="#ffeccb", tall=.71, wisps=.5, cover=.34, belly="#c0a4d6"), grade=dict(sat=1.14, warm=.022), sun=(132, 40), sunc="#ffeccb", key=3.6, haze=("#f0dfc0", .0030))
    derive("highday", "day", sky=dict(top="#0d4cc6", mid="#3f97f2", low="#e4f0e6", tall=.96, wisps=.7, cover=.36, belly="#b7a6e0"), grade=dict(sat=1.20, warm=.014), sun=(130, 42), key=3.7, haze=("#cfe6ee", .0022))
    derive("frostday", "day", sky=dict(top="#3f78c4", mid="#8fb9e6", low="#f2ecea", tall=.31, wisps=.6, cover=.46, belly="#aeb2da"), grade=dict(sat=1.02, warm=-.006), sun=(140, 28), sunc="#ffe7cf", key=2.9, haze=("#dbe3f0", .0050))
    derive("warmdusk", "dusk", sky=dict(top="#161a68", mid="#8f3f92", low="#ffa25a", wisps=.7), grade=dict(sat=1.18), sun=(-34, 8), haze=("#c4687e", .0030), lamps=1.3)
