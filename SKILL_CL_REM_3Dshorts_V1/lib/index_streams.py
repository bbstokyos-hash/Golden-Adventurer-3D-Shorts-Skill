"""Water and rock: sea, rivers, brooks, lakes, beaches, waterfalls, boulders, cliffs, ice on the water (streams.py)."""
PLACES = {}
ABOUT = {}
UNDERFOOT = {}
THINGS = {
    "streams.ocean(S, y=0.0, size=700, swell=.5, tone='blue', seed=1, near=60, foam=1.0, calm=None)": "open sea to the horizon with real swells and whitecaps; tones blue, turquoise, slate, night; returns the height function for boats",
    "streams.river(S, path, w=6.0, H=None, depth=.7, flow=.25, tone='green', banks=True, stones=1.0, seed=1, land='grass')": "river along (x, z) points: running water, stony bed, wet stones with foam, gravel bars, earth banks with roots; H = land before the cut",
    "streams.river_cut(path, w=6.0, depth=.7, H=None)": "returns g(x, z) = metres to lower the land for river(): ground = land - g",
    "streams.river_meadow(S, path, w=6.0, depth=.7, box_=(-30, 30, -30, 30), base=0.0, land='grass')": "a ready rolling meadow with the river already sunk into it; returns land(x, z)",
    "streams.stream(S, path, w=1.4, H=None, seed=1, steps=True)": "small brook: pools, little falls, stepping stones, low banks; stream_cut(path, w, H) for uneven land",
    "streams.lake(S, at, rx=30, rz=20, H=None, tone='blue', seed=1, shore='pebble', land='grass')": "calm lake with a pale shallow rim; shore pebble, sand, reed, mud; lake_cut(at, rx, rz, H, depth, seed) for uneven land",
    "streams.pond(S, at, r=4.0, H=None, seed=1)": "still pond with a muddy rim and mossy stones",
    "streams.shore(S, path, side=1, w=9.0, H=None, tone='turquoise', seed=1, y=0.0, beach=14.0)": "sand beach along the water's edge: wet band, moving lace foam, a low breaker, shells and weed; join the sea with ocean(calm=streams.shore_calm(path, side, w))",
    "streams.boulder(S, at, r=1.0, seed=1, kind='granite', moss=0.0, node=None)": "one rock: granite, sandstone, basalt, limestone; moss 0..1; returns top, width, height",
    "streams.boulders(S, spots, kind='granite', seed=1, moss=0.0, H=None)": "many different rocks at spots = [((x, z), r), ...]",
    "streams.pebbles(S, inside, box, n=2000, H=None, seed=1, size=(.03, .12), kind='river')": "loose round pebbles, or broken scree of a rock kind, where inside(x, z) is True",
}


def looks(add, derive):
    pass
