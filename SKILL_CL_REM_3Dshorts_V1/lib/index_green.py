"""Plants and ground: trees of several kinds and ages, bushes, hedges, grass, flowers, paths, roads, fences, and a small park (trees.py, groundwork.py)."""
PLACES = {"park": "groundwork.park"}
ABOUT = {
    "park": "a small park: lawn with daisies, two gravel paths, a very old oak, smaller trees, a young tree in a bed of bark, flower beds, bushes, a bench, a rail fence, woods all round; "
            "looks day, morning, sunset, grey; setup: season summer|autumn|winter, tree old|grown|none, flowers 0..2, bench, fence, leaves 0..3, grow, light, seed",
}
UNDERFOOT = {"park": "grass"}
THINGS = {
    # trees.py
    'trees.tree(S, at=(0, 0, 0), kind="oak", age="grown", h=None, season="summer", seed=None, node=None)': "one tree on its own moving part: oak at the ages sapling, young, garden, grown, old; maple, myrtle, magnolia",
    'trees.old_oak(S, at=(0, 0, 0), node="oldoak", h=16.0, season="summer", ice=True)': "a very old oak, 16 m tall and 22 m wide, a low limb that can break off, ice for winter",
    'trees.new_oak(S, at=(0, 0, 0), node="newoak", h=20.0, season="summer")': "a grown oak with one straight trunk",
    'trees.young_oak(S, at=(0, 0, 0), node="youngoak", h=5.0, season="summer")': "the same oak when young, 5 m",
    'trees.sapling(S, at=(0, 0, 0), node="sapling", h=1.5, ball=True)': "a sapling with every leaf modelled, root ball in sackcloth: to carry and to plant",
    'trees.street_tree(S, at=(0, 0, 0), h=9.0, seed=1, kind="oak", season="summer")': "garden and street trees: oak, maple, myrtle (pink blossom), magnolia (white flowers)",
    'trees.tree_wall(S, path, h=11.0, seed=1, season="summer")': "a row of light background trees along a line, to close a place off",
    'trees.shrub(S, at=(0, 0, 0), r=.7, seed=1, bloom=None)': "a round bush, green or in blossom",
    'trees.hedge(S, a, b, h=1.1, w=.7)': "a clipped hedge from a to b",
    'trees.ivy_bank(S, a, b, h=.8)': "a bank or low wall covered with hanging ivy",
    'trees.stump(S, at=(0, 0, 0), r=.34, h=.72, node=None)': "a sawn stump with year rings: to sit on, to write on",
    'trees.acorn(S, at=(0, 0, 0), node=None, s=1.0)': "one acorn to hold or to plant",
    'trees.acorn_scatter(S, places, s=1.6)': "acorns lying on the ground",
    'trees.growth(at=(0, 0, 0), t0=0.0, dur=3.5, small="sapling", middle="youngoak", big="newoak")': "the keys for a shot that lets a sapling grow into a big tree",
    'trees.leaf_mat(S, like="leaf_bg", color=None, season="summer")': "a leaf material in an own colour or in autumn colours",
    # groundwork.py
    'groundwork.terrain(S, H, x0, x1, z0, z1, mat="turf")': "the base surface of a place over a height function",
    'groundwork.lawn(S, inside, H, box=(-10, 10, -10, 10), n=40000, h=.22)': "thick mown grass, blade by blade, wherever inside(x, z) is true",
    'groundwork.meadow(S, inside, H, box=(-14, 14, -14, 14), n=24000, h=.50)': "long wild grass with seed heads",
    'groundwork.flowers(S, places, kind, H=None, s=1.25)': "daisies, dandelions, poppies, blue flowers, clover, violets at given places",
    'groundwork.sprinkle(inside, box, n, seed=1, clump=.6)': "places in loose groups for flowers",
    'groundwork.flower_bed(S, at, R=1.2, kinds="mixed", H=None, node=None)': "a round or oval flower bed with earth, edging stones and dense flowers",
    'groundwork.footpath(S, path, w=1.4, H=None, color=None)': "a garden path of gravel with pebbles and grassy edges",
    'groundwork.on_path(path, w, margin=0.0)': "the area of a path, to cut lawns and flowers out",
    'groundwork.dirt_road(S, path, w, H=None, color=None)': "a rutted cart track of clay",
    'groundwork.cobbles(S, path, w, H=None, color=None)': "a street of stone setts, each stone modelled",
    'groundwork.asphalt(S, path, w, H=None, color=None)': "a worn asphalt road with patches, cracks and tyre tracks",
    'groundwork.wear(S, path, w, top, seed=1)': "patches, cracks, weeds and stains on any road surface",
    'groundwork.kerb(S, path, H=None, yellow=False, side=1, w=0.0)': "a row of chipped kerb stones",
    'groundwork.leaves_along(S, path, H=None, n=600, side=1, w=0.0)': "drifts of fallen leaves in a gutter",
    'groundwork.fallen_leaves(S, inside, box=(-6, 6, -6, 6), n=600, H=None, node=None)': "loose autumn leaves on a lawn or a path",
    'groundwork.rail_fence(S, path, h=1.0, rails=2, H=None, color=None)': "a weathered timber fence of posts and boards",
    'groundwork.low_wall(S, path, h=.5, H=None, color=None)': "a mossy concrete garden wall along a curved line",
    'groundwork.ring(S, at, R=2.44, node="ring", n=8, chain=True)': "granite posts in a circle with a heavy chain: round a tree, a well, a monument",
    'groundwork.tablet(S, at, yaw=0, H=None, node=None, lines=None)': "an old marble slab in the grass with worn cut rows (own words: lines=[...])",
    'groundwork.bare_soil(S, at, R=2.25, node="soil")': "a round patch of dark crumbly earth",
    'groundwork.leaf_carpet(S, at, R=2.2, node="leaves", n=950)': "a round carpet of fallen leaves that can rise out of the ground",
    'groundwork.frost(S, at, R=2.3, node="frost", posts=2.44)': "thin snow in patches, rime, caps of snow on the posts of a ring",
    'groundwork.weeds(S, at, R=2.2, node="weeds", n=170)': "a patch of tall weeds that can grow by scale",
    'groundwork.vine(S, post_at, node="vine", k=None)': "a creeper that winds up one post and can grow by scale",
    'groundwork.mulch(S, at, R=1.1, node="mulch")': "a round bed of bark chips round a young tree",
    'groundwork.earth_ring(S, at, R=2.44, n=28, node="er")': "a circle scratched into the grass piece by piece while the picture runs",
    'groundwork.season_paint(season, at=-5, dur=0.0)': "the \"paint\" of a shot that turns grass, flowers and leaves to autumn or winter",
    'groundwork.tint(S, mat, color=None)': "a copy of any material in another colour",
}


def looks(add, derive):
    """the park uses the looks day, morning, sunset and grey that are always there"""
