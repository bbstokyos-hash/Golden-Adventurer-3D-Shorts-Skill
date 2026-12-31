"""Trees of all kinds: pine, spruce, leafy trees in every season, birch, willow, cypress, fruit trees, olive, palms, baobab, jungle giant, bamboo, dead wood, forests (woods.py)."""
PLACES = {}
ABOUT = {}
UNDERFOOT = {}
THINGS = {
    "woods.pine(S, at, h=18, seed=1, snow=0.0, clear=.46, cones=True, detail=2, node=None, leafnode=None)": "tall forest pine: bare lower trunk with dead stubs, plated bark turning orange above, needle tufts, cones; snow 0..1",
    "woods.spruce(S, at, h=12, seed=1, snow=0.0, clear=.05, detail=2, node=None, leafnode=None)": "dense tiered spruce with skirts down to the ground, 2 m to 25 m; snow 0..1 on every tier",
    "woods.broadleaf(S, at, h=9, seed=1, kind='round', season='summer', detail=2, litter=0.0, H=None, node=None, leafnode=None)": "leafy tree: kind round, spreading, tall; season summer, spring (blossom), autumn (mixed colours), winter (bare); litter: fallen leaves below",
    "woods.birch(S, at, h=12, seed=1, season='summer', stems=1, detail=2, litter=0.0, H=None, node=None, leafnode=None)": "birch with white peeling bark, dark scars and a rough black foot, hanging twig ends; stems 1..4 from one root; all seasons",
    "woods.willow(S, at, h=10, seed=1, season='summer', low=.7, detail=2, node=None, leafnode=None)": "weeping willow: short thick trunk, curtains of leafy strands down to `low` metres above the ground that swing in the wind",
    "woods.cypress(S, at, h=12, seed=1, slim=1.0, detail=2, node=None, leafnode=None)": "slim dark cypress like a flame, for lanes, gardens and dry hills",
    "woods.fruit_tree(S, at, h=4.5, seed=1, fruit='apple', blossom=False, season='summer', detail=2, litter=0.0, H=None, node=None, leafnode=None)": "low orchard tree: fruit apple, orange, cherry or None; blossom=True: white and pink in spring",
    "woods.olive(S, at, h=5, seed=1, fruit=True, detail=2, node=None, leafnode=None)": "old olive tree: gnarled twisted trunk, silver-green crown, small dark olives",
    "woods.dead_tree(S, at, h=9, seed=1, yaw=0, hole=True, detail=2, node=None)": "dead standing tree: silver wood, splintered top, broken limbs, peeling bark, a dark hollow facing +z",
    "woods.stump(S, at, r=.4, h=.5, seed=1, yaw=0, moss=.45, fungus=True, node=None)": "sawn stump with year rings, bark rim, roots, moss, shelf fungus; returns seat (its top)",
    "woods.fallen_log(S, at, yaw=0, L=5, r=.35, seed=1, moss=True, fungus=True, sawn=False, detail=2, node=None)": "fallen trunk along x with broken stubs, moss, mushrooms, one end sawn and one torn; returns top: points to sit on",
    "woods.coconut_palm(S, at, h=10, seed=1, lean=.22, yaw=0, nuts=True, detail=2, node=None, leafnode=None)": "leaning ringed stem, long feathered fronds that swing, dead fronds, coconuts",
    "woods.date_palm(S, at, h=9, seed=1, lean=.03, yaw=0, dates=True, detail=2, node=None, leafnode=None)": "thick trunk with the diamond pattern of old leaf feet, stiff blue-green fronds, hanging bunches of dates",
    "woods.baobab(S, at, h=13, seed=1, season='summer', detail=2, node=None, leafnode=None)": "huge swollen trunk (about 4 m thick), short thick limbs, sparse leaves, long pods; season winter: bare",
    "woods.jungle_tree(S, at, h=26, seed=1, lianas=True, detail=2, node=None, leafnode=None)": "rain forest giant: plank roots, umbrella crown, hanging lianas, ferns and red rosettes on the limbs, climbing leaves",
    "woods.bamboo(S, at, r=1.5, n=24, h=8, seed=1, dry=.12, detail=2, node=None, leafnode=None)": "clump of n jointed canes with leafy arching tops and young shoots",
    "woods.forest_wall(S, path, h=14, kind='mixed', seed=1, deep=6, H=None, season='summer', snow=0.0, step=None, detail=0, shadow=False, leafnode=None)": "deep belt of background forest along (x, z) points, trunks in front, no sky gaps low down; kind mixed, conifer, broadleaf, jungle or a tuple of kinds",
    "woods.grove(S, inside, box, n, kinds=('round', 'birch', 'spruce'), H=None, seed=1, detail=1, h=None, season='summer', snow=0.0, gap=1.0, avoid=(), leafnode=None)": "n trees of any kinds where inside(x, z) is true, never two in the same place; returns their places",
}


def looks(add, derive):
    pass
