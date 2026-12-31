"""The light list of the railway story (railplaces, airbrake, rollingstock, smoke3d; engines and wagons are in trains.py): read without loading them."""

PLACES = {k: "railplaces." + k for k in ("railcrossing", "winterline", "cuttrain", "gorgeline", "moderntrain", "inventorattic", "bossoffice", "tunnelface", "bikestreet")}

ABOUT = {
    "railcrossing": "a main line in late summer: tunnel mouth, planked street crossing, brick town, meadow; steam train, horse wagon. Look line",
    "winterline": "a goods train in a snowy pass, for people on the roofs; the land runs past. Look snowy",
    "cuttrain": "the same steam train with its air brake cut open and glowing pipes. Look line",
    "gorgeline": "a goods train on a rock shelf over a river; the hoses between the cars can tear. Look warmday",
    "moderntrain": "a long goods train of today at sunrise with wind turbines. Look sunset",
    "inventorattic": "an attic workshop with a test wheel, a drawing board and a model train. Look indoor",
    "bossoffice": "a rich railway office with desk, painting, globe and fire. Look indoor",
    "tunnelface": "the end of a tunnel under a mountain: drill, hose, lamps, and the wall that breaks open. Look indoor",
    "bikestreet": "a small-town side street with a bicycle in close-up. Look morning",
}

UNDERFOOT = {}

THINGS = {
    'rollingstock.goods(S, at, node, color, snow=True)': "an old wooden goods car with a walkway, ladder and brake wheel on its roof",
    'rollingstock.dray(S, at, yaw=0, node="wg", color="#3f6a5c")': "a heavy horse wagon with turning wheels; for cast kind horse3",
    'rollingstock.portal(S, at, yaw=0, node=None, year="1851")': "a cut-stone tunnel mouth, 6 m wide",
    'rollingstock.warning(S, at, yaw=0)': "a crossed warning board; rollingstock.planks(S, at, w=6.4) = the planked crossing",
    'airbrake.gearcar(S, at, node, color, lining, roof, seat)': "a coach with its side cut open and the brake gear in colour; airbrake.pump(S, node) = the air pump on an engine",
    'airbrake.beads(S, n=8)': "bright drops that shoot along a pipe",
    'railplaces.rolling(parts, t0, t1, lock)': "for plan scripts: keys that roll vehicles and turn their wheels and rods",
}


def looks(add, derive):
    pass
