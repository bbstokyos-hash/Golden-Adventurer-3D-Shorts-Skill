"""The light list of the flying story (flyingplaces, warbirds, highsky, skyland, highclouds, fighterfield, engineshed, bankedtrack, racebike, bigengine, engineinside, coaster, planes):
read without loading them."""

PLACES = {k: "flyingplaces." + k for k in ("highsky", "highgold", "engineshed", "bankedtrack", "fighterfield", "seacoaster", "engineinside")}

ABOUT = {
    "highsky": "inside heaped soft clouds over a green coast far below; two detailed fighters near the origin, others wait. Look highday or highmorn",
    "highgold": "the same sky in the evening, other clouds, another land. Look highgold",
    "engineshed": "a 1940s test shed: V12 on a tilting stand, dials, bench, a brass gadget, tool bag, motorbike. Look indoor",
    "bankedtrack": "a banked concrete race track of the 1930s: stands, crowd, paddock, speed board, three motorbikes. Look field",
    "fighterfield": "a grass fighter airfield of the 1940s: six bays, hangar, huts, balloon, windsock, a country lane, a wood with a brook, a gate. Looks field, fieldmorn, fieldgold, fieldgrey. "
                    "Settings only, planes, cowls, bike",
    "seacoaster": "a wooden roller coaster over a funfair at the sea; hat, sweets and ice cream can float. Look pier",
    "engineinside": "inside an old carburettor, cut open and as big as a room, with real moving fuel: engineinside.story([(state, from, to), ...]). Look indoor",
}

UNDERFOOT = {"fighterfield": "grass"}

THINGS = {
    'warbirds.fighter(S, at=(0, 0, 0), rot=(0, 0, 0), node="fighter", gear="up", cowl="shut", hood="shut", far=False)': "a very detailed green and brown fighter of the 1940s; parts prop, disc, hood, stick, "
        "rudder, flames; warbirds.parked(S, at, yaw) = on its wheels; warbirds.fire_keys and burst_keys = exhaust flames",
    'warbirds.raider(S, at=(0, 0, 0), rot=(0, 0, 0), node="raider", gear="up", far=False)': "the other side's grey-green fighter with a yellow nose",
    'planes.biplane(S, at, yaw=0, node=None, color="#a8322a")': "a biplane; also planes.bomber, transport, light_plane, jet_fighter, airliner, glider, all on their wheels, nose to +x",
    'racebike.racebike(S, at, yaw=0.0, node="bike", bags=False, stand=False, far=False, number="7")': "a racing motorbike of the 1930s; wheels turn on z by -168.5 degrees a metre",
    'bigengine.engine(S, at, rot=(0, 0, 0), node=None, scale=1.0)': "a big V12 aircraft engine",
    'engineinside.thimble(S, at, rot, scale=1.0, node=None)': "a brass thimble with a hole",
    'highsky.backdrop(S, names, seed=5, war=False)': "a clean sky with soft clouds as depth for own places; names = the looks the place may have",
    'fighterfield.lorry(S, at, yaw=0, kind="tank", node=None)': "a 1930s lorry, tank or canvas; after fighterfield.mats(S). Also tractor, starter, platform, drum, ammo_box, toolbox, windsock, hangar, nissen, "
        "bell_tent, sentry_box, phone_box, pillar_box, hay_cart, finger_post, balloon, camo_net, gate_barrier",
    'bankedtrack.crowd(S, at, yaw, seed=1, seated=False)': "solid little spectators for far away; also bankedtrack.bunting, advert (raised letters), lapboard, tent, bale",
    'coaster.carousel(S, at, yaw=0, node="carousel")': "a merry-go-round; also coaster.bigwheel, helter, swingboats, car, hat, bag, cone",
}


def looks(add, derive):
    _G = dict(contrast=1.11, sat=1.20, warm=.004, vignette=.44, bloom=.26, clarity=.24, sharp=.42)
    add("highday", dict(sun=(145, 34), sunc="#ffe9c6", key=4.35, fill=.86, shade="#86a4f0", pshade="#8b9be4", people=(.26, .36), haze=("#d9e4ec", .00115), figure="#fffaf0", glare=.22,
                           sky=dict(top="#174cb2", mid="#3f8be0", low="#d2e6f2", cover=0, band=("#fff0e2", .60)), grade=dict(**_G, lo="#12235a", hi="#ffedc6", tone=.10)), 0)
    add("highmorn", dict(sun=(145, 24), sunc="#ffd9a8", key=4.4, fill=.92, shade="#8a9af0", pshade="#9693e0", people=(.30, .38), haze=("#e9d3cc", .0013), figure="#fff4e4", glare=.30,
                               sky=dict(top="#1c55bc", mid="#6fa6ea", low="#ffdcb4", cover=0, glow="#ffe2a8"), grade=dict(**_G, lo="#1c2560", hi="#ffe4b4", tone=.12)), 0)
    add("highgold", dict(sun=(58, 13), sunc="#ffbe7c", key=4.4, fill=.98, boost=1.3, shade="#8f7ee2", pshade="#8d74d4", people=(.40, .44), haze=("#ef9d7c", .0017), figure="#ffe6d0", glare=.44,
                               sky=dict(top="#2b3a9c", mid="#d9726a", low="#ffc874", cover=0, glow="#ffe9a8"), grade=dict(**{**_G, "vignette": .46, "bloom": .46}, lo="#2a1a5c", hi="#ffcf86", tone=.14)), 0)
    add("field", dict(sun=(236, 30), sunc="#ffe4ba", key=3.9, fill=.88, shade="#8ea9ee", pshade="#8f9fe0", people=(.26, .36), haze=("#cfdfe9", .0023), figure="#fffaf0", glare=.26,
                            sky=dict(top="#0f48b4", mid="#4390e2", low="#d8e8f1", cover=0, band=("#fff0e2", .50)), grade=dict(**_G, lo="#16245a", hi="#ffeac4", tone=.10)), 0)
    add("fieldmorn", dict(sun=(242, 18), sunc="#ffd3a0", key=4.2, fill=.94, shade="#93a0ee", pshade="#9692de", people=(.32, .40), haze=("#efd8c6", .0032), figure="#fff3e2", glare=.34,
                                sky=dict(top="#1f59bb", mid="#77abe8", low="#ffdfb4", cover=0, glow="#ffe2a8"), grade=dict(**_G, lo="#1c2458", hi="#ffe2b0", tone=.12)), 0)
    add("pier", dict(sun=(198, 34), sunc="#ffe9c4", key=4.0, fill=.90, shade="#8ab0f0", pshade="#8f9fe4", people=(.26, .36), haze=("#c4e2f2", .0019), figure="#fffaf0", glare=.26,
                           sky=dict(top="#0d49ba", mid="#3a92e8", low="#d2e9f3", cover=0, band=("#fff0e2", .50)), grade=dict(**_G, lo="#12285e", hi="#ffecc6", tone=.10)), 0)
    add("fieldgold", dict(sun=(190, 13), sunc="#ffbe7a", key=4.5, fill=.98, boost=1.2, shade="#8d82e0", pshade="#8c78d6", people=(.40, .44), haze=("#f0ab84", .0034), figure="#ffe8d2", glare=.44,
                                sky=dict(top="#31419f", mid="#dc7c6a", low="#ffcf80", cover=0, glow="#ffe9a8"), grade=dict(**{**_G, "vignette": .46, "bloom": .44}, lo="#2a1a5c", hi="#ffcf86", tone=.14)), 0)
    add("fieldgrey", dict(sun=(135, 26), sunc="#ffe8c8", key=2.9, fill=1.10, shade="#9db2de", pshade="#94a4d6", people=(.26, .36), haze=("#c3cfdc", .0042), figure="#fbfaf4", glare=.20,
                                sky=dict(top="#4d78b4", mid="#92b2d2", low="#e6e8e4", cover=0), grade=dict(**{**_G, "sat": 1.14}, lo="#17264c", hi="#fff0d2", tone=.10)), 0)
