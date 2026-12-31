"""The light list of what works.py and snowcar.py offer: read without loading them."""

PLACES = {'factoryyard': 'works.factoryyard', 'creekroad': 'works.creekroad'}

ABOUT = {
    'factoryyard': "the concrete apron of a big factory on a warm afternoon: a giant red snow car (13.6 m, wheels 3 m high) in front of a long brick hall with an open lit door, a timber ramp with a small biplane behind it, ladder, staging, benches, crates, drums, a chain hoist, a city in haze. Look: yardday. Moving parts: sc (the car, its wheels sc_wFR.., door sc_door, steps, winch crank), plane, tyre (rolls), towline, sign (a hung board that swings). Settings: sign, shop_sign, slogan, tank, crates, car, plane, without",
    'creekroad': "a two-lane country road that crosses a creek on a short concrete bridge, autumn trees, a farm, a cut corn field; by default the giant snow car lies nose down in the pool beside the bridge with a broken railing, a tow lorry and parked cars. Look: autumnday. Moving parts: sc (the car), railing (the length that breaks away), wreck, lorry, rope, handrope, jacks, car0 to car2. Settings: crashed (false = before the accident, the car on the road), season (autumn or summer), year, warning, route, car, without",
}

UNDERFOOT = {'creekroad': 'leaves'}

THINGS = {
    # ---- the machines (snowcar.py); see the top of that file for how they move
    'snowcar.snowcar(S, name="sc", at=(0, 0, 0), yaw=0, body="#d63c1e", band="#d9d3c0", roof="#e9e0c8", lettering=(), tyre_text=None, shown=(), stowed=(), size=1.0)': "a giant snow car, 13.6 m long, 4.8 wide, 4.7 high, on four smooth tyres 3 m across: wheels that roll and steer, a side door that opens, folding steps, a steering wheel, a winch on the roof, hidden spares, snow chains, a timber shelter and a coat of snow. A driver rides it at [4.03, 3.15, .28], scale .78",
    'snowcar.biplane(S, name="plane", at=(0, 0, 0), yaw=0, parent=None, body="#e8dec4", trim="#c9341f", mark="", size=1.0)': "a small cabin biplane, span 7.4 m, 6.0 long, tail down on its wheels; its propeller is its own part. The cabin glass is dark: show the pilot beside the door, or riding the part behind the cabin roof",
    'snowcar.spare(S, name="spare", at=(0, 0, 0), yaw=0, parent=None, body="#d63c1e", size=1.0)': "one loose wheel of the snow car with its real tyre, 3 m across, standing upright; its part name_roll rolls",
    'works.car(S, name="sc", pos=(0, 0, 0), rot=(0, 0, 0), **settings)': "the snow car put down in any pose: rot = [roll, yaw, pitch], so it can lie nose down in a ditch",
    'works.wheel(S, at, yaw=0, name=None)': "a loose wheel of the snow car, simply made, 3 m across; with a name it is a part that rolls, 38.2 degrees for each metre",
    'works.skids(S, at=(0, 0, 0), yaw=0, towline=True)': "a timber ramp on trestles for winching the biplane up on the snow car's roof: 9.25 m along, 3.6 m up; works.skid_pos(s) gives the plane's place on it",
    # ---- a factory yard
    'works.shop(S, at=(0, 0, -7.5), yaw=0, sign="ERECTING SHOP", slogan="SAFETY FIRST", looks=("yardday",))': "a long brick factory hall, 68 m by 30, 13.4 high: arched windows, two great sliding doors (one open on a lit inside), saw-tooth roof, wall clock, lamps",
    'works.hall(S, at=(0, 0, 0), yaw=0, looks=("yardday",))': "the lit inside of a factory hall to stand behind any open door, 18 m wide: a railway coach being built, staging, a crane, hanging lamps",
    'works.water_tower(S, at, h=17.0, r=2.9, text="", face=225.0)': "a riveted water tank on four braced legs, 24 m high, with a balcony, a ladder and letters round the tank",
    'works.chimney(S, at, h=42.0, spot="smoke")': "a round brick factory chimney with iron bands; a standing point at its mouth for smoke",
    'works.hung_sign(S, text, at=(0, 9.55, 0), yaw=0, name="sign", w=7.4, h=1.9, wall=1.45, board="#17324a", ink="#fbf1d6")': "a big painted plank board hung on two chains from an iron rail on wall brackets; a moving part that swings with rot x",
    'works.skyline(S, seed=5)': "a big city in haze all round, 150 to 400 m away: blocks, towers, stacks, a gas holder, a grain elevator",
    'works.far_block(S, x, z, w, d, h, mat="yd_far_a")': "one far building with painted rows of windows, for a background street",
    'works.board_fence(S, at, length=20.0, yaw=0, h=2.5)': "a tall tarred board fence with posts and rails",
    'works.timber_stack(S, at, yaw=0, n=6, rows=4, length=6.0)': "sawn baulks stacked on two bearers",
    'works.lamp_pole(S, at, h=6.4, yaw=0)': "an old yard lamp: timber pole, iron bracket, enamel shade",
    'works.gantry(S, at, yaw=0, w=4.6, h=4.5)': "a travelling chain hoist on two A-frames with castors, chain block and hook",
    'works.workbench(S, at, yaw=0, w=2.4)': "a fitter's bench with a leg vice, a tool board, tools and a lunch left on it",
    'works.forge(S, at, yaw=0)': "a rivet forge: an iron pan of glowing coke on three legs, a hand blower, tongs",
    'works.weld_cart(S, at, yaw=0)': "an old gas welding set: two bottles chained on a hand truck, gauges, hoses, a torch",
    'works.easel(S, at, yaw=0)': "a drawing board on three legs with a blueprint of a vehicle",
    'works.crate(S, at, w=1.0, h=.8, d=.8, yaw=0, mat="wood", text=None)': "a nailed packing case with battens; text is stencilled on its side and lid",
    'works.drum(S, at, mat="yd_drum_r", yaw=0, lying=False)': "a steel oil drum, 0.88 m, red, green, black or blue, standing or lying",
    'works.tin(S, at, s=1.0, paint=None, yaw=0, lid=True)': "a paint tin with a wire handle, shut or open with paint in it",
    'works.bucket(S, at, mat="yd_tin", s=1.0, fill=None)': "a bucket with a wire handle, empty or filled",
    'works.hand_truck(S, at, yaw=0, lean=-18)': "a two-wheeled sack truck",
    'works.sawhorse(S, at, yaw=0, h=1.0, w=1.2)': "a carpenter's trestle; two of them carry a plank or a staging",
    'works.ladder(S, at, yaw=0, length=4.2, lean=0)': "a wooden ladder, leaning against something or lying down",
    # ---- a country road at a creek
    'works.bridge(S, at=(0, 0, 0), yaw=0, broken=False, year="", name="railing", pool_wall=False)': "a short concrete road bridge, 9.6 m by 7.9, with kerbs and a baluster railing; one length of the railing is a moving part that can be broken out",
    'works.railing(S, at, length=6.0, yaw=0, ends=True)': "a concrete post-and-baluster railing, 1.04 m high, in lengths of 3 m",
    'works.road_sign(S, at, lines, yaw=-90, kind="diamond", h=2.2)': "an old road sign on a white post: a yellow diamond with words, or a white route shield with a number",
    'works.autumn_tree(S, at, h=9.0, seed=1, kind="o", n=90, far=False)': "a broad-leaved tree in autumn colour: orange, yellow, red or still green",
    'works.corn_shocks(S, pts, seed=1, h=2.2)': "shocks of cut corn stalks tied near the top, one at each point",
    'works.pumpkins(S, pts, seed=1)': "pumpkins lying on the ground, one at each point",
    'works.cattails(S, pts, seed=1)': "reed mace for the water's edge, a clump at each point",
    'works.silo(S, at, h=11.0, r=2.2)': "a round concrete farm silo with iron hoops and a domed cap",
    'works.wind_pump(S, at, yaw=0, h=9.0)': "a farm wind pump: braced iron tower, a wheel of tin blades, a tail vane",
    'works.haystack(S, at, r=3.0)': "a round stack of hay",
    'works.mailbox(S, at, yaw=0)': "a tin letter box with a red flag on a post at the roadside",
    'works.milk_stand(S, at, yaw=0)': "a low wooden stand with milk churns at a farm lane",
    'works.press_camera(S, at, yaw=0)': "an old plate camera on a wooden tripod",
}


def looks(add, derive):
    # a factory yard: warm afternoon sun from the left behind the camera, a little haze
    add("yardday", dict(sun=(236, 31), sunc="#ffe2b6", key=3.25, fill=.88, shade="#96a8de", pshade="#939fdc", people=(.26, .36), haze=("#dccfb9", .0040), figure="#fff7ea", glare=.26,
                        sky=dict(top="#2a60b4", mid="#78a9de", low="#f1ddc0", cloud="#fff1dd", shade="#b6aac2", cover=.0, glow="#ffe7b4"),
                        grade=dict(contrast=1.09, sat=1.19, warm=.016, vignette=.48, bloom=.30, clarity=.24, sharp=.40, lo="#1a2450", hi="#ffe6b4", tone=.11)), 0)
    # open country: a clear autumn day, warm sun, soft haze
    add("autumnday", dict(sun=(228, 34), sunc="#ffe7c0", key=3.3, fill=.92, shade="#8faaee", pshade="#8f9fe0", people=(.24, .34), haze=("#e3dccb", .0030), figure="#fffaf0", glare=.26,
                          sky=dict(top="#1d58bc", mid="#62a0e6", low="#f4e6cc", cloud="#fff6e6", shade="#a9b0d0", cover=.0, glow="#ffe9b8"),
                          grade=dict(contrast=1.08, sat=1.20, warm=.014, vignette=.44, bloom=.30, clarity=.24, sharp=.42, lo="#16264e", hi="#ffe8b8", tone=.11)), 0)
