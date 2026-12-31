"""Houses, gardens, street furniture and wheeled vehicles as building blocks, and a ready street of houses (houses.py, wheels.py)."""
PLACES = {"sidestreet": "houses.sidestreet"}
ABOUT = {"sidestreet": "a quiet street of four different houses with porches, front gardens, picket fences and gates, a parked car, a bicycle and street lamps, older houses behind a rose gate on the near side; "
                       "looks day, morning, sunset, evening, dusk, night (windows and lamps are lit in the dark ones); moving parts: car with turning wheels, bike, gate_0..gate_3, gate, the front doors, a rocking chair, a swing; "
                       "settings: houses, walls, roofs, doors, car, car_color, sign, fence, lamps, gardens, season"}
UNDERFOOT = {"sidestreet": "dust"}
THINGS = {
    # houses: the front faces +z, `at` is the ground under the middle
    'houses.house(S, (0, 0, 0), yaw=0, style="yellow", name=None, wall=None, roof=None, door=None, shut=None, lamp=True, garden=True, seats=True, chimney=True)':
        "any house by its style: yellow, cape, white, blue (bright, 7 to 10.6 m wide) or old0..old3 (small and worn); colours, porch lamp, garden, porch seats and chimney are settings; lit windows in evening and night",
    'houses.house_yellow(S, (0, 0, 0), yaw=0, name="yellow")': "one-storey house 9.6 x 7.0 m with a tall hipped roof, a white front gable, a porch with square columns and a rocking chair",
    'houses.house_cape(S, (0, 0, 0), yaw=0, name="cape")': "storey-and-a-half cottage 10.4 x 6.6 m with a steep roof, two dormers and shutters",
    'houses.house_white(S, (0, 0, 0), yaw=0, name="white")': "low cottage 10.6 x 6.6 m with a hipped roof, a tall chimney, a porch on brick piers and a bench",
    'houses.house_blue(S, (0, 0, 0), yaw=0, name="blue")': "two-storey house 6.9 x 8.6 m, 10 m high, with a trimmed gable, a porch with turned posts and a swing",
    'houses.house_old(S, (0, 0, 0), yaw=0, kind=0, name=None)': "small worn wooden house, kind 0 to 3: narrow with a front gable, with a side wing and a shed, with a four-sided tin roof, broad with a shingle roof",
    'houses.porch_view(S, (0, 0, 0), yaw=0, fh=.55, depth=4.8, name="porch", lamp=True)': "a porch seen from inside, for shots that look out at a street: posts, rail, swinging lamp, rocking chair",
    'houses.record_room(S)': "a whole room of records: wall of drawers (one slides out), desk with a lamp and a huge book that opens, ledgers, ladder, window with a sunbeam",
    'houses.far_town(S, z=-60, spread=120, x=0.0, seed=5, hills=True, halls=True, steeples=True)': "a whole town as a backdrop: brick halls, steeples, hundreds of small roofs between trees, three hazy ridges",
    # garden and yard
    'houses.shed(S, (0, 0, 0), yaw=0, w=2.2, d=2.0, h=2.0, lean=4.0)': "old leaning plank shed with a tin roof",
    'houses.woodpile(S, (0, 0, 0), yaw=0, w=2.2, h=1.0)': "split logs stacked between two stakes",
    'houses.picket_fence(S, (0, 0, 0), (8, 0, 0), h=1.0, gate=.5, node="picket_gate")': "white picket fence between two points, with a gate that opens if wanted",
    'houses.garden_gate(S, (0, 0, 0), yaw=0, node="gate", arbour=True, wings=1.2, roses=True)': "wooden garden gate that opens, under an arch of climbing roses",
    'houses.stone_steps(S, (0, 0, 0), yaw=0, n=4, w=1.7)': "worn stone steps between two side stones",
    'houses.stepping_path(S, [(0, 0, 0), (.3, 0, 2), (0, 0, 4)], w=.95)': "garden path of flat stones along points",
    'houses.washing_line(S, (0, 0, 0), (6, 0, 0), node="washing", h=2.0)': "clothes and a bed sheet on a line between two posts; they swing",
    'houses.vegetable_bed(S, (0, 0, 0), yaw=0, w=2.6, d=1.2)': "raised bed with cabbages, carrots, lettuces and tomatoes",
    'houses.bird_bath(S, (0, 0, 0), yaw=0, birds=2)': "stone bird bath with water and small birds",
    'houses.bird(S, (0, .84, 0), yaw=0, color="#c8452f", node="bird")': "small round garden bird, 12 cm high",
    'houses.watering_can(S, (0, 0, 0), yaw=0, node="can")': "zinc watering can that can be tilted to pour",
    'houses.pump(S, (0, 0, 0), yaw=0, node="pump_handle")': "cast-iron hand pump with a trough; the handle moves",
    'houses.well(S, (0, 0, 0), yaw=0, node="well_bucket")': "round stone well with a little roof, a windlass and a bucket on a rope",
    'houses.bench(S, (0, 0, 0), yaw=0, w=1.7, color="#2f8f84")': "garden bench with cast-iron ends",
    # street
    'houses.street_lamp_old(S, (0, 0, 0), yaw=0, h=3.6, lamp=True)': "cast-iron street lamp with a glass lantern, lit in dusk and night",
    'houses.pole_line(S, [(-20, 0), (0, 0), (20, 0)], h=8.5, transformer=1)': "leaning wooden poles with cross-arms and sagging wires",
    'houses.stop_sign(S, (0, 0, 0), yaw=0, h=2.35, text="STOP", color="#cf2020")': "eight-sided road sign on a steel post; its word and colour are settings",
    'houses.mailbox(S, (0, 0, 0), yaw=0, color="#5f86b8")': "round-topped letter box on a wooden post",
    'houses.bins(S, (0, 0, 0), yaw=0, n=2, kind="old")': "rubbish bins: zinc cans (old) or wheeled bins (new)",
    # vehicles: the nose points to +x, the driver sits on the left; with a node name the wheels turn
    'wheels.car(S, (0, 0, 0), yaw=0, kind="today", color=None, second=None, node="car")':
        "any car by its kind: today, tourer15, tourer40 (open, with a turning steering wheel), sedan40, sedan30, coupe50, hatch, wagon (closed) or pickup; returns wheel radius, seat and size",
    'wheels.open_car(S, (0, 0, 0), yaw=0, node="car", style="today", color=None)': "open car in three styles; returns where driver and passengers sit and where the hands hold the wheel",
    'wheels.closed_car(S, (0, 0, 0), yaw=0, node=None, style="sedan40", color=None, second=None)': "car with a roof in five styles; node=None parks it as a still object",
    'wheels.pickup(S, (0, 0, 0), yaw=0, node="pickup", color="#e8e4d8", load=True)': "work pickup with a lamp bar; ladder, tools and leaf bags in the bed if wanted",
    'wheels.log_truck(S, (0, 0, 0), yaw=0, node="truck", color="#a63a2a", second="#26303c", load=True)': "old flat-bed lorry, with one huge chained log if wanted",
    'wheels.cart(S, (0, 0, 0), yaw=0, kind="farm", node="cart", load=True, color=None)': "any cart by its kind: farm (two big wheels, shafts for an animal), hand (street cart) or barrow (wheelbarrow)",
    'wheels.mule_cart(S, (0, 0, 0), yaw=0, node="cart", load=True, color=None, second=None)': "two-wheeled farm cart with hay, sacks and barrels; a drawn animal of the cast goes between the shafts",
    'wheels.bicycle(S, (0, 0, 0), yaw=0, node="bike", color="#2aa5a0")': "upright bicycle with a basket of flowers; wheels, cranks and steering move",
    'wheels.wheelbarrow(S, (0, 0, 0), yaw=0, node="barrow", load="leaves", color="#2f8f5a")': "wheelbarrow with leaves, mulch, soil, stones or nothing",
    'wheels.handcart(S, (0, 0, 0), yaw=0, node="handcart", load="stones", color="#3f6fa8")': "two-wheeled street cart with a push bar",
    'wheels.roll("car", "today", speed=3.0)': "the plan's node keys that turn a vehicle's wheels at a speed in metres a second",
}


def looks(add, derive):
    """no look of its own: the street uses day, morning, sunset, evening, dusk and night"""
