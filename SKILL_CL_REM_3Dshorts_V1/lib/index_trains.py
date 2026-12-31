"""Railway: curved track, trains old and new, signals and a station platform (trains.py)."""
PLACES = {}
ABOUT = {}
UNDERFOOT = {}
_C = "color, node, parent='loco node', dx=... to hang it on the engine; "
THINGS = {
    "trains.track(S, path, H=None, seed=1, ballast=True, near=None, weeds=.4, stones=1.0, worn=False)": "railway track along a curved (x, z) path over ground H: stone bed with single stones, sleepers, plates, spikes, real rails, joints. Rail top .34 above the ground point. Returns f(s) -> (x, y, z, yaw) for setting vehicles on the line; worn=True: a forgotten line",
    "trains.steam_loco(S, at, yaw=0, node=None, color='#1f4a2e', lining='#d9a441', number='7', front='buffers', bell=None, wheels='#7d2420')": "rich steam engine, 10.6 m; front 'pilot' = iron wedge and one big lamp. Wheels, rods and crossheads move together: trains.rod_pose(angle, node) or trains.run_keys(metres, t0, t1, node). Also smokedoor, firedoor, regulator, brake, bell. Returns chimney, whistle, driver, fireman",
    "trains.tender(S, at, yaw=0, node=None, color=..., text='7', coal=.8, parent=None, dx=None)": "coal and water wagon behind the engine, 7.1 m; bg0 bg1 turn on y, w0..w3 spin on z (r .46)",
    "trains.coach(S, at, yaw=0, node=None, color='#7a1f24', lining='#e2b85a', text=None, lit=False, cls='saloon', roof=..., seat=..., parent=None, dx=None)": "passenger carriage with seats, racks and lamps inside, 18.8 m; cls 'saloon' or 'compartment'; door rot y 0..95, door2 0..-95; returns seats, aisle",
    "trains.boxcar(S, at, yaw=0, node=None, color='#8b3a2b', door_color=None, text=None, parent=None, dx=None)": "planked goods van, 10.3 m; door and door2 slide 2.1 m along x",
    "trains.flat_wagon(S, at, yaw=0, node=None, color=..., load=None, tarp='#6d7355', parent=None, dx=None)": "long flat wagon, 11.9 m; load logs, crates, pipes, tarp",
    "trains.open_wagon(S, at, yaw=0, node=None, color='#5b5f66', load='coal', high=True, parent=None, dx=None)": "short open wagon, 7.9 m; load None, coal, ore, sand; gate rot x 0..178",
    "trains.tank_wagon(S, at, yaw=0, node=None, color='#c9c4b4', text=None, text_color=..., parent=None, dx=None)": "riveted tank wagon with ladders, 9.3 m",
    "trains.brake_van(S, at, yaw=0, node=None, color='#6d3a2c', second=..., text=None, parent=None, dx=None)": "guard's van with a stove, two verandas and red tail lamps, 7.7 m; door, brakewheel",
    "trains.diesel_loco(S, at, yaw=0, node=None, color='#c8702c', second='#2d3a4a', line='#f0dcae', number='24')": "bonnet-type diesel engine with walkways, 16.5 m; door door2, fan0 fan1 spin on y, w0..w3 (r .50); returns driver, stacks",
    "trains.handcar(S, at, yaw=0, node=None, color='#a8322a')": "pump trolley for two, 2.4 m; beam rot z -16..16, w0 w1 (r .27); returns two standing points",
    "trains.buffer_stop(S, at, yaw=0, node=None)": "end of the line with a red beam and a lamp",
    "trains.signal(S, at, yaw=0, kind='semaphore', node='signal', h=6.2, light='red')": "signal facing +z; semaphore: arm rot z 0 = stop, 45 = go; kind 'lamps': light red, amber, green",
    "trains.points(S, at, yaw=0, hand=1, node='points', L=17.0)": "turnout with moving blades, frog, check rails, lever and target; returns the ends of both lines",
    "trains.level_crossing(S, at, yaw=0, w=6.0, node='gate', kind='gates')": "plank crossing with ramps, warning crosses and red lamps; kind 'gates' (four swing gates) or 'booms' (two striped booms)",
    "trains.water_crane(S, at, yaw=0, node=None, color=...)": "cast-iron water crane; arm rot y",
    "trains.platform(S, a, b, w=4.0, h=1.05, canopy=True, text='STATION', seed=1, node=None, color='#2f5a48', y=0, lit=True)": "station platform from a to b with the track on its right side (1.70 m from the edge): canopy, name board, clock, lamps, benches, luggage, flowers; returns standing points",
    "trains.couple(a, b)": "how far behind vehicle a the middle of vehicle b must stand",
}


def looks(add, derive):
    pass
