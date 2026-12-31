"""Cars and light vehicles of today and of the 1940s (motors.py)."""
PLACES = {}
ABOUT = {}
UNDERFOOT = {}
THINGS = {
    "motors.sedan(S, at, yaw=0, node=None, color=None, livery=None, text=None, lights=False)": "family saloon of today, 4.6 m; livery None, 'taxi', 'police', 'service'; w0..w3 spin on z (r .335), fl fr steer on y, door_fl door_rl rot y 0..-65, door_fr door_rr 0..65, wheel; returns driver, passenger, seats, doors, sizes",
    "motors.suv(S, at, yaw=0, node=None, color=None, livery=None, text=None, lights=False)": "family 4x4 of today with roof rails, 4.7 m; settings and parts as sedan (wheels r .375)",
    "motors.sports(S, at, yaw=0, node=None, color='#f0a51e', lights=False)": "low two-seat coupe with a tail wing, 4.3 m; w0..w3 (r .34), door_fl rot y 0..-62, door_fr 0..62, wheel",
    "motors.van(S, at, yaw=0, node=None, color='#f2efe6', text=None, load=True, word_color='#2456a8', lights=False)": "delivery van with parcels, 5.5 m; w0..w3 (r .35), door_fl door_fr rot y -68/68, door_side slides back (pos), door_bl door_br rot y -105/105, wheel",
    "motors.jeep(S, at, yaw=0, node=None, color='#6c6b41', lights=False)": "small open off-road car with canvas seats, spare wheel, fuel can and shovel, 3.5 m; w0..w3 (r .37), fl fr, wheel, screen rot z 9 upright to -97 folded",
    "motors.staff_car(S, at, yaw=0, node=None, color='#1d2230', second=None, lights=False)": "long formal car of the 1940s with flowing wings, running boards and a glass division, 5.3 m; w0..w3 (r .385), door_fl door_rl rot y 0..-68, door_fr door_rr 0..68, wheel; two empty pennant rods",
    "motors.motorbike(S, at, yaw=0, node=None, color='#b3261e', frame='#22232a', wheels='cast', parked=True, lights=False)": "road motorbike, 2.1 m; frame rot x = lean, steer rot y up to 32, w0 w1 spin on z (r .315), stand rot z 0..-78; returns rider, grips, feet",
    "motors.scooter(S, at, yaw=0, node=None, color='#7fc4b4', second='#f1ead8', parked=True, lights=False)": "small step-through scooter with leg shield and round lamp, 1.95 m; frame rot x = lean, steer rot y, w0 w1 (r .225), stand rot z 0..-88; returns rider, grips, feet",
    "motors.sidecar(S, at, yaw=0, node=None, color='#b3261e', second='#efe6d2', frame='#22232a', to=None, lights=False)": "sidecar that fits motorbike(..., parked=False): same at and yaw as the bike, or to='bike node' with at (0, 0, 0); w2 spins on z (r .315), screen rot z 22..-50; returns passenger",
}


def looks(add, derive):
    pass
