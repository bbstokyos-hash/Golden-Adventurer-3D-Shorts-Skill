"""trucks and work machines: rigid trucks, a semi with trailers (haulers.py)."""
PLACES = {}
ABOUT = {}
UNDERFOOT = {}
THINGS = {
    "haulers.truck(S, at, yaw=0, node=None, color='#2f6fb0', cab='flat', body='box', load=None, text=None)": "two-axle truck, 8.3 m; cab flat | nose; body box | flat | stake | tipper | tanker | canvas; load crates | sacks | logs | gravel | barrels on open bodies; t_w0..w3 spin on z (r .48), t_door rot y 0..-70; returns driver, bed, door",
    "haulers.tip_pose(angle, node='truck', cab='flat')": "node keys that lift a tipper's body to 0..50 degrees, with its tailgate and ram",
    "haulers.semi(S, at, yaw=0, node=None, color='#b3271f')": "three-axle tractor unit with bunk cab and twin stacks, 7.2 m; s_w0..w5 spin on z (r .51), s_fl / s_fr steer on y; returns fifth (the coupling point)",
    "haulers.trailer(S, at, yaw=0, node=None, kind='box', color='#b3271f', load=None, text=None, tow=None)": "trailer 12.4 to 13.2 m: box | flatbed | tanker | container | lowloader; tow=<node of the semi> couples it, then rot y of its node bends the pair",
    "haulers.couple(at, yaw=0, kind='box', bend=0)": "where a free trailer stands when it is coupled to a still semi: returns (at, yaw)",
}


def looks(add, derive):
    pass
