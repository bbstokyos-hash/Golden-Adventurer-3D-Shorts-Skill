"""An ice shelf with an unloading camp, a supply ship and a giant snow car, and a shelf that breaks in two (icecamp.py, icebreak.py, snowkit.py)."""
PLACES = {'iceshelf': 'icecamp.iceshelf', 'icebreak': 'icebreak.shelf_break'}
ABOUT = {
    'iceshelf': 'polar ice shelf at a low ice edge: moored wooden supply ship, timber ramp, camp of cases, drums, tents and sledges, a giant snow car, wheel grooves running inland (looks polar, polargold, polargrey)',
    'icebreak': 'the edge of a huge ice shelf seen from high above: a crack runs across it and one half drifts out to sea; bergs and floes (looks polarlow, polar, polargrey)',
}
UNDERFOOT = {'iceshelf': 'snow', 'icebreak': 'snow'}
THINGS = {
    'icecamp.mats(S)': 'every material the icecamp blocks use (call it first); icecamp.snow_mats(S) = only the snow and ice surfaces',
    'icecamp.crate(S, at, w=1.0, h=.6, d=.7, yaw=0, mat="pine_w", text="STORES", snow=.08)': 'packing case with stencilled words and snow on it',
    'icecamp.drum(S, at, yaw=0, mat="ice_drum_r", lie=False, snow=.06)': 'fuel drum, standing or lying (ice_drum_r, _g, _k, _y)',
    'icecamp.sledge(S, at, yaw=0, load=True)': 'polar hauling sledge 3.3 m long with a lashed load',
    'icecamp.tent(S, at, yaw=0, w=2.3, L=3.1, h=1.8)': 'ridge tent with guy ropes, snow blocks on its skirt and a lamp inside',
    'icecamp.skis(S, at, yaw=0, seed=1)': 'skis and sticks stood in the snow',
    'icecamp.flag(S, at, h=2.5, mat="ice_flag_o")': 'trail flag on a bamboo cane (ice_flag_o, _r, _k)',
    'icecamp.timber(S, at, yaw=0, L=4.4)': 'stack of heavy timbers with snow on top',
    'icecamp.coil(S, at, yaw=0)': 'coil of rope with a small case',
    'icecamp.cart(S, at, yaw=0)': 'two-wheeled hand cart tipped on its shafts',
    'icecamp.tarp(S, at, yaw=0, seed=1, words=("STORES", "RADIO"))': 'stores under a lashed tarpaulin',
    'icecamp.blocks(S, at, yaw=0, seed=1)': 'wind wall of sawn snow blocks',
    'icecamp.anchor(S, at, yaw=0)': 'ice anchor with turns of rope',
    'icecamp.bamboo(S, at, yaw=0, seed=1)': 'bundle of spare bamboo canes',
    'icecamp.ship(S, at=(x, water_y, z), yaw=90, name="", moor=())': 'wooden polar supply ship 40 m long, as the moving part ship',
    'snowkit.snowfield(S, f, (x0, x1, z0, z1), cell=.2, far=300.0, mat="ice_snow", mat_far="ice_shelf")': 'the snow ground of a place as one sheet, fine near, coarse far; f(x, z) = its height',
    'snowkit.dunes(x, z, seed=1, level=[(x, z, radius)])': 'height of open wind-blown snow: swell, dunes, wind-cut ridges; level = flat patches',
    'snowkit.lee(x, z, [(x, z, radius, height)])': 'height of the drifts behind things',
    'snowkit.track(x, z, line, gauge=.5, wide=.1, deep=.016)': 'height of a pressed sledge or wheel track along a line',
    'snowkit.slabs(S, [(x, z, count, size)], seed=1, f=height, top="ice_snow", cut="ice_cut")': 'heaps of broken wind crust for an empty foreground',
    'snowkit.drift_lumps(S, pts, seed=1)': 'soft mounds of snow',
    'snowkit.peaks(S, seed, r0, r1, h, "ice_far", "ice_rock")': 'a far ring of snow mountains',
    'snowkit.clouds(S, seed, rows=((380, 11, 8, 66),))': 'heaped clouds',
    'snowcar.snowcar(S, "sc", at, yaw)': 'the giant snow car (after snowcar.mats(S))',
}


def looks(add, derive):
    # polar: a clear polar day, the sun low in the south-west (bearing 243, 25 degrees up)
    add("polar", dict(sun=(243, 25), sunc="#fff1dd", key=4.1, fill=1.05, shade="#a9c2f4", pshade="#93a6dc", people=(.26, .36), haze=("#cbdaf2", .0017), figure="#fbfaf6", glare=.22,
                      sky=dict(top="#1650b0", mid="#5796de", low="#e4ecf5", cloud="#fff6ea", shade="#a9b7d6", cover=.0),
                      grade=dict(contrast=1.10, sat=1.16, warm=.0, vignette=.46, bloom=.24, clarity=.24, sharp=.40, lo="#13204a", hi="#fff8ea", tone=.08)), 0)
    # polargold: the same day late, a golden sun 17 degrees up
    add("polargold", dict(sun=(249, 17), sunc="#ffdcb2", key=4.7, fill=1.0, shade="#9fb2ee", pshade="#9a98dc", people=(.34, .40), haze=("#d6cde6", .0018), figure="#fff3e4", glare=.34,
                          sky=dict(top="#2752b0", mid="#789fe0", low="#ffd9a6", cloud="#ffe6c8", shade="#b6a2cc", cover=.0, glow="#ffe2a8"),
                          grade=dict(contrast=1.10, sat=1.20, warm=.0, vignette=.48, bloom=.30, clarity=.24, sharp=.40, lo="#1a2456", hi="#fff0d4", tone=.09)), 0)
    # polargrey: flat grey light under a closed sky, more haze
    add("polargrey", dict(sun=(232, 34), sunc="#eef0f2", key=.8, fill=1.5, shade="#b6bfcc", pshade="#a2b0d6", people=(.2, .3), haze=("#c6d0dc", .0062), figure="#f2f3f6", glare=.12,
                          sky=dict(top="#5a7aa6", mid="#94acc6", low="#dce2e8", cloud="#eceef0", shade="#8292ac", cover=.78),
                          grade=dict(contrast=1.08, sat=1.10, warm=.0, vignette=.54, bloom=.20, clarity=.22, sharp=.38, lo="#16243e", hi="#f6f2e6", tone=.10)), 0)
    # polarlow: a clear polar evening, a warm sun very low in the north-east (bearing 58, 15 degrees up), long shadows: made for looking down from high above
    add("polarlow", dict(sun=(58, 15), sunc="#ffdcae", key=4.3, fill=.66, shade="#9db2e2", pshade="#97a6da", people=(.3, .4), haze=("#cfdcee", .0012), figure="#fbfaf6", glare=.14,
                         sky=dict(top="#1a52b0", mid="#6aa2de", low="#f1e4d2", cloud="#ffeeda", shade="#b0aed0", cover=.28, glow="#ffe6b8"),
                         grade=dict(contrast=1.10, sat=1.20, warm=.012, vignette=.46, bloom=.20, clarity=.26, sharp=.40, lo="#12204c", hi="#ffe6bc", tone=.11)), 0)
