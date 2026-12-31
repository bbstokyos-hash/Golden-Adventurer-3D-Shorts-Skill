"""Fourteen more looks (light, sky and colour of a whole shot) and the things that stand in the sky or hang in the air (skies.py)."""
PLACES = {}
ABOUT = {}
UNDERFOOT = {}
THINGS = {
    "skies.moon(S, az=30, el=28, size=9.0, phase=1.0, node='moon', glow=True, color='#fff3d6', tilt=-18)": "big cream moon with grey seas and a halo, 380 m away; phase .15 thin crescent to 1 full; default place = the light of the look moonlit_night",
    "skies.sun_disc(S, az=108, el=12, size=7, node='sun', color='#fff2c0')": "visible sun with a wide bloom; give it the sun angles of the look",
    "skies.clouds(S, kind='heap', n=9, seed=1, node='clouds', height=(48, 190), spread=500, az=0, size=1.0, tint=None)": "real soft clouds with depth: heap, puff, storm, streak; every cloud a part clouds_0... to drift",
    "skies.cloud_sea(S, y=-40, seed=1, color='#cfc6ea', node=None, lumps=520, eye=0.0)": "the top of a cloud layer from above, out to the horizon, for mountain tops and aircraft",
    "skies.birds(S, at=(0, 30, -40), n=12, kind='vee', node='birds', seed=1, span=1.1, yaw=0, color='#2a2833')": "a wedge (vee) or a loose crowd (flock) of real small birds flying to +x, one moving part",
    "skies.smoke_column(S, at, h=40, r=3.0, color='#2e2a2c', lean=(.25, 0), node='smoke', seed=1, yaw=0, fire=False)": "heavy rolling smoke, dark at the foot, leaning with the wind; grows by scale",
    "skies.steam_plume(S, at, h=7, r=.55, color='#f3f5f8', lean=(.35, 0), node='steam', seed=1, yaw=0)": "short white plume of steam",
    "skies.rainbow(S, az=0, el=0, r=160, node='rainbow', strength=.34, double=True)": "faint wide rainbow with a second bow; stands opposite the sun",
    "skies.aurora(S, az=0, seed=1, node='aurora', colors=('#40f0a0', '#b050e0'), strength=.8)": "northern light: three folded curtains whose rays wander by themselves; for night looks",
    "skies.lightning(S, at, h=120, node='bolt', seed=1, on=False, color='#e8eeff', glow='#7f8cff')": "forked bolt down to the ground point at; hidden (scale .001) until a plan sets the scale of bolt to 1 for a few frames",
    "skies.light_rays(S, at, yaw=0, tilt=35, w=8, L=30, n=5, node=None, color='#fff0c8', strength=.30, seed=1)": "fan of soft light shafts from an opening at `at`",
    "skies.fog_bank(S, at, w=120, d=40, h=6, node='fog', color='#dfe6ee', yaw=0, n=8, dense=.42)": "low drifting fog over water or a field; keep people in front of it",
    "skies.planet(S, az, el, size=40, kind='blue', node='planet', lit=-42, tilt=0, halo=True)": "a planet in the sky: blue, red, ringed, moon; for the look starry_night",
    "skies.star_field(S, n=1500, seed=1, node='stars', band=True, size=1.0)": "extra bright stars and the pale band of far stars",
}


def looks(add, derive):
    # (the seeds of the skies are chosen so that no brushed ice cloud is cut at the seam of the dome picture, which lies straight ahead)
    # a deep cloudless noon blue with short crisp shadows
    derive("clear", "day", sky=dict(top="#0636ac", mid="#1c74e8", low="#a4d8f8", cover=.0), grade=dict(contrast=1.12, sat=1.16, warm=.012), sun=(130, 56), sunc="#fff6e0", key=3.95, fill=.80,
           shade="#86aaf6", haze=("#a2d2f6", .0017), glare=.15, birds=True)
    # the standard beautiful day: big heaped clouds with warm tops and lilac undersides
    derive("fair", "day", sky=dict(top="#0b47c4", mid="#3590f2", low="#d3ebf6", cloud="#fff8ea", shade="#a3b0ec", belly="#b49ae0", cover=.22, tall=1.12, wisps=.2, seed=73), grade=dict(sat=1.16, warm=.014),
           sun=(134, 42), sunc="#fff0d0", key=3.75, fill=.92, haze=("#c2e0f4", .0022), birds=True)
    # golden hour: sun 12 degrees up from the right, long warm light, violet shade, the horizon glows
    derive("golden", "sunset", sky=dict(top="#3a66be", mid="#9db4dc", low="#ffcf78", cloud="#ffe2ae", shade="#b288aa", belly="#a47cbc", cover=.14, tall=.62, wisps=.2, seed=98, glow="#ffe9a6"), grade=dict(sat=1.16, warm=.022, vignette=.18, bloom=.32),
           sun=(108, 12), sunc="#ffbe74", key=4.3, fill=1.0, shade="#9484e2", pshade="#8f7cd6", people=(.46, .42), haze=("#f8bd84", .0030), figure="#fff0dc", glare=.32, birds=True)
    # pink and lilac early morning: soft low light from the left, a little mist in the haze
    derive("dawn", "morning", sky=dict(top="#5f78cc", mid="#d3a2d2", low="#ffd8c6", cloud="#ffd9d2", shade="#a792cc", belly="#b08cc8", cover=.14, wisps=.2, seed=147, glow="#fff0d6"), grade=dict(contrast=1.07, sat=1.12, warm=.004, lo="#2a245c", hi="#ffd9c8"),
           sun=(-74, 9), sunc="#ffb898", key=3.3, fill=1.12, shade="#a796ea", pshade="#a08cd8", people=(.36, .36), haze=("#eec3cd", .0052), figure="#fff0f0", glare=.30, birds=True)
    # an even pale grey ceiling, soft light without real shadows
    derive("overcast", "grey", sky=dict(top="#a4b0c0", mid="#c2cbd5", low="#e2e6e9", cloud="#e6eaee", shade="#b6c0cd", cover=.55, glow="#eceff1"), grade=dict(contrast=1.10, sat=1.08, warm=.004),
           sun=(152, 52), sunc="#fbf6ee", key=1.05, fill=1.85, shade="#c6d0e0", pshade="#a9b4d4", people=(.10, .22), haze=("#d3dae1", .0044), figure="#f8f9fc", glare=.05, rays=.1)
    # dark towers of cloud and a cold hard light breaking through below them
    derive("thunder", "stormy", sky=dict(top="#0f1626", mid="#28344c", low="#a3aaa0", cloud="#8390a4", shade="#1c2438", belly="#20243e", cover=.70, tall=1.45, glow="#d3deea"), grade=dict(contrast=1.18, sat=1.10, warm=-.012, vignette=.28, lo="#0c1734", hi="#eef4ff"),
           sun=(122, 32), sunc="#e2ecff", key=3.7, fill=.62, shade="#6482cc", pshade="#5f78c0", people=(.36, .50), haze=("#5d6d80", .0040), figure="#eef2fb", glare=.10, rays=.3)
    # dark wet grey, blue-grey haze; add the falling rain as an effect
    derive("rain", "grey", sky=dict(top="#3c4a5c", mid="#5f6f80", low="#909da8", cloud="#8491a0", shade="#4c5a6c", cover=.86, glow="#98a5b0"), grade=dict(contrast=1.10, sat=1.06, warm=-.014, vignette=.26, lo="#122036", hi="#e6eef6"),
           sun=(150, 50), sunc="#dfe8f2", key=.75, fill=1.42, shade="#9fb2cc", pshade="#7f92ba", people=(.10, .32), haze=("#7c8a97", .0090), figure="#dde4ee", glare=.03, rays=.05, lamps=.7)
    # a thick pale morning haze that swallows everything beyond about 60 m; the sun is a soft glow ahead
    derive("mist", "morning", sky=dict(top="#9db3d2", mid="#c2ced9", low="#dcdcd8", cover=.0, glow="#fff3d6"), grade=dict(contrast=1.08, sat=1.10, warm=.008, lo="#223056", hi="#fff0d4"),
           sun=(24, 17), sunc="#ffebcc", key=1.9, fill=1.55, shade="#bccbe6", pshade="#a3b2dc", people=(.22, .28), haze=("#d9dbda", .0260), figure="#fbf8f4", glare=.26, rays=.9)
    # just after sunset: deep blue above a last orange band, lamps lit
    derive("bluehour", "dusk", sky=dict(top="#081150", mid="#1e3da6", low="#ff9450", cloud="#8a68b4", shade="#2c357e", cover=.0, wisps=.2, seed=101, glow="#f58a58"), grade=dict(contrast=1.10, sat=1.16, warm=-.012, vignette=.22, bloom=.44, lo="#0e1458", hi="#ffd2a4"),
           sun=(-84, 6), sunc="#ff9c74", key=1.6, fill=1.10, shade="#6a80ea", pshade="#4f5cc8", people=(.40, .50), haze=("#4e5cac", .0048), figure="#c4cbf2", glare=.20, rays=.4, lamps=1.45)
    # a clear night under a bright moon: saturated blue, readable shadows, stars, lamps lit; the light comes from where skies.moon() hangs by default
    derive("moonlit_night", "night", sky=dict(top="#060f40", mid="#112e80", low="#3156a8", cloud="#5f7cc8", shade="#26397e", cover=.0, wisps=.2, seed=52, glow="#38589f"), grade=dict(contrast=1.10, sat=1.14, warm=-.026, vignette=.26, bloom=.42, lo="#0c1658", hi="#dce8ff"),
           sun=(30, 28), sunc="#b4ccff", key=2.3, fill=1.28, shade="#5a74e0", pshade="#4a5ac4", people=(.42, .46), haze=("#2c4b96", .0042), figure="#b8c6f4", glare=.12, rays=.4, lamps=1.45)
    # hot saturated noon over turquoise sea and sand: high sun, warm bounce, small puffs of cloud
    derive("tropic", "day", sky=dict(top="#0560d2", mid="#18a0f2", low="#baf0f2", cloud="#ffffff", shade="#9cc8f0", cover=.18, wisps=.0, seed=73), grade=dict(contrast=1.10, sat=1.20, warm=.018, lo="#0c2c5c", hi="#fff0c0"),
           sun=(126, 62), sunc="#fff2cc", key=4.25, fill=1.12, shade="#a6ccee", pshade="#9cc0ec", people=(.24, .30), haze=("#b4ebee", .0019), glare=.20, birds=True)
    # dry ochre haze, the sun a pale disc: sandstorm edge, drought, battle smoke
    derive("dusty", "desert", sky=dict(top="#b48e5a", mid="#d2ad76", low="#e2c89a", cloud="#ecd3a6", shade="#c09a68", cover=.0, wisps=.2, seed=144, glow="#fff6da"), grade=dict(contrast=1.05, sat=1.05, warm=.016, lo="#3a2a3c", hi="#ffe6b4"),
           sun=(32, 27), sunc="#ffd89c", key=2.7, fill=1.25, shade="#cdb09a", pshade="#b08c84", people=(.30, .32), haze=("#dcbb84", .0120), figure="#fdf0da", glare=.26, rays=.6)
    # a pale low winter sun: cool crisp light, long blue shadows, thin high haze
    derive("wintersun", "day", sky=dict(top="#4583d0", mid="#98c2ea", low="#f3efe6", cloud="#ffffff", shade="#b9c8e6", cover=.0, wisps=.35, seed=346, glow="#fff9ea"), grade=dict(contrast=1.10, sat=1.06, warm=-.006, lo="#142a5c", hi="#fff4e0"),
           sun=(114, 15), sunc="#ffeccf", key=3.9, fill=.98, shade="#8caef8", pshade="#8ea4ea", people=(.28, .38), haze=("#dfe7f2", .0032), figure="#fafaff", glare=.24)
    # a dark moonless night full of stars, with a faint cool fill so that people stay readable
    derive("starry_night", "night", sky=dict(top="#02040f", mid="#070d2a", low="#111a40", cloud="#39427c", shade="#0a0f28", cover=.0, wisps=.3, seed=144, glow="#050a20"), grade=dict(contrast=1.10, sat=1.12, warm=-.02, vignette=.24, bloom=.42, lo="#0a1148", hi="#d6e2ff"),
           sun=(146, 54), sunc="#9fb2f4", key=1.05, fill=.95, shade="#5468c4", pshade="#434fb0", people=(.34, .46), haze=("#10183c", .0050), figure="#9aa8dc", glare=.0, rays=.0, lamps=1.45)
