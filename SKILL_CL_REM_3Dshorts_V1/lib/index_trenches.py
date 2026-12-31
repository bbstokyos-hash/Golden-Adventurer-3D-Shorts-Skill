"""The light list of what trenches.py offers: read without loading it."""

PLACES = {"trenches": "trenches.trenches"}

ABOUT = {"trenches": "two lines of trenches with sandbags, boards, lanterns and wire in dry hills above a beach with boats and ships; six rifles, each with a post of two tins that can fire it alone. "
                     "Looks trenchnight, day, morning. Setting gear = false leaves the posts out"}

UNDERFOOT = {"trenches": "dust"}

THINGS = {
    # after outdoors._base(S, looks, box) and trenches.mats(S)
    'trenches.trench(S, xl, xr, side, "tr_boards", "tr_bag", seed)': "a trench along z with board walls, duckboards and sandbags; side +1 = the front wall is the right one",
    'trenches.rifle(S, k, z)': "a rifle on the sandbags with a trigger and a muzzle flash as moving parts rif_k, trig_k, flash_k",
    'trenches.lantern(S, x, y, z, s=1)': "a lantern on a wall that lights its surroundings in the night look",
    'trenches.wires(S)': "two long rolls of barbed wire on posts",
    'trenches.boats(S)': "four rowing boats at the beach (boat0..3) and two dark ships far out",
}


def looks(add, derive):
    # a clear blue night: everything stays readable, lanterns are warm
    add("trenchnight", dict(sun=(140, 46), sunc="#b9d0ff", key=2.5, fill=1.05, shade="#4f62dc", pshade="#5a62d0", people=(.34, .44), haze=("#26408e", .0050), figure="#d2dcfb", glare=.2,
                            sky=dict(top="#0a1650", mid="#20409a", low="#6484d0", cloud="#7f96dc", shade="#2c3f82", cover=.36, glow="#eaf0ff"),
                            grade=dict(contrast=1.08, sat=1.16, warm=-.02, vignette=.40, bloom=.66, clarity=.26, sharp=.50, lo="#0e1860", hi="#dce8ff", tone=.12, lift=.12)), 1.5)
