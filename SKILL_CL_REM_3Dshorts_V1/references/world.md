# Places

Look at `places.jpg` in this folder. Run `PY SKILL/tools/catalog.py` for the current list: places with their standing points and moving parts, objects, effects, looks.

| place | what is there | moving parts | looks it was made for |
|---|---|---|---|
| `harbour` | stone quay, cargo steamer, crane, boats, sandy town | `ship`, `crane`, boats | all outdoor |
| `seabed` | sand, weed, coral, a ship cut open | `wreck`, `hose` | underwater |
| `workshop` | inventor's room, blackboard, water tank | `toy` | indoor |
| `street` | eight shops, road with crossing, parked cars, trees, skyline | `car` | day morning sunset night |
| `airfield` | four-engine airliner, hangars, tower, lorries, goods | `plane`, `plane_p0` to `plane_p3` (propellers) | grey day morning |
| `railway` | red canyon, steam train, station, water tower, cactus | `train`, `signal` | day morning sunset night |
| `countryside` | house with porch, barn, big tree, lane, main road, field hills | `car` | all outdoor |
| `ocean` | sailing ship among green rock towers; people can stand on `deck`, `bow`, `stern` | `sailer`, `boat0`, `boat1` | all outdoor |
| `wellfield` | desert oil field: burning well, bulldozer with a long boom and a steel drum, water cannon, tents, sandbags, lorries, pond | `dozer`, `charge`, `tower` (straight), `wreck` (bent), `plunger`, `tanker`, `truck`, `flag` | desert dusk firenight |
| `tent` | command tent, field desk, carpets, lamp, map | `lamp` | tent firenight |
| `underground` | the same field cut open: layers of earth, pipe with rising gas | none | desert dusk firenight |
| `room` | a real room: walls, trim, window with a sunbeam, door, beams, a ceiling lamp; furnished as an `office` (desk, lamp, shelves, cabinets, clock, map) or a `parlour` (fireplace, sofa, rug, clock, map) | `door`, `clock_min`, `clock_hr` | indoor night dusk |

Room choices in the setup: `"room": {"wall": "panel" | "brick" | "plaster" | "paper", "floor": "planks" | "checker" | "slabs", "furnish": "office" | "parlour" | null, "w": 8, "d": 7, "h": 3.6}`. Two different rooms in one Short: in `places.py` write `import rooms` and `PLACES = {"office": rooms._room_place, "home": rooms._room_place}`, then give each its own setup. Standing points: `middle`, `window`, `door`, plus `desk` or `sofa`. Spin `clock_min` to show time passing. A room is a stage: keep the camera inside it (`span` up to about 6 m, `el` under 8), or it looks over the walls.

**Light from the place itself.** Street lamps, shop windows, ceiling lamps, desk lamps and fireplaces light the world around them in dark looks (night, dusk, indoor, firenight): warm pools on the ground and warm light on faces close by. The six nearest to what the camera looks at shine. In your own place, `S.lamp((x, y, z), "#ffc27a", k=6, range=9)` adds one; `P.house(..., brick="#a9533a")` gives an all-brick front whose lit windows also glow onto the street.

The richer worlds (houses, trees, cars, snow and ice, a creek, a factory) are in `worlds.md`.

Words and colours can be chosen in the plan, for example
`"setup": {"harbour": {"ship_name": "..."}, "airfield": {"town": "...", "airline": "...", "stripe": "#c8352b"}, "street": {"shops": ["...", "..."], "car_color": "#d9382c"}, "railway": {"station": "...", "engine": "#26324a", "number": "27"}, "countryside": {"house": "#f3ead2", "car": "classic", "village": "..."}, "ocean": {"ship_name": "...", "ship_color": "#c23227"}}`.

Every place also takes:
- `"season": "spring" | "summer" | "autumn" | "winter"`: blossom; orange and red leaves with golden grass; or snow on ground, roofs and treetops (pair winter with the `snowy` look and a `snow` effect).
- `"mountains": true`: a far range with forest, rock and snowy peaks behind the hills.
- `"dress": 0..2`: pebbles, grass tufts, wildflowers, twigs and (autumn) fallen leaves round every named spot; on by default in countryside, airfield and railway, light in the street, off indoors. `"bare": ["spot", ...]` keeps some spots clean. Successful Shorts show far more small detail on the ground than an empty lawn.
Your own place in `places.py` gets the same three from the setup under its own name.

A moving part is driven by keys: `"nodes": {"train": [{"at": 0, "pos": [-40, 0, -3.6]}, {"at": 0, "dur": 3, "pos": [4, 0, -3.6], "ease": "out"}]}`. `pos` is the place of the part itself, so read its starting value in the catalog first.

## Ready objects

| module | objects |
|---|---|
| `rides as V` | `car` (sedan, classic, wagon, suv, pickup, mini; `style="taxi"` or `"police"`), `lorry` (box, flat, tow), `track`, `steam_engine`, `wagon` (coach, goods, open) |
| `wings` | `airplane` |
| `sails` | `sailship` (returns the deck heights), `foam` round a hull |
| `land as L` | `cottage`, `shop`, `tower`, `barn`, `water_tank`, `picket`, `rail_fence`, `guard_rail`, `ribbon` (curved road) with `road_mat` town, country or dirt, `zebra`, `sign_post`, `traffic_light`, `telegraph`, `billboard`, `oak`, `pine`, `poplar`, `cactus`, `flowers`, `cliff`, `mesa`, `pillar` |
| `rigs as R` | `dozer`, `barrel_bomb`, `cannon`, `wellhead`, `derrick` (`wreck` 0 to 1), `lattice` (crane arm), `tent`, `tanker`, `pump`, `hose`, `sandbags`, `detonator`, `pipes` |
| `props as P` | crates, barrels, sacks, boats, steamer, crane, stall, bench, lamps, palm, tree, bush, grass, gulls, fish, weed, shelf, table and more |

A new kind of vehicle or building: copy the nearest one and change its outline. What makes an object convincing is in the list at the end of this page.

## A place of your own (`places.py` in the channel or the Short)

```python
import numpy as np
import looks, props as P, tex as T, land as L, rides as V
from kit import box, cyl, lathe, sphere, ground, many, sag, tube

def bakery(S):
    S.room = [-3.9, 3.9, .2, 3.4, -2.8, 7]                 # the camera stays inside x0 x1 y0 y1 z0 z1
    P.mats(S)                                              # shared materials (wood, steel, stone, colours)
    looks.dome(S, "indoor")                                # one line per look the plan will use
    S.mat("tiles_w", "#e9dcc0", T.get(S.texdir, "tiles_w", T.slabs), 1.2, .6)
    S.add(ground(8, 10), "tiles_w")
    S.add(box(8, 3.5, .2), "cream", (0, 0, -3), ink=.03)
    P.table(S, (0, 0, -1.2), w=2.6)
    S.node("door", (1.2, 0, -2.85))                        # a moving part
    S.add(box(1, 2.1, .08, .02), "wood_teal", (.5, 0, 0), ink=.03, node="door")
    P.board(S, "BREAD", (-1.5, 2.2, -2.85), 1.8)
    S.spot("counter", (0, 0, -.3))                         # standing points for the plan

PLACES = {"bakery": bakery}
```
Then `"set": "bakery"` in the plan.

Axes: metres, y up, the default camera looks towards -z. `S.add(mesh, material, at, rot, ink=, node=, shadow=)`; `ink` is the width of the dark outline in metres (about .03 near, .05 to .1 far away). `rot` in degrees, turned about y, then x, then z. Read `lib/outdoors.py` and `lib/sets.py`: the built-in places are the best examples.

**The story's key object as a moving part with moving pieces.** Build it as one function so it can go into several places:

```python
import rides as V, props as P
from kit import box, cyl

def coffee_cart(S, at, yaw=0, node="cart"):
    S.node(node, at, (0, yaw, 0))                          # the whole object; plan keys move it in world metres
    V.car(S, (0, 0, 0), 0, "classic", "#e2552b", "#f7ead0", node=node)   # ready objects take node= so they ride along
    S.add(box(.8, 1.7, .8, .05), "steel_dark", (-3.1, .48, -.4), node=node, ink=.03)
    S.node(node + "_lid", (-3.4, .9, 0), parent=node)      # a child part: its place is in the parent's own metres,
    S.add(box(.56, .56, .04), "steel_dark", (.28, 0, 0), node=node + "_lid", ink=.015)   # and its keys too
    S.into = node                                          # everything added until S.into = None rides with it,
    P.sack(S, (-.6, 1.5, -.4), 90, .62)                    # also ready objects that take no node=
    S.into = None
    S.spot(node + "_back", (at[0] - 2.75, at[1] + .48, at[2] + .5))   # where a rider stands (`"ride": "cart"`)
```

- **Start an outdoor place** with `O._base(S, ("day", "morning", "sunset", "night"), [x0, x1, y0, y1, z0, z1])` (`import outdoors as O`): it sets the camera room, the skies for those looks, the shared materials and grass. Then add ground, roads (`L.ribbon`), buildings, trees and `O.hills` in two or three layers for depth.
- **When a built-in place fits the story, add your object to it:** `def my_road(S): O.countryside(S); coffee_cart(S, (0, .03, 7.2))`. Built-in places have their own moving parts (`car` in countryside and street). Move it out of the way with a key (`"car": [{"at": -5, "pos": [-60, 0, 8]}]`) when your object takes its place.
- **Materials:** after `P.mats(S)`, `L.mats(S)` and `V.mats(S)` many named materials exist (wood, wood_dark, steel_dark, steel_grey, brass, rust, sack and colours); `catalog.py` prints the full list under MATERIALS. Make new ones with `S.mat(name, colour, texture, tile, rough, metal=, emit=, bump=)`.
- **Check it without drawing:** `PY SKILL/tools/catalog.py places SHORT` builds your places in about a minute and lists their standing points and moving parts, with the place of each.
- **Size it for the vertical frame.** The picture is only 0.56 times as wide as it is high. At `full` size it is about 2 m wide, so a 5 m car seen side-on never fits. Show long objects from the front or a corner (`az` 30 to 60), or as `wide`.

## Hero machines and close-up props (`lib/machines.py`, `import machines as M`)

- `M.tank(S, at, yaw, node="tank", color="#5f6b3c")`: linked tracks, road wheels, riveted plates. Moving parts `tank`, `tank_turret` (turn on y), `tank_gun` (tilt on z); a standing point `tank_top`.
- `M.gauge(S, at, yaw, name="boiler")`: a dial with green, yellow and red zones. `boiler_needle` turns on z from -135 (empty) to +135 (full): `"nodes": {"boiler_needle": [{"at": 0, "rot": [0, 0, -100]}, {"at": "L5:2", "dur": 2, "rot": [0, 0, 120]}]}`.
- `M.screen(S, at, yaw, kind="monitor" | "tv" | "phone", text="ALL OK", color="#7dffa8")`: a glowing screen with words on it; it lights faces near it in dark looks.
- `M.flag(S, at, yaw, colors=(...), stripes="h" | "v", node="flag")`: cloth in folds on a pole; make it wave with `"swing": [[0, 14, 4], [0, .3, .6], 2.4]`.
- Cars: `V.car(S, at, yaw, "sedan" | "classic" | "wagon" | "suv" | "pickup" | "mini", color)`; an olive `suv` makes a field car.

A hero object is the thing the story is about: put it in the first seconds, big, and return to it close up. Close-ups of dials and screens are cheap, clear "proof" shots.

## Fire, smoke, explosions

`"flames": [{"kind": "pillar", "on": [24, 0, -26], "h": 72, "w": 30}]` in a shot. Kinds: `pillar` (roaring jet), `camp`, `smoke`, `blast` (once, at its cue, `dur`), `glow`, `sheet`, `flash` (blinding white), `gas` (pale, unlit). `at`, `until` and `grow` time them; a `glow` behind a `pillar` makes it light the haze. They bring their own sound (`"sound": false` to stop it, `"gain_db"` to set it).
Put the fire light on the world with `"key": {"from": [x, y, z], "color": "#ff9a55", "k": 1.0, "people": 0.7}`, so that light and shadows come from the flame.

**Engine smoke** has depth and light of its own (`lib/smoke3d.py`): `"flames": [{"kind": "engine", "on": [x, y, z], "v": 5, "air": [-0.3, 0, 0.2], "beat": 4, "L": 2.4, "soot": 0.5, "zero": T}]`. `on` = the chimney at second 0 of `zero` (the film second at which the shot starts), `v` = its speed along x, `beat` = puffs a second, `L` = life in seconds, `soot` 0 white steam to 1 coal smoke; `jet` = a blast to the side. Use it for every steam engine: solid puffs read as balls.

**Soft clouds:** `highsky.volume` makes a cloud the engine looks into; `highsky.put` places it. For people in the air use the places `highsky` and `highgold`.

## Water

`S.mat("sea", "#ffffff", T.get(S.texdir, "sea", T.water), 15, .18, bump=.55, flow=(.007, .012))` flows by itself; `flow` is the speed in the two directions of the surface. Water can be calm, spin as a whirlpool (a funnel-shaped surface with foam arms on a node with `spin`; boats as children of turning nodes), run as a torrent, break as a wave or fall; build the surface yourself in `places.py` and let `pour`, `spray` and `splash` do the moving water.

Water that falls, shoots up or splashes is painted, through `"flames"` like fire:

| kind | what | sizes in metres |
|---|---|---|
| `pour` | falls through a hole; `on` is its foot | `h` height of the fall, `half` half its width, `fall` seconds until the first water lands, `melt` how softly it leaves the water above |
| `spray` | the foam where water lands or is churned | `h`, `w` of the picture, `wide` half width of the foam |
| `splash` | one crown, once | `h`, `w`, `wide` half width of what fell in |
| `geyser` | a jet that opens and rains back | `h`, `w` |

A `pour` without a `spray` at its foot looks pasted on. When the pool fills, give both the same `"rise": [seconds after the cue, seconds it takes, metres]`. `"tint": "dirt"` turns `spray` and `splash` into thrown earth, for drills and digging. A drill also needs a hole that grows with it: a node that sinks while the cut-away ground around it is shown in section.

`P.boat(S, at, L, yaw, mat, node, oars=True)` builds a rowing boat; its oars are the nodes `<node>_oarL` and `<node>_oarR`. Let a sitting person `ride` it and `grip` them.

- Big water is a **surface with flowing texture and a few torn white streaks**, never a cloud of balls.
- `burst` with `"shape": "drop"`, small `r` and `"ink": 0` for spray; `puffs` with many small ones only where water hits the ground.
- Water from a jug: `lib/pourwater.py` (stream, first drops, tail) and `"fx": [{"kind": "wsplash", ...}]` where it lands.
- Whatever floats must tilt, drift or bob.

## What makes it look right

- **Three depths.** Something near the camera, the stage, and a far skyline. An empty middle is fine, an empty edge is not.
- **Texture on everything big.** Plain colour only on small things.
- **Warm light, cool shade.** Each look sets this. Put the sun to one side so shadows fall across the ground towards the viewer.
- **Saturated things, calmer ground.** People must be the brightest or the most colourful spot.
- **Round the edges** (`box` has a bevel) and tilt, stack and repeat objects unevenly.
- **Readable words in the world**: one or two signs, large letters.
- **Ink** on objects people touch and on silhouettes against the sky; none on ground and sky.
- **Scale**: people are 1.8 m. Doors 2.1, tables .8, barrels 1, trucks 6 long.
- **Draw the joints.** Dark line on the outline *and* on inner edges: door gaps, panel seams, kerbs. Boxes, round bars and cut shapes get this by themselves; add more with `S.line([[p, q], ...], width)`.
- **Real depth.** Window frames, sills, steps, eaves and wheel arches stick out and throw shadows; a flat picture of a window does not.
- **Strong, few colours.** Two main colours per object, one shared mood per scene, glossy paint on vehicles, light trim.
- **Nature in clumps.** Trees: trunk with roots, several separate crowns, light leaves on top and dark below. Rock: bands of colour, ledges, cracks. Grass and stones only where surfaces meet.
- **Two or three hazy layers** behind everything (trees, fields, hills), never a bare horizon.
- Built-in places have 260,000 to 860,000 triangles; stay below a million.

## This skill's own drawing style

`lib/style.txt` says `lit`. Soft light with a clear shade edge, rich colours, thin dark lines on near objects, blur behind people. `ink` in that file (or `SHORT_STYLE=ink` for one run) gives a flatter cartoon with lines on everything; a channel should stay with one.

## Looks

`day morning sunset grey night indoor underwater desert dusk firenight tent shop line snowy stormy salt` in `lib/looks.py`: sun direction, strengths, haze, sky, and the finishing grade. To add one in `places.py`, copy an entry, change it and register it with `looks.add("name", look, lamps=0)` (it gets the same finishing as the built-in looks), then compare a still with the ranges for luma (78 to 140), black level (11 to 41), white level (223 to 246) and saturation (72 to 139). Every look also lifts its darkest parts towards blue-violet (`"lift"` in the grade, about .09) instead of black, and lets the sun throw soft rays through haze (`"rays"`, 0 to 1.2).
