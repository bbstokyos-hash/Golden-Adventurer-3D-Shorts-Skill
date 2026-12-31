# Ready worlds and their parts

Look at `worlds.jpg`, `worlds2.jpg` and `worlds3.jpg` in this folder. `PY SKILL/tools/catalog.py worlds` prints every ready place with its looks, settings, moving parts. `catalog.py things tree` (or car, house, snow, water, road ...) lists the building blocks with their settings. Look at a place before you plan in it:

```
PY SKILL/tools/peek.py sidestreet street.jpg --view "1,1.9,9.5, 0,1.1,0, 38" --look day --man "0,-4.6"
```
`--man` puts a red figure as tall as a person there: judge every size against it.

| kind | places | good for |
|---|---|---|
| town and houses | `sidestreet`, `corner`, `oldcorner`, `emptycorner`, `porchevening`, `garden`, `recordroom` | neighbours, cars, daily life, then and now, papers and proof |
| trees and country | `hilltop`, `park`, `creekroad` | one great tree, walks, a road over a creek, an accident |
| snow and ice | `iceshelf`, `icebreak`, `snowpit`, `snowcabin` | expeditions, digging, a frozen room, ice that breaks away |
| far north | `tradingpost`, `gallery` | bush planes on skis, a repair with what is at hand, making a propeller, winter turning into thaw; and the thing on show later |
| old mountain village | `mountainvillage`, `boulderbend`, `forgesquare` | clever tricks with simple tools, moving a great weight, swordsmiths, crowds in straw hats |
| works | `factoryyard` | building and showing a big machine |
| old desert kingdom | `haulroad`, `paintedtomb`, `labroom` | moving a stone giant, a contest of two crews, a painting that gives a clue, the proof in a lab |
| trenches | `trenches` | two lines above a beach, a trick with rifles that fire alone, night and morning |
| country railway | `hillstation`, `bog`, `cowline`, `seasidehalt` | a one-rail train that must balance, animals and a piano, small stations |
| old sea war | `galleydeck`, `foedeck`, `bayhills` | fleets with oars and sails, throwing pots, snakes, big crowds on deck |
| old siege | `siegewall`, `siegefield`, `wallwork`, `greeksquare`, `towersquare`, `sailhome`, `mudlorry` | a clever man against a giant machine, a hole in a wall, a night of work with water and mud, a crowd in a market square, a king who leaves |
| flying | `highsky`, `highgold`, `fighterfield`, `engineshed`, `engineinside`, `bankedtrack`, `seacoaster` | fighters among clouds, a field with parked planes, an engine on test, the inside of a carburettor, a motorbike race, a roller coaster |
| main line railway | `railcrossing`, `winterline`, `cuttrain`, `gorgeline`, `moderntrain`, `inventorattic`, `bossoffice`, `tunnelface`, `bikestreet` | a train that cannot stop, men on icy roofs, a brake cut open, a runaway on a cliff, an inventor and a boss, a tunnel |

`corner`, `oldcorner`, `emptycorner` and `porchevening` are one spot at different times: the same camera on two of them, with a blend, shows years going by.

Settings go into the plan: `"setup": {"sidestreet": {"season": "autumn", "car_color": "#d9382c"}}`. Outdoor places take every outdoor look.

## Ready, changed or new

Many people use this skill, so the same ready street in the same light can turn up on several channels. **Start from the story:** write down its place, time, country, weather and key objects, then compare. Each scene is decided for itself, so one Short can mix all three ways.

| way | when | what it takes |
|---|---|---|
| **ready** | it fits the story perfectly: right place, right time, right things in it | nothing, the plan names it |
| **changed** | the place and time are right, only colours, light, season or signs are not | a few lines in the plan's `setup`: other colours, light, season, signs, another corner of the place |
| **new** | everything else: another country or century, a missing key object, a different kind of place, or this one was used last time | a function in `places.py`, built from the blocks below |

"Close enough" is not a fit: a Greek market is no Roman forum, and a steam train is no tram. The same goes for objects, vehicles, clothes and animals: take a ready one when it is the right one, otherwise build the right one after its example.

**Changed.** `PY SKILL/tools/catalog.py surfaces sidestreet` lists the surfaces of a ready place, biggest first (`icebreak` takes about five minutes, the rest seconds). Give some of them other colours; joints, grain and stains stay:

```json
"setup": {"siegewall": {"recolor": {"cw_w*": "#b4bcc0", "cw_e*": "#a9b4ba", "cw_grey*": "#8f989c"}}, "sidestreet": {"season": "autumn", "recolor": {"grass": "#b59a4c"}}}
```
A `*` stands for any ending. Change three or four big surfaces that touch each other, not one alone, and keep the ground quieter than the people. Look with `peek.py ... --opt '{"recolor": {...}}'` before planning in it. Then stand somewhere else: a view from the far side of a ready place looks like another place.

**New, with a ready place as the example.** Look at its picture, read only its function (`catalog.py worlds` names it, the code is in `lib/`), and note what makes it work: how many layers, what lies on the ground, where the light comes from. Then write your own function with another layout, another landmark and the story's object, using the same blocks (`catalog.py things WORD`). That costs far less than inventing walls, trees and wheels again. Peek two or three times, repair, go on.

## Building blocks for a place of your own

| module | what is in it |
|---|---|
| `houses` | houses in many styles with porches, lit windows, front gardens, fences, gates, lamps, vegetable beds |
| `wheels` | cars of several times (open, closed, pickup, lorry), bicycle, carts, wheelbarrow; wheels turn and steer |
| `trees` | oak from sapling to giant, maple, blossom trees, a stump; four seasons |
| `groundwork` | lawns with real blades, paths, clay roads, leaves, flowers |
| `snowkit`, `icecamp`, `snowpit`, `icebreak` | cut snow walls, drifts, ice edge, camp, tents, sledges, bulldozer, snow carrier |
| `skiplane` | a ribbed metal ski plane with an open cockpit; plane, skis and propeller move; factory made, hand made and broken propellers |
| `tradingpost` | log house, church, a river steamer frozen in, a propeller workshop with every stage of the work, glue fire, balance stand, tools, barrels, firewood, furs, signs, snow drifts |
| `oldvillage` | halls, pagoda, gate, walls, stone and paper lanterns, bamboo, autumn maples; a rock that tilts and rolls, a bamboo lever, cart, timber frame; forge, anvil, blades that bend and break |
| `trains`, `rollingstock`, `airbrake` | steam engine with moving rods, tender, coaches, goods cars, diesel, signals, tracks; horse wagon, tunnel mouth, crossing; coaches cut open to show the brake |
| `monorail`, `stationbog`, `seasideend`, `raildress` | the one-rail train, stations, bog, seaside, and all that stands about there |
| `haulers`, `motors`, `racebike` | lorries, tractors, building machines; cars, motorbikes, scooters with doors that open; a racing motorbike |
| `planes`, `warbirds`, `bigengine` | aircraft of many kinds; two finely made fighters; a V12 engine as a hero object |
| `woods`, `streams`, `skies` | trees of all kinds from birch to palm, forests; sea, rivers, waterfall, cliffs; sun, moon, clouds, birds, northern light |
| `skyland`, `highclouds`, `coaster` | soft clouds with depth and land seen from the air; a roller coaster whose cars run by themselves |
| `wargalley`, `claypots`, `galleydeck`, `oldharbour` | oared warships in three liveries, pots that break, snakes that slither, deck gear, hills and bays |
| `citywall`, `greektown`, `siegetower`, `siegeplaces` | a city wall with a hole that opens, siege field and camp; a Greek town with houses, stoa, fountain, temple, stalls and pots; a 40 m siege tower on wheels; wet mud, jars, trough, pipes, torches, toy crane, bag of gold |
| `haulroad`, `stonegiant`, `sandtemple`, `nilekit` | the desert road, the statue on its sledge with ropes, temple front, palms, mud-brick houses, vats and jars |
| `trenches`, `forge` | sandbags, boards, wire, rifles, boats; plates, windows, stairs and girders for things of your own |
| `snowcar`, `works` | a giant snow car with door, steps, winch and wheels 3 m high; a small biplane; ramps, benches, chain hoist; road, creek, bridge, railing, silo, haystacks, autumn trees |

```python
import wheels, trees, houses
def my_street(S):
    ...
    wheels.car(S, (0, 0, 1.4), kind="coupe50", color="#d9382c", node="car")
    trees.tree(S, at=(-6, 0, -8), kind="oak", age="grown")
```

## Driving

Write the plan with a small Python script and `lib/plans.py` (`catalog.py plans` explains everything):

```python
import plans as P
S.add(0, "sidestreet", "day", P.view((1, 1.9, 9.5), (0, 1.1, .5), 38, push=2),
      nodes=P.drive("car", [(-11, 1.4), (-2, 1.4), (7, 1.4)], 4.6, r=.345))
```
`drive` turns the wheels exactly as far as the way is long, steers the front wheels in bends and follows the slope of the ground. `riding` keeps a camera outside the glass of a moving cabin, `towed` pulls a sledge behind a walking person, `spray` throws snow, dust or water up at the wheels.

## Things that bend, break, tip and grow

- **Bend:** build the thing as a chain of short links, each on the one before, and turn every link a little (`oldvillage.blade`, `bend_keys`). One stiff piece that turns looks like a hinge.
- **Break:** two halves that look like one piece until the crack. On the exact frame of the sound they part, with chips at the break and one flying piece of its own.
- **Lift with a lever:** pole, stone and rock keep touching. `oldvillage.lever_keys` and `rock_keys` work out both from one height. Hanging people have their head below the pole, and the pole never crosses a face. Order: people strain, nothing moves, the rock tilts, dust, it rolls, the fence breaks, dust again.
- **Tip a plane on its nose:** `skiplane` tells the angles. The skis turn the other way so that they stay flat on the snow. A little too far, then back.
- **A fast propeller** is a thin round haze (`NAME_disc`), not blades: blades for the first turns, then the haze takes over. The plane shivers with a small `bob`.
- **Something being made:** a part for every stage (boards, glued block, outline, rough, finished). Change the stage with a cut, and let the heap of shavings grow with it.
- **Hot metal:** glowing material, a warm `key` light from the hearth, sparks on each blow. Steam rises behind the hero object, never in front of it.

## Trains, planes, ships: how they were played

- **Wheels** turn by the metres they roll. `railplaces.rolling({"en": (X, r, 0), "c1": (X, r, 4)}, t0, t1, lock=...)` writes the keys for vehicles, wheels and driving rods; `lock` = the second from which braked wheels stand still while the train still slides. A stop is one long curve, and everybody on board leans.
- **The land may move instead.** For people on a train roof or in a plane keep them near the middle of the place and let the ground run past (`scn` in `winterline`, `land` and the `cl_` parts in `highsky`). Things near the lens should cross about half the picture width in a second; slower looks like standing still.
- **A flying plane is never quite still:** a little roll and pitch all the time, and it answers to its engine. A cough is a nod of 2 to 4 degrees and a drop.
- **Flames at the exhaust** stay lit and keep their long shape; only the length changes a little (`warbirds.fire_keys`, `burst_keys`).
- **Ships:** wakes are painted foam that fades out at its edges, never white strips. A sideways camera past a row of ships goes about 14 m in 1.75 s.
- **A leaning vehicle:** one node carries it and the people `ride` it. `"upright": 0.6` lets them straighten up against the lean.
- **A camera beside something that moves:** `"follow": "bike"` on the shot; all camera numbers are then measured from that part and go with it (`"follow_turn": false`: without its turning).

## A giant thing against small people: how it was played

- **Tower on wheels:** `siegetower.roll_keys(x0, x1, t0, dur)` moves it and turns every wheel by the way it goes; `push_world` and `push_grip` put people and their hands on the push bars. Below ground (`y1`) and tilted (`tilt1`) it sinks; squeezed-up earth (`siegeplaces.ridge`) belongs round the wheels.
- **Show its size** from low in front with people on or under it, then once from high up along the wall. From very far it is only a brown patch.
- **One world, several lights.** The side of a wall that faces away from the sun looks dull. Take a second look with the sun on that side (`greekday` inside, `greekout` outside) and change it with a cut.
- **A hole people look through** shows a whole face only from straight in front, with the head at its height.
- **A thing that lies on an edge** gets its height from that edge. When something odd shows inside a pipe or a box, first look at what it cuts through.
- **Chips and stones** come to rest flat: turn them by whole halves (180, 360 degrees), or one stands on its point for the rest of the film.
- **Carved words** grow line by line: one part for every state, changed on a blow of the mallet (`towersquare`).

## What made these worlds look real

- **Dense and layered.** Hundreds of small things on the ground, real buildings behind the people, then trees, then two or three rows of hills, and leaves or snow in the air. An empty lawn behind good people still looks cheap.
- **Snow needs room for light.** Ground a little darker than white (about `#d3d1ce`), a low warm sun, blue shade. Lumps brighter than the ground read as stones; drifts need edges that run out flat.

- **Snow and ice.** Many thin layers, flat broken pieces, tooth marks of the shovel, torn edges. Wavy lines read as cloth. Warm sun on it, blue in the shade.
- **Flying snow.** Small crumbs (radius under 8 cm near the camera). Big round puffs read as grey balls, from far away too.
- **Clouds.** One melted shape over many puffs, never separate balls.
- **Things that break** need their own part with torn ends, and what is in front must break with them. A crack runs in pieces, one to three frames apart, with chips at its tip. Change from "closed" to "open" with a cut, not during a camera flight.
- **Things that grow out of the ground** wait well below the grass (17 cm), or bare patches show early.
- **The ground in front.** A few small things (stones, rope, a tin, tufts) take away the empty lower third. Keep them off the standing points and off the side the camera travels along.
- **A crowded middle.** Something near the lens, the people, a crowd or a row of ships behind them, then hills: the strongest pictures had all four.
- **Poured water** is one bulging stream that thins as it falls and breaks into drops (`pourwater`), with a wet spot that grows. The cup or jug swings out to the side, so that the stream is not in front of the body.
- **Signs belong to the place:** solid boards with posts. Their words are settings (`sign`, `board`, `signs`); use names of your own story.
- **No flat boards.** Papers, signs and stamps have thickness, a lit side and a shadow.
- **Light in dark rooms** comes from things you can see: a lamp, a window, an open door.
