# Shot plan

`plan.json` = `setup` (choices for built-in places), `music`, `accept`, and `shots` in order.

## Time words ("cues")

Anything that happens has an `at`: `"L3"` = start of line 3, `"L3:4"` = its 4th word, `"L3:end"` = its end, `"L3:4+0.2"` = a bit later, or a plain number = seconds after the shot starts (negative = already running). Never type absolute seconds; cues survive a new voice. In a plan script let a small helper look up the word (`w("L5", "crack")` gives `"L5:7"`), so that a changed sentence does not shift every cue.

## One shot

```json
{"id": "s08", "at": "L5", "in": "travel", "set": "harbour", "look": "day",
 "cam": {"on": "docker", "size": "med", "x": 0.5, "y": 0.46, "az": 12, "el": 6, "push": 6, "pan": 2},
 "cast": [{"who": "docker", "at": [-1.2, 0, 2.2], "pose": "grab", "face": "strain", "look": "right", "lean": -0.2,
           "do": [{"at": "L5:8", "face": "shock", "pose": "up"}]}],
 "moves": [{"at": "L5:6", "dur": 1.4, "to": {"on": [2, 1.5, 0], "span": 3, "az": -8}}],
 "cards": [{"text": "65 TONS", "on": [0, 2.2, 0], "w": 1.9, "at": "L5:4", "style": "board", "color": "#26437f"}],
 "fx": [{"kind": "puffs", "at": "L5:9", "on": [0, 0.1, 2], "n": 20}],
 "nodes": {"ship": [{"at": 0, "pos": [0, -4, -30], "rot": [66, -48, 0]}]},
 "sfx": [{"kind": "creak", "at": "L5:3", "gain": -8}]}
```

**Joins (`in`)**: `cut`, `blend` (14-frame dissolve; add `"blend": 10` to change) or `travel` (the camera flies from the last framing to this one in about 1.35 s; only inside one place and one `look` flow; add `"travel": 1.1`, `"lift": 1.5` for an arc). Measured mix: about two thirds cuts, one third travels, hardly any blends. Cut on the word that brings the new thing; travel when the next picture is in the same place and the eye should be led there; blend only for "days later".
`whip` swings the old view fast to one side and the new one in from the other, silently (about 0.4 s; `"whip": 0.3`, `"whip_deg": 70`, `"whip_dir": "left"`). It may join two places: use it for "meanwhile, elsewhere" and for energy at a turn of the story, about one in eight joins at most.
**Slow push**: `push` runs freely through a normal shot and eases off in a long one (at most about 63 % closer); for a real move to a close-up, use `moves`. 
**Motion blur**: fast camera moves (travels, whips, quick pushes) smear the way a real shutter does. It is on by default; `"setup": {"motion_blur": false}` turns it off. Quick test renders skip it.

**Camera**: `on` = a person, a list of people, a spot name, or a point `[x, y, z]`. Frame by `size` (head height: `xcu cu mcu med full wide xwide`) for people, or by `span` = metres across the picture for things. `x`, `y` = where the subject's head sits, 0 to 1 from left and top. `az` turns round the subject, `el` looks down (+) or up (-), in degrees. `push` = % per second towards the subject, negative = away; `pan` = % of the width per second; `roll` in degrees.

**Lens.** People talking: `fov` 40 to 46. Big things, crowds, falling: 50 to 60. Leave it out for 34, a long gentle lens for quiet pictures. A `travel` lasts 1.2 to 1.6 s (the standard is 1.35) and a move inside a shot 1.2 to 1.8 s; below one second it feels like a jerk. Give both sides room: a shot that is entered and left by flights needs at least 1.4 s. `roll` and `shake` only on a hit.

The camera always drifts: typical push 8 to 15 %/s in short shots, 6 to 10 in longer ones, with pan 2 to 3 %/s (the default is 5.7 and 2.7). The camera never stands still: it drifts in every picture, chases the action with `moves`, whips between people and pushes in on hits (a `moves` entry of about 0.5 s to a closer `size`, plus `shake`). Pull back (negative push) when the size of the place is the point.

**Moves**: `moves` change framing inside a shot. Travels plus moves should come to 1 to 4 per ten seconds.

**Shot sizes**, share of time: faces very close 2 %, close 6 %, medium close 11 %, medium to full 37 %, wide with people 14 %, things close up 16 %, wide without people 15 %. `check_plan.py` prints yours.

**Places to keep clear**: captions sit at 64 to 69 % of the height. Heads above 62 %. Signs between 8 % and 60 %. The right tenth below the middle belongs to the app's buttons.

**People**: see `people.md`. Whoever listens turns to the speaker on the first words and nods, so no one freezes (`"react": false` turns it off; their own `look` events win). Act on words: every big gesture gets its own `do` event on the word that names it, and the rig adds the wind-up before and the overshoot after by itself. `at` = `[x, 0, z]` on the ground, or a spot name. More keys: `says` (line id whose words move the mouth), `hop` (bouncing, 0 to 1.5), `flip` -1, `scale`, `sit`, `crouch`, `flush` (red face), `tilt`, `lit` (tint), `turn`.
`do` events change any of them at a cue, plus `walk: [x, z]` with `dur` (`"gait": "run"` to run), and `act`: `strike` (wind up, swing), `jump`, `shake`, `blown` (thrown through the air, `side` -1 or 1, `far`, `high`, `dur`), `dive`, `duck`.
`work` = whole-body labour that repeats, see `people.md`. `"ride": "dozer"` puts a person on a moving part; `at` is then measured from that part.

**Signs (`cards`)**: `style` `board`, `tag` or `bubble`; `sub` = small second line; `until` = cue to leave (without it a sign stays to the end of its shot). Counter: `"text": "#", "count": [1000, 1000000], "count_dur": 0.8, "log": true`. Two to five per Short, three words at most, only for names, years and numbers being spoken.

**Effects (`fx`)**: `catalog.py` lists them with their parameters. Weather and air: `rain`, `snow` (drifting flakes; `n`, `wide`, `wind`), `leaves` (tumbling autumn leaves), `motes` (dust specks floating in a sunbeam, indoors; `size` = box in metres). Something should always move in the picture: when the people stand still, give the shot one of these, smoke, flowing water or a swaying part. A shot without effects gets background life by itself: a few birds far off outdoors, dust in the light indoors (`"life": false` in a shot or in the setup turns it off). `birds` can also be asked for: `{"kind": "birds", "on": [x, y, z], "way": [1, 0], "n": 7}`. Clouds drift slowly in every outdoor sky.
Measured: in successful Shorts something moves in almost every frame (only about one shot in ten is nearly still). Keep people working while they talk (hammer, stir, write, steer), keep machines turning, flags swinging and water flowing. Contact effects (dust, splash, debris) start on the exact cue of the hit.

**Camera sides:** a positive `az` puts the camera on the +x side of its target, a negative one on the -x side. **Hiding:** `"hide": ["name"]` on a shot hides a moving part for the whole shot.

**Moving parts (`nodes`)**: key times with `at`, `dur`, `pos`, `rot`, `ease` (`smooth linear in back`), plus `spin` (degrees a second) and `bob` ([height, tilt, seconds]), and `swing` ([[x, y, z degrees], [when each one leads, 0 to 1], seconds]) for oars, pendulums, doors in the wind. What must already stand somewhere when the camera flies in gets its first key at `-5`, not `0`.

**Hands on things**: `"grip": [["wheel", [0.27, 0, 0.3]], null]` on a person (or in one of their `do` events; `"grip": false` lets go). One entry for the hand on the right of the picture, one for the left: a node and a point in that node's own metres. The hands stay on the moving part and the body follows. Whoever turns, pulls, rows or pushes something needs this; keep the point below the chin and within .6 m of the chest.

**Opening shot**: plan it first, with the list in `story.md`. Start with the person at `med` or a `span` of about 4 m, already in `work`, then `travel` at 1.0 to 1.5 s.

**Big moments**: the camera punches in by itself on the first `shake` or hard sound (`hit`, `boom`, `crash`, `thud`, `crack`, `clang`) of a shot, about a fifth closer in half a second (`"punch": false` on the shot turns it off). One node key can combine `pos`, `rot` and `bob` or `swing`. A child part turns about its own pivot: a door hinged on y opens with `rot` [0, -100, 0] or [0, 100, 0], depending on the side. `"shake": [{"at": "L2:6", "dur": 1.3, "amp": 0.045}]` (an impact, fades by itself; `"steady": true` with `amp` .003 to .007 for engines and roaring fire). `"flames"` paints fire, smoke and explosions, see `world.md`. Order for an explosion: `flash` and `blast` on the same cue, `shake`, dark `burst` of debris, then people thrown with `act: "blown"` and a travel outwards.

**Keep it close.** The common mistake is standing too far away. A head is typically 31 % of the picture wide. One person: `cu` or `mcu`, or `span` 2 to 2.6. Two people: 2.5 to 3.5. Person with a machine: 3.5 to 6. Use more than 10 only when the size of the place is the point. The numbers under "time by shot size" in `check_plan.py` show it at once.

## A calm, clear camera

- One move in a shot, slow (`push` 1 to 4). No shake outside a real blow, no blur to look exciting.
- First decide what the sentence names, then place the camera so that this thing is in the picture completely when its word is spoken.
- Fly on to the next shot (`travel`) only where nobody has to change place. Whoever is still in view at the end of the flight must be in the next cast list too, in the same movement.
- A tall thing behind people needs a higher view (`el` 10 to 15). To show how big something is, pull back slowly; put a person beside it.
- The same camera on the same spot at another time (`"same_cam": true` with a blend) tells years going by in two seconds.
- `push` counts per second: 6 on a shot of three seconds cuts away almost a fifth of the picture. Check who stands at the edge.
- A hard sound (`hit`, `crash`, `thud` ...) makes the camera punch in. For a calm shot write `"punch": false`.
- In a `travel`, list the same moving parts with the same positions on both shots, or they jump during the flight.
- Work out where every head is for the first **and** the last framing of a move. A person at the edge drifts out, and one between two main people gets covered as soon as somebody leans.
- A camera that follows a walker starts a little later than the walk and lasts as long. One quick eased move runs ahead of the person.
- Two people who quarrel stand about 1.3 m apart with their heads nearly touching in the picture. Further apart they look like strangers.
- A face in a window or an opening needs an eye scan (left, right, up) and a push of about 6, or it reads as a still picture.
- Moving a camera in shows new faults: hands, shoes, the edge of the floor. Draw the changed shot again and look.
- `"glide": "linear"` in a move follows something at steady speed; `"out"` and `"in"` start or end fast. `"tilt"` in `cam` leans the picture and holds it.
- Over scenery let a flight rise: `"lift": 2.2` on a `travel`.
- A prop that hangs or flies through the picture must not cross a face. Draw stills at three moments of its way.
- Many cameras, vehicles or keyed parts: write `plan.json` with a small Python script and `lib/plans.py` (`catalog.py plans`). If the script stops, repair it first: the old plan is still there and the pictures show the old film.

## Planning method

1. Print the line and word numbers; mark the words where the picture should change (70 % of joins land within 3 frames of a word start).
2. One picture per thought: 30 to 47 changes a minute, typical shot 1.5 s, a few of 2 to 4 s for spoken jokes, first change within the first sentence.
3. Write each shot's sentence first: *who does what to which object*. If you cannot, the shot is decoration; drop it.
4. Choose the size that shows that action and no more. Then differ from the previous shot in size **or** angle by a clear step.
5. Give everybody on screen something to do, also in the background, and let faces change on the word that changes the mood.
6. Set the light: same light inside one scene; a new look for a new time. Failure at sunset or night, success in the morning reads without words.

## Music and sound in the plan

`"music": {"mood": "curious", "bpm": 129, "energy": [["L1", 0.9], ["L6", 0.5], ["L14", 0.3], ["L18", 1.0]]}`. Energy below 0.3 leaves almost only plucks: use it right before the success. Effects for signs, counters, splashes, steps come automatically; every camera travel, move and whip is silent (`"move_whooshes": true` in setup gives them a whoosh); add `sfx` for what they miss, `"mute_auto": true` to silence a shot. Plain cuts stay silent too (`"cut_whooshes": true` in setup adds a short whoosh to cuts far from any other). For the big beats add them by hand: `riser` (1 to 1.5 s) ending on the reveal word, then `hit` on it; `sub_drop` under a sad or ominous turn; `swish` on a fast flick of a sign or prop. Effects take the space of the place by themselves (a short slap outdoors, a warmer tail in rooms), and whooshes travel across the stereo picture. Never add a whoosh for the camera; use one only when a thing in the picture visibly flies past.

**Quiet moments:** `"rests": [["L7:3", "L8", -14]]` in `music` lets music and air sink for a moment while the effects stay; `"effects_db": 2` makes all effects louder or softer. If the music check says the voice is too low, look at the voice recording first: its loud and soft words may be far apart.
**Your own sounds:** `noises.py` in the Short with a function `install()` that adds makers to `synth.SFX` (see `lib/enginesounds.py`: old aircraft engines, motorbikes, coaster, bells of metal, water, valves).

**Storyboard moment:** the storyboard draws each shot at 60 % of its length. A sign, counter or gesture cued later is not in that picture, so add `"still": "L7:4"` (a cue) or `"still": 1.2` (seconds into the shot) to the shot to draw it at that moment.

**Signs per Short:** two to five different signs. A counter that keeps counting over several shots (10, 50, 100 MILES) counts as one.
