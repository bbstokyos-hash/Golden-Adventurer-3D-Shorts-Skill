# Movement that is right in every small action

Viewers forgive a simple drawing. They do not forgive a foot that slides, a hand that holds air or an elbow that snaps. This page is about that.

## Ready movements

`PY SKILL/tools/catalog.py moves` lists more than 100 (walk, run, climb, sit, kneel, slip, look, double_take, point, wave, cheer, shiver, dig, hammer, chop, rake, haul, push, carry, pour, plant, write, steer, ride ...); `catalog.py moves dig` explains one. On a person in a shot:

```json
{"who": "nico", "at": [1.2, 0.4], "move": [
  {"do": "walk", "at": 0.1, "to": 0.9},
  {"do": "dig", "at": "L4:3", "what": "snow", "times": 2},
  {"do": "wipe_brow"}]}
```

- `at` in a movement is a cue or seconds in the shot; without it the movement follows the one before. `"at": -0.4` begins before the cut, so the shot opens in the middle of the action.
- `to` and `x` are metres along the stage line (to our right in the picture), measured from where the person stands.
- `"at": [x, z]` on the person puts them on the ground of the place, also on snow drifts and slopes. Give a height only for a deck, a ladder or a roof.
- Steps, digging and blows bring their own puffs, crumbs and sounds, in the right frame and for the ground they stand on.
- `"carry_on": true` starts in the pose the same person had at the end of the shot before. `"together": true` moves a group in step; without it each one starts a little later, as people do.
- `"start": {"prop": "rake"}` sets the first pose. Held things: `catalog.py holds`; `"a+b"` puts one in each hand.
- A movement written by hand: `"acting": {"tracks": {channel: [[time, value, ease], ...]}}`; the channels are explained at the top of `lib/acting.py`, and `lib/actions.py` shows how the ready ones are made.

## Big movements with the whole body

`lib/bigmoves.py` holds the strongest ones, made to be read in one second: `stumble` `sit_crash` `leap_up` `leap` `lunge` `thrown` `blown_back` `duck` `slide_off` `wobble` (falls and jumps), `tell` `scold` `rage` `guffaw` `roll_laugh` `peer` `sneak_lid` `tiptoe` `proud_walk` (talk and temper), `lift` `heave` `toss` `catch` `hold_high` `rowing` `pull_valve` `cycle` `turn_sheet` (work); `smash` (a sledge at a wall) `heave_pipe` `grab` (hands go to a moving thing and stay) `march` `long_step` `hop` (rage) `bar_way` `stab` (points and jabs) `refuse` `whisper` `peek_out` `spot_below` `see_far`. `keys` takes your own keys in one list. A hook needs these: feet, hips, back, head and arms all have their part. A held pose with a new face is not acting.

Things that go with a body are worked out in the plan script with `lib/moveit.py`: `bake` turns every `move` into tracks first; then `held` gives the keys of a thing in both hands, `fly` a true throw, `tumble` a bounce and roll, `rattle` a thing that settles.

## Check it, then look at it

```
PY SKILL/tools/motion.py SHORT          # every frame measured: sliding feet, hands that miss, snapping elbows, things that hide a face
PY SKILL/tools/render.py SHORT --clip s07    # one shot, moving, with sound
```
Repair what `motion.py` finds before the hook preview. Then look at one moving clip of every kind of action: a still cannot show timing.

## Rules that came from repairing films

**Feet.** A standing foot keeps its place while the body moves over it. First and last steps are shorter. If somebody has to be in a new place, let them walk there or cut.

**Hands on things.**
- Arms are .63 m long. Stand close enough, or lean and bend the knees; never let the hand stop short.
- Give the hand a point of the world (`"rt"`, `"lt"`, or `"grip"` on a moving part). The tool then aims through the camera. A hand keyed by eye misses as soon as the camera changes.
- To slide a hand over a surface, grip one invisible part and move that part. Let go near where the hand goes next, or the body jumps.
- Near-black arms vanish on black tyres and dark doors: hold the bright rim, or stand against something light.

- A hand that grips something stays on one side of its shoulder. If the thing travels past the shoulder, move the person too, or let go (`"grip": []`) and take hold again. `"grip_in": 0.4` gives the hands that long to arrive.
- Doors, gates and lids that open have a hand on them from the first frame, or they look haunted.
- A hand target written as `[x, height]` counts from where the person stands at the start of the shot, not from where they have walked to.
- A big jug or pot held in front hides the person: hold it a little behind the flat figure, or beside it.
- A hand truck leans back towards the person who pushes it.

**Elbows.** An elbow changes sides when the hand crosses shoulder height (count the lean of the body). If the arm is folded at that moment it looks broken. Stretch the arm at the crossing, or keep the hand on one side for the whole gesture.

`"bend": [3, 3]` in a movement lets both elbows hang down whatever the hands do (heavy things at belly height); `4` does the same and swings over softly under the shoulder; `2` or `-2` keeps the side of a hand that holds something. `[1, 1]` ends it.

**Faces stay free.** Under a wide hat `cheer` sweeps the arms over the face: shout with the hands wide out instead (`rh` about [.62, .74]). A hand that goes from high on one side to low on the other goes out first, then down. Raised arms and long tools pass behind the head. The poses `face`, `shield` and `cower` cover the mouth: not while that person speaks.

**Timing.** Wind up slowly, strike in three frames, let it bounce, then settle. A state (an open mouth, a tool in the other hand) lasts at least three pictures, or it reads as a flash. The head looks first, the body follows.

**Everybody does something of their own.** One digs, one shivers, one looks up. Two people in the same pose look like copies.

**Marks on people last.** Snow, dirt and wet clothes must be the same before and after a cut, also in the last frames before a camera flight. Thrown snow sticks: `snowed` 0 to 1.

**Long robes.** The hem sinks into the ground when the person crouches or drops the hips. Use `stretch`, `tilt` and lean, or `hop`.

**People at a long thing** (a pipe, a beam, a rope) stand wholly behind it with the fists on top. Figures are flat and face the camera, so check both edges of the body. Whoever it is carried past needs .3 m of free depth. Near a wall leave half a body width (.3 m, a wide hat .35) on the wall side.

**Shouting.** `says` moves the lips and lets an angry face smile between words. For one shouted line leave `says` out and hold the face `shout`.

**A pose that must last** (`kneel`, `sit`) needs one more key at the end of the shot, or the person stands up when the last key is over. A later movement in the list cuts off keys of the one before it: put extra keys inside one `keys` movement.

**Standing height.** Take it from the model's own value (rail top, coach floor, deck), never by eye, and look at the feet: a sunken shoe is the first thing a viewer sees.

**Changing places.** When people stand somewhere else in the next shot, cut. A camera flight shows them jumping.

**Very fast shaking** (many turns a second) looks broken and can stop the render check. For big figures leave `act: "shake"` out.

**Dust.** Steps bring crumbs of the ground they stand on. A clean floor, a deck or a room has none: leave such a place out of `UNDERFOOT` in `places.py`.

**Left and right.** `look: "right"` is right in the picture. Somebody seen from the front who looks at a partner on the right of the picture looks `right`.

**Hats and helmets from behind.** Turn every new person round once before you use them.

**People and vehicles.** A moving vehicle has a driver you can see. A rider follows the place and the turning of the vehicle, not its tilt. An open car seen from straight above makes the driver look as if they lie down.
