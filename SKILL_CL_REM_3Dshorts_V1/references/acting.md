# Acting the story out

The voice tells the story; the picture must **show** it. A strong Short can be followed with the sound off. Weak Shorts have people who strike a pose and wait while the voice describes things nobody does. `check_plan.py` refuses those plans.

## The method: line, verb, body, thing

Before writing `plan.json`, write a beat table for every line of the script:

| line | the verb on its word | who does it, with which body part | what thing moves | face on which word |
|---|---|---|---|---|

Then turn every row into plan events, each on its word (`"at": "L4:3"`):

1. **The verb is acted, not illustrated.** "He poured the coffee into the drum": the person tips a pot (`pose: "hold"` with `lean` 0.3 toward the drum), the coffee streams (`fx: stream`), and the drum fills (`fx: fill`). Standing beside a drum is not pouring.
2. **The story's key object is built and it moves.** Give every Short its own place (`references/world.md`) with the object the story is about as a moving part (`nodes`). It rises, drops, wobbles, deflates and drives on the words that say so. Use `"ease": "back"` for a springy overshoot and `bob` for something that floats.
3. **People touch the object.** Hands on it (`grip`, `hold`, `carry`, `push`), strain on the face, a wide stance (`stance`), knees bent (`crouch`). Four people lifting a thing beats one person pointing at it.
4. **A beat every second, a change every half second.** Write a pose, a face, a look, a step, a thing moving or an effect at least 8 times every 10 seconds. Between your beats the rig adds small moves on its own (a head tilt, a hand gesture, a lean, a knee dip on the next words, faster while a person talks), so together a pose or face changes every 0.3 to 0.6 s, as in the measured Shorts. `"fidget": false` on a person, or in the plan's setup, stops the small moves.
5. **Big shapes.** Crouches of 0.3 or more, leans of 0.25 or more, jumps, falls (`act: blown`), dives. Small changes read as standing still on a phone.
6. **The joke is shown.** When something is light, fake or absurd, show it with bodies. The strainers drop their effort one after another (faces from `strain` to `deadpan`, 0.05 s apart) while the thing keeps floating.
7. **People fill the screen.** No more than about 15 % of the time without a person. A wide picture of a place is a breath, not a scene: someone in it acts.
8. **Everyone acts.** Listeners react (the rig turns them to the speaker by itself). Give the side people their own small beats: a flinch, a glance, a laugh.

Ready whole-body movements (dig, climb, push, haul, wave, shiver ...) and how to keep feet and hands right: `movement.md`.

## The hook: a 10 out of 10

The first sentence and the first picture together must make a stranger stop scrolling within two seconds, with the sound off.

- **Frame 0 is the impossible thing happening**, with people already in the act. No setting, no walking in, no title.
- **Something moves before 0.6 s:** the object lifts, falls or explodes; a body jumps, strains or swings.
- **The object fills at least a quarter of the picture** in the strongest colour of the Short.
- **A face with an attitude:** dead calm, terrified or sly. A calm face over a mad act is the strongest pair.
- **The camera follows the result:** first change near 1.3 s, a big move near 2.6 s.
- **Score it** before showing the user. Give 0 to 2 points for each of these: strange in one sentence, the act seen in frame 0, motion before 0.6 s, the object big and clear, a face with an attitude. Below 9 of 10, rewrite the first line or the first picture.

- **Several pictures in the first sentence** (three or four), each showing the next thing that is named. Show the problem and the mad idea there, never how it ends.
- **Keep the air clean:** no dust or snow puffs in front of faces or the hero object.

## Many people in one act

- Give each person in a crowd another phase of the same work, another lean and another face. If all move in step, they look copied.
- Heavy and light bodies move differently: a wrestler sinks and pushes slowly, a boy hops.
- People watch the thing, not the camera. One person looks into the camera for the dry joke at the end of a line.
- Working hands stay on the thing (`grip`), and the thing moves with the hands: a plane goes along the wood, a ladle round in the pot, a pencil along its line.
- People at the edge of the frame leave it when the camera pushes in. Keep those who matter within the middle two thirds.

## A worked sample (invented)

Script line 1: *"Two brothers moved a whole lighthouse with nothing but bicycles."*

```json
{"id": "s01", "at": "L1", "set": "MY_COAST", "cam": {"on": [0, 3, 0], "span": 7, "az": 18, "el": -8, "fov": 48, "push": 12},
 "cast": [
  {"who": "pedro", "at": [-1.4, 0, 1.2], "pose": "push", "face": "strain", "stance": 0.9, "lean": 0.35,
   "do": [{"at": "L1:4", "face": "grin"}, {"at": "L1:9", "act": "jump", "face": "laugh"}]},
  {"who": "nico", "at": [1.4, 0, 1.2], "pose": "push", "face": "strain", "stance": 0.9, "lean": 0.35, "crouch": 0.3,
   "do": [{"at": "L1:6", "face": "shock", "look": "up"}]}],
 "nodes": {"lighthouse": [{"at": 0, "pos": [0, 0, 0], "rot": [0, 0, -3]},
                          {"at": 0.05, "dur": 0.6, "ease": "back", "pos": [1.2, 0, 0], "rot": [0, 0, 2]}]},
 "fx": [{"kind": "puffs", "at": 0.05, "on": [0, 0.1, 1.3], "n": 14}],
 "sfx": [{"kind": "groan", "at": 0.02, "gain": -8}]}
```

In frame 0 both brothers are already shoving, and the tower lurches with a springy overshoot at 0.05 s. Dust bursts and one brother looks up in shock as it tilts. The other grins and jumps on "bicycles". There are five beats in under three seconds, and every one is visible with the sound off.

## Before you show the storyboard

- Every row of the beat table appears in the plan on its word.
- `check_plan.py` prints no FIX for beats, hook, lines, idle people, empty screen or the key object.
- Look at the stills at 0, 0.4, 0.8, 1.2, 2 and 3 s with the sound off: a stranger can say what is happening.
