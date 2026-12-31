# People

Flat drawn figures with a thick uneven ink line, near-white round head, pill body, thin black limbs, standing in a 3D world that throws their shadow. About 1.8 m tall; the head is a third of that.

Look at `people.jpg` (people, faces, poses, hand props), `clothes.jpg` (every hat, outfit and accessory), `folk.jpg` (the old mountain village and the trading post) and `bold.jpg` (the bold cast) and `crowd1.jpg`, `crowd2.jpg`, `crowd3.jpg` (the groups of the newer worlds) in this folder.

The built-in cast has 328 people and 14 animals (`sheep`, `camel`, `ox`, `horse`, `mule`, `duck`, `rooster` drawn like the people, seven solid ones below; face `strain` makes the ox lower its head and pull). For sea, air, trade and work stories there is a group with big readable hats, beards and uniforms: `skipper`, `admiral`, `mechanic`, `trapper`, `ace`, `keeper`, `painter`, `merchant`, `foreman`, `quartermaster`, `dockwoman`, `reporter`, `flyer`, `galley`. Several of them have warm skin tones (`"skin"`); give a channel's own people the same mix.

Groups that belong to a world:
- **Old mountain village:** `village_boy` `village_headman` `old_monk` `village_carpenter` `village_carpenter2` `sword_master` `old_smith`, `wrestler1` to `wrestler5` (big and heavy, bare chest), `villager1` to `villager10` (work jackets, long robes, straw hats); the `ox` pulls the cart.
- **Trading post:** `post_carpenter` `post_mechanic` `bush_pilot` `bush_pilot2` (`"goggles": 1` in the air, `0` on the ground) `fur_trader`; `museum_child` and `museum_guide` for the gallery.

- **Old desert kingdom:** `water_boy` `haul_foreman` `lean_governor` `rich_governor` `fan_bearer`, two crews `hauler1` to `hauler10` (blue belts) and `rival_hauler1` to `rival_hauler12` (red bands); later times `desert_scholar` `physicist` `physicist2`.
- **Trenches:** `trench_scout` `trench_friend` `trench_sergeant` `trench_mate1` to `4`; the other side `fez_captain` `fez_soldier1` to `3`.
- **Country railway:** `young_porter` `old_stationmaster` `local_driver` `local_fireman` `piano_lady` `hill_farmer1` `hill_farmer2` `mover1` to `4` `rail_guest1` to `8`.
- **Old sea war (bold line):** `old_general` `red_officer` `hungry_sailor` `red_sailor1` to `3` `old_rower` `red_crew1` to `12`; `violet_king` `tiny_king` `envoy_runner`; `blue_guard` `blue_laugher` `blue_sailor1` to `3`.
- **Flying:** `spotted_pilot` `spotted_pilot2` `spotted_pilot3`, `raider_pilot1` to `3`, `engine_engineer` (`engine_engineer_ride` with cap and goggles) `engine_maker1` `engine_maker2` `fitter1` `fitter2` `old_racer` `young_racer` `fair_gent` `fair_belle`.
- **Old siege:** `greek_architect` `greek_councillor` `greek_visitor` `greek_priest` `greek_girl` `greek_youth` `greek_town1` to `12` `greek_guard1` `greek_guard2`; the other side `siege_king` `siege_builder` `siege_soldier1` to `6`; today `field_trucker`.
- **Main line railway:** `young_inventor` `rail_boss` `loco_engineer` `loco_fireman` `dray_driver` `brakeman1` to `3` `platform_lady` `rail_grocer` `overall_kid` `thin_clerk` `tunnel_miner1` `tunnel_miner2`.

## Solid animals

`cow` `calf` `calf_patch` `bay_horse` `grey_horse` `chestnut_horse` `solid_camel` are real bodies with bones, muscles and combed hair, lit by the sun of the scene. Use them whenever an animal matters; the drawn ones are for the far background. `cow~3` is another cow of the same herd.

- What they can do in a plan is written at the top of `lib/cattle.py` (walk, heading, head, chew, tail, ramp) and `lib/horse3d.py` (path, rear, scare, head).
- Look at them full size in the scene, not on a sheet. Coats come out lighter in the sun than on paper: choose the colour a little darker than you want. A horse has short glossy hair, clear muscles and a dark eye.
- The first picture of each takes a while; finished shapes are kept.

## The bold cast

25 people with a weighted black outline (thin on the lit side, heavy on the shaded side) and richer hair and clothes; the same faces, poses, movements and held things as everybody else. Use their names like any other: `courier` `detective` `rocker` `deejay` `puddler` (child in a raincoat) `florist` `skater` `astronaut` `boxer` `ballerina` `magician` `beekeeper` `barber` `viking` `pharaoh` `lifeguard` `snowboarder` `striker` `hippie` `judge` `jester` `icecream` `dinokid` (child in a dinosaur suit) `diva` (opera singer) `rollerskater`.

- Keep one Short in one style: either everybody bold or nobody, so that the lines match. Extras such as `boxer~4` keep the bold line but wear everyday clothes and hair.
- A new bold person is a normal design with `"line": [2.3, 9.0]` (thin and heavy side in % of the face width) and `"arms": 0.9`. Every hat, outfit and hairstyle of the table below works with it.
- Extra hairstyles: `pony` `pigtails` `mohawk` `afro` `crop` `braid` `bubble` `flattop` `topbun` `widowpeak` `pomp` `dreads` `flow` `beehive` `buns`. Headwear that is drawn as hair (give no `hat` with it): `backcap` `veil` `horns` `nemes` `swimcap` `pompom` `wig` `jester` `paper` `dino`; colours `cap_c` and `trim_c`. Hat: `fedora`.
- Ancient Greek dress (`lib/greekdress.py`): outfit `plain` with `"skirt": [.34, .18]` (short), `[.5, .2]` (knee) or `[.84, .2]` (ankle), and details `chiton` `exomis` `overfold` `zone:#colour` `border` `meander` `himation:#colour` `chlamys` `linothorax` `strap_sandals` `drape`; heads `wreath` `fillet`; hats `petasos` `kausia` `helm` `helm_wide` `helm_peak` (give the person any wardrobe hat too); `shieldback` with `shield_c`, `shield_sign` (`star`, `rose`, `rings`). Crowds need people of their own: extras such as `greek_town1~2` wear modern clothes.
- Clothes of an old sea war (`lib/antique.py`): outfits `general` `seaman` `royal` `marine` `envoy`; details `glow` `trousers:#colour` `sandals` `tails:#colour`; hair `helm` (a crested helmet, `cap_c`, `plume_c`).
- Extra outfits, which bring the bold line by themselves: `courier` `trench` `biker` `tracktop` `raincoat` `florist` `skater` `astronaut` `boxer` `ballerina` `magician` `beekeeper` `barber` `viking` `pharaoh` `lifeguard` `snowboarder` `striker` `hippie` `judge` `jester` `icecream` `dinokid` `diva` `rollerskater`.
- `lib/bold.py` draws them, `lib/boldcast.py` holds most of their hair and clothes.

## New person (`cast.json` in the channel or the Short)

```json
{"baker": {"seed": 31, "hair": "curly", "hair_c": "#5a3322", "hat": "chef", "outfit": "apron", "wear": ["kerchief:#d8342b"],
           "body_c": "#d96b52", "body_c2": "#fff6e6", "moustache": "curled", "wide": 1.15, "tall": 0.96}}
```

**Keep them simple.** In the measured Shorts a person is a white circle, a pill and four black lines, and is recognised by three things: the shape of the head (hair or hat), one strong body colour, and one object. So:

- one hat or one hair shape, one outfit, one `wear` item, two at most
- no gloves, boots, sleeves, buckles or seams; hands are black dots, feet are short black strokes
- one clear colour per piece; detail goes into the world, not onto the person
- glasses only when they say something about the person
- if two people look alike when you squint, change the head shape, not the decoration

| key | choices |
|---|---|
| `hair` | none bald short swoop slick bowl long bun curly wild spiky, colour `hair_c` |
| `hat` | captain police beanie hardhat fire scarf bowler boater wide ranger flatcap tophat straw pith wrap hood cap ballcap engine cloche chef bandana crown knight crested army bike pirate visor balaclava nightcap bucket fez beret wizard cowl aviator kasa (straw cone hat); `hat_c`, `band_c`, `trim_c`, `hat_tilt` |
| `outfit` | plain polo cardigan coat uniform overalls stripes vest hivis waistcoat robe kimono tunic shirt apron suit tux jumpsuit firesuit safari aloha dress labcoat harness armor hoodie poncho soldier sweater haori (open jacket over wide trousers) hakama (wide trousers) happi (short work jacket with a sash) mawashi (bare chest and sumo belt; `body_c` is the skin); `body_c`, `body_c2`, `tie_c`, `trim_c`, `apron_c`, `sash_c`, `pants_c` |
| `wear` | list of `"name"` or `"name:#colour"`. On the body: bowtie tie flower badge nametag lanyard strap belt toolbelt pouches chain medal necklace beads muffler kerchief camera braces pen sash walkie. On the head: headset headband headlamp shades aviators eyepatch monocle pencil grass earrings mask blush topknot |
| face extras | `glasses` true, `glasses_c`, `moustache` brush, walrus or curled, `beard` goatee or full (`beard_c`), `stubble`, `freckles`, `cheeks` true, `brow_c`, `skin` (keep it light: expressions need contrast) |
| build | `tall`, `wide`, `head_w`, `arms`, `legs`, `limb`, each around 1 |
| `seed` | any number; varies the hand-drawn wobble, blinking and breathing |

`"kind": "sheep"` makes a sheep, `"camel"` a camel. `name~4` in a plan gives a recoloured extra of the same build, good for crowds.

## Measured proportions (already built in; keep them when you add things)

| part | size |
|---|---|
| head | a true circle; a hat or hair covers about the top fifth |
| eyes | on the middle line, about a quarter of the face apart; each a tenth of the face wide |
| body | two thirds of the head wide, about one head tall |
| legs | 1.2 to 1.3 heads long, line 7 % of the head's width |
| outline | about 4.5 % of the face, thin at the upper left and thickest at the lower right |
| face shade | one soft cool crescent on the side away from the light |

For a new hat or garment use `lib/wardrobe.py`; for hair or an animal add a branch in `lib/puppet.py` next to the others, built from `ring`, `curve`, `P.inked` and `P.line`, and look at it with `catalog.py cast`.

## Painted detail (only when the story wants it)

`"detail": ["daubs", "pinafore:#fff6e6"]` in `cast.json` paints extra things on a person: working dirt, a long coat, checks, an apron and more; `catalog.py details` lists them. Without the list a person is drawn plain, as always. For a kilt use outfit `tunic` with `bare:#skin`, `pleats` and `clothbelt:#colour`; `beadcollar`, `hembands` and `headstripes` make a great lord. An `aviator` cap takes `cups` (earphones), `rim_c` and `crown_c`; `spots` puts dots on a muffler.

## Things they hold

`catalog.py holds` lists them, with one line for each: tools, books, papers, bags, ropes, lamps. `"axe+hat"` puts one in each hand. New ones go in `places.py`:

```python
import math
def umbrella(P, T):                      # (0, 0) is the hand; metres; T turns points with the hand
    P.line(T([(0, -.12), (0, .46)]), .014)
    P.inked(T([(math.cos(a) * .24, .40 + math.sin(a) * .13) for a in [math.pi * k / 16 for k in range(17)]]), "#c5432d", .012)
PROPS = {"umbrella": umbrella}
```
Then `"prop": "umbrella"` in the plan; also `prop_ang` (degrees), `prop_hand` (0 right, 1 left), `prop_top` (in front of the body).

## Poses and labour

`pose`: behind belly binoc carry cower cross down face fists flail grab hips hold offer plead point press push raise reach rest run salute shield shrug steer think up wave wipe.

`work` repeats with the whole body and looks far better than a held pose whenever somebody *does* something: swing (sledge, axe), dig, crank, push, pull, run, flail, crouchwalk, blow, pour, lug (stands with a heavy jug), lugwalk, shakejug (the last drop), haulstep (drags a great weight one slow step at a time). `"work": {"kind": "swing", "phase": 0.5}` puts two workers out of step; tool hits make their own sound. `"work": false` in a `do` event ends it.

More keys: `lean` `crouch` `sit` `stance` (feet apart, 0 to 1.2), `soot` 0 to 1, `goggles` 1 over the eyes, 0 pushed up (for `shades` and `aviators`), `tilt`.

Sitting high: `"dangle": 0.5` with `sit` lets the legs hang that many metres down (`"feet_x"` = half the distance between the feet). `"pegs": [["bike", [x, y, z]], null]` keeps feet on footrests of a moving part. `"toward": 0.4` draws a person that much nearer to the eye, so that a near leg passes in front of the machine.

## Turning round

The head is a ball. Face, hair, hat and beard are fixed to it, so they turn together, and the body follows a moment later.

- `look`: `left`, `right`, `up`, `down`, `camera`, or `[turn, x, y]` where turn 1 is 40 degrees to the right. A change takes a fifth of a second.
- `"view": "back"` shows the back of the head, `"view": "front"` turns round again, both in under half a second. `"round": -1` turns over the other shoulder.
- Use it: the reference Shorts hardly ever hold a face still. Somebody watches the disaster from behind, then turns to us with the verdict. In a talk, whoever listens looks at the speaker, and looks away before answering.
- Cover the turn with a reason (a sound, a shout, a name), and give the new face on the same cue.

## Acting

- Movement has weight by itself: a pose change dips first, overshoots a little and settles; heads, hats and arms follow late. Give it room: hold a pose for at least a third of a second.
- Pose first, then face: the pose must read from across a street.
- One change per thought. A mood change brings a quick blink and nod by itself; blinking, breathing and mouth shapes are automatic.
- `look` towards whatever the sentence is about; look at the viewer only for a joke, a plea or a triumph.
- Two people: one acts, one reacts half a second later. `deadpan` is the best reaction to madness.
- Crowds: give each extra a different pose and `hop`.
- A strike winds up for about 7 frames, holds 6, swings in 2 to 3. Debris starts on the contact frame.
- Comic, never cruel: no blood, no corpses in close-up.
