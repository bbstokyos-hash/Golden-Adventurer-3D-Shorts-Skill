# When something goes wrong

| sign | cause and cure |
|---|---|
| `script has N words but the timing file has M` | the script changed after the voice: run `voice.py` again |
| `unknown cue` / `that line has only N words` | a cue in the plan points past the line; hyphenated words count as one |
| `the camera can only travel inside one place` | a travel between two places: use a blend |
| `aligner heard` below 85 % | wrong recording, heavy noise or a changed script; listen first, then try `--model medium.en` |
| a name is mispronounced | spell it as it sounds in the text sent to the voice, then put the right spelling back in `words.json` (same number of words) |
| own recording sounds gated or watery | run again with `--no-denoise` |
| Gemini or ElevenLabs error | stop, tell the user what the message says; do not retry. 402 and 429 mean no balance or quota |
| a person floats or sinks | `at` needs the floor height of that place; spots already have it |
| somebody vanishes | behind an object or outside the frame: `check_plan.py`, then one still at that second |
| picture turns wide and distorted | the camera hit the edge of the place: use a larger `S.room`, a smaller `span` or another `az` |
| an object of your own is all black | it is inside out, so the ink shell covers it: turn its faces round or use `Mesh.outward` |
| water looks like popcorn or a solid block | give it a drawn water texture and white streaks, keep spray drops small (`r` about .02) and without ink |
| a hidden thing flashes up during a dissolve | the first key that hides it must lie before the shot: `{"at": -5, "pos": [0, -60, 0]}` |
| people missing from a lift, boat or lorry | with `ride`, `at` is counted from the vehicle, not from the place |
| something covers two faces at a table, wheel or desk | put the people left and right of it and the camera square to it |
| things flicker on a surface | two surfaces in the same spot: move one by 1 cm; on wide ground, seen from far, by 2 cm |
| fine stripes shimmer (ribs, boards, tiles) | they are thinner than a pixel at that angle: wider ribs, or fewer |
| letters on an object are mirrored or flicker | the four corners start at the lower left as the reader sees it; the letters stand 1 to 2 cm off the surface |
| `failed the frame check twice` | look at the named frames; a real one-frame flash in the plan (a sign shown for one frame) also triggers it |
| drawing people takes long | normal on the first full render; finished drawings are reused afterwards |
| `motion.py`: a foot slides | give the walk enough time (about 1.7 m a second), or stand still: no `walk` under half a step |
| `motion.py`: a hand stops short | stand nearer, or let the body lean and the knees bend; the arm is .63 m long |
| an elbow jumps in one frame | the hand crossed shoulder height with a folded arm: keep it on one side, or stretch it there |
| an arm crosses the face | another pose, or a movement whose arm goes up behind the head |
| the driver is missing or stands outside the cabin | `"ride": part` on the person, with `at` counted from the vehicle; tilt of the vehicle is not followed |
| the camera drifts through the glass of a moving cabin | `plans.riding()` instead of a plain pan |
| the focus jumps when somebody leaves the picture | `"blur": 0` on that shot |
| a thing swings past the lens | something stands on the side the camera travels along: hide it (`"hide": [part]`) or move the camera |
| `BrokenProcessPool`, `Unable to allocate` | too little free memory: close other programs, or set `PYTHON_CPU_COUNT=3` and run the same command again |
| `No space left on device` | free some space; `SHORT/job` and `SHORT/out/places` can be made again at any time |
| the computer went to sleep during a render | run the same command again; finished parts are kept. Keep it awake for a full render |
| voice, music balance off | never fix it by ear in `mix.wav`; change `music.energy` or gains in the plan and run `sound.py` again |
| blank or black pictures | the graphics driver refused: `--gl swangle`, or update the driver |
| `the graphics memory was full, going on with one browser tab` | nothing to do, the part is drawn again by itself; if it happens all the time start with `--tabs 1` or close other programs |
| the picture is one step behind the caption | never move the `delayRender` in `engine/src/index.jsx` out of the layout effect |
| `npm` blocked an install script | `setup.py --install` runs the esbuild step itself; run it again |
| only a few shots changed | the tools draw only what changed; run the same render command again and look at those shots and their joins |
| no serious fault is left, only taste | stop reviewing and show it: every further round costs an hour and may bring new faults |
| a solid animal takes minutes | its shape is made once and kept; the next shots are quick |
| `numba` is missing | run `setup.py` again: engine smoke needs it |
| a sign still shows the old words | delete that picture in `SHORT/job/tex` |
| `Access is denied` or a broken place in `out/places` | two tools were building the same Short at once: run `render.py`, `motion.py` and `peek.py` one after another |
| your own module is not the one that loads | Python has a module of that name already (`site`, `code`, `types` ...): choose another file name |
