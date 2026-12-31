---
name: skill-cl-rem-3dshorts-v1
license: Proprietary, see LICENSE.txt
description: Makes finished vertical story Shorts from one sentence to the upload files - it checks and installs everything it needs, suggests viral topics, writes a hooked script, makes the voice, shows the cast and a 10 s hook preview, then renders (YouTube Shorts, Reels, TikTok; 1080x1920, 50-75 s) in a lit 3D cartoon style with flat inked characters, drawn by Remotion and three.js from the command line. Covers the whole job - story choice, script, voice (Gemini, ElevenLabs or the user's own recording), shot plan, render, music and sound effects, quality check and upload package - with every number taken from measurements of successful Shorts in this format. Use it when the user wants a narrated 3D cartoon Short, a true-story or "how did they do that" Short, a new topic for such a channel, or wants to continue or fix a Short made with this skill, especially when they mention Remotion, React or three.js or have no Blender.
---

# 3D cartoon Shorts with Remotion and three.js

One person tells one astonishing true story in under a minute, while small inked characters act it out in a bright 3D world and the camera never quite rests. This skill makes that video from an idea to the upload files.

**How it works.** You write three small files: `script.json` (what is said), `plan.json` (what is seen) and, if needed, `cast.json` / `places.py` (new people and worlds). The tools do the rest and measure the result.

Folder of this skill = `SKILL`. After setup, every command below uses the Python inside it:
`PY = SKILL/.venv/Scripts/python.exe` (Windows) or `SKILL/.venv/bin/python`.

## The user's path (keep it this simple)

The user only does five things: **say yes to installing (once per computer), save a voice key (once), pick or accept a topic, approve the script with the voice price, and approve the cast + hook preview before the final render.** You do everything else, and you never ask a question the files already answer.

```
setup check ─ install all (1 yes) ─ key saved? ─ topic (user's or 3 suggested) ─ script + hook + visuals (yes + voice price)
   ─ voice ─ cast sheet ─ storyboard + 10 s hook with sound (yes) ─ full render ─ sound, check ─ final video + upload package
```

## House rules

1. **The user approves four things only:** the topic, the script together with the voice price, the cast sheet with the hook preview, and the final video. Check and repair everything else yourself before showing it. Never show work with a known fault without naming the fault.
2. **One price, one yes, per Short.** Gemini and ElevenLabs cost money. Show the voice price once, beside the script (`voice.py ... ` without `--approved` prints it and sends nothing). The user's yes to "script + this voice price" covers that one voice request for that Short only, never another Short or a retry. On any error stop and report; never retry a paid call. A new voice sample (`--lines 1`) is its own small price and its own yes.
3. **Keys are saved once and never pass through the chat.** Before asking anything about keys run `PY SKILL/tools/keys.py status`. If a key is saved (environment variable, `keys.env`/`.env` in the project, or `~/.3dshorts/keys.env`), just use it: do not ask again in this or any later session. If none is saved, ask the user to make, once, a file named `.env` in the project folder with the line `GEMINI_API_KEY=their-key` (or `ELEVENLABS_API_KEY=...`), in their own editor; or to run `python SKILL/tools/keys.py set gemini` in their own terminal. Never ask for a key in chat, never print one, never write one yourself.
4. **Original work only.** Own story, own words, own characters. Do not recreate an existing video, channel, character or title, even when the user names one; take the topic and make something new.
5. **True stories need two sources.** Invented dialogue is fine when listed under `dramatised`; invented facts are not.
6. **Nothing gets uploaded.** Publishing stays with the user.
7. **The camera is silent.** Never put a whoosh, swish or riser on a camera travel, move, whip or cut, and never switch on `move_whooshes` or `cut_whooshes` unless the user asks. Sound effects belong to things that happen in the story (a door, a crash, a sign popping up), not to the camera.

## The stages

| stage | you make | check with | who decides |
|---|---|---|---|
| 1 Setup | working computer | `setup.py`, `setup.py --install`, `setup.py --test` | **user** says yes to installing, once |
| 2 Voice key | saved key | `keys.py status` | user saves it, once ever |
| 3 Topic | user's topic, or three scored ideas | score table below | **user** picks |
| 4 Script, hook, visuals | `script.json` + one picture idea per sentence | `check_script.py` + list below | **user** (with the voice price) |
| 5 Voice | `voice.wav`, `words.json` | listening list below | tool |
| 6 Cast and hook | `cast.jpg`, `plan.json`, `storyboard.jpg`, `hook.mp4` | `check_plan.py` + list below | **user** |
| 7 Render | `picture.mp4` | built-in frame guard | tool |
| 8 Sound and check | `final.mp4`, `qa.md` | `qa.py` + watching it | **user** |
| 9 Upload package | `publish.md`, `cover.jpg` | list below | user uploads |

### 1 Setup (once per computer, before anything else)

Check first, without changing anything:
```
python SKILL/tools/setup.py
```
It checks Python, ffmpeg, Node.js and the Remotion engine packages, the private Python packages, the free speech model and the saved voice keys, and ends with one line: what `--install` would add and its size. If anything is missing, show that line and ask **once**: "Install these now?" On a yes:
```
python SKILL/tools/setup.py --install      # installs every missing program and package in one go (Windows: winget, Mac: Homebrew)
python SKILL/tools/setup.py --test         # draws two pictures: the proof everything works
```
Every line must then say `ok`. On Linux, or where winget/Homebrew are missing, the tool prints the exact command for each program; give those to the user. Installing accepts each program's own licence; say so in the question.
Needs Node.js 18+, Python 3.10+, ffmpeg and about 2 GB of disk space. Remotion is free for individuals and companies of up to three people; larger companies need a Remotion licence. Say so when the user works for one.

### 2 Voice key (once ever)

`PY SKILL/tools/keys.py status`. Saved: move on, say nothing. Not saved: ask which voice they want (1 Gemini, 2 ElevenLabs, 3 own recording); for 1 or 2 tell them the one `.env` line from rule 3 and wait until they say it is done. Own recording needs no key.

### Channel kit (optional, once per channel)

Ask two questions, no more: **brand name**, and **voice: 1 Gemini, 2 ElevenLabs, 3 own recording**. Then:

```
PY SKILL/tools/new.py channel MY_CHANNEL --brand "Name" --voice own
```
Design 3 to 5 people of the channel's own in `MY_CHANNEL/cast.json` (see `references/people.md`) and look at them: `PY SKILL/tools/catalog.py cast MY_CHANNEL/cast.json people.jpg`. The built-in people may be used too, best as side roles and crowds: with leads of its own a channel is recognised at once.

*Self-check:* each person recognisable as a black silhouette; no two share hat, hair and colour; faces stay near white so expressions read.

### 3 Topic

Ask one question: **"Do you have a topic, or shall I find three for you?"**
- **Their topic:** check it against the six questions below; if it scores under 9 of 12, say what is weak and offer the closest stronger angle on the same subject.
- **Find three:** search the web for true, little-known stories, score each 0 to 2 on the six questions in `references/story.md` (strange in one sentence, visible, one clever turn, a number that grows, true, fits two or three places) and show a short table: title idea, the one-sentence hook, score. Take nothing below 9 of 12. Check `made` in `channel.json` so the channel does not repeat itself.

### 4 Script, hook and visuals

`PY SKILL/tools/new.py short MY_CHANNEL/shorts/NAME`, then write `script.json` by the rules in `references/story.md` and run `check_script.py`.

The measured shape: **190 to 290 words at 210 to 236 a minute, 10 to 30 sentences, first sentence 9 to 19 words.**

**The hook decides everything.** The first sentence states the impossible thing in plain words (who, what, the number). Write three hooks and keep the strongest; a good one makes a stranger ask "how?" within two seconds. No greeting, no "did you know", no call to subscribe. The picture under it must stop a thumb on its own, with the sound off: people already in the middle of the impossible act in frame 0, something moving before 0.6 s, the object big and clear, a face with an attitude. **Score the hook out of 10** with the list in `references/acting.md` and rewrite until it scores 9 or 10; show the user the score.

**Built to be watched to the end:** a new picture or turn every 3 to 5 seconds; a number that grows; at least two changes of direction; an open question held until the last 10 seconds; the last line adds a twist instead of a summary, and ideally makes the first line read differently on a second watch (loops are rewatched).

*Self-check before showing:* read it aloud in your head at full speed; every sentence must be drawable; each number can be found in a source; a ten-year-old follows it.

**Show the user, in one message:** the hook (and the two you dropped), the script with one short picture idea beside each sentence, the sources, what is dramatised, and the voice price (run `voice.py SHORT --source gemini` or `elevenlabs` without `--approved`; it prints the price and sends nothing). Ask once: "Approve the script and the voice at this price?"

### 5 Voice

```
PY SKILL/tools/voice.py SHORT --source own                      # recording at SHORT/voice/raw.wav (or mp3, m4a, flac, ogg)
PY SKILL/tools/voice.py SHORT --source gemini --voice Puck      # prints the price, sends nothing
PY SKILL/tools/voice.py SHORT --source elevenlabs --voice ID    # prints the price, sends nothing
```
The script approval in stage 4 included the price: run the same command once with `--approved` (Gemini also needs `GEMINI_USER_APPROVED=yes` set for that single command only); the key is read from where `keys.py` saved it. `--lines 1` buys only a short sample: offer it whenever a voice is new.
All three give the same two files: a clean voice at a fixed level, and a time for every word. ElevenLabs sends word times itself; the others are timed on this computer for free. Own recordings are cleaned of hum and hiss, evened out and brought to the measured pace.

*Self-check:* the tool reports at least 85 % of the script words heard; names are pronounced right; no clipped first or last word; no pause over half a second.

### 6 Cast, storyboard and hook

Read `references/acting.md`, `references/movement.md` and `references/shots.md`; `references/worlds.md` shows the ready places and how to make new ones. **First write the beat table** (every line: the verb on its word, who acts it with which body part, what thing moves, which face), then write `plan.json` from it. **The story chooses the world, never the list of ready places.** First write down what the story needs: where, when, which key objects. Use a ready place only when it fits that perfectly; if it is right except for colours, season or signs, change those. In every other case build a **new** place and new objects in `places.py`, with the ready ones as reference for quality and as a source of parts (`references/worlds.md`, *Ready, changed or new*). Never bend the story, its time or its country to suit a ready place. Whichever it is, the story's key object is a moving part (`references/world.md`); people touch it, strain on it, ride it, and it moves on the words that say so.

```
PY SKILL/tools/check_plan.py SHORT
PY SKILL/tools/motion.py SHORT                # every foot, hand and elbow, frame by frame, before anything is drawn
PY SKILL/tools/render.py SHORT --stills        # -> out/storyboard.jpg
```
Repair every `FIX` (the acting checks are never accepted away: a thin plan makes a weak Short), think about every `LOOK`, then **look at the storyboard picture yourself** and change the plan until this list is clean:

- every picture says what the sentence says, even without sound
- the person who acts is the largest thing; faces are clear of the caption line
- no head, sign or prop cut by the edge by accident; nobody stands inside an object
- somebody turns round, passes something on or touches a thing in at least every third picture
- neighbouring pictures differ in size, angle or place
- floor or sky never fills more than half the picture without a reason
- light and time of day make sense from shot to shot
- one picture in the first two seconds would stop a thumb
- every verb of the voice is done by a body or a thing on its word; nobody just stands and poses
- with the sound off a stranger can follow the story
- the thing the sentence names is in the picture completely
- hands lie on what they hold, a moving vehicle has a driver, nobody stands in a drift or a table

Then make the two things the user sees before the long render:
```
PY SKILL/tools/catalog.py short SHORT          # -> out/cast.jpg: every person, front, side, back, speaking, with shot counts
PY SKILL/tools/render.py SHORT --hook          # -> out/hook.mp4: the first 10 s, drawn in full quality with voice, music and effects
```
Name each person's part in `plan.json` under `setup.roles` (`{"soldier": "the tank commander"}`) so the cast sheet shows it. People come only from the skill's own cast and the channel's `cast.json`; never redesign them for a story.

**Show the user** `cast.jpg`, `storyboard.jpg` and `hook.mp4` together and ask once: "Go ahead with the full render?" Changes to the opening are cheap now and dear later. The hook's finished parts are kept, so the full render does not draw them again.

### 7 Render

```
PY SKILL/tools/render.py SHORT
```
About 12 to 17 (45 to 50 in the big detailed worlds, longer with motion blur) minutes for a 60 s Short on the test laptop. Drawn in parts of 8 s; every part is decoded, counted and searched for stray frames before it is kept. No graphics chip? Add `--gl swangle` (about three times slower). Little memory? `--tabs 1`.
Stopped halfway? Run the same command; finished work is kept. After a change in the plan the same command draws only the frames that changed. Never run a second drawing job for the same Short beside it.

### 8 Sound and check

```
PY SKILL/tools/sound.py SHORT      # music, effects, mix, out/final.mp4
PY SKILL/tools/qa.py SHORT         # out/qa.md
```
`qa.py` measures the finished file the way the references were measured. **Damage (missing, stray, blank or frozen frames) is never acceptable.** For each value outside its range either repair the cause and repeat, or, when the story truly wants it, write the reason in `plan.json` under `accept`: `{"name_of_value": "reason"}`. An honest reason, not an excuse; if more than six values need one (not counting those that come from the voice itself), the plan is wrong.

Then look at the whole film, not at samples: `PY SKILL/tools/review.py SHORT` lays it out in contact sheets, `--seams` shows the frames around every join. The checks above can all pass while a hand holds nothing or a car drives through another. Look as somebody who does not know the plan, write down every fault with its second, repair, redraw, and look again at the changed shots: plan two rounds. Check mouths move when that person speaks, signs are readable, counters end on the spoken number, and joins do not flash.

**Show the user** `final.mp4`, the qa summary and every accepted value with its reason. Wait for approval.

### 9 Upload package

```
PY SKILL/tools/publish.py SHORT --cover 12.4
```
Write the title (under 60 characters, true, names the strange thing) and a two-sentence `description` in `script.json` first. Offer two other titles in chat. The description holds only those two sentences, the sources and hashtags: never add a "Dramatised for the story" paragraph or a list of what was made up to any upload text (`publish.md` keeps that list under *Private notes*, for the user only), and never claim there that a made-up part is true. Remind the user to declare a computer-made voice if the app asks.

## Where the numbers live

`targets.json` holds every measured range (low, middle and high value). Pace, joins, light, voice and caption values come from 5 successful Shorts in this format, the rest from a wider set of 35. The tools read it; `references/targets.md` explains it. Do not change it to make a check pass.

## No bundled film

This skill ships no finished Short to copy, on purpose: every Short starts from its own story, places and shots. The formats are in `references/` (`story.md` for `script.json`, `shots.md` for `plan.json`, `world.md` for `places.py`, `people.md` for `cast.json`), and `catalog.py` lists everything built in. Never reuse another Short's plan as a template; write each one fresh.

## When something goes wrong

`references/trouble.md`.
