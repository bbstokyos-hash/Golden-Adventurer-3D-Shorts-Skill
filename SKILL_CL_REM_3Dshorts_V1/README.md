# SKILL_CL_REM_3Dshorts_V1

A Claude Code skill that makes narrated 3D cartoon Shorts (1080x1920, 30 fps, 50-75 s) with **Remotion and three.js**. Its rules come from measuring 5 successful Shorts in this format closely, and 35 more widely; none of their frames, sound, words, people or names are inside.

## Install (Claude does everything)

1. Make a new folder, for example `My Shorts`, and put this zip file in it.
2. Open that folder in Claude Code and paste this:

   ```text
   Install the skill from SKILL_CL_REM_3Dshorts_V1.zip into this project's .claude/skills folder, then make a Short.
   ```

3. Claude unpacks the skill, checks your computer, tells you what is missing and how big it is, and installs everything after **one yes**. Then it draws two test pictures to prove it all works.
4. For a Gemini or ElevenLabs voice, make a file named `.env` in `My Shorts` with one line, once:

   ```text
   GEMINI_API_KEY=your-key-here
   ```

   (or `ELEVENLABS_API_KEY=your-key-here`). Claude finds it in every later session. Never paste a key into the chat.

If Claude does not start, close and reopen Claude Code in that folder and say *make a Short*. The skill works only in this folder, so your other projects stay untouched.

Needed before you start: Claude Code and Python 3.10 or newer. Setup installs the rest (Node.js 18 or newer, Python 3.10 or newer, ffmpeg).

## You already have an earlier copy?

1. Put the new zip file in the same folder and paste this:

   ```text
   Install the skill from SKILL_CL_REM_3Dshorts_V1.zip into this project's .claude/skills folder and remove the older folder SKILL_CL_REM_3Dshorts there. Keep my channel folders, my Shorts and my .env file. Then run setup --install and setup --test.
   ```

2. Your channels, people, places, finished videos and saved key stay as they are; they are not inside the skill folder.
3. A Short that is half finished: finish it with the old copy first, or let it be drawn again from the start.

## Worlds and people: ready, changed or new

The skill brings many finished 3D worlds, vehicles, animals and people, so a good-looking Short no longer needs everything drawn from nothing. Claude looks at your story first: a ready world is used only when it fits perfectly; otherwise Claude builds a new world and new objects, with the ready ones as reference. You can also ask for other colours, another season, or say *make a new world for this story*. For a look nobody else has, ask for that, and for leads of your own.

## Voices

| option | what to do | price per 55 s Short (check the current price page) |
|---|---|---|
| Gemini | the `.env` line above, once (or `python tools/keys.py set gemini`) | about US$0.013 to 0.018 (it sometimes speaks a few seconds extra, which the tool cuts off), from January 2027 about double |
| ElevenLabs | the `.env` line above, once (or `python tools/keys.py set elevenlabs`), and a voice id | about US$0.11, depends on the plan |
| own recording | drop it into the Short's `voice` folder | free |

The tool prints the price and stops; it sends nothing until it is started again with `--approved`. Everything else runs on your computer and is free.

## What is inside

| path | what |
|---|---|
| `SKILL.md` | the nine stages, with checks and the three approvals |
| `references/` | story, shots, people, places, measured targets, troubleshooting, pictures of all people, poses and places |
| `tools/` | setup, keys, new, check_script, voice, check_plan, catalog, render, sound, qa, publish |
| `lib/` | character rig, world kit, textures, places, effects, timing, camera, sound synthesis |
| `engine/` | the Remotion composition and the three.js stage (light, shadows, ink, contact shade, lens blur, glow, grade, captions) |
| `targets.json` | the measured ranges |

## Test results

Test laptop: Windows 11, Intel i5-11320H (4 cores), 16 GB memory, built-in Iris Xe graphics. Test Shorts of 61 to 66 s, about 1,850 to 1,970 frames, Gemini voice.

| test | result |
|---|---|
| clean install from this zip into an empty folder, then `setup.py --test` | passed |
| complete Shorts from script to finished file | passed on several Shorts |
| missing, stray, blank or frozen frames | none |
| measured values inside the range | 49 to 51 of 59; with motion blur on, two camera values (move length, where a move peaks) can read out of range because blur lowers the measured peak speed |
| render time | 12 to 17 minutes without motion blur, 44 to 48 minutes in the big detailed worlds; about 36 minutes for a 63 s Short with motion blur on (fast moves are drawn up to eleven times). `"setup": {"motion_blur": false}` for quick drafts |
| loudness, true peak | -14.1 LUFS, -2.0 dBTP |
| Gemini voice | live calls made and used for finished Shorts; if the voice reads the style instruction aloud, the tool cuts it off |
| ElevenLabs voice | **no live call made**; price display, refusal without approval, and reading of a made-up reply tested |
| own recording | tested |
| search for word runs, names, titles, channel names and video ids of all measured Shorts, and for copied files | none found |
| running cost per Short | voice only, see the table above; 0 with an own recording |

**Computer.** Tested only on the laptop above; 16 GB memory is the sensible minimum. Mac and Linux are expected to work but were not tested.

## Licences

**This skill: see `LICENSE.txt`.** In short: make, publish and sell as many videos as you like; do not share, resell or re-upload the skill itself.

The code, texts, characters, places, textures, music and effects in this folder were made for this skill; textures, music and effects are computed, so there are no samples or pictures to license.

| used | licence | comes |
|---|---|---|
| Bangers (captions) | SIL Open Font License 1.1, commercial use allowed | included, with its licence text in `assets/` |
| Libre Franklin Black (signs) | SIL Open Font License 1.1, commercial use allowed | included, with its licence text in `assets/` |
| NumPy, SciPy | BSD 3-clause | pip |
| OpenCV (headless) | Apache 2.0 | pip |
| Pillow | MIT-CMU | pip |
| librosa | ISC | pip |
| soundfile / libsndfile | BSD 3-clause / LGPL 2.1 | pip |
| faster-whisper, its speech model | MIT | pip, model downloaded once |
| FFmpeg | LGPL 2.1 or GPL 2, depending on your build (x264 is GPL) | your own install |
| Remotion 4.0 | Remotion License: free for individuals, non-profits and companies up to 3 people; others need a paid company licence | npm |
| three.js, React | MIT | npm |
| Chrome Headless Shell (fetched by Remotion) | BSD and others | downloaded once |

Word-timing, pictures and sound made with these tools are yours to publish. H.264 and AAC files are covered by the platforms you upload to.
