# Story and script

## The six questions (0, 1 or 2 points each; take 9 or more)

1. **Strange in one sentence?** Say it to a stranger in under 15 words. 2 = they ask "how?".
2. **Visible?** Can each step be drawn as someone doing something to a thing? Money, law and feelings score 0 until they become objects.
3. **One clever turn?** Somebody notices what everybody else missed, and the viewer can follow why it works.
4. **Something that grows?** Balls, floors, days, coins, crowd. It carries the middle.
5. **True and checkable?** Two independent sources agree on the core. Differences between sources go to the user.
6. **Two or three places?** More places cost time and confuse.

Good hunting grounds: engineering rescues, odd patents, animals that ruined plans, sieges and escapes won by a trick, deliveries that should not have worked, buildings with one absurd flaw, sport rules somebody read too carefully, accidents that became products.

Leave alone: recent tragedies, living private people, medical or money advice, anything that needs a real person's likeness, and stories known mainly from another creator's video.

## Shape of the script

| part of the time | job |
|---|---|
| 0 to 5 % | the impossible result, stated as fact, with the person in it |
| 5 to 25 % | the problem, and why it hurts right now |
| 25 to 35 % | the obvious solution fails, people laugh or give up |
| 35 to 60 % | the trick, explained with one physical picture per sentence |
| 60 to 80 % | it seems not to work; the number climbs |
| 80 to 95 % | it works, all at once |
| last line | a twist on the first line: the cost, the weight, the irony; best when the doubter's joke comes back and the film can start again from it |

These marks are guides. What is measured is the pace: see `targets.md`.

## The first five seconds

What the openings of the measured Shorts have in common, seen frame by frame:

- **Frame 0 is in the middle of the act.** Hands already on the thing, body already leaning, face already decided. Nobody walks in, nobody introduces anything, there is no title.
- **The verb happens before half a second.** Pick an opening verb with a visible result: push, drop, bury, fire, smash, drill.
- **One object carries the story**, at least a quarter of the picture wide and in the strongest colour. The viewer must be able to name it without sound.
- **Danger or nonsense is visible, not only spoken**: the fall, the fire, the thing that should not be there.
- **The camera follows the result.** First change at about 1.3 s, biggest camera move at about 2.6 s, two changes in five seconds. Best order: *person does it* -> *ride along with the object or the effect* -> *the size of what happened*.
- **The face gives the attitude** (sly, terrified, dead calm). Calm face and mad act is the strongest pair.
- **Second sentence opens the question** and goes back to the start of the story, with a new place or light.

Test it: look at stills at 0, .4, .8, 1.2, 2 and 3 s with the sound off. If a stranger cannot say what the person is doing, change the act, not the words.

**True, and not guessable.** A story that feels made up, or whose end can be guessed after ten seconds, loses people even with fine pictures. Look for real events with an answer nobody expects. Then ask of each part: could the viewer say the next sentence? If so, change the order or cut it.

## Sentences

- 190 to 290 words for the whole story. Read at about 217 words a minute.
- First sentence 9 to 19 words, with the person and the absurd thing in it.
- Mostly 10 to 18 words, broken by a few of one to three words ("Nothing.").
- Verbs you can draw: stuff, drag, float, leak, shove. Replace *utilised*, *managed to*, *was able to*.
- One idea per sentence. If it needs "which", split it.
- Spoken numbers: "five thousand sheep", not "5,000". Years may stay as digits.
- One to three spoken lines by characters, in quotation marks, at most eight words each. Add `"by": "name"` so the plan can move that mouth.
- At least two direction changes (but, so, until, then). Never two in a row with the same word.
- At most two questions. Never ask what you answer in the same breath.
- End on the punch word. Nothing after it.

## File

```json
{"title": "TITLE: the strange thing in under 60 characters",
 "description": "Two sentences for the upload.",
 "sources": ["https://...", "https://..."],
 "dramatised": ["what the mayor says"],
 "lines": [
  {"id": "L1", "text": "The first sentence states the impossible thing."},
  {"id": "L2", "by": "mayor", "text": "\"A line a person says, with who says it in by.\""}]}
```
One line per sentence works best, because shots are timed on lines and words.
