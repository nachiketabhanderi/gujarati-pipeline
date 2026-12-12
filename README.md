# Gujarati Script Pipeline

English Sadhguru video/audio → final Gujarati dubbing script.
It is the Telugu tool's **Video Translation → Run Pipeline** (up to Proofing), set up for Gujarati.

## One-time setup

1. **Install Python 3.11 or newer** from python.org. During install, tick **"Add Python to PATH"**.
2. **Install ffmpeg** (reads video files). Open PowerShell and run:
   ```
   winget install Gyan.FFmpeg
   ```
3. **Double-click `Install.bat`.** It installs the Python packages (needs internet, a few minutes).
4. **Make your `.env` file:** `Install.bat` creates it from `.env.example`. Open `.env` in Notepad and fill in:
   - `ELEVENLABS_API_KEY` — your ElevenLabs key
   - `GEMINI_BASE_URL` and `GEMINI_API_KEY` — the AI gateway URL and key

   Never share your `.env` — it holds your keys.

## Every time

1. **Double-click `Run_Gujarati_Pipeline.bat`.**
2. **Open audio / video…** and pick the English file.
3. **Translation Regions:** if the count is red ("too few"), click **Suggest**. Press **Space** to listen; drag a box edge to adjust; **Ctrl+Z** undoes.
4. Click **▶ Run Pipeline**.

## Where the files go

**Output folder** (under *Open audio / video*): click **Browse…** to choose a folder, or leave it empty (**Same as video**) to save next to the video. The choice is remembered next time.
A re-run only resumes (reuses the transcription and finished parts) when it writes to the **same** output folder.

## What you get (in the output folder)

| File | What it is |
|---|---|
| `<name>_Proofed.txt` | **Final Gujarati script** (+ English, + list of proofing changes) |
| `<name>_ReviewedScript.txt` | Script before proofing |
| `<name>_Proofreading.docx` | **Proofreading document** for the proofreader and the dubbing team (see below) |
| `<name>_transcript.json` | Saved ElevenLabs transcription (re-runs and the document reuse it) |

Tick **Keep intermediate files** to also get the SRT and the Step 1 / Step 2 outputs.

With **Prompts: V2**, the results get `_V2` in their names (`<name>_V2_Proofed.txt`, `<name>_V2_ReviewedScript.txt`, `<name>_V2_Proofreading.docx`, `<name>_V2_Parts`), so a V1 run and a V2 run in the same folder never replace each other. Both share one `<name>_transcript.json`. The first line of every `_Proofed.txt` says which prompts, model and thinking made it, and when.

## Proofreading → dubbing (Google Doc)

With **Make proofreading doc** ticked (next to Run Pipeline, on by default), every run also writes `<name>_Proofreading.docx`, a landscape document made for proofreading:

- a short instruction box at the top (Suggesting mode, keep the pause marks, the English is a machine transcript…);
- one table row per Gujarati paragraph: **Time + speaker** | **English** (small, grey) | **ગુજરાતી — correct here** (large); the header repeats on every page and audience rows are lightly shaded;
- other wordings the AI's proofing step considered appear as **comments** in the margin.

1. Google Drive → **New → File upload** → the `.docx` → right-click it → **Open with → Google Docs**.
2. **Share** it with the proofreader as **Editor**. They switch to **Suggesting** mode, so every change shows in colour with their name.
3. Review the suggestions (accept / reject anything you disagree with).
4. **For ElevenLabs:** in Google Docs, **File → Download → Microsoft Word (.docx)**. In the pipeline window click **📋 Gujarati for ElevenLabs (from proofread doc)…** and pick that file. You get **only Sadhguru's Gujarati text** (no times, English, speaker names, and no audience / સહભાગીઓ lines), one paragraph per row with a blank line between them:
   - it is **copied to the clipboard** — paste it into ElevenLabs with **Ctrl+V**;
   - it is also saved as `<name>_ForDubbing.txt`.

   Suggestions still open in the document are taken as **accepted** (inserted words in, deleted words out) — so reject the ones you disagree with *before* downloading.

For a script made earlier, click **Make proofreading doc for an earlier run…** and pick its `<name>_Proofed.txt` (its `<name>_transcript.json` must be next to it). It costs one short Gemini call per 30 paragraphs, no ElevenLabs credits.

**Gemini thinking** (next to Proofing step): how much the model thinks before it writes. More thinking is usually more careful, but slower and more expensive.
- `auto` (default): the model's own normal level. If a step ever times out (Cloudflare 524, fixed by IT in December 2026), it is redone with low thinking.
- `low`: less thinking, so faster and cheaper. On **3.7 / 3.8 Flash** this switches thinking **off** completely (about 10× cheaper, rougher translation). On **Flash-Lite** it switches a little thinking **on**.
- `full`: the model's own normal level, never lowered.
- `high`: asks the model to think **more**. In a test, 3.1 Pro thought about 50% more, at about 1.5× the cost per step. Use it for important talks.

Claude models only think on `high`; DeepSeek ignores this setting.

**Gateway** (row under the options): the pipeline uses the AI gateway at offeringschat.isha.in (`GEMINI_BASE_URL` and `GEMINI_API_KEY` in `.env`). The office gateway (172.18.1.17) was closed in December 2026 and has been removed.
- **Model** dropdown (same row, remembered between runs). Each line shows a rough cost compared with Gemini 3.1 Pro. Results on a full test run of a 3.6-min talk:

  | Model | Cost vs 3.1 Pro | Result |
  |---|---|---|
  | `vertex_ai/gemini-3.1-pro-preview` (default) | 100% | best quality |
  | `vertex_ai/gemini-3.7-flash` | ~25% | close to Pro: right speakers and length; uses more pause marks. **Best cheap choice.** |
  | `vertex_ai/gemini-3.8-flash` | ~30% | wording closest to Pro, but it put one audience reply ("બરાબર; હા.") inside Sadhguru's line, so check speakers; slower (220 s against 95 s) |
  | `vertex_ai/claude-sonnet-4-6` | ~60% | good Gujarati, but writes **no speaker names**, so audience lines must be removed by hand before dubbing |
  | `vertex_ai/gemini-3.1-flash-lite` | ~6% | puts audience lines under Sadhguru and adds too many pauses: only for rough drafts |

  The other models in the list answered a short Gujarati test but haven't had a full run. Click **↻** to add every chat model your key can use on the gateway (new ones are marked "not tested"). You can also type any model name into the box.
- **Test gateway** button (same row): checks the gateway from this PC and writes the reason for any failure in the log, such as a missing key in `.env`, no connection, or a wrong key. No key values are shown. The command-line version is `--test-gateway`.

**Videos up to 15 minutes** are translated in one piece. **Longer videos** are worked on in equal parts of at most about 12 minutes (20 min → 2 × 10, 40 min → 4 × 10), like the Telugu tool's *Long Video* button: each cut is placed in a pause, each part goes through all the steps on its own, and the parts are joined into one `<name>_Proofed.txt`. Each part's own files are kept in a `<name>_Parts` folder.

**If a run stops half way** (network, 524…), just run the same file again with **Reuse finished parts** ticked (default):
- the ElevenLabs transcription is reused from `<name>_transcript.json` — no ElevenLabs credits;
- every part already finished (in `<name>_Parts`) is reused — no Gemini credits; only the remaining parts are sent.

Untick it (or delete the `_Parts` folder) when you **want** everything redone — e.g. after changing the prompts.

## The window (v1.7)

Dub Fit has two voice boxes: Sadhguru's voice and the other speaker's voice (empty = same voice); each speaker's lines are checked with their own voice's speed. Type part of a name to search all voices of the account.

Main screen: **Open audio / video** → check the speech boxes → **Quality** (Best = Gemini 3.1 Pro · Save credits = Gemini 3.7 Flash, about ¼ the cost) → **▶ Run Pipeline**. After proofreading: **📋 Gujarati for ElevenLabs** (Sadhguru's lines to the clipboard and `_ForDubbing.txt`; every other speaker gets their own `_ForDubbing_<speaker>.txt` to paste with their voice), or **✂ Dub Fit** for scripts that are too long. Everything else (prompts V1/V2, thinking, the full model list, gateway test, voice model and speed…) is under **⚙ Advanced**, closed by default.

The English transcript: ElevenLabs is told the talk is in English, detects who speaks each word, and gets a list of names to spell right (`STT_KEYTERMS` at the top of the script: add more there). The voices guide the speaker headings in the Gujarati.

## Dub Fit: fit a finished Gujarati script to Sadhguru's timing

The **Dub Fit** box (under Run Pipeline) uses `Gujarati_Dub_Fit_Prompt.txt` to fit a finished, correct Gujarati script to the English timing, line by line, without changing the meaning. It does not translate and does not make audio.

1. **Folder → Browse…**: a folder that has `<name>_transcript.json` and the Gujarati proofreading document (`<name>_Proofreading.docx`, or the proofread one downloaded from Google Docs). Pick the document in **Gujarati doc** (newest first).
2. **Voice**: click **↻** to load the voices of your ElevenLabs account (Gujarati ones first), then choose one and the **TTS model**.
3. **Speed**: each voice speaks at its own speed (Gujarati syllables per second). Click **Measure** once per voice and model: the voice speaks 4 short sentences (about 300 characters of ElevenLabs credit) and the speed is saved for that voice. You can also type it. Measured so far with `eleven_v4`: Guj Female 5.04 · gujarati · tuned for Gujarati 5.35 · Nachiketa · tuned for Gujarati 4.62.
4. **▶ Run Dub Fit**. It uses the **Model** and **Gemini thinking** chosen above.

**Prompt** (next to the document): **v2 · long scripts (2 passes)** (default, `Gujarati_Dub_Fit_Prompt_v2.txt`) or **v1 · original** (`Gujarati_Dub_Fit_Prompt.txt`, one model call, results named `…_PromptV1_DubFit…` so both can be compared).

How v2 works (simple):
1. The code counts every line and finds the lines that are **longer than Sadhguru's time**. Lines that fit are never touched.
2. The model splits those paragraphs into sentences (no changes), so each sentence gets its own time.
3. The model **shortens** the long lines with the prompt's STEP 3 rules, without changing the meaning.
4. The code checks each shorter line. If it broke a rule (meaning changed, a "..." removed, a clipped verb, કેવી રીતે → કેમ, a broken જ્યારે…ત્યારે), the **original line is kept**.
5. A line that cannot be made short enough stays as it is, marked **⏱ still long** for you to decide.

The `_DubFit.docx` is **a copy of your own proofreading doc** (time, English, Gujarati, your comments): Dub Fit's changes are **real suggestions in the ગુજરાતી column** (in Word: Review → Accept / Reject; in Google Docs they show as Suggesting), so you can compare every change with the English next to it. Lines that are still long get a ⏱ comment. Reject any change you don't like.

**For ElevenLabs:**
- Right away: `<name>_DubFit_ForElevenLabs.txt` is written next to it: Sadhguru's lines only, every change accepted, no times, no marks. Paste it into ElevenLabs.
- After you reviewed the doc (rejected some changes): save it, click **📋 Gujarati for ElevenLabs** and choose the `_DubFit.docx`. It reads the doc as you left it and copies the clean text to the clipboard.

Edit the rules in the prompt file's sections (ROLE, STEP 1, STEP 3, STEP 4); keep the `## ` headings so the pipeline finds them.

**English segments** come from `<name>_segments.json`, which every pipeline run now saves (the exact segments Step 1 saw). For older runs, they are found again in the talk's audio or video if it is in the folder (default region settings), otherwise split at pauses of 0.5 s or more between the transcript's words.

**The code counts, the model edits.** The model matches the Gujarati to the English segments and tightens long lines. The pipeline's code then counts the Gujarati syllables of every block (as spoken: કરવું = 2, ભાગ્ય = 2), works out its fit, and flags any line the model called "fits" that is still too long, plus missing or doubled segments, text dropped while aligning, the spelling સદ્‍ગુરુ and the word જાતને.

**You get** (next to the document):
- `<name>_DubFit.docx`: summary, **Needs human review** (only the flagged lines, with suggested options), **Lines that needed attention** (team Gujarati → final Gujarati, fit before → after, what changed), and the **final script for voice generation**, one row per block with its time, maximum seconds and speed-up.
- `<name>_DubFit_Script.txt`: the same final script, one line per block: `S# | Speaker | Max seconds | Speed-up % | Final Gujarati`.

Long talks are fitted in pieces of about 8 minutes, cut between paragraphs. Command line: `python Gujarati_Script_Pipeline.py --dubfit --voice "Guj Female" "<folder>\<name>_Proofreading.docx"` (`--sps 5.0` to give the speed by hand; `--measure-voice --voice "<name>"` to measure one).

## Prompt files (keep in this folder)

- `Step1_Translation_Prompt_Gujarati.docx`
- `Step2_Review_Prompt_Gujarati.docx`
- `Step3_Punctuation_Prompt_Gujarati.docx`
- `Detection_and_Suggestions_Prompt_Gujarati.docx`

These four are the **V1 · 4 layers** prompts. The **Prompts** dropdown (next to Proofing step) can switch to **V2 · 3 layers**, which uses the three files in the `Prompt V2` folder (Step 1, Step 2 and Detection, `_v2`) and has no Step 3. V2 keeps the "..." pauses at the real audio gaps and the plain punctuation that ElevenLabs uses.

Edit them in Word to change how the translation works — no code changes needed.

## Command line (optional)

```
python Gujarati_Script_Pipeline.py "talk.mp4" --threshold -25
```
`--out-dir FOLDER`, `--no-doc`, `--doc-only <name>_Proofed.txt`, `--dub-text <proofread>.docx` (add `--all-speakers` to keep audience lines), `--thinking low|high`, `--prompts v1|v2`, `--no-reuse`, `--hysteresis`, `--min-silence`, `--keep-intermediate`, `--no-proofing`. Run with `--help` for all options.
