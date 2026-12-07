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

**Gemini thinking** (next to Proofing step): the public gateway used to cut a request off when Gemini thought for over ~100 s before writing (Cloudflare error 524). IT raised that limit in December 2026: a test with 400 s of thinking finished fine. The settings below stay as a safety net in case a timeout comes back.
- `auto` (default): full thinking; if a step times out it is redone with low thinking, and the rest of the run stays on low.
- `low`: always low thinking — fastest, recommended for long videos.
- `full`: always full thinking.

**Gateway** (row under the options, remembered between runs):
- **Public (offeringschat.isha.in)**: works from anywhere. This is the normal choice.
- **Office (172.18.1.17:14005)**: the same Gemini models, without Cloudflare, and usually faster. It works only on the office network or VPN, and its key has its own budget. It needs `GEMINI_OFFICE_API_KEY` in `.env` (`GEMINI_OFFICE_BASE_URL` is optional; the default is the address above).
- **Model** dropdown (same row, remembered between runs). Each line shows a rough cost compared with Gemini 3.1 Pro. Results on a full test run of a 3.6-min talk:

  | Model | Cost vs 3.1 Pro | Result |
  |---|---|---|
  | `vertex_ai/gemini-3.1-pro-preview` (default) | 100% | best quality |
  | `vertex_ai/gemini-3.7-flash` | ~25% | close to Pro: right speakers and length; uses more pause marks. **Best cheap choice.** |
  | `vertex_ai/gemini-3.8-flash` | ~30% | wording closest to Pro, but it put one audience reply ("બરાબર; હા.") inside Sadhguru's line, so check speakers; slower (220 s against 95 s) |
  | `vertex_ai/claude-sonnet-4-6` | ~60% | good Gujarati, but writes **no speaker names**, so audience lines must be removed by hand before dubbing |
  | `vertex_ai/gemini-3.1-flash-lite` | ~6% | puts audience lines under Sadhguru and adds too many pauses: only for rough drafts |

  The other models in the list answered a short Gujarati test but haven't had a full run. Click **↻** to add every chat model your key can use on the chosen gateway (new ones are marked "not tested"). You can also type any model name into the box.
- **Test gateways** button (same row): checks both gateways from this PC and writes the reason for any failure in the log, such as a missing key in `.env`, the PC's network not being allowed to reach 172.18.1.17 (ask IT, giving them the IP address shown), or a wrong key. No key values are shown. The command-line version is `--test-gateway`.
- A Windows proxy (Internet Options) is skipped for the office address, so it connects directly.

**Videos up to 15 minutes** are translated in one piece. **Longer videos** are worked on in equal parts of at most about 12 minutes (20 min → 2 × 10, 40 min → 4 × 10), like the Telugu tool's *Long Video* button: each cut is placed in a pause, each part goes through all the steps on its own, and the parts are joined into one `<name>_Proofed.txt`. Each part's own files are kept in a `<name>_Parts` folder.

**If a run stops half way** (network, 524…), just run the same file again with **Reuse finished parts** ticked (default):
- the ElevenLabs transcription is reused from `<name>_transcript.json` — no ElevenLabs credits;
- every part already finished (in `<name>_Parts`) is reused — no Gemini credits; only the remaining parts are sent.

Untick it (or delete the `_Parts` folder) when you **want** everything redone — e.g. after changing the prompts.

## Prompt files (keep in this folder)

- `Step1_Translation_Prompt_Gujarati.docx`
- `Step2_Review_Prompt_Gujarati.docx`
- `Step3_Punctuation_Prompt_Gujarati.docx`
- `Detection_and_Suggestions_Prompt_Gujarati.docx`

Edit them in Word to change how the translation works — no code changes needed.

## Command line (optional)

```
python Gujarati_Script_Pipeline.py "talk.mp4" --threshold -25
```
`--out-dir FOLDER`, `--gateway office`, `--no-doc`, `--doc-only <name>_Proofed.txt`, `--dub-text <proofread>.docx` (add `--all-speakers` to keep audience lines), `--thinking low`, `--no-reuse`, `--hysteresis`, `--min-silence`, `--keep-intermediate`, `--no-proofing`. Run with `--help` for all options.
