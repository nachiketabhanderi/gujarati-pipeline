# Changelog

## 1.7.0
- Better English transcript: ElevenLabs is told the language is English, finds who speaks each word (speaker detection), and gets a list of names/terms to spell right (Sadhguru, Isha, Inner Engineering…). The translation steps see "[Voice 1] / [Voice 2]" marks, so speaker headings come from the audio instead of a guess.
- Speech regions: when the normal setting gives pieces that are too long (noisy audio), Suggest runs by itself on opening the file.
- Simpler window: Quality (Best / Save credits), Run Pipeline, Gujarati for ElevenLabs and Dub Fit on the main screen; everything else under ⚙ Advanced (closed by default). The proofreading doc is always made. V2 prompts are the default.
- Dub Fit: shortens only the too-long lines with the prompt's own rules, keeps the original where a shorter line would break a rule, and writes the changes as suggestions into a copy of your proofreading doc (with the English next to them); a ⏱ comment marks lines still long. The voice speed is measured by itself the first time a voice is used. A clean <name>_DubFit_ForElevenLabs.txt is written every time.

## 1.6.0
- Prompts dropdown: V1 (4 layers) or V2 (3 layers from the "Prompt V2" folder, no Step 3). Reused parts are kept apart per prompt set and model.
- Gemini thinking has a new "high" choice that asks the model to think more (~1.5x cost per step).
- Dub Fit v2 works in two passes (align, then fix only the too-long lines with exact syllable numbers); code merges with neighbours, allows 8% speed-up, adds [fast] up to fit 1.25 and flags the rest. Segments are matched to paragraphs by their words (two-speaker segments split). Lines needing a human are marked ⚠ #n in the docx and the txt.
- Dub Fit prompt v2 for long scripts (Gujarati_Dub_Fit_Prompt_v2.txt, default) next to the original v1; pieces where every paragraph already fits are skipped.
- Dub Fit box: fits a finished Gujarati proofreading document to Sadhguru's timing with Gujarati_Dub_Fit_Prompt.txt. Choose a folder, an ElevenLabs voice and its speed (Measure button, saved per voice and TTS model). The code counts Gujarati syllables and checks the model's work. Output: <name>_DubFit.docx and <name>_DubFit_Script.txt. Pipeline runs now save <name>_segments.json.
- V2 results are saved as <name>_V2_… so V1 and V2 runs in one folder no longer overwrite each other (the transcript is shared). Each _Proofed.txt and _ReviewedScript.txt starts with a "Made with:" line (prompts, model, thinking, date).
- Office gateway (172.18.1.17) removed: it was closed. The pipeline uses offeringschat.isha.in only; the automatic switch to Office and the Gateway choice are gone. "Test gateways" is now "Test gateway".

## 1.5.0
- Model dropdown (next to Gateway) with every chat model our key can use, each with a rough cost vs Gemini 3.1 Pro and test notes; ↻ fetches the live list; the choice is remembered.
- Claude models get a large output limit (the gateway default of 4096 tokens would cut the script off).
- Scripts that put the speaker name on the same line ("સહભાગી: બરાબર") are now read correctly for the proofreading doc and the ElevenLabs text.

## 1.4.0
- Videos up to 15 minutes are now translated in one piece (was 10). Longer videos are split into equal parts of at most ~12 minutes (was ~8), so there are fewer cuts. Possible because IT removed the public gateway's ~100 s timeout.
- Between equally long pauses, a cut now goes at the one nearest the target, so parts come out even.

## 1.3.0
- Office gateway now skips any Windows proxy (fixes Office not working on some office PCs).
- New "Test gateways" button (and --test-gateway): checks Public and Office from this PC and says why one fails. Keys are never shown.

## 1.2.0
- Update button now also works without Git (for teammates who downloaded the ZIP). Private repo needs a read-only GITHUB_TOKEN in .env.

## 1.1.0
- Added "Check for updates" button: checks GitHub on start-up and updates in one click.

## 1.0.0
- First tracked release of the Gujarati Script Pipeline.
