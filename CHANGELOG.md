# Changelog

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
