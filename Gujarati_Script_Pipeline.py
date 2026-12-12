"""
Gujarati Script Pipeline
========================
The "Run Pipeline" flow from End_to_End_Pipeline.py (Video Translation tab),
cut down to ONE job: English audio/video  ->  final Gujarati dubbing script.

Steps (same as the Telugu tool with "Run pipeline up to: Proofing"):
  1. Video -> audio (ffmpeg), if a video file is given
  2. Translation regions (silence detection, adjustable on the waveform)
     + ElevenLabs transcription -> English SRT -> Telugu-tool analysis format
  3. Gemini: Step1 Translation -> Step2 Review -> Step3 Punctuation
  4. Gemini: Detection & Suggestions (proofing) -> Version 1 applied

Outputs (next to the input file):
  <name>_ReviewedScript.txt   English + Gujarati after step 3
  <name>_Proofed.txt          English + FINAL Gujarati + list of changes
  <name>.srt                  English SRT (only with --keep-intermediate)
  <name>_TranslationStep.txt / _ReviewStep.txt   (only with --keep-intermediate)

Files needed in this folder:
  .env  with  ELEVENLABS_API_KEY, GEMINI_BASE_URL, GEMINI_API_KEY, GEMINI_MODEL
        (old key files api.txt / openaiapi.txt / vertex_key.json /
         geminiapi.txt still work as a fallback)
  Step1_Translation_Prompt_Gujarati.docx
  Step2_Review_Prompt_Gujarati.docx
  Step3_Punctuation_Prompt_Gujarati.docx
  Detection_and_Suggestions_Prompt_Gujarati.docx
  (a .txt with the same name is used instead of the .docx if present)

Usage:
  python Gujarati_Script_Pipeline.py                 -> window with waveform
  python Gujarati_Script_Pipeline.py talk.mp4 [more files...]
        [--threshold -42] [--hysteresis 10] [--min-silence 500]
        [--mode OPENROUTER|JSON|API] [--model MODEL] [--keep-intermediate]
        [--no-proofing]

pip:  librosa numpy matplotlib google-genai   (google-genai not needed for OPENROUTER)
"""

import argparse
import json
import math
import mimetypes
import os
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

try:
    import librosa
except ImportError:
    librosa = None

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

try:
    import pyphen as _pyphen_module
    PYPHEN_AVAILABLE = True
except ImportError:
    PYPHEN_AVAILABLE = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_env_file(path=os.path.join(SCRIPT_DIR, ".env")):
    """Read KEY=VALUE lines from .env into os.environ (no extra package needed).
    Values already set in the real environment win."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
                val = val[1:-1]
            if key and val and key not in os.environ:
                os.environ[key] = val


load_env_file()

_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE

# ─── Settings (same values as the Telugu tool) ──────────────────────────────
LANGUAGE = "Gujarati"

PROMPT_STEP1 = "Step1_Translation_Prompt_Gujarati"
PROMPT_STEP2 = "Step2_Review_Prompt_Gujarati"
PROMPT_STEP3 = "Step3_Punctuation_Prompt_Gujarati"
PROMPT_PROOF = "Detection_and_Suggestions_Prompt_Gujarati"

# Prompt sets (chosen in the window or with --prompts). A name may include a
# sub-folder of this program's folder. step3 None = no punctuation layer.
PROMPT_SETS = {
    "v1": {"label": "V1 · 4 layers", "tag": "",
           "step1": PROMPT_STEP1, "step2": PROMPT_STEP2, "step3": PROMPT_STEP3, "proof": PROMPT_PROOF},
    "v2": {"label": "V2 · 3 layers (no Step 3)", "tag": "_V2",
           "step1": "Prompt V2/Step1_Translation_Prompt_Gujarati_v2",
           "step2": "Prompt V2/Step2_Review_Prompt_Gujarati_v2",
           "step3": None,
           "proof": "Prompt V2/Detection_and_Suggestions_Prompt_Gujarati_v2"},
}
PROMPT_SET = "v2"          # V2 (3 layers) is the team's choice; V1 stays in ⚙ Advanced


def prompt_name(step, pset=None):
    return PROMPT_SETS[pset or PROMPT_SET][step]

REVIEWED_SUFFIX = "_ReviewedScript.txt"
PROOFED_SUFFIX = "_Proofed.txt"

# Translation Regions defaults — DEFAULT_TR_* in the Telugu tool. Each region
# (speech between silences) becomes one subtitle; the silences between them
# are the gaps Gemini marks with "...". On noisy audio raise the threshold
# (e.g. -42 -> -30) and Re-Apply until the boxes split at the pauses.
TR_THR_DB = -42.0
TR_HYS_DB = 10.0
TR_MIN_MS = 500

# Safety check (not in the Telugu tool): if regions average longer than this,
# the threshold is probably below the background noise and the pauses are lost.
MAX_AVG_REGION_SEC = 12.0

# Long videos (like the Telugu tool's "Long Video" button): up to PART_MAX_SEC
# is one piece. A longer file is worked on in equal parts of at most
# ~PART_TARGET_SEC, each cut placed in the longest pause found within
# +/- PART_WINDOW_SEC of the target. Each part goes through Step 1-3 + proofing
# on its own (keeps every answer well inside Gemini's output limit), and the
# parts are joined into one final script. Was 10 / 8 min while the public
# gateway still cut requests off after ~100 s (fixed by IT, Dec 2026).
PART_TARGET_SEC = 12 * 60.0
PART_WINDOW_SEC = 1.5 * 60.0
PART_MAX_SEC = 15 * 60.0
MAX_REGION_SEC = 20.0          # warn if any single region is longer than this
SUGGEST_MAX_REGION_SEC = 8.0   # 'Suggest' picks the lowest threshold below this

STT_MODEL = "scribe_v2"
# Words ElevenLabs should always spell this way (names and Isha terms). Add more here if needed.
STT_KEYTERMS = ["Sadhguru", "Isha", "Isha Foundation", "Inner Engineering", "Isha Yoga", "Shambhavi",
                "Adiyogi", "Mahashivratri", "Kriya", "Sadhana", "Shiva", "Linga Bhairavi", "Dhyanalinga"]

VERTEX_LOCATION = "global"
# Gateway: retry busy/timeout errors (524 = Cloudflare gave up waiting).
GATEWAY_RETRIES = 3
GATEWAY_524_TRIES = 2        # a 524 rarely clears on retry; the part is split instead

# Gemini thinking (gateway only). Measured on a 10-minute part: full thinking
# hit Cloudflare's 524 (no word for >100 s); "low" started writing after 52 s
# with the same pause marks and comparable Gujarati.
#   auto - the model's own default thinking; a step that times out is redone
#          with low thinking
#   low  - always low (fastest). On 3.7/3.8 Flash this turns thinking OFF.
#   full - the model's own default thinking, never lowered
#   high - asks the model to think more (Dec 2026 test: 3.1 Pro ~50% more
#          thinking, ~1.5x the cost per step). For important talks.
THINKING_CHOICES = ["auto", "low", "full", "high"]
THINKING_MODE = "auto"
RETRY_HTTP_CODES = {429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529, 530}
# The gateway's server itself is down / unreachable (Cloudflare can't reach it)
GATEWAY_DOWN_CODES = {500, 502, 503, 504, 520, 521, 522, 523, 530}
GATEWAY_READ_TIMEOUT = 900   # seconds between bytes before giving up
# URL + key + model of the AI gateway come from .env (GEMINI_BASE_URL etc.).
OPENROUTER_BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://offeringschat.isha.in/")

# The AI gateway (offeringschat.isha.in). The office gateway (172.18.1.17)
# was closed in December 2026 and removed.
GATEWAYS = {
    "public": ("GEMINI_BASE_URL", "GEMINI_API_KEY", "https://offeringschat.isha.in/"),
}
GATEWAY_LABELS = {"public": "Public (offeringschat.isha.in)"}
GATEWAY_CHOICE = "public"


def gateway_url(choice=None):
    url_env, _key_env, default = GATEWAYS[choice or GATEWAY_CHOICE]
    return (os.environ.get(url_env) or "").strip() or default


def gateway_key(choice=None):
    _url_env, key_env, _default = GATEWAYS[choice or GATEWAY_CHOICE]
    key = _clean_key(os.environ.get(key_env, ""))
    if not key and (choice or GATEWAY_CHOICE) == "public":
        return _read_key_file("openaiapi.txt")      # old key-file fallback
    if not key:
        raise FileNotFoundError(f"{key_env} is not set in .env")
    return key


def gateway_open(req, timeout):
    return urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX)


def test_gateways(log=print):
    """Check each gateway from this PC and say plainly what is wrong.
    Never shows key values. Returns {choice: True/False}."""
    import socket
    results = {}
    proxies = urllib.request.getproxies()
    log(f"This PC: {socket.gethostname()}  ·  Windows/system proxy: "
        + (", ".join(f"{k}={v}" for k, v in proxies.items()) if proxies else "none"))
    try:
        ips = sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)})
        log("This PC's IP address(es): " + ", ".join(ips))
    except OSError:
        pass
    for choice in GATEWAYS:
        url_env, key_env, _ = GATEWAYS[choice]
        url = gateway_url(choice)
        log(f"\n— {GATEWAY_LABELS[choice]} —")
        log(f"  address: {url}" + ("" if os.environ.get(url_env) else "  (default; not set in .env)"))
        try:
            key = gateway_key(choice)
            log(f"  key: {key_env} is set ({len(key)} characters)")
        except FileNotFoundError:
            log(f"  ✗ {key_env} is not set in .env — add it (the .env next to this program)")
            results[choice] = False
            continue
        parts = urllib.parse.urlsplit(url)
        host, port = parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)
        t0 = time.time()
        try:
            socket.create_connection((host, port), timeout=6).close()
            log(f"  network: port {port} on {host} is reachable ({time.time() - t0:.1f}s)")
        except socket.timeout:
            log(f"  ✗ network: no answer from {host}:{port} in 6 s. This PC can't reach it — "
                "its network (LAN port / VLAN / Wi-Fi) is not allowed to the gateway server, "
                "or a firewall blocks it. Ask IT to open "
                f"{host} port {port} for this PC's IP address (above).")
            results[choice] = False
            continue
        except OSError as e:
            log(f"  ✗ network: can't connect to {host}:{port} — {e}. Check the internet connection.")
            results[choice] = False
            continue
        ok_url = url.rstrip("/")
        ok_url = (ok_url if ok_url.endswith("/v1") else ok_url + "/v1") + "/chat/completions"
        body = json.dumps({"model": DEFAULT_MODEL["OPENROUTER"], "reasoning_effort": "low",
                           "messages": [{"role": "user", "content": "Say OK"}]}).encode()
        req = urllib.request.Request(ok_url, data=body, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "User-Agent": "Gujarati-Script-Pipeline/1.0"})
        t0 = time.time()
        try:
            with gateway_open(req, timeout=60) as r:
                r.read()
            log(f"  ✓ WORKS — Gemini answered in {time.time() - t0:.1f}s")
            results[choice] = True
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", errors="replace")
            t = re.search(r"<title>(.*?)</title>", txt, re.S | re.I)
            txt = t.group(1).strip() if t else txt[:200]
            upstream = "GeminiException" in txt or "API key not valid" in txt
            why = {401: ("the gateway's own Google key failed (gateway team's problem, not yours)"
                         if upstream else "the key is wrong or not allowed on this gateway — re-copy "
                         f"{key_env} exactly (no spaces or quotes)"),
                   403: "the gateway refuses this PC or key"}.get(e.code, "the gateway server has a problem")
            log(f"  ✗ HTTP {e.code}: {why}.  ({txt})")
            results[choice] = False
        except Exception as e:
            log(f"  ✗ failed after reaching the server: {e}")
            results[choice] = False
    return results
DEFAULT_MODEL = {
    "OPENROUTER": os.environ.get("GEMINI_MODEL", "vertex_ai/gemini-3.1-pro-preview"),
    "JSON": "gemini-3.1-pro-preview",
    "API": "gemini-3.1-pro-preview",
}

# Models for the "Model" dropdown: every chat model that answered a Gujarati
# test through the public gateway with our key (Dec 2026). Full pipeline runs
# on a 3.6-min talk: 3.7 Flash close to 3.1 Pro; Claude Sonnet 4.6 wrote no
# speaker names; 3.1 Flash-Lite put audience lines under Sadhguru. "cost" is a rough
# estimate per run compared with Gemini 3.1 Pro, from the prices the gateway
# reports (output price matters most, and thinking counts as output).
GATEWAY_MODEL_CHOICES = [
    ("vertex_ai/gemini-3.1-pro-preview", "best quality (default) · cost 100%"),
    ("vertex_ai/gemini-2.5-pro", "older Pro · cost ~80%"),
    ("vertex_ai/gemini-3.5-flash", "Flash, thinks · cost ~75%"),
    ("vertex_ai/gemini-3.8-flash", "wording closest to Pro, check speakers · cost ~30%"),
    ("vertex_ai/gemini-3.7-flash", "best cheap choice, full run tested OK · cost ~25%"),
    ("vertex_ai/gemini-3.6-flash", "Flash, thinks · cost ~30%"),
    ("vertex_ai/gemini-3-flash-preview", "Flash, thinks · cost ~25%"),
    ("vertex_ai/gemini-2.5-flash", "Flash, thinks · cost ~20%"),
    ("vertex_ai/gemini-3.5-flash-lite", "cheap, no thinking · cost ~9%"),
    ("vertex_ai/gemini-3.1-flash-lite", "mixes up speakers, too many pauses · cost ~6%"),
    ("vertex_ai/gemini-2.5-flash-lite", "cheapest · cost ~2%"),
    ("vertex_ai/claude-sonnet-4-6", "Claude: no speaker names in script · cost ~60%"),
    ("vertex_ai/claude-sonnet-4-5", "Claude Sonnet 4.5 · cost ~60%"),
    ("vertex_ai/claude-opus-4-6", "Claude Opus 4.6 · cost ~100%"),
    ("vertex_ai/deepseek-ai/deepseek-v4.1-flash-maas", "DeepSeek · cost ~5%"),
]
_MODEL_NOTES = dict(GATEWAY_MODEL_CHOICES)
# Not chat models (images, speech, embeddings…): left out of the dropdown.
_NON_CHAT_MODEL = re.compile(r"image|tts|live-|robotics|embedding|computer-use|deep-research|"
                             r"medlm|unicorn|nano-banana|cyber|customtools|@|experimental|omni")


def model_choice_label(model_id):
    note = _MODEL_NOTES.get(model_id)
    return f"{model_id}   — {note}" if note else model_id


def model_id_from_choice(text):
    """The model id from a dropdown line ("id   — note"), or None if empty."""
    text = (text or "").strip()
    return text.split()[0] if text else None


def list_gateway_models(choice=None):
    """Chat model ids the gateway offers for this key (live list)."""
    base = gateway_url(choice).rstrip("/")
    base = base if base.endswith("/v1") else base + "/v1"
    req = urllib.request.Request(base + "/models", headers={
        "Authorization": "Bearer " + gateway_key(choice), "User-Agent": "Gujarati-Script-Pipeline/1.0"})
    with gateway_open(req, 30) as r:
        ids = {m["id"] for m in json.loads(r.read()).get("data", [])}
    return sorted(i for i in ids if not _NON_CHAT_MODEL.search(i))

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg"}


# ═════════════════════════════════════════════════════════════════════════════
#  Keys and prompts
# ═════════════════════════════════════════════════════════════════════════════

def _clean_key(raw: str) -> str:
    """First non-empty line, without BOM / quotes (Notepad-safe)."""
    for line in (raw or "").lstrip("﻿").splitlines():
        line = line.strip().strip("﻿").strip()
        if len(line) >= 2 and line[0] == line[-1] and line[0] in "'\"":
            line = line[1:-1].strip()
        if line:
            return line
    return ""


# .env variable name  <->  old key file name (the file still works as a fallback)
ENV_FOR_FILE = {
    "api.txt": "ELEVENLABS_API_KEY",
    "openaiapi.txt": "GEMINI_API_KEY",
    "geminiapi.txt": "GOOGLE_GEMINI_API_KEY",
}


def _has_secret(name: str) -> bool:
    env = ENV_FOR_FILE.get(name)
    return bool(env and _clean_key(os.environ.get(env, ""))) or \
        os.path.exists(os.path.join(SCRIPT_DIR, name))


def _read_key_file(name: str) -> str:
    env = ENV_FOR_FILE.get(name)
    if env and _clean_key(os.environ.get(env, "")):
        return _clean_key(os.environ[env])
    path = os.path.join(SCRIPT_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{env or name} is not set in .env")
    with open(path, "r", encoding="utf-8") as f:
        key = _clean_key(f.read())
    if not key:
        raise ValueError(f"{name} is empty.")
    return key


def detect_gemini_mode() -> str:
    """Pick the Gemini access mode from .env / whichever key file is present."""
    if _has_secret("openaiapi.txt"):
        return "OPENROUTER"
    for fname, mode in (("openaiapi.txt", "OPENROUTER"),
                        ("vertex_key.json", "JSON"),
                        ("geminiapi.txt", "API")):
        if os.path.exists(os.path.join(SCRIPT_DIR, fname)):
            return mode
    return "OPENROUTER"


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _read_docx_text(path: str) -> str:
    """Plain text of a .docx: one line per paragraph, tabs and breaks kept."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(_W + "body")
    lines = []
    for p in body.iter(_W + "p"):
        parts = []
        for el in p.iter():
            if el.tag == _W + "t":
                parts.append(el.text or "")
            elif el.tag == _W + "tab":
                parts.append("\t")
            elif el.tag in (_W + "br", _W + "cr"):
                parts.append("\n")
        lines.append("".join(parts))
    return "\n".join(lines)


# Windows hides extensions, so "name.txt" typed in Explorer often becomes
# "name.txt.txt" (or "name.docx.docx"). Those are accepted too.
PROMPT_EXTS = (".txt", ".txt.txt", ".docx", ".docx.docx")


def find_prompt_file(base_name: str):
    for ext in PROMPT_EXTS:
        path = os.path.join(SCRIPT_DIR, base_name + ext)
        if os.path.exists(path):
            return path
    return None


def load_prompt(base_name: str) -> str:
    """<base_name>.txt if present, else <base_name>.docx (doubled extensions ok)."""
    path = find_prompt_file(base_name)
    if path is None:
        raise FileNotFoundError(f"{base_name}.docx (or .txt) not found in {SCRIPT_DIR}")
    if path.endswith(".docx"):
        return _read_docx_text(path)
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except UnicodeError:
            continue
    raise ValueError(f"Could not read {os.path.basename(path)} — save it as UTF-8.")


# ═════════════════════════════════════════════════════════════════════════════
#  Audio: video extraction, regions, ElevenLabs transcription, SRT
# ═════════════════════════════════════════════════════════════════════════════

def extract_audio_from_video(video_path: str) -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH - needed to read video files.")
    wav_path = os.path.splitext(video_path)[0] + ".wav"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", video_path,
                    "-vn", "-ac", "1", "-ar", "44100", wav_path], check=True)
    return wav_path


def _frame_rms(y, sr):
    """(rms per 10 ms frame over a 20 ms window, hop) — same as the Telugu tool."""
    hop = max(1, int(sr * 0.010))
    win = hop * 2
    n_fr = len(y) // hop
    frames = np.array([np.sqrt(np.mean(y[i * hop: i * hop + win] ** 2))
                       for i in range(n_fr)], dtype=np.float32)
    return frames, hop


def detect_regions(y, sr, threshold_db=TR_THR_DB, hysteresis_db=TR_HYS_DB,
                   min_sil_ms=TR_MIN_MS, _frames=None):
    frames, hop = _frames if _frames is not None else _frame_rms(y, sr)
    n_fr = len(frames)
    thr_open = 10 ** (threshold_db / 20.0)
    thr_close = 10 ** ((threshold_db - abs(hysteresis_db)) / 20.0)
    min_sil_f = max(1, int((min_sil_ms / 1000.0) * sr / hop))
    active, raw, seg_start = False, [], 0
    for i, rms in enumerate(frames):
        if not active:
            if rms >= thr_open:
                active, seg_start = True, i
        elif rms < thr_close:
            active = False
            raw.append([seg_start, i])
    if active:
        raw.append([seg_start, n_fr - 1])
    merged = []
    for seg in raw:
        if merged and (seg[0] - merged[-1][1]) < min_sil_f:
            merged[-1][1] = seg[1]
        else:
            merged.append(seg[:])
    hop_s = hop / sr
    return [(r[0] * hop_s, r[1] * hop_s) for r in merged]


def _multipart_body(fields, files):
    boundary = "----ElevenLabsBoundary7MA4YWxkTrZu0gW"
    body = b""
    for name, value in fields:
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f"name=\"{name}\"\r\n\r\n{value}\r\n").encode()
    for name, filename, mime, data in files:
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f"name=\"{name}\"; filename=\"{filename}\"\r\n"
                 f"Content-Type: {mime}\r\n\r\n").encode()
        body += data + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return body, boundary


def transcribe_audio(audio_path, api_key, *, timeout=900, max_retries=3):
    """ElevenLabs Speech-to-Text with retries on network / 5xx errors."""
    with open(audio_path, "rb") as f:
        audio_data = f.read()
    mime = mimetypes.guess_type(audio_path)[0] or "audio/mpeg"
    body, boundary = _multipart_body(
        fields=[("model_id", STT_MODEL), ("language_code", "en"),   # the talks are in English
                ("diarize", "true")]                                  # who speaks each word
               + [("keyterms", k) for k in STT_KEYTERMS],
        files=[("file", os.path.basename(audio_path), mime, audio_data)])
    last_err = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            "https://api.elevenlabs.io/v1/speech-to-text",
            data=body, method="POST",
            headers={"xi-api-key": api_key,
                     "Content-Type": f"multipart/form-data; boundary={boundary}"})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            if 500 <= e.code < 600 and attempt < max_retries:
                last_err = e
                time.sleep(2.0 * attempt)
                continue
            detail = e.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"ElevenLabs HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            if attempt >= max_retries:
                break
            time.sleep(2.0 * attempt)
    raise last_err or RuntimeError("Transcription failed.")


def _srt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = min(999, int(round((seconds - int(seconds)) * 1000)))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_subtitle_srt(regions, words) -> str:
    """One subtitle per region; each word goes to the first region it fits."""
    if not regions:
        return ""
    word_list = [w for w in words if w.get("type", "word") == "word"]
    buckets = [[] for _ in regions]
    wi = ri = 0
    while wi < len(word_list) and ri < len(regions):
        if word_list[wi].get("start", 0.0) <= regions[ri][1]:
            buckets[ri].append(word_list[wi])
            wi += 1
        else:
            ri += 1
    buckets[-1].extend(word_list[wi:])
    lines, idx = [], 1
    for (rs, re_), bucket in zip(regions, buckets):
        text = " ".join(t for t in (w.get("text", "").strip() for w in bucket) if t)
        if not text:
            continue
        lines += [str(idx), f"{_srt_ts(rs)} --> {_srt_ts(re_)}", text, ""]
        idx += 1
    return "\n".join(lines)


def subtitles_from_regions(regions, words, speakers=False):
    """[(start, end, text)] — exactly the subtitles build_subtitle_srt writes.
    With speakers=True (and a transcript that has speaker_id), "[Voice n]" is
    written where a different voice starts, for the translation steps only."""
    if not regions:
        return []
    word_list = [w for w in words if w.get("type", "word") == "word"]
    buckets = [[] for _ in regions]
    wi = ri = 0
    while wi < len(word_list) and ri < len(regions):
        if word_list[wi].get("start", 0.0) <= regions[ri][1]:
            buckets[ri].append(word_list[wi])
            wi += 1
        else:
            ri += 1
    buckets[-1].extend(word_list[wi:])
    voice, cur = {}, None
    if speakers:
        counts = {}
        for w in word_list:
            if w.get("speaker_id") is not None:
                counts[w["speaker_id"]] = counts.get(w["speaker_id"], 0) + 1
        voice = {sp: i for i, sp in enumerate(sorted(counts, key=lambda k: -counts[k]), 1)}
    subs = []
    for (rs, re_), bucket in zip(regions, buckets):
        out = []
        for w in bucket:
            t = w.get("text", "").strip()
            if not t:
                continue
            sp = w.get("speaker_id")
            if len(voice) > 1 and sp in voice and sp != cur:
                out.append(f"[Voice {voice[sp]}]")
                cur = sp
            out.append(t)
        text = " ".join(out)
        if text:
            subs.append((rs, re_, text))
    return subs


SPEAKER_NOTE = """=== Speakers ===
[Voice 1], [Voice 2] … mark where a different voice starts speaking (found from the audio).
Voice 1 speaks the most and is usually Sadhguru. Use these marks to put every line under the right
speaker heading. Never write the [Voice n] marks in your answer.

"""


def subtitles_to_srt(subs):
    lines = []
    for idx, (rs, re_, text) in enumerate(subs, 1):
        lines += [str(idx), f"{_srt_ts(rs)} --> {_srt_ts(re_)}", text, ""]
    return "\n".join(lines)


_SPEAKER_HEAD = re.compile(r"^\s*([^\s:：]{1,30}(?:\s+[^\s:：]{1,30}){0,2})\s*[:：]\s*(?:\n|$)")
_SPEAKER_LINES = re.compile(r"(?m)^\s*([^\s:：]{1,30}(?:\s+[^\s:：]{1,30}){0,2})\s*[:：]\s*$")
# "Name: text" on one line; the name is one or two words without pause marks.
_SPEAKER_INLINE = re.compile(r"^\s*([^\s:：.,;!?…\-]{1,30}(?:\s+[^\s:：.,;!?…\-]{1,30})?)\s*[:：]\s+(\S.*)$")


def join_parts(texts):
    """Joins part scripts. Step 1 opens every part with the speaker heading
    ("સદ્‍ગુરુ:"); a part that opens with the same speaker as the one speaking
    at the end of the previous part does not repeat it."""
    out, speaker = [], None
    for t in texts:
        t = t.strip()
        m = _SPEAKER_HEAD.match(t)
        if m and speaker is not None and m.group(1).strip() == speaker:
            t = t[m.end():].lstrip()
        heads = [h.strip() for h in _SPEAKER_LINES.findall(t)]
        if heads:
            speaker = heads[-1]
        elif m:
            speaker = m.group(1).strip()
        if t:
            out.append(t)
    return "\n\n".join(out)


MIN_SPLIT_SEC = 45.0   # a part shorter than this is never split further


def split_in_half(part):
    """Two halves of a part, cut at the longest pause in its middle 40 %."""
    if len(part) < 2:
        return None
    start, end = part[0][0], part[-1][1]
    if end - start < MIN_SPLIT_SEC:
        return None
    lo, hi = start + 0.3 * (end - start), start + 0.7 * (end - start)
    gaps = [(part[k + 1][0] - part[k][1], k) for k in range(len(part) - 1)]
    middle = [g for g in gaps if lo <= part[g[1]][1] <= hi]
    k = max(middle or gaps)[1]
    return part[:k + 1], part[k + 1:]


def plan_parts(subs, total_dur):
    """Split the subtitles into parts like the Telugu Long Video splitter.
    Returns a list of subtitle lists (one list = one part). A cut always falls
    in the gap between two subtitles, never inside speech."""
    if not subs or total_dur <= PART_MAX_SEC:
        return [subs]
    gaps = [(subs[k][1], subs[k + 1][0], k) for k in range(len(subs) - 1)
            if subs[k + 1][0] > subs[k][1]]
    cuts, cur = [], 0.0
    while total_dur - cur > PART_MAX_SEC:
        # equal parts: 20 min -> 10 + 10, 28 min -> 3 x ~9.3 (no short tail)
        left = total_dur - cur
        n = max(2, math.ceil(left / PART_TARGET_SEC - 0.05))
        target = cur + left / n
        ws, we = target - PART_WINDOW_SEC, target + PART_WINDOW_SEC
        best, best_key = None, None
        for gs, ge, k in gaps:
            if gs <= cur:
                continue
            ov = min(ge, we) - max(gs, ws)
            if ov <= 0:
                continue
            # longest pause wins; between equal pauses, the one nearest the target
            key = (round(ov, 1), -abs((gs + ge) / 2 - target))
            if best_key is None or key > best_key:
                best, best_key = (gs, ge, k), key
        if best is None:   # no pause in the window: the gap nearest the target
            later = [g for g in gaps if g[0] > cur + 60]
            if not later:
                break
            best = min(later, key=lambda g: abs((g[0] + g[1]) / 2 - target))
        cut_time = (best[0] + best[1]) / 2
        if cut_time >= total_dur - 1.0 or cut_time <= cur + 1.0:
            break
        cuts.append(best[2])
        cur = cut_time
    parts, start = [], 0
    for k in cuts:
        parts.append(subs[start:k + 1])
        start = k + 1
    parts.append(subs[start:])
    return [p for p in parts if p]


def srt_to_analysis_format(final_srt: str) -> str:
    """SRT -> the per-segment analysis lines the Telugu tool sends to Step 1/2
    (duration, gap after, gap %, available time, syllables, words, text)."""
    """SRT -> the per-segment analysis lines the Step 1/2 prompts expect."""
    if not final_srt:
        return ""

    def _to_sec(ts):
        h, m, s_ms = ts.split(":")
        s, ms = s_ms.split(",")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000

    pattern = re.compile(
        r"\d+\n(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\n([\s\S]*?)(?=\n\n|\n$|$)",
        re.MULTILINE)
    segments = [{"start": _to_sec(m.group(1)), "end": _to_sec(m.group(2)),
                 "text": m.group(3).replace("\n", " ").strip()}
                for m in pattern.finditer(final_srt)]
    if not segments:
        return ""

    if PYPHEN_AVAILABLE:
        dic = _pyphen_module.Pyphen(lang="en")

        def _syl(text):
            return sum(len(dic.inserted(w).split("-"))
                       for w in re.findall(r"\b[a-zA-Z]+\b", text))
    else:
        def _syl(text):
            return max(1, len(re.findall(r"[aeiouAEIOU]+", text)))

    total, valid = 0.0, 0
    for seg in segments:
        seg["duration"] = max(seg["end"] - seg["start"], 0.001)
        seg["words"] = len(re.findall(r"\b\w+\b", seg["text"]))
        seg["syllables"] = _syl(seg["text"])
        seg["sps"] = seg["syllables"] / seg["duration"]
        if seg["words"] > 0:
            total += seg["sps"]
            valid += 1
    avg = (total / valid) if valid else 1.0
    avg = avg or 1.0

    out = [("[Segment duration][Gap after segment][Gap after segment in percentage wrt segment length]"
            "[Total duration available for dubbing segment] [Number of syllables in the segment] "
            "[Number of syllables per second] [Relative number of syllables per second] "
            "[Number of words] Actual text of segment")]
    for i, seg in enumerate(segments):
        gap = segments[i + 1]["start"] - seg["end"] if i < len(segments) - 1 else 0.0
        out.append(
            f"[{seg['duration']:.2f}s][{gap:.2f}s][{gap / seg['duration'] * 100:.0f}%]"
            f"[{seg['duration'] + gap:.2f}s] [{seg['syllables']}] [{seg['sps']:.2f}] "
            f"[{seg['sps'] / avg:.2f}] [{seg['words']}] {seg['text']}")
    return "\n".join(out)


# ═════════════════════════════════════════════════════════════════════════════
#  Gemini
# ═════════════════════════════════════════════════════════════════════════════

class GatewayTimeout(RuntimeError):
    """Cloudflare 524: Gemini thought for over ~100 s before answering.
    The pipeline answers it by splitting the part in two."""


class _GatewayClient:
    """Same surface as genai.Client (client.models.generate_content(...).text)
    but talks to the OpenAI-compatible company gateway."""

    class _Resp:
        def __init__(self, text):
            self.text = text

    class _Models:
        def __init__(self, api_key, base_url=None):
            self._key = api_key
            self.on_notice = None
            self.stay_low = False
            base = (base_url or OPENROUTER_BASE_URL).rstrip("/")
            if not base.endswith("/v1"):
                base += "/v1"
            self._url = base + "/chat/completions"

        def generate_content(self, *, model, contents):
            return self._generate(model, contents)

        def _generate(self, model, contents):
            """Streams the answer (SSE) so long answers keep the connection
            alive. Busy errors are retried. A Cloudflare 524 (no word for
            ~100 s while Gemini thinks) is redone with low thinking in "auto"
            mode; if that also times out, GatewayTimeout tells the pipeline to
            split the part."""
            # After one timeout in "auto", the rest of the run stays on low
            # thinking, so a long video doesn't lose ~2 min on every step.
            effort = "low" if (THINKING_MODE == "low" or self.stay_low) else None
            if THINKING_MODE == "high":
                effort = "high"
            tried_524 = 0
            last = None
            for attempt in range(1, GATEWAY_RETRIES + 2):
                try:
                    return _GatewayClient._Resp(self._stream(model, contents, effort))
                except RuntimeError as e:
                    last = e
                    code = getattr(e, "http_code", None)
                    if code == 524:
                        tried_524 += 1
                        if THINKING_MODE == "auto" and effort is None:
                            effort = "low"
                            self.stay_low = True
                            self.notice("the gateway timed out while Gemini was thinking "
                                        "(Cloudflare 524) — redoing this step with low thinking, "
                                        "and using low thinking for the rest of this run…")
                            continue
                        if tried_524 >= GATEWAY_524_TRIES or effort == "low":
                            raise GatewayTimeout(
                                f"Gateway HTTP 524: Gemini thought for more than ~100 s before "
                                f"answering (thinking: {effort or 'full'}), and the Cloudflare "
                                f"server in front of the gateway gave up.") from e
                        continue
                    if code not in RETRY_HTTP_CODES or attempt >= GATEWAY_RETRIES:
                        raise
                    time.sleep(10 * attempt)
                except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                    last = e
                    if attempt >= GATEWAY_RETRIES:
                        raise RuntimeError(f"Gateway connection failed: {e}") from e
                    time.sleep(10 * attempt)
            raise last

        def notice(self, msg):
            try:
                (self.on_notice or print)("  ⚠ " + msg)
            except Exception:
                pass

        def _stream(self, model, contents, effort=None):
            body = {"model": model, "stream": True,
                    "messages": [{"role": "user", "content": contents}]}
            if effort:
                body["reasoning_effort"] = effort
            if "claude" in model.lower():
                # The gateway gives Claude only 4096 output tokens unless asked:
                # far too few for a Gujarati script.
                body["max_tokens"] = 64000
            payload = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(
                self._url, data=payload, method="POST",
                headers={"Authorization": f"Bearer {self._key}",
                         "Content-Type": "application/json",
                         "Accept": "text/event-stream",
                         # Default urllib UA is blocked by Cloudflare (1010).
                         "User-Agent": "Gujarati-Script-Pipeline/1.0"})
            try:
                resp = gateway_open(req, timeout=GATEWAY_READ_TIMEOUT)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                if "<html" in body[:400].lower():
                    # A Cloudflare error page: keep its title, not the whole page.
                    t = re.search(r"<title>(.*?)</title>", body, re.S | re.I)
                    body = (t.group(1).strip() if t else "an HTML error page")
                    if e.code in GATEWAY_DOWN_CODES:
                        body += (" — the gateway server behind Cloudflare is down or unreachable "
                                 "(not a problem with your file or the pipeline; try again later)")
                err = RuntimeError(f"Gateway HTTP {e.code}: {body[:500]}")
                err.http_code = e.code
                raise err from e
            parts, finish, raw_head = [], None, []
            with resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "event-stream" not in ctype:
                    # Gateway ignored "stream": plain JSON answer.
                    body = resp.read().decode("utf-8", errors="replace")
                    try:
                        return json.loads(body)["choices"][0]["message"]["content"] or ""
                    except (KeyError, IndexError, ValueError) as e:
                        raise RuntimeError(f"Unexpected gateway response: {body[:500]}") from e
                for raw in resp:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if len(raw_head) < 3:
                        raw_head.append(data[:200])
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    if obj.get("error"):
                        raise RuntimeError(f"Gateway error: {json.dumps(obj['error'])[:500]}")
                    for ch in obj.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            parts.append(delta["content"])
                        finish = ch.get("finish_reason") or finish
            text = "".join(parts)
            if not text.strip():
                raise RuntimeError(f"Gateway returned an empty answer (finish: {finish}; "
                                   f"first chunks: {raw_head})")
            if finish == "length":
                raise RuntimeError("Gateway answer was cut off (output limit reached). "
                                   "Try a shorter file, or split the talk.")
            return text

    def __init__(self, api_key, base_url=None):
        self.models = _GatewayClient._Models(api_key, base_url)


def make_gemini_client(mode: str, model: str = None):
    """(client, model_id) for the chosen access mode."""
    model = model or DEFAULT_MODEL[mode]
    if mode == "OPENROUTER":
        return _GatewayClient(gateway_key(), gateway_url()), model
    # google-genai wants the bare id, not the gateway's "vertex_ai/" prefix.
    if model.startswith("vertex_ai/"):
        model = model[len("vertex_ai/"):]
    if not GENAI_AVAILABLE:
        raise ImportError("google-genai not installed. Run: pip install google-genai")
    if mode == "API":
        return genai.Client(api_key=_read_key_file("geminiapi.txt")), model
    key_file = os.path.join(SCRIPT_DIR, "vertex_key.json")
    if not os.path.exists(key_file):
        raise FileNotFoundError(f"vertex_key.json not found in {SCRIPT_DIR}")
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = key_file
    with open(key_file, "r", encoding="utf-8") as f:
        project_id = json.load(f).get("project_id")
    if not project_id:
        raise ValueError("vertex_key.json is missing 'project_id'.")
    return genai.Client(vertexai=True, project=project_id,
                        location=VERTEX_LOCATION), model


def run_translation_steps(formatted_srt, client, model, log):
    """Step1 translate -> Step2 review -> Step3 punctuate."""
    has3 = prompt_name("step3") is not None
    n = 3 if has3 else 2
    log(f"Step 1/{n}: Translating…  (prompts {PROMPT_SETS[PROMPT_SET]['label']})")
    p1 = load_prompt(prompt_name("step1"))
    tr = client.models.generate_content(
        model=model, contents=f"{p1}\n\n=== Formatted SRT Content ===\n{formatted_srt}").text

    log(f"Step 2/{n}: Reviewing…")
    p2 = load_prompt(prompt_name("step2"))
    rev = client.models.generate_content(
        model=model,
        contents=f"{p2}\n\nEnglish text\n{formatted_srt}\n\n{LANGUAGE} Script for Tuning\n{tr}").text

    if not has3:
        return tr, rev, rev          # this prompt set has no punctuation layer
    log("Step 3/3: Punctuating…")
    p3 = load_prompt(prompt_name("step3"))
    punc = client.models.generate_content(model=model, contents=f"{p3}\n\n{rev}").text
    return tr, rev, punc


# ─── Proofing (Detection & Suggestions, one call) ───────────────────────────

PROOF_OUTPUT_CONTRACT = f"""

=== OUTPUT FORMAT (STRICT — THIS OVERRIDES ANY FORMAT DESCRIBED ABOVE) ===
Return ONLY a JSON array. No markdown code fence, no commentary before it or
after it.

One object per identified sentence, in the order the sentences appear in the
script, with exactly these four keys:

  "text"         The identified sentence or phrase, copied VERBATIM from the
                 {LANGUAGE} script — character for character, including every … ;
                 - and comma. Do NOT translate it, re-punctuate it, shorten
                 it, correct it, or tidy the spacing.

                 This is the ONLY thing that ties your answer back to the
                 script — there is no sentence number to fall back on. An
                 entry whose "text" is not an exact substring of the script
                 is dropped whole, its three versions with it. It is worth
                 more to copy the sentence exactly than to improve it.

  "issue"        A one-line description of what is wrong with that sentence.

  "english"      The corresponding sentence from the English transcript,
                 copied VERBATIM from it — character for character, the
                 way "text" is copied from the {LANGUAGE}. Do NOT translate the
                 {LANGUAGE} back into English, and do not paraphrase, shorten,
                 re-order or tidy the transcript's wording. Where the {LANGUAGE}
                 covers more than one English sentence, copy all of them;
                 where it covers part of one, copy that part.

  "suggestions"  An array of exactly three strings: version 1, version 2 and
                 version 3, in that order, as described above. Each one is a
                 complete drop-in replacement for "text".

The required shape:
[
  {{"text": "<verbatim {LANGUAGE.lower()} sentence>",
   "issue": "<one line issue>",
   "english": "<corresponding english sentence>",
   "suggestions": ["<version 1>", "<version 2>", "<version 3>"]}}
]

If nothing needs improving, return exactly: []
"""


def _loads_array(body: str):
    """json.loads, salvaging the complete objects of a cut-off reply."""
    try:
        return json.loads(body), False
    except Exception:
        pass
    depth, in_str, esc, cut = 0, False, False, -1
    for i, ch in enumerate(body):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                cut = i
    if cut < 0:
        return None, False
    try:
        return json.loads(body[:cut + 1] + "]"), True
    except Exception:
        return None, False


def parse_proof_reply(raw: str):
    if not raw:
        return [], "the model returned an empty response"
    s = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    s = re.sub(r"\s*```$", "", s).strip()
    i = s.find("[")
    if i < 0:
        return [], "the response was not a JSON array"
    data, truncated = None, False
    j = s.rfind("]")
    if j > i:
        data, truncated = _loads_array(s[i:j + 1])
    if data is None:
        data, truncated = _loads_array(s[i:])
    if not isinstance(data, list):
        return [], "could not parse the JSON"
    out = []
    for el in data:
        if not isinstance(el, dict):
            continue
        t = str(el.get("text", "") or "").strip()
        if not t:
            continue
        sug = el.get("suggestions")
        if isinstance(sug, str):
            sug = [sug]
        out.append({
            "text": t,
            "issue": str(el.get("issue", "") or "").strip() or "(no description given)",
            "english": str(el.get("english", "") or "").strip(),
            "suggestions": [str(x).strip() for x in (sug or []) if str(x).strip()],
        })
    return out, ("the reply was cut off — the last, incomplete finding was dropped"
                 if truncated else "")


def _normalise(s: str):
    out, imap, prev_ws = [], [], False
    for i, ch in enumerate(s):
        if ch.isspace():
            if prev_ws:
                continue
            out.append(" ")
            prev_ws = True
        else:
            out.append(ch)
            prev_ws = False
        imap.append(i)
    return "".join(out), imap


def locate(haystack: str, needle: str, used: list):
    """(start, end) of needle in haystack, whitespace-tolerant, skipping used spans."""
    needle = needle.strip().strip('"“”‘’').strip().strip(".,;!?")
    if not needle.strip():
        return None
    nh, imap = _normalise(haystack)
    nn = _normalise(needle)[0].strip()
    if not nn:
        return None
    from_i = 0
    while True:
        j = nh.find(nn, from_i)
        if j < 0:
            return None
        s, e = imap[j], imap[j + len(nn) - 1] + 1
        # Re-attach one sentence mark, but never swallow a ".." pause marker.
        if e < len(haystack) and haystack[e] in ".,;!?":
            if not (haystack[e] == "." and haystack[e:e + 2] == ".."):
                e += 1
        if not any(s < ue and e > us for us, ue in used):
            return (s, e)
        from_i = j + 1


def proof_script(english, script, client, model):
    """(proofed_script, items, note) — Version 1 of each finding spliced in."""
    prompt = load_prompt(prompt_name("proof")) + PROOF_OUTPUT_CONTRACT
    payload = (f"=== English transcript ===\n{english}"
               f"\n\n=== {LANGUAGE} dubbing script ===\n{script}")
    raw = client.models.generate_content(
        model=model, contents=f"{prompt}\n\n=== Input Text ===\n{payload}").text
    items, note = parse_proof_reply(raw)
    used = []
    for item in items:
        item["span"] = locate(script, item["text"], used)
        if item["span"]:
            used.append(item["span"])
    proofed = script
    for item in sorted((i for i in items if i["span"]),
                       key=lambda i: i["span"][0], reverse=True):
        if item["suggestions"]:
            a, b = item["span"]
            proofed = proofed[:a] + item["suggestions"][0] + proofed[b:]
    return proofed, items, note


def write_proofed_file(path, english, proofed, items, note="", info=""):
    located = [i for i in items if i.get("span")]
    up = LANGUAGE.upper()
    lines = ([info, ""] if info else []) + [
        "=== ENGLISH TRANSCRIPTION ===", english.strip(), "",
        f"=== PROOFED {up} TRANSLATION ===", proofed.strip(), "",
        "=== SUGGESTIONS ===",
        f"{len(located)} of {len(items)} identified sentence(s) were located "
        f"in the script and had Version 1 applied above.",
        "Versions 2 and 3 are the alternatives that were considered — "
        "swap one in by hand if it reads better.",
    ]
    if note:
        lines.append(f"NOTE: {note}.")
    lines.append("")
    for n, item in enumerate(items, 1):
        sug = item.get("suggestions") or []
        head = f"--- [{n}]" + (f" (Part {item['part']})" if item.get("part") else "")
        if not item.get("span"):
            head += "   NOT LOCATED — the model altered the wording, so this one was NOT applied"
        lines += [
            head,
            f"1. English sentence : {item.get('english', '')}",
            f"2. Original {LANGUAGE:<8}: {item.get('text', '')}",
            f"3. Issue            : {item.get('issue', '')}",
            f"4. Version 1        : {sug[0] if len(sug) > 0 else ''}",
            f"5. Version 2        : {sug[1] if len(sug) > 1 else ''}",
            f"6. Version 3        : {sug[2] if len(sug) > 2 else ''}",
            "",
        ]
    if not items:
        lines.append("Nothing was flagged — the script came back unchanged.")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ── Resume: reuse what an earlier run already paid for ──────────────────────
TRANSCRIPT_SUFFIX = "_transcript.json"


def load_cached_transcript(input_path, base):
    """The ElevenLabs result saved by an earlier run of the same file, or None."""
    path = base + TRANSCRIPT_SUFFIX
    try:
        with open(path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        st = os.stat(input_path)
        if saved.get("size") == st.st_size and abs(saved.get("mtime", 0) - st.st_mtime) < 2:
            return saved.get("result")
    except (OSError, ValueError):
        pass
    return None


def save_transcript(input_path, base, result):
    try:
        st = os.stat(input_path)
        with open(base + TRANSCRIPT_SUFFIX, "w", encoding="utf-8") as f:
            json.dump({"size": st.st_size, "mtime": st.st_mtime, "result": result},
                      f, ensure_ascii=False)
    except OSError:
        pass


def _norm_text(t):
    return re.sub(r"\s+", " ", t or "").strip()


def _section(text, head, *ends):
    if head not in text:
        return None
    body = text.split(head, 1)[1]
    for e in ends:
        body = body.split(e, 1)[0]
    return body.strip()


def _parse_suggestions(text):
    """Findings back out of a Proofed file's SUGGESTIONS section."""
    items = []
    sug = text.split("=== SUGGESTIONS ===", 1)
    if len(sug) < 2:
        return items, ""
    note = ""
    m = re.search(r"(?m)^NOTE: (.*)\.$", sug[1])
    if m:
        note = m.group(1)
    for block in re.split(r"(?m)^--- \[\d+\]", sug[1])[1:]:
        def field(label):
            mm = re.search(r"(?m)^\d\. " + label + r"\s*: ?(.*)$", block)
            return mm.group(1).strip() if mm else ""
        vs = [field("Version 1"), field("Version 2"), field("Version 3")]
        items.append({
            "english": field("English sentence"),
            "text": field("Original " + LANGUAGE),
            "issue": field("Issue"),
            "suggestions": [v for v in vs if v],
            "span": None if "NOT LOCATED" in block.split("\n", 1)[0] else True,
        })
    return items, note


def find_finished_part(parts_dir, part_en, proofing, prompts="v1", model=None):
    """A part an earlier run finished with exactly this English, from its
    files in parts_dir: {'punc', 'proofed', 'items', 'note', 'name'} or None.
    Reads the _part.json this version writes, or the older run's
    _ReviewedScript.txt / _Proofed.txt pair."""
    if not os.path.isdir(parts_dir):
        return None
    want = _norm_text(part_en)
    # The exact _part.json first; the older runs' text files after.
    for name in sorted(os.listdir(parts_dir), key=lambda n: (not n.endswith("_part.json"), n)):
        path = os.path.join(parts_dir, name)
        try:
            if name.endswith("_part.json"):
                with open(path, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if (_norm_text(d.get("english")) == want
                        and (d.get("proofed") is not None or not proofing)
                        and d.get("prompts", "v1") == prompts
                        and (not model or not d.get("model") or d.get("model") == model)):
                    return {**d, "name": name}
            elif name.endswith(REVIEWED_SUFFIX) and prompts == "v1":
                with open(path, "r", encoding="utf-8") as f:
                    rv = f.read()
                en = _section(rv, "=== ENGLISH TRANSCRIPTION ===", f"=== {LANGUAGE.upper()} TRANSLATION ===")
                if en is None or _norm_text(en) != want:
                    continue
                punc = _section(rv, f"=== {LANGUAGE.upper()} TRANSLATION ===")
                out = {"english": en, "punc": punc, "proofed": None, "items": [], "note": "", "name": name}
                if proofing:
                    pf = path[: -len(REVIEWED_SUFFIX)] + PROOFED_SUFFIX
                    if not os.path.exists(pf):
                        continue           # translated but not proofed: redo the part
                    with open(pf, "r", encoding="utf-8") as f:
                        pt = f.read()
                    out["proofed"] = _section(pt, f"=== PROOFED {LANGUAGE.upper()} TRANSLATION ===",
                                              "=== SUGGESTIONS ===")
                    out["items"], out["note"] = _parse_suggestions(pt)
                    if out["proofed"] is None:
                        continue
                return out
        except (OSError, ValueError):
            continue
    return None


# ═════════════════════════════════════════════════════════════════════════════
#  The pipeline
# ═════════════════════════════════════════════════════════════════════════════

def check_setup(mode: str, proofing: bool = True, gateway: str = None, prompts: str = None):
    """List of problems that would stop a run (empty = ready)."""
    problems = []
    if librosa is None:
        problems.append("librosa not installed (pip install librosa)")
    if not _has_secret("api.txt"):
        problems.append("ELEVENLABS_API_KEY is not set in .env")
    if mode == "OPENROUTER":
        if not _has_secret("openaiapi.txt"):
            problems.append("GEMINI_API_KEY is not set in .env")
        if not os.environ.get("GEMINI_BASE_URL"):
            problems.append("GEMINI_BASE_URL is not set in .env")
    elif mode == "API":
        if not _has_secret("geminiapi.txt"):
            problems.append("GOOGLE_GEMINI_API_KEY is not set in .env")
    elif not os.path.exists(os.path.join(SCRIPT_DIR, "vertex_key.json")):
        problems.append("vertex_key.json is missing (needed for Gemini mode JSON)")
    if mode != "OPENROUTER" and not GENAI_AVAILABLE:
        problems.append("google-genai not installed (pip install google-genai)")
    pset = prompts if prompts in PROMPT_SETS else PROMPT_SET
    names = [prompt_name(k, pset) for k in ("step1", "step2", "step3")] + \
            ([prompt_name("proof", pset)] if proofing else [])
    for p in names:
        if p and find_prompt_file(p) is None:
            problems.append(f"{p}.docx is missing")
    return problems


def prepare_audio(input_path):
    """(audio_path, is_temp): the input itself, or a .wav pulled out of a video."""
    if os.path.splitext(input_path)[1].lower() in VIDEO_EXTS:
        return extract_audio_from_video(input_path), True
    return input_path, False


def regions_warning(regions, duration):
    """A message when the regions look like the threshold is under the
    background noise (pauses lost), else ""."""
    if not regions:
        return "No speech regions were found. Lower the threshold and Re-Apply."
    lens = [b - a for a, b in regions]
    avg, longest = sum(lens) / len(lens), max(lens)
    if avg > MAX_AVG_REGION_SEC or longest > MAX_REGION_SEC:
        return (f"{len(regions)} region(s) for {duration:.0f}s of audio — the "
                f"longest is {longest:.1f}s. The background is probably louder "
                f"than the threshold, so pauses inside those long regions are "
                f"not detected and the script gets few '...'. Click 'Suggest' "
                f"(or raise the threshold) and Re-Apply.")
    return ""


def suggest_threshold(y, sr, hysteresis_db=TR_HYS_DB, min_sil_ms=TR_MIN_MS):
    """The LOWEST threshold (so quiet speech is kept) at which no region is
    longer than SUGGEST_MAX_REGION_SEC — i.e. the pauses become visible."""
    limit = SUGGEST_MAX_REGION_SEC
    frames = _frame_rms(y, sr)
    for thr in range(-50, -9):
        r = detect_regions(y, sr, thr, hysteresis_db, min_sil_ms, _frames=frames)
        if r and max(b - a for a, b in r) <= limit:
            return float(thr)
    return TR_THR_DB   # nothing worked: leave the Telugu default


def run_pipeline(input_path, mode, model=None, keep_intermediate=False,
                 proofing=True, log=print, *, audio_path=None, regions=None,
                 y=None, sr=None,
                 thr_db=TR_THR_DB, hys_db=TR_HYS_DB, min_ms=TR_MIN_MS,
                 thinking=None, reuse=True, out_dir=None, gateway=None, make_sheet=True,
                 prompts=None):
    """English audio/video -> final Gujarati script. Returns its path.

    Same stages as the Telugu tool's Run Pipeline (stop step "Proofing"):
      1a transcribe  1b translate / review / punctuate  1c proof
    """
    input_path = os.path.abspath(input_path)
    # Outputs go next to the video, or into out_dir when one is chosen. The
    # saved transcription and the _Parts folder live there too, so a re-run
    # resumes only when it writes to the same folder.
    name = os.path.splitext(os.path.basename(input_path))[0]
    if out_dir:
        out_dir = os.path.abspath(out_dir)
        os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir or os.path.dirname(input_path), name)
    temp_files = []
    try:
        if audio_path is None:
            log("Preparing audio…")
            audio_path, is_temp = prepare_audio(input_path)
            if is_temp and not keep_intermediate:
                temp_files.append(audio_path)
        if y is None:
            y, sr = librosa.load(audio_path, sr=None, mono=True)
        en_dur = len(y) / sr if sr else 0.0

        if regions is None:
            log(f"Detecting translation regions ({thr_db:g} dB / {hys_db:g} dB / {min_ms} ms)…")
            regions = detect_regions(y, sr, thr_db, hys_db, min_ms)
            warn = regions_warning(regions, en_dur)
            if not regions:
                raise ValueError(warn)
            if warn:
                log("WARNING: " + warn + f"  (suggested threshold: {suggest_threshold(y, sr, hys_db, min_ms):g} dB)")
        log(f"  {len(regions)} translation region(s).")

        # ── Stage 1a: transcription ──────────────────────────────────────────
        result = load_cached_transcript(input_path, base) if reuse else None
        if result and result.get("words"):
            log("Stage 1a: Using the saved transcription from an earlier run "
                f"({os.path.basename(base + TRANSCRIPT_SUFFIX)}) — no ElevenLabs credits used.")
        else:
            log("Stage 1a: Transcribing English audio (ElevenLabs)…")
            result = transcribe_audio(audio_path, _read_key_file("api.txt"))
            save_transcript(input_path, base, result)
        words = result.get("words", [])
        if not words:
            raise ValueError("No word data from ElevenLabs.")
        english = result.get("text", "").strip() or " ".join(
            w.get("text", "").strip() for w in words if w.get("type", "word") == "word")

        global THINKING_MODE, GATEWAY_CHOICE, PROMPT_SET
        if prompts in PROMPT_SETS:
            PROMPT_SET = prompts
        if thinking in THINKING_CHOICES:
            THINKING_MODE = thinking
        if gateway in GATEWAYS:
            GATEWAY_CHOICE = gateway
        client, model_id = make_gemini_client(mode, model)
        if hasattr(client.models, "on_notice"):
            client.models.on_notice = log
        if mode == "OPENROUTER":
            log(f"Gateway: {GATEWAY_LABELS[GATEWAY_CHOICE]}  ·  model {model_id}  ·  "
                f"Gemini thinking: {THINKING_MODE}")
        # V2 results get their own names (<name>_V2_Proofed.txt…), so a V1 and
        # a V2 run in the same folder never replace each other. The ElevenLabs
        # transcript (<name>_transcript.json) stays shared.
        obase = base + PROMPT_SETS[PROMPT_SET]["tag"]
        run_info = (f"Made with: prompts {PROMPT_SETS[PROMPT_SET]['label']}  ·  model {model_id}  ·  "
                    f"thinking {THINKING_MODE}  ·  {time.strftime('%Y-%m-%d %H:%M')}")
        proofed_path = obase + PROOFED_SUFFIX

        # ── Long video → parts (Telugu "Long Video" rule) ───────────────────
        subs = subtitles_from_regions(regions, words)
        if not subs:
            raise ValueError("No English subtitles could be built from the regions.")
        try:      # the exact segments, for Dub Fit later (shared by V1 and V2)
            with open(base + SEGMENTS_SUFFIX, "w", encoding="utf-8") as f:
                json.dump([[round(a, 3), round(b, 3), t] for a, b, t in subs], f, ensure_ascii=False)
        except OSError:
            pass
        marked = {(a, b): (a, b, t) for a, b, t in subtitles_from_regions(regions, words, speakers=True)}
        if len({w.get("speaker_id") for w in words if w.get("speaker_id") is not None}) > 1:
            log(f"  Speakers: {len({w.get('speaker_id') for w in words if w.get('speaker_id') is not None})} "
                f"voices found in the audio (they guide the speaker headings).")
        parts = plan_parts(subs, en_dur)
        if len(parts) > 1:
            lens = ", ".join(f"{(p[-1][1] - p[0][0]) / 60:.1f}" for p in parts)
            log(f"Long video ({en_dur / 60:.1f} min) → {len(parts)} parts of {lens} min, "
                f"each cut at a pause (like the Telugu Long Video).")
            parts_dir = obase + "_Parts"
            os.makedirs(parts_dir, exist_ok=True)
        if keep_intermediate:
            with open(obase + ".srt", "w", encoding="utf-8") as f:
                f.write(subtitles_to_srt(subs))
        log(f"Gemini: mode {mode}, model {model_id}")

        all_en, all_punc, all_proofed, all_items, notes = [], [], [], [], []
        queue = [(f"{i:02d}", p) for i, p in enumerate(parts, 1)]
        parts_dir = obase + "_Parts"
        done = 0
        while queue:
            label, part = queue.pop(0)
            multi = len(parts) > 1 or label != "01" or bool(queue)
            minutes = (part[-1][1] - part[0][0]) / 60
            tag = f"Part {label} ({minutes:.1f} min): " if multi else ""
            if multi:
                os.makedirs(parts_dir, exist_ok=True)
            pbase = (os.path.join(parts_dir, os.path.basename(obase) + f"_Part{label}")
                     if multi else obase)
            part_srt = subtitles_to_srt(part)
            formatted = srt_to_analysis_format(part_srt)
            fl = formatted.split("\n")                       # same numbers, voice marks added to the text
            k = 0
            for i, line in enumerate(fl):
                if k < len(part) and line.endswith(part[k][2]):
                    mt = marked.get((part[k][0], part[k][1]), part[k])[2]
                    fl[i] = line[: len(line) - len(part[k][2])] + mt
                    k += 1
            formatted = "\n".join(fl)
            if any("[Voice " in m[2] for m in marked.values()):
                formatted = SPEAKER_NOTE + formatted
            part_en = " ".join(t for _, _, t in part) if multi else english
            if keep_intermediate:
                with open(pbase + "_analyzed.txt", "w", encoding="utf-8") as f:
                    f.write(formatted)
                if multi:
                    with open(pbase + ".srt", "w", encoding="utf-8") as f:
                        f.write(part_srt)
            reused = (find_finished_part(parts_dir, part_en, proofing, PROMPT_SET, model_id)
                      if (reuse and multi) else None)
            if reused:
                log(f"{tag}already finished in an earlier run ({reused['name']}) — reused, "
                    f"no Gemini credits used.")
                punc = reused["punc"] or ""
                proofed = reused.get("proofed") or punc
                items = reused.get("items") or []
                note = reused.get("note") or ""
                if proofing:
                    for it in items:
                        it["part"] = label
                    if note:
                        notes.append(f"Part {label}: {note}")
                    all_items += items
                done += 1
                all_en.append(part_en)
                all_punc.append(punc.strip())
                all_proofed.append(proofed.strip())
                continue
            try:
                # ── Stage 1b: translate → review → punctuate ─────────────────
                tr, rev, punc = run_translation_steps(formatted, client, model_id,
                                                      lambda m, t=tag: log(t + m))
                # ── Stage 1c: proofing ───────────────────────────────────────
                proofed, items, note = punc, [], ""
                if proofing:
                    log(f"{tag}Stage 1c: Proofing (Detection & Suggestions)…")
                    proofed, items, note = proof_script(part_en, punc, client, model_id)
            except GatewayTimeout:
                halves = split_in_half(part)
                if not halves:
                    raise RuntimeError(
                        f"{tag}Gemini still took over ~100 s on a part of {minutes:.1f} min, "
                        f"too short to split further. The gateway's Cloudflare limit is the "
                        f"cause — ask for a direct Vertex key (vertex_key.json) or a longer "
                        f"gateway timeout.")
                a_, b_ = halves
                log(f"  ⚠ {tag}the gateway timed out (Cloudflare 524) — splitting this part "
                    f"into {(a_[-1][1] - a_[0][0]) / 60:.1f} + {(b_[-1][1] - b_[0][0]) / 60:.1f} "
                    f"min at a pause and redoing it.")
                queue[0:0] = [(label + "a", a_), (label + "b", b_)]
                continue

            if keep_intermediate:
                with open(pbase + "_TranslationStep.txt", "w", encoding="utf-8") as f:
                    f.write(tr)
                with open(pbase + "_ReviewStep.txt", "w", encoding="utf-8") as f:
                    f.write(rev)
            if multi:
                with open(pbase + REVIEWED_SUFFIX, "w", encoding="utf-8") as f:
                    f.write(f"=== ENGLISH TRANSCRIPTION ===\n{part_en}\n\n"
                            f"=== {LANGUAGE.upper()} TRANSLATION ===\n{punc}")
            log(f"  {tag}'...' pauses before proofing: {punc.count('...') + punc.count('…')}")
            if proofing:
                applied = len([i for i in items if i.get("span") and i.get("suggestions")])
                log(f"  {tag}{applied} of {len(items)} suggestions applied")
                if multi:
                    write_proofed_file(pbase + PROOFED_SUFFIX, part_en, proofed, items, note)
                    for it in items:
                        it["part"] = label
                    if note:
                        notes.append(f"Part {label}: {note}")
                elif note:
                    notes.append(note)
                all_items += items
            if multi:
                try:
                    with open(pbase + "_part.json", "w", encoding="utf-8") as f:
                        json.dump({"english": part_en, "punc": punc,
                                   "prompts": PROMPT_SET, "model": model_id,
                                   "proofed": proofed if proofing else None,
                                   "items": [{k: (bool(v) if k == "span" else v)
                                              for k, v in it.items() if k != "part"}
                                             for it in items],
                                   "note": note}, f, ensure_ascii=False, indent=1)
                except OSError:
                    pass
            done += 1
            all_en.append(part_en)
            all_punc.append(punc.strip())
            all_proofed.append(proofed.strip())
        parts = [None] * done   # how many pieces were actually joined

        # ── Final files: the whole talk in one script ────────────────────────
        reviewed_path = obase + REVIEWED_SUFFIX
        with open(reviewed_path, "w", encoding="utf-8") as f:
            f.write(f"{run_info}\n\n=== ENGLISH TRANSCRIPTION ===\n{english}\n\n"
                    f"=== {LANGUAGE.upper()} TRANSLATION ===\n" + join_parts(all_punc))
        last = reviewed_path
        if proofing:
            write_proofed_file(proofed_path, english, join_parts(all_proofed),
                               all_items, "; ".join(notes), info=run_info)
            last = proofed_path
            if len(parts) > 1:
                log(f"  All {len(parts)} parts joined → {os.path.basename(proofed_path)} "
                    f"(each part also in {os.path.basename(parts_dir)})")

        if make_sheet:
            # A document problem never costs the finished script.
            try:
                make_proof_doc(obase, join_parts(all_proofed if proofing else all_punc),
                                 words, all_items, client, model_id, log,
                                 title=os.path.basename(obase))
            except Exception as e:
                log(f"  ⚠ The proofreading document could not be made ({e}). The script is fine; "
                    f"use 'Make proofreading doc for an earlier run…' to try again.")

        log(f"Done → {last}")
        return last
    finally:
        for p in temp_files:
            try:
                os.remove(p)
            except OSError:
                pass


# ═════════════════════════════════════════════════════════════════════════════
#  Proofreading document (.docx → upload to Google Drive → Google Doc)
#  The proofreader corrects the Gujarati column (Suggesting mode); dubbing reads it.
# ═════════════════════════════════════════════════════════════════════════════

DOC_SUFFIX = "_Proofreading.docx"
ALIGN_CHUNK = 30            # Gujarati paragraphs per alignment call

ALIGN_PROMPT = """You are aligning a Gujarati dubbing script with the English talk it was translated from.

Below are {n} numbered Gujarati paragraphs, in order, and the English transcript they translate, starting at the same point.
For EACH paragraph give the English it translates, copied VERBATIM from the transcript (same words, same order, nothing added or reworded).
The pieces follow each other with no gaps and no overlaps: together, in order, they form one continuous stretch of the transcript, starting at its first word.
The transcript may go on beyond the last paragraph: stop where the last paragraph's English ends.
A paragraph with no English counterpart (rare) gets "".

Return ONLY JSON, no code fence: {{"english": ["<English of paragraph 1>", "<English of paragraph 2>", ...]}} with exactly {n} entries.

=== Gujarati paragraphs ===
{gu}

=== English transcript ===
{en}"""


def script_rows(script):
    """[(speaker, paragraph)] from a final script: one row per paragraph."""
    rows, speaker, buf = [], "", []

    def flush():
        text = "\n".join(buf).strip()
        if text:
            rows.append((speaker, text))
        buf.clear()

    for line in (script or "").splitlines():
        m = _SPEAKER_LINES.match(line)
        if m:
            flush()
            speaker = m.group(1).strip()
            continue
        # Some models (Flash, Claude) write the name on the same line:
        # "સહભાગી: બરાબર." -> speaker + text. The last name wins.
        inline = _SPEAKER_INLINE.match(line)
        if inline:
            flush()
            while inline:
                speaker, line = inline.group(1).strip(), inline.group(2)
                inline = _SPEAKER_INLINE.match(line)
        if not line.strip():
            flush()
        else:
            buf.append(line.rstrip())
    flush()
    return rows


def _en_tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", (text or "").lower().replace("’", "'"))


def _clock(sec):
    if sec is None:
        return ""
    sec = int(round(sec))
    h, m, s = sec // 3600, (sec % 3600) // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _parse_json_reply(raw):
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        return json.loads(raw)
    except ValueError:
        m = re.search(r"\{.*\}", raw, re.S)
        return json.loads(m.group(0)) if m else {}


def align_rows_to_english(rows, words, client, model, log=print):
    """For each row: (english, first_word, last_word) taken from the transcript
    itself, so the English column is always the real transcript text. Gemini
    only says where each paragraph's English ends; code maps that onto the
    transcript words, and gaps between rows go to the row before them."""
    import difflib
    W = [w for w in words if w.get("type", "word") == "word" and str(w.get("text", "")).strip()]
    wtok = [_en_tokens(w["text"]) for w in W]
    out = [("", None, None)] * len(rows)
    if not W or not rows:
        return out
    gu_total = sum(len(t) for _, t in rows) or 1
    pos = 0
    for c in range(0, len(rows), ALIGN_CHUNK):
        chunk = rows[c:c + ALIGN_CHUNK]
        last_chunk = c + ALIGN_CHUNK >= len(rows)
        left = len(W) - pos
        if left <= 0:
            break
        share = sum(len(t) for _, t in chunk) / gu_total
        n = left if last_chunk else min(left, int(len(W) * share * 1.6) + 150)
        window = list(range(pos, pos + n))
        gu = "\n\n".join(f"[{i + 1}] {t}" for i, (_, t) in enumerate(chunk))
        en = " ".join(W[i]["text"].strip() for i in window)
        try:
            reply = client.models.generate_content(
                model=model, contents=ALIGN_PROMPT.format(n=len(chunk), gu=gu, en=en)).text
            pieces = list(_parse_json_reply(reply).get("english") or [])
        except Exception as e:
            log(f"  ⚠ proofreading doc: English for rows {c + 1}-{c + len(chunk)} could not be matched ({e}).")
            pieces = []
        pieces = (pieces + [""] * len(chunk))[:len(chunk)]
        # piece tokens (with their row) vs window tokens (with their word)
        a, a_row = [], []
        for r, p in enumerate(pieces):
            for t in _en_tokens(str(p)):
                a.append(t)
                a_row.append(r)
        b, b_word = [], []
        for i in window:
            for t in wtok[i]:
                b.append(t)
                b_word.append(i)
        firsts, lasts = [None] * len(chunk), [None] * len(chunk)
        matched = 0
        for blk in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
            for k in range(blk.size):
                r, wi = a_row[blk.a + k], b_word[blk.b + k]
                firsts[r] = wi if firsts[r] is None else min(firsts[r], wi)
                lasts[r] = wi if lasts[r] is None else max(lasts[r], wi)
                matched += 1
        if a and matched / len(a) < 0.8:
            log(f"  ⚠ proofreading doc: rows {c + 1}-{c + len(chunk)}: English matched only "
                f"{100 * matched // len(a)}% — check those rows' English by ear.")
        # contiguous spans: each row runs up to the word before the next row's start
        starts = [(r, f) for r, f in enumerate(firsts) if f is not None]
        for k, (r, f) in enumerate(starts):
            end = starts[k + 1][1] - 1 if k + 1 < len(starts) else lasts[r]
            if k + 1 == len(starts) and last_chunk:
                end = len(W) - 1                      # nothing of the talk is left out
            end = max(end, f)
            out[c + r] = (" ".join(W[i]["text"].strip() for i in range(f, end + 1)), f, end)
        if starts:
            r_last = starts[-1][0]
            pos = max(pos, out[c + r_last][2] + 1)
        else:
            pos += int(len(W) * share)
    return [(e, W[f]["start"] if f is not None else None, W[l]["end"] if l is not None else None)
            for e, f, l in out]


def write_proof_doc(path, rows, aligned, items, title=""):
    """The proofreading document (.docx → Google Docs). One table row per
    Gujarati paragraph: time + speaker | English | Gujarati. The proofreader
    corrects the Gujarati column in Suggesting mode; dubbing reads it. Other
    wordings the proofing step considered are attached as comments."""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, Cm, RGBColor

    GU_FONT = "Noto Sans Gujarati"       # Google Docs has it; Word falls back to Nirmala UI
    INK, GREY, ACCENT_C = RGBColor(0x1E, 0x1B, 0x4B), RGBColor(0x64, 0x74, 0x8B), RGBColor(0x31, 0x2E, 0x81)

    def shade(cell, hex_fill):
        tcPr = cell._tc.get_or_add_tcPr()
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_fill)
        tcPr.append(sh)

    def font(run, name, size, color=None, bold=False):
        run.font.name = name
        run.font.size = Pt(size)
        run.font.bold = bold
        if color is not None:
            run.font.color.rgb = color
        rpr = run._element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.append(rf)
        for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(k), name)

    def spacing(par, before=0, after=0, line=None):
        pf = par.paragraph_format
        pf.space_before, pf.space_after = Pt(before), Pt(after)
        if line:
            pf.line_spacing = line

    alts = {}
    for it in items or []:
        sug = [s for s in (it.get("suggestions") or []) if s]
        if it.get("span") and len(sug) > 1:
            alts[sug[0].strip()] = sug[1:]

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(1.6))
    sec.top_margin = sec.bottom_margin = Cm(1.4)

    h = doc.add_paragraph()
    font(h.add_run("ગુજરાતી પ્રૂફરીડિંગ  ·  Gujarati proofreading"), GU_FONT, 18, ACCENT_C, True)
    spacing(h, 0, 2)
    if title:
        p = doc.add_paragraph()
        font(p.add_run(title), "Arial", 10, GREY)
        spacing(p, 0, 8)

    box = doc.add_table(rows=1, cols=1)
    box.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = box.cell(0, 0)
    shade(c, "EEF2FF")
    tips = [
        ("Before you start: ", "turn on Suggesting mode (the pencil at the top right in Google Docs → Suggesting). Every change then shows in colour with your name."),
        ("Correct only the Gujarati column. ", "The English is a machine transcript of the talk; it can mishear a word."),
        ("Keep the pause marks where they are:  ...  ;  -  , ", "— they tell the dubbing artist where Sadhguru pauses."),
        ("Keep the meaning and the spoken style; ", "keep the repetitions and hesitations he made."),
        ("Check who speaks: ", "only rows under સદ્‍ગુરુ go to the ElevenLabs dubbing. If Sadhguru's words sit in an audience (સહભાગીઓ) row, move them into the nearest સદ્‍ગુરુ row, or change that row's speaker name in the first column to સદ્‍ગુરુ."),
        ("Doubts? ", "Select the words and add a comment (Ctrl+Alt+M). Grey comments already there are other wordings the AI considered — use one if it reads better."),
    ]
    first = True
    for b, rest in tips:
        p = c.paragraphs[0] if first else c.add_paragraph()
        first = False
        font(p.add_run("•  " + b), "Arial", 10, INK, True)
        font(p.add_run(rest), "Arial", 10, INK)
        spacing(p, 1, 1)
    doc.add_paragraph()

    t = doc.add_table(rows=1, cols=3)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths = (Cm(2.6), Cm(9.2), Cm(14.6))
    hdr = t.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    rh = OxmlElement("w:tblHeader"); rh.set(qn("w:val"), "true"); trPr.append(rh)   # repeat on every page
    for cell, text, w in zip(hdr.cells, ("Time", "English", "ગુજરાતી  —  correct here"), widths):
        cell.width = w
        shade(cell, "312E81")
        p = cell.paragraphs[0]
        font(p.add_run(text), GU_FONT if "ગુ" in text else "Arial", 10, RGBColor(0xFF, 0xFF, 0xFF), True)
        spacing(p, 2, 2)

    main_speaker = None
    for speaker, _ in rows:
        if speaker:
            main_speaker = speaker
            break
    prev = None
    for i, ((speaker, gu), (en, t0, t1)) in enumerate(zip(rows, aligned), 1):
        r = t.add_row()
        a, b, g = r.cells
        for cell, w in zip(r.cells, widths):
            cell.width = w
        if speaker and speaker != main_speaker:
            for cell in r.cells:
                shade(cell, "F1F5F9")
        p = a.paragraphs[0]
        font(p.add_run(f"{i}"), "Arial", 8, GREY)
        if t0 is not None:
            p2 = a.add_paragraph()
            font(p2.add_run(_clock(t0)), "Arial", 10, INK, True)
        if speaker and speaker != prev:
            p3 = a.add_paragraph()
            font(p3.add_run(speaker), GU_FONT, 9, ACCENT_C, True)
        prev = speaker or prev
        p = b.paragraphs[0]
        font(p.add_run(en or ""), "Arial", 10, GREY)
        spacing(p, 2, 2, 1.15)
        lines = gu.split("\n")
        runs = []
        for k, line in enumerate(lines):
            p = g.paragraphs[0] if k == 0 else g.add_paragraph()
            run = p.add_run(line)
            font(run, GU_FONT, 14, INK)
            spacing(p, 3, 3, 1.4)
            runs.append(run)
        other = [s for v1, rest in alts.items() if v1 and v1 in gu for s in rest]
        if other and runs:
            try:
                doc.add_comment(runs, text="\n".join(f"Option {k}: {s}" for k, s in enumerate(other, 2)),
                                author="AI proofing", initials="AI")
            except Exception:
                pass
    doc.core_properties.title = f"Gujarati proofreading — {title}" if title else "Gujarati proofreading"
    doc.save(path)
    return path


def make_proof_doc(base, script, words, items, client, model, log=print, title=""):
    """Writes <base>_Proofreading.docx. Returns its path."""
    rows = script_rows(script)
    if not rows:
        raise ValueError("The script has no paragraphs to put in the document.")
    log(f"Proofreading doc: matching {len(rows)} Gujarati paragraph(s) to the English…")
    aligned = align_rows_to_english(rows, words or [], client, model, log)
    path = base + DOC_SUFFIX
    write_proof_doc(path, rows, aligned, items, title)
    log(f"Proofreading doc → {path}  (upload to Google Drive → opens as a Google Doc)")
    return path


DUB_SUFFIX = "_ForDubbing.txt"


def _para_text(p_el):
    """A paragraph's text as it reads with every suggestion accepted: inserted
    text counts (w:ins), deleted text does not (it is w:delText, not w:t)."""
    from docx.oxml.ns import qn
    out = []
    for el in p_el.iter():
        if el.tag == qn("w:t"):
            out.append(el.text or "")
        elif el.tag == qn("w:tab"):
            out.append("\t")
        elif el.tag in (qn("w:br"), qn("w:cr")):
            out.append("\n")
    return "".join(out)


_SADHGURU = re.compile(r"સદ્?ગુરુ|sadhguru", re.I)


def _is_sadhguru(name):
    return bool(_SADHGURU.search(re.sub(r"[‌‍]", "", name or "")))


def gujarati_from_proof_doc(docx_path, sadhguru_only=True):
    """(text, skipped): the Gujarati column of a (proofread) proofreading
    document, in order, one paragraph per row with a blank line between rows.
    With sadhguru_only, rows spoken by anyone else (સહભાગીઓ…) are left out;
    the speaker comes from the first column, which names it when it changes."""
    from docx import Document
    from docx.oxml.ns import qn
    doc = Document(docx_path)
    table = None
    for t in doc.tables:
        if len(t.columns) >= 3 and "ગુજરાતી" in "".join(_para_text(p) for p in t.rows[0]._tr.iter(qn("w:p"))):
            table = t
            break
    if table is None:
        raise ValueError("This is not a proofreading document (no table with a ગુજરાતી column).")
    head = [" ".join(_para_text(p) for p in c._tc.iter(qn("w:p"))) for c in table.rows[0].cells]
    col = next(i for i, h in enumerate(head) if "ગુજરાતી" in h)
    blocks, skipped = [], 0
    speaker, any_speaker = "", False
    for row in table.rows[1:]:
        tcs = row._tr.findall(qn("w:tc"))
        if col >= len(tcs):
            continue
        if col > 0:
            for p in tcs[0].iter(qn("w:p")):
                s = _para_text(p).strip()
                if s and not re.fullmatch(r"[\d:\s–\-]+", s) and not s.startswith("⏱"):   # not the number / time / a note
                    speaker, any_speaker = s, True
        lines = [_para_text(p).strip() for p in tcs[col].iter(qn("w:p"))]
        text = "\n".join(l for l in lines if l)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        if not text:
            continue
        if sadhguru_only == "others":                 # the other speakers' lines, with who says them
            if any_speaker and not _is_sadhguru(speaker):
                blocks.append((speaker, text))
            continue
        if sadhguru_only and any_speaker and not _is_sadhguru(speaker):
            skipped += 1
            continue
        blocks.append(text)
    if sadhguru_only == "others":
        return blocks, 0
    if not blocks:
        raise ValueError("No Sadhguru lines found in the ગુજરાતી column." if sadhguru_only
                         else "The ગુજરાતી column is empty.")
    return "\n\n".join(blocks), skipped


def other_speaker_files(docx_path, stem):
    """One <stem>_<speaker>.txt per other speaker (questioner, participants…),
    their Gujarati lines only, in order: to paste with that speaker's voice.
    Returns [(path, speaker, number of lines)]."""
    try:
        lines, _ = gujarati_from_proof_doc(docx_path, "others")
    except ValueError:
        return []
    by = {}
    for sp, t in lines:
        by.setdefault(sp, []).append(t)
    out = []
    for sp, ts in by.items():
        safe = re.sub(r'[\\/:*?"<>|\s]+', "_", sp).strip("_") or "Other"
        path = f"{stem}_{safe}.txt"
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(ts) + "\n")
        out.append((path, sp, len(ts)))
    return out


def dubbing_text_from_doc(docx_path, out_path=None, sadhguru_only=True):
    """Writes <name>_ForDubbing.txt (Gujarati only, Sadhguru's lines by
    default) next to the document. Returns (path, text, skipped_rows)."""
    text, skipped = gujarati_from_proof_doc(docx_path, sadhguru_only)
    if not out_path:
        stem = os.path.splitext(docx_path)[0]
        for tail in ("_Proofreading", " - Proofreading"):
            if stem.endswith(tail):
                stem = stem[: -len(tail)]
        out_path = stem + DUB_SUFFIX
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    others = other_speaker_files(docx_path, os.path.splitext(out_path)[0]) if sadhguru_only and skipped else []
    return out_path, text, skipped, others


def read_proofed_file(path):
    """(english, script) from a <name>_Proofed.txt (or _ReviewedScript.txt)."""
    text = open(path, encoding="utf-8").read()
    en = re.search(r"=== ENGLISH TRANSCRIPTION ===\s*\n(.*?)\n\s*===", text, re.S)
    gu = re.search(r"=== (?:PROOFED )?[A-Z]+ TRANSLATION ===\s*\n(.*?)(?:\n\s*=== SUGGESTIONS ===|\Z)", text, re.S)
    if not gu:
        raise ValueError(f"No Gujarati script found in {os.path.basename(path)}.")
    return (en.group(1).strip() if en else ""), gu.group(1).strip()


def doc_for_earlier_run(proofed_path, mode, model=None, log=print, gateway=None):
    """Proofreading document for a script made earlier, using its saved transcript
    (<name>_transcript.json next to it) for the English and the times."""
    global GATEWAY_CHOICE
    if gateway in GATEWAYS:
        GATEWAY_CHOICE = gateway
    for suf in (PROOFED_SUFFIX, REVIEWED_SUFFIX):
        if proofed_path.endswith(suf):
            base = proofed_path[: -len(suf)]
            break
    else:
        base = os.path.splitext(proofed_path)[0]
    _en, script = read_proofed_file(proofed_path)
    tpath = base + TRANSCRIPT_SUFFIX
    for ps in PROMPT_SETS.values():          # <name>_V2_Proofed.txt -> <name>_transcript.json
        if ps["tag"] and not os.path.exists(tpath) and base.endswith(ps["tag"]):
            tpath = base[: -len(ps["tag"])] + TRANSCRIPT_SUFFIX
    if not os.path.exists(tpath):
        raise FileNotFoundError(f"{os.path.basename(tpath)} was not found next to the script — "
                                f"the English column and times need it.")
    with open(tpath, encoding="utf-8") as f:
        data = json.load(f)
    words = (data.get("result") or data).get("words") or []
    items = []
    text = open(proofed_path, encoding="utf-8").read()
    for blk in re.split(r"\n--- \[\d+\]", text)[1:]:
        if "NOT LOCATED" in blk.splitlines()[0]:
            continue
        vs = [re.search(rf"{k}\. Version {k - 3}\s*: ?(.*)", blk) for k in (4, 5, 6)]
        sug = [v.group(1).strip() for v in vs if v and v.group(1).strip()]
        if sug:
            items.append({"span": True, "suggestions": sug})
    client, model_id = make_gemini_client(mode, model)
    return make_proof_doc(base, script, words, items, client, model_id, log,
                            title=os.path.basename(base))


# ═════════════════════════════════════════════════════════════════════════════
#  Dub Fit: fit a finished Gujarati script to Sadhguru's English timing
#  Input : a folder with <name>_transcript.json (English words + times) and the
#          Gujarati proofreading document (<name>…Proofreading.docx).
#  Prompt: Gujarati_Dub_Fit_Prompt.txt (the model aligns and tightens).
#  Code  : counts Gujarati syllables, works out every block's fit, checks the
#          model's answer and writes <name>_DubFit.docx + <name>_DubFit_Script.txt.
# ═════════════════════════════════════════════════════════════════════════════
DUBFIT_PROMPT = "Gujarati_Dub_Fit_Prompt"
# v1 = the original prompt; v2 = for long scripts (shortening first, code-given budgets,
# Rel SPS kept in 0.8–1.25, at most 1.5 s taken from a pause over 2 s, JSON answer).
DUBFIT_PROMPTS = {"v2": ("Gujarati_Dub_Fit_Prompt_v2", "v2 · long scripts"),
                  "v1": ("Gujarati_Dub_Fit_Prompt", "v1 · original")}
DUBFIT_DOC_SUFFIX = "_DubFit.docx"
DUBFIT_TXT_SUFFIX = "_DubFit_Script.txt"
SEGMENTS_SUFFIX = "_segments.json"        # the exact English segments a run used
DUBFIT_MIN_PAUSE = 0.25                   # seconds of silence always left before the next segment
DUBFIT_MAX_STRETCH = 0.08                 # most the audio may be sped up afterwards
DUBFIT_CHUNK_SEC = 8 * 60.0               # long talks are fitted in pieces of about this length
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".wma"}
ELEVEN_API = "https://api.elevenlabs.io"
TTS_MODELS = ["eleven_v4", "eleven_v4_turbo", "eleven_v3"]   # the ones that speak Gujarati
# Spoken by the chosen voice to measure its speed (syllables per second).
CALIBRATION_LINES = [
    "જીવનમાં આપણે જે કંઈ પણ કરીએ છીએ, તે આપણી અંદરની સ્થિતિ પર આધાર રાખે છે.",
    "જો તમે પોતાને યોગ્ય રીતે સંભાળો, તો બહારની પરિસ્થિતિઓ તમને હલાવી શકતી નથી.",
    "ધ્યાન એટલે કંઈક કરવું નહીં, પણ એક ખાસ ગુણવત્તામાં હોવું.",
    "તમારું શરીર, તમારું મન અને તમારી ઊર્જા, આ ત્રણેય તમારા હાથમાં છે.",
]

# ── Gujarati syllables, counted the way they are spoken ──────────────────────
_GU_CONS = set(range(0x0A95, 0x0ABA)) | {0x0AF9}
_GU_VOWEL = set(range(0x0A85, 0x0A95)) | {0x0AE0, 0x0AE1}
_GU_MATRA = set(range(0x0ABE, 0x0ACD)) | {0x0AE2, 0x0AE3}
_GU_VIRAMA, _GU_NUKTA = 0x0ACD, 0x0ABC
_DELIVERY_TAG = re.compile(r"\[[^\]]{1,30}\]")


def gu_syllables(text):
    """Spoken syllables in Gujarati text: one per vowel sound; a conjunct with
    its vowel is one; the word-final and the medial (VC_CV) inherent 'a' is
    dropped as in speech (કરવું = 2, સમજણ = 2, મનમાં = 2); anusvara,
    chandrabindu and a final halant add nothing. Tags like [slowly] are skipped."""
    text = _DELIVERY_TAG.sub(" ", text or "")
    total = 0
    for word in re.findall(r"[઀-૿‌‍]+", text):
        cs = [ord(c) for c in word if c not in "‌‍"]
        units, i, n = [], 0, len(cs)
        while i < n:
            c = cs[i]
            if c in _GU_VOWEL:
                units.append("x")
                i += 1
            elif c in _GU_CONS:
                i += 1
                joined = False
                while i < n:                       # nukta, and virama + consonant (conjunct)
                    if cs[i] == _GU_NUKTA:
                        i += 1
                    elif cs[i] == _GU_VIRAMA and i + 1 < n and cs[i + 1] in _GU_CONS:
                        i += 2
                        joined = True
                    else:
                        break
                if i < n and cs[i] in _GU_MATRA and cs[i] != _GU_VIRAMA:
                    units.append("x")
                    i += 1
                elif i < n and cs[i] == _GU_VIRAMA:
                    units.append("")
                    i += 1
                else:
                    units.append("A" if joined else "a")   # 'a' after a conjunct is kept (ભાગ્ય = 2)
            else:
                i += 1                             # anusvara, visarga, digits…
        if len(units) > 1 and units[-1] == "a":
            units[-1] = ""
        for k in range(len(units) - 2, 0, -1):
            if units[k] == "a" and units[k - 1] and units[k + 1]:
                units[k] = ""
        total += sum(1 for u in units if u)
    return total


def _en_syllables(text):
    if PYPHEN_AVAILABLE:
        dic = _pyphen_module.Pyphen(lang="en")
        return sum(len(dic.inserted(w).split("-")) for w in re.findall(r"\b[a-zA-Z]+\b", text))
    return max(1, len(re.findall(r"[aeiouAEIOU]+", text)))


# ── ElevenLabs voices and their speed ────────────────────────────────────────
def _eleven(path, body=None, timeout=120, raw=False):
    req = urllib.request.Request(
        ELEVEN_API + path, data=json.dumps(body).encode() if body is not None else None,
        headers={"xi-api-key": _read_key_file("api.txt"), "Content-Type": "application/json"},
        method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_SSL_CTX) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"ElevenLabs HTTP {e.code}: {msg}") from None
    return data if raw else json.loads(data)


def list_voices():
    """[(name, voice_id, language)] of the ElevenLabs account, Gujarati first."""
    out, token = [], None
    for _ in range(100):                     # the account has thousands of voices: load them all
        q = "/v2/voices?page_size=100" + (f"&next_page_token={urllib.parse.quote(token)}" if token else "")
        d = _eleven(q, timeout=60)
        for v in d.get("voices", []):
            lang = (v.get("labels") or {}).get("language") or ""
            out.append((v.get("name", "").strip(), v["voice_id"], lang))
        token = d.get("next_page_token")
        if not d.get("has_more") or not token:
            break

    def gujarati(v):
        return v[2] == "gu" or "guj" in v[0].lower()
    return sorted(out, key=lambda v: (not gujarati(v), v[0].lower()))


def search_voices(query):
    """[(name, voice_id, language)] of the account whose name matches the query.
    Asks ElevenLabs (all voices, not only the loaded ones); with several words,
    a voice matching more of them comes first; a misspelt word also tries its close matches."""
    words = [w for w in re.split(r"\s+", (query or "").strip().lower()) if len(w) >= 2]
    found = {}
    for q in [" ".join(words)] + (words if len(words) > 1 else []):
        try:
            d = _eleven("/v2/voices?page_size=100&search=" + urllib.parse.quote(q), timeout=30)
        except Exception:
            continue
        for v in d.get("voices", []):
            found[v["voice_id"]] = (v.get("name", "").strip(), v["voice_id"],
                                    (v.get("labels") or {}).get("language") or "")
    return sorted(found.values(), key=lambda v: (-sum(w in v[0].lower() for w in words), v[0].lower()))


def voice_label(name, voice_id, lang=""):
    return f"{name}{'  [' + lang + ']' if lang else ''}  ·  {voice_id}"


def voice_id_from_label(label):
    return (label or "").rsplit("·", 1)[-1].strip()


def _speech_seconds(pcm, sr=24000):
    """Length of the speech in 16-bit PCM, without the silence at both ends."""
    y = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    if not len(y):
        return 0.0
    hop = sr // 100
    frames = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2)) for i in range(0, len(y) - hop + 1, hop)])
    if not len(frames) or frames.max() <= 0:
        return 0.0
    on = np.where(frames > frames.max() * 0.05)[0]
    return (on[-1] - on[0] + 1) * hop / sr if len(on) else 0.0


def measure_voice_speed(voice_id, tts_model="eleven_v4", log=print):
    """The voice speaks CALIBRATION_LINES; returns its Gujarati syllables per
    second at normal pace (about 300 characters of ElevenLabs credit)."""
    syl = secs = 0.0
    for i, line in enumerate(CALIBRATION_LINES, 1):
        body = {"text": line, "model_id": tts_model, "language_code": "gu"}
        path = f"/v1/text-to-speech/{voice_id}?output_format=pcm_24000"
        try:
            pcm = _eleven(path, body, raw=True)
        except RuntimeError as e:
            if "language_code" not in str(e) and "HTTP 400" not in str(e):
                raise
            body.pop("language_code")
            pcm = _eleven(path, body, raw=True)
        s = _speech_seconds(pcm)
        n = gu_syllables(line)
        log(f"  line {i}: {n} syllables in {s:.2f} s")
        syl, secs = syl + n, secs + s
    if secs <= 0:
        raise RuntimeError("ElevenLabs returned no audio.")
    return syl / secs


def voice_speed_key(voice_id, tts_model):
    return f"{voice_id}|{tts_model}"


# ── Inputs: English segments + the Gujarati document ─────────────────────────
def proof_doc_rows(docx_path):
    """[{start, speaker, english, gujarati}] from a (proofread) proofreading
    document, suggestions accepted. Speaker and time come from the first column."""
    from docx import Document
    from docx.oxml.ns import qn
    doc = Document(docx_path)
    table = None
    for t in doc.tables:
        if len(t.columns) >= 3 and "ગુજરાતી" in "".join(_para_text(p) for p in t.rows[0]._tr.iter(qn("w:p"))):
            table = t
            break
    if table is None:
        raise ValueError(f"{os.path.basename(docx_path)} is not a proofreading document "
                         f"(no table with a ગુજરાતી column).")
    head = [" ".join(_para_text(p) for p in c._tc.iter(qn("w:p"))) for c in table.rows[0].cells]
    gcol = next(i for i, h in enumerate(head) if "ગુજરાતી" in h)
    ecol = next((i for i, h in enumerate(head) if "english" in h.lower()), 1)
    rows, speaker = [], ""
    for ti, row in enumerate(table.rows[1:], 1):
        tcs = row._tr.findall(qn("w:tc"))
        if gcol >= len(tcs):
            continue
        start = None
        for p in tcs[0].iter(qn("w:p")):
            s = _para_text(p).strip()
            if re.fullmatch(r"(?:\d+:)?\d{1,2}:\d{2}", s):
                nums = [int(x) for x in s.split(":")]
                start = sum(v * 60 ** k for k, v in enumerate(reversed(nums)))
            elif s and not re.fullmatch(r"[\d\s.–\-]+", s):
                speaker = s
        gu = "\n".join(l for l in (_para_text(p).strip() for p in tcs[gcol].iter(qn("w:p"))) if l)
        en = " ".join(l for l in (_para_text(p).strip() for p in tcs[ecol].iter(qn("w:p"))) if l)
        gu = re.sub(r"[ \t]{2,}", " ", gu).strip()
        if gu or en:
            rows.append({"start": start, "speaker": speaker or "સદ્‍ગુરુ", "english": en, "gujarati": gu, "_ti": ti})
    if not rows:
        raise ValueError("The document's table is empty.")
    return rows


def _media_for(folder, name):
    for f in os.listdir(folder):
        stem, ext = os.path.splitext(f)
        if stem == name and ext.lower() in VIDEO_EXTS | AUDIO_EXTS:
            return os.path.join(folder, f)
    return None


def english_segments(folder, name, words, log=print):
    """[(start, end, text)]: the segments the pipeline run used (<name>_segments.json),
    else regions found again in the talk's audio (default settings), else pauses
    of half a second or more between the transcript's words."""
    p = os.path.join(folder, name + SEGMENTS_SUFFIX)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            segs = [tuple(s) for s in json.load(f)]
        log(f"  English segments: {len(segs)} (saved by the pipeline run)")
        return segs
    media = _media_for(folder, name)
    if media and librosa is not None:
        audio, temp = prepare_audio(media)
        try:
            y, sr = librosa.load(audio, sr=None, mono=True)
        finally:
            if temp:
                try:
                    os.remove(audio)
                except OSError:
                    pass
        segs = subtitles_from_regions(detect_regions(y, sr), words)
        if len(segs) >= max(3, len(words) // 60):
            log(f"  English segments: {len(segs)} (regions found again in {os.path.basename(media)}, "
                f"default settings: {TR_THR_DB:g} dB / {TR_HYS_DB:g} dB / {TR_MIN_MS} ms)")
            return segs
        log(f"  ({os.path.basename(media)} gave too few speech regions; using the word pauses instead)")
    W = [w for w in words if w.get("type", "word") == "word" and str(w.get("text", "")).strip()]
    segs, cur = [], []
    for w in W:
        if cur and w["start"] - cur[-1]["end"] >= TR_MIN_MS / 1000:
            segs.append((cur[0]["start"], cur[-1]["end"], " ".join(x["text"].strip() for x in cur)))
            cur = []
        cur.append(w)
    if cur:
        segs.append((cur[0]["start"], cur[-1]["end"], " ".join(x["text"].strip() for x in cur)))
    log(f"  English segments: {len(segs)} (no audio in the folder: split at pauses of "
        f"{TR_MIN_MS} ms or more between words)")
    return segs


def segments_to_rows(segs, rows, words, starts):
    """(segments, row of each segment, how many were split). Each transcript word
    is matched to the document paragraph whose English column holds it (the
    English column is the transcript's own text), so every segment goes to the
    right paragraph and speaker. A segment holding words of two paragraphs (two
    speakers in one region) is split at the paragraph break. Falls back to the
    paragraphs' start times if the English column can't be matched."""
    import difflib
    W = [w for w in words if w.get("type", "word") == "word" and str(w.get("text", "")).strip()]
    wt, wi = [], []
    for i, w in enumerate(W):
        for t in _en_tokens(w["text"]):
            wt.append(t); wi.append(i)
    rt, rk = [], []
    for k, r in enumerate(rows):
        for t in _en_tokens(r["english"]):
            rt.append(t); rk.append(k)
    word_row = [None] * len(W)
    if wt and rt:
        sm = difflib.SequenceMatcher(None, wt, rt, autojunk=False)
        for a, b, n in sm.get_matching_blocks():
            for j in range(n):
                if word_row[wi[a + j]] is None:
                    word_row[wi[a + j]] = rk[b + j]
    matched = sum(r is not None for r in word_row)
    if not W or matched < 0.6 * len(W):          # English column unusable: use the times
        out_row = []
        for s0, _s1, _t in segs:
            out_row.append(max([j for j, st in enumerate(starts) if st <= s0 + 0.5] or [0]))
        return segs, out_row, 0
    last = 0
    for i in range(len(W)):                      # unmatched words follow the word before
        if word_row[i] is None:
            word_row[i] = last
        last = word_row[i]
    # the words of each segment: those that start in it (as subtitles_from_regions does)
    seg_words = [[] for _ in segs]
    si = 0
    for i, w in enumerate(W):
        while si + 1 < len(segs) and w["start"] >= segs[si + 1][0] - 0.05:
            si += 1
        seg_words[si].append(i)
    out, out_row, split = [], [], 0
    for (s0, s1, t), idx in zip(segs, seg_words):
        if not idx:
            out.append((s0, s1, t)); out_row.append(out_row[-1] if out_row else 0)
            continue
        runs = [[idx[0]]]
        for i in idx[1:]:
            if word_row[i] == word_row[runs[-1][-1]]:
                runs[-1].append(i)
            else:
                runs.append([i])
        if len(runs) > 1:
            split += 1
        for n, run in enumerate(runs):
            # the words' own times where they reach outside the region
            a = min(s0, W[run[0]]["start"]) if n == 0 else W[run[0]]["start"]
            b = max(s1, W[run[-1]]["end"]) if n == len(runs) - 1 else W[run[-1]]["end"]
            out.append((a, max(b, a + 0.05), " ".join(W[i]["text"].strip() for i in run)))
            out_row.append(word_row[run[0]])
    return out, out_row, split


def dubfit_pairs(folder):
    """[(docx_path, transcript_path)] in a folder: every proofreading .docx that
    has its <name>_transcript.json, newest document first."""
    files = os.listdir(folder)
    names = [f[: -len(TRANSCRIPT_SUFFIX)] for f in files if f.endswith(TRANSCRIPT_SUFFIX)]
    out = []
    for f in files:
        if not f.lower().endswith(".docx") or f.startswith("~$") or DUBFIT_DOC_SUFFIX in f:
            continue
        stem = os.path.splitext(f)[0]
        match = max((n for n in names if stem.startswith(n)), key=len, default=None)
        if match:
            out.append((os.path.join(folder, f), os.path.join(folder, match + TRANSCRIPT_SUFFIX)))
    return sorted(out, key=lambda p: -os.path.getmtime(p[0]))


# ── The model call ───────────────────────────────────────────────────────────
DUBFIT_OUTPUT_CONTRACT = """
---

## HOW TO ANSWER (this replaces the OUTPUT FORMAT above: the pipeline builds Parts A–D itself)
- The segments are already numbered (S12, S13…). Use these numbers.
- The pipeline has already worked out each segment's Usable time and Syllable budget at this
  voice's speed (PRECOMPUTED, below). Use them in Step 2; for a group, add the segments' budgets.
- Return ONLY one JSON object, no other text:
{"blocks": [
  {"segments": "S4-S6", "speaker": "Sadhguru",
   "team_gujarati": "the team's Gujarati for this block, copied exactly",
   "final_gujarati": "the Gujarati to speak (with a delivery tag at the start if one was added)",
   "fix": "fits | stretch | merged | tightened | tag | needs_translator | mismatch",
   "speed_up_pct": 0,
   "what_changed": "one short line in English naming the rule(s), or empty",
   "meaning": "same, or the exact concern",
   "review_reason": "for needs_translator / mismatch: why a human must look; else empty",
   "options": ["up to 2 suggested options, only for needs_translator"]}
]}
- Cover EVERY segment exactly once, in order. Every word of the team's Gujarati must be in
  exactly one block's team_gujarati, in order: nothing dropped, nothing added.
- A block that already fits: final_gujarati = team_gujarati, fix = "fits".
- A merged block gives its whole range ("S7-S8"). An English segment with no Gujarati:
  team_gujarati = "", fix = "mismatch".
"""


def _squash(s):
    return re.sub(r"[\s\W_]+", "", _DELIVERY_TAG.sub("", s or ""))


def _strip_paste_sections(prompt):
    i = prompt.rfind("## INPUT 1: ENGLISH SEGMENTS")
    return prompt[:i].rstrip() if i > 0 else prompt.rstrip()


def _seg_range(text, lo, hi):
    """'S4-S6' -> (4, 6), checked against the chunk's numbers."""
    m = re.search(r"S?\s*(\d+)\s*(?:[-–—]|to)\s*S?\s*(\d+)", text or "") or re.search(r"S?\s*(\d+)", text or "")
    if not m:
        return None
    a = int(m.group(1))
    b = int(m.group(2)) if m.lastindex and m.lastindex >= 2 else a
    a, b = min(a, b), max(a, b)
    return (a, b) if lo <= a and b <= hi else None


def _usable_and_rel(xs, avg, v2):
    """Usable seconds and Rel SPS of a group of segments (the prompt's Step 2 rules)."""
    last = xs[-1]
    spare = max(0.0, last["gap"] - DUBFIT_MIN_PAUSE)
    if v2 and last["gap"] > 2.0:
        spare = min(spare, 1.5)
    usable = (last["end"] - xs[0]["start"]) + spare
    dur = sum(x["dur"] for x in xs)
    rel = (sum(x["syl"] for x in xs) / dur) / (avg[xs[0]["en_speaker"]] or 1.0) if dur else 1.0
    if v2:
        rel = min(1.4, max(0.8, rel))
    return usable, rel


DUBFIT_PAUSE_SEC = 0.4      # a "..." in the middle of a line costs about this much speaking time
DUBFIT_FAST_MAX = 1.25      # a line up to this fit can be saved with [fast]…[/fast] (prompt step 3d)
DUBFIT_V2_STRETCH = 0.08    # v2: a line up to 8% long still fits (small speed-up)
DUBFIT_FIX_BATCH = 20       # too-long lines per pass-2 call
_MID_PAUSE = re.compile(r"(?:\.\.\.|…)(?=\s*[^\s.…])")
_FAST_TAGS = re.compile(r"\[/?fast\]", re.I)


def gu_load(text, sps, free=0):
    """Speaking load of a Gujarati line in syllables: its spoken syllables plus
    the time of each '...' pause in the middle of the line that does not sit on
    one of the line's own real pauses (`free`: those are already in its time)."""
    extra = max(0, len(_MID_PAUSE.findall(text or "")) - free)
    return gu_syllables(text) + extra * DUBFIT_PAUSE_SEC * sps


def _free_pauses(xs):
    """Real pauses inside a group of segments (gaps of 0.3 s or more between them)."""
    return sum(1 for x in xs[:-1] if x["gap"] >= 0.3)


def _prompt_sections(text, *heads):
    """The parts of the prompt file under '## <head>…' headings, in file order."""
    parts = re.split(r"(?m)^(?=## )", text or "")
    return "\n".join(p.rstrip() for p in parts if any(p.startswith("## " + h) for h in heads))


def _ask_json(client, model_id, prompt, key, log, what):
    for attempt in (1, 2):
        if attempt == 2:
            log(f"  {what} — again (the answer was not valid JSON)…")
        raw = client.models.generate_content(model=model_id, contents=prompt).text
        try:
            got = _parse_json_reply(raw).get(key)
        except (ValueError, AttributeError):
            got = None
        if isinstance(got, list):
            return got
    raise RuntimeError(f"The model's answer for {what} could not be read.")


def _dubfit_two_pass(rows, info, seg_row, chunks, avg, spk_sps, client, model_id, prompt_text, log):
    """v2: pass 1 the model only splits each paragraph into sentence blocks and
    matches them to English segments; the code counts every block, shares time
    with a neighbour and allows up to 8% speed-up; pass 2 the model tightens only
    the lines still too long, with their exact numbers. Returns (blocks, notes)."""
    notes = []
    role = _prompt_sections(prompt_text, "ROLE")
    align_rules = _prompt_sections(prompt_text, "STEP 1")
    fix_rules = _prompt_sections(prompt_text, "STEP 3", "STEP 4", "STEP 6")
    if not align_rules or not fix_rules:
        notes.append("the prompt's '## STEP 1' / '## STEP 3, 4, 6' headings were not found; "
                     "both passes got the whole prompt")
        align_rules = fix_rules = prompt_text

    row_segs = {}
    for x in info:
        row_segs.setdefault(seg_row[x["n"] - 1], []).append(x)

    def fit_of(rng, text):
        xs = info[rng[0] - 1: rng[1]]
        usable, rel = _usable_and_rel(xs, avg, True)
        sps = spk_sps[xs[0]["en_speaker"]]
        budget = max(usable * sps * rel, 0.1)
        return gu_load(text, sps, _free_pauses(xs)) / budget, budget

    def en_line(x):
        return f"S{x['n']} [{x['dur']:.2f}s, pause after {x['gap']:.2f}s] {x['text']}"

    # ── Pass 1: align (sentence blocks per paragraph) ──────────────────────
    blocks, prev_end = [], 0
    for ci, ks in enumerate(chunks, 1):
        ask = []
        for k in ks:
            r, xs = rows[k], row_segs.get(k)
            if not r["gujarati"]:
                continue
            if not xs:                      # Gujarati with no English of its own
                at = max(prev_end, 1)
                blocks.append({"_range": (at, at), "_row": k, "_no_segment": True,
                               "team_gujarati": r["gujarati"], "final_gujarati": r["gujarati"],
                               "fix": "mismatch", "meaning": "same", "what_changed": ""})
                notes.append(f"paragraph at {_clock(r['start'])} has no English segment of its own; "
                             f"kept at S{at} and flagged")
                continue
            prev_end = xs[-1]["n"]
            sentences = [s for s in re.split(r"(?<=[.?!।])\s+", r["gujarati"]) if s.strip()]
            if len(xs) == 1 or len(sentences) == 1 or \
                    fit_of((xs[0]["n"], xs[-1]["n"]), r["gujarati"])[0] <= 1.0:   # fits: nothing to split
                blocks.append({"_range": (xs[0]["n"], xs[-1]["n"]), "_row": k, "team_gujarati": r["gujarati"],
                               "final_gujarati": r["gujarati"], "fix": "fits", "meaning": "same", "what_changed": ""})
            else:
                blocks.append({"_ask": k})
                ask.append(k)
        if not ask:
            continue
        paras = []
        for k in ask:
            xs = row_segs[k]
            paras.append(f"P{k + 1} ({xs[0]['en_speaker']}): segments S{xs[0]['n']}–S{xs[-1]['n']}\n" +
                         "\n".join(en_line(x) for x in xs) + f"\nGujarati: {rows[k]['gujarati']}")
        prompt = (role + "\n\n" + align_rules + """

---

## YOUR TASK NOW (pass 1 of 2: ALIGN ONLY)
Do only STEP 1. Do NOT change, shorten or fix any Gujarati: that is pass 2, done by the pipeline later.
For each paragraph below, split its Gujarati into blocks and give each block its English segments.
- A block is one or more COMPLETE Gujarati sentences (normally ONE sentence), copied EXACTLY.
- A paragraph's blocks, in order, are the whole paragraph text: nothing dropped, added or changed.
- Each block's segments are a range ("S4-S6", or "S7") inside that paragraph's segments, in order.
  Together they cover all of the paragraph's segments: no gaps, no overlaps.
Return ONLY JSON:
{"paragraphs": [{"p": 3, "blocks": [{"segments": "S4-S6", "gujarati": "…"}, {"segments": "S7", "gujarati": "…"}]}]}

## PARAGRAPHS
""" + "\n\n".join(paras))
        log(f"  Pass 1 (align) piece {ci}/{len(chunks)}: {len(ask)} paragraph(s)…")
        got = _ask_json(client, model_id, prompt, "paragraphs", log, f"pass 1 piece {ci}")
        by_p = {}
        for g in got:
            try:
                by_p[int(str(g.get("p")).lstrip("Pp")) - 1] = g.get("blocks") or []
            except (TypeError, ValueError):
                pass
        for i, b in enumerate(blocks):
            k = b.get("_ask")
            if k is None or k not in ask:
                continue
            xs = row_segs[k]
            lo, hi = xs[0]["n"], xs[-1]["n"]
            parts, ok, nxt = [], True, lo
            for pb in by_p.get(k, []):
                rng = _seg_range(str(pb.get("segments", "")), lo, hi)
                if not rng or rng[0] != nxt:
                    ok = False
                    break
                parts.append((rng, str(pb.get("gujarati") or "").strip()))
                nxt = rng[1] + 1
            if ok and (nxt != hi + 1 or _squash(" ".join(t for _, t in parts)) != _squash(rows[k]["gujarati"])):
                ok = False
            if ok and parts:
                blocks[i] = [{"_range": rng, "_row": k, "team_gujarati": t, "final_gujarati": t,
                              "fix": "fits", "meaning": "same", "what_changed": ""} for rng, t in parts]
            else:
                notes.append(f"pass 1: paragraph at {_clock(rows[k]['start'])} could not be split reliably "
                             f"(text or segments did not add up); kept as one block")
                blocks[i] = [{"_range": (lo, hi), "_row": k, "team_gujarati": rows[k]["gujarati"],
                              "final_gujarati": rows[k]["gujarati"], "fix": "fits", "meaning": "same",
                              "what_changed": ""}]
    flat = []
    for b in blocks:
        flat.extend(b if isinstance(b, list) else [b])
    blocks = flat

    # ── Code: count, share time with a neighbour (3a), speed-up (3b) ───────
    def too_long(b, limit=1 + DUBFIT_V2_STRETCH):
        return fit_of(b["_range"], b["final_gujarati"])[0] > limit

    i = 0
    while i < len(blocks):
        b = blocks[i]
        if not b.get("_no_segment") and too_long(b):
            for j in (i + 1, i - 1):
                if not (0 <= j < len(blocks)):
                    continue
                o = blocks[j]
                if o.get("_no_segment") or o["_row"] != b["_row"]:
                    continue
                first, second = (b, o) if j > i else (o, b)
                if info[first["_range"][1] - 1]["gap"] > 1.5:
                    continue                       # an intentional pause: don't borrow across it
                if fit_of(o["_range"], o["final_gujarati"])[0] >= 0.85:
                    continue
                rng = (first["_range"][0], second["_range"][1])
                text = first["final_gujarati"] + " " + second["final_gujarati"]
                merged = {"_range": rng, "_row": b["_row"], "team_gujarati": text, "final_gujarati": text,
                          "fix": "merged", "meaning": "same",
                          "what_changed": f"3a: shared time with the next/previous line"}
                lo_i = min(i, j)
                blocks[lo_i: lo_i + 2] = [merged]
                i = lo_i
                break
            else:
                i += 1
                continue
            continue
        i += 1

    # ── Pass 2: shorten the too-long lines (the prompt's STEP 3 rules) ──────
    sps = spk_sps["Sadhguru"]
    pause_syl = DUBFIT_PAUSE_SEC * sps

    def load_of(b):
        xs = info[b["_range"][0] - 1: b["_range"][1]]
        return gu_load(b["final_gujarati"], spk_sps[xs[0]["en_speaker"]], _free_pauses(xs))

    todo = [i for i, b in enumerate(blocks) if not b.get("_no_segment") and too_long(b)]
    for s0 in range(0, len(todo), DUBFIT_FIX_BATCH):
        batch = todo[s0: s0 + DUBFIT_FIX_BATCH]
        items = []
        for i in batch:
            b = blocks[i]
            f, budget = fit_of(b["_range"], b["final_gujarati"])
            xs = info[b["_range"][0] - 1: b["_range"][1]]
            a, z = b["_range"]
            items.append(f"#{i}  S{a}{'' if a == z else f'–S{z}'}  ({xs[0]['en_speaker']}) · "
                         f"about {(f - 1) * 100:.0f}% too long\n"
                         f"English: {' '.join(x['text'] for x in xs)}\n"
                         f"Gujarati: {b['final_gujarati']}")
        prompt = (role + "\n\n" + fix_rules + """

---

## YOUR TASK NOW
These lines are longer than their time. Shorten each one as much as you can WITHOUT changing the meaning,
using only the STEP 3 changes and keeping every STEP 4 rule. A little shorter is fine. If it cannot be
shortened safely, return it exactly as it is. Never add tags; never remove a "...".
Return ONLY JSON:
{"fixes": [{"id": 7, "final": "…", "what_changed": "Rule 1: dropped ખરેખર", "meaning": "same"}]}

## LINES
""" + "\n\n".join(items))
        log(f"  Shortening {len(batch)} too-long line(s)…")
        got = _ask_json(client, model_id, prompt, "fixes", log, "shortening")
        for g in got:
            try:
                i = int(str(g.get("id")).lstrip("#"))
            except (TypeError, ValueError):
                continue
            if i not in batch:
                continue
            b = blocks[i]
            old, new = b["final_gujarati"], str(g.get("final") or "").strip()
            if not new or re.sub(r"\s+", "", new) == re.sub(r"\s+", "", old):
                continue
            problem = None
            if str(g.get("meaning") or "same").strip().lower() not in ("same", "✅ same", "✅", ""):
                problem = "the model said the meaning changed"
            elif gu_load(new, sps) >= gu_load(old, sps):
                problem = "it was not shorter"
            else:
                problem = _cut_problem(old, new)
            if problem:
                notes.append(f"S{b['_range'][0]}: the shorter version was not used ({problem}); kept the original")
                continue
            b["final_gujarati"] = new
            b["fix"] = "shortened"
            b["what_changed"] = str(g.get("what_changed") or "")
    for b in blocks:
        a, z = b["_range"]
        b["segments"] = f"S{a}" if a == z else f"S{a}-S{z}"
    return blocks, notes


def _cut_problem(old, new):
    """A rule the shorter line breaks (checked by code), or None."""
    _F = re.compile(r"\[/?fast\]", re.I)
    if len(_F.findall(new)) < len(_F.findall(old)) or len(_F.findall(new)) > len(_F.findall(old)):
        return "a [fast] tag was added or removed"
    if len(re.findall(r"\.\.\.|…", new)) < len(re.findall(r"\.\.\.|…", old)):
        return "a '...' pause was removed"
    if old.count("કેવી રીતે") > new.count("કેવી રીતે"):
        return "કેવી રીતે (how) was shortened"
    for w1, w2 in (("જ્યારે", "ત્યારે"), ("એનો અર્થ", "એવો")):
        if old.count(w1) <= old.count(w2) and new.count(w1) > new.count(w2):
            return f"the pair {w1}…{w2} was broken"
        if old.count(w2) <= old.count(w1) and new.count(w2) > new.count(w1) and w1 == "જ્યારે":
            return f"the pair {w1}…{w2} was broken"
    for full, short in (("લાગે છે કે", "લાગે કે"), ("નથી હોતાં", "નથી."), ("ભૂલી ગયા", "ભૂલ્યા"),
                        ("ભૂલી ગઈ", "ભૂલી."), ("પૂછે છે", "પૂછે,")):
        if old.count(full) > new.count(full) and new.count(short) > old.count(short):
            return f"a clipped verb ({full} → {short})"
    return None


def run_dub_fit(docx_path, sps, *, sps_other=None, model=None, voice_desc="", log=print, out_dir=None, thinking=None,
                prompt_ver="v2"):
    """Dub Fit for one proofreading document. Returns (docx_out, txt_out)."""
    global THINKING_MODE
    if thinking in THINKING_CHOICES:
        THINKING_MODE = thinking
    if prompt_ver not in DUBFIT_PROMPTS:
        prompt_ver = "v2"
    v2 = prompt_ver == "v2"
    folder = os.path.dirname(os.path.abspath(docx_path))
    stem = os.path.splitext(os.path.basename(docx_path))[0]
    names = [f[: -len(TRANSCRIPT_SUFFIX)] for f in os.listdir(folder) if f.endswith(TRANSCRIPT_SUFFIX)]
    name = max((n for n in names if stem.startswith(n)), key=len, default=None)
    if not name:
        raise FileNotFoundError(f"No <name>{TRANSCRIPT_SUFFIX} for {os.path.basename(docx_path)} "
                                f"in its folder (the English and the times come from it).")
    if not sps or sps <= 0:
        raise ValueError("The voice speed (syllables per second) is missing: measure the voice or type it.")
    with open(os.path.join(folder, name + TRANSCRIPT_SUFFIX), encoding="utf-8") as f:
        data = json.load(f)
    words = (data.get("result") or data).get("words") or []
    rows = proof_doc_rows(docx_path)
    segs = english_segments(folder, name, words, log)
    if not segs:
        raise ValueError("No English segments could be built from the transcript.")
    spk_sps = {"Sadhguru": sps, "Questioner": sps_other or sps}     # each speaker's voice speed
    log(f"  Gujarati document: {len(rows)} paragraph(s)  ·  voice speed {sps:.2f} syllables/sec" +
        (f" (Sadhguru), {sps_other:.2f} (other speaker)" if sps_other else ""))

    starts = [r["start"] for r in rows]
    for k in range(len(starts)):
        if starts[k] is None:
            starts[k] = starts[k - 1] if k else 0.0
    segs, seg_row, split = segments_to_rows(segs, rows, words, starts)
    if split:
        log(f"  {split} English segment(s) held two paragraphs (e.g. two speakers): split at the paragraph break")

    # Per-segment numbers (the 8 fields of the prompt) and per-speaker average speed.
    info = []
    for i, (s0, s1, t) in enumerate(segs):
        dur = max(s1 - s0, 0.001)
        gap = max(0.0, segs[i + 1][0] - s1) if i + 1 < len(segs) else 0.0
        syl = _en_syllables(t)
        spk = rows[seg_row[i]]["speaker"]
        info.append({"n": i + 1, "start": s0, "end": s1, "text": t, "dur": dur, "gap": gap,
                     "syl": syl, "sps": syl / dur, "words": len(re.findall(r"\b\w+\b", t)),
                     "speaker": spk, "en_speaker": "Sadhguru" if _is_sadhguru(spk) else "Questioner"})
    avg = {}
    for sp in {x["en_speaker"] for x in info}:
        xs = [x for x in info if x["en_speaker"] == sp and x["words"]]
        avg[sp] = (sum(x["syl"] for x in xs) / sum(x["dur"] for x in xs)) if xs else 1.0
    for x in info:
        x["rel"] = x["sps"] / (avg[x["en_speaker"]] or 1.0)
        x["usable"], rel = _usable_and_rel([x], avg, v2)
        x["budget"] = x["usable"] * spk_sps[x["en_speaker"]] * rel

    # Pieces of about DUBFIT_CHUNK_SEC, cut between document rows.
    chunks, cur, t0 = [], [], None
    for k, r in enumerate(rows):
        st = starts[k]
        if cur and t0 is not None and st - t0 >= DUBFIT_CHUNK_SEC:
            chunks.append(cur)
            cur, t0 = [], None
        if t0 is None:
            t0 = st
        cur.append(k)
    if cur:
        chunks.append(cur)

    client, model_id = make_gemini_client("OPENROUTER", model)
    if hasattr(client.models, "on_notice"):
        client.models.on_notice = log
    pname, plabel = DUBFIT_PROMPTS[prompt_ver]
    base_prompt = _strip_paste_sections(load_prompt(pname))
    base_prompt = re.sub(r"(GUJ_BASE_SPS\s*=\s*)\[FILL IN\]", lambda m: f"{m.group(1)}{sps:.2f}", base_prompt)
    log(f"  Prompt {plabel}  ·  model {model_id}  ·  {len(chunks)} piece(s)")

    # Each paragraph's own fit, before any change: a piece where every paragraph
    # fits needs no model call (Dub Fit is meant for scripts that are too long).
    row_segs = {}
    for x in info:
        row_segs.setdefault(seg_row[x["n"] - 1], []).append(x)
    row_fit = {}
    for k, xs in row_segs.items():
        u, rel = _usable_and_rel(xs, avg, v2)
        ksps = spk_sps[xs[0]["en_speaker"]]
        row_fit[k] = (gu_load(rows[k]["gujarati"], ksps) if v2 else gu_syllables(rows[k]["gujarati"])) \
            / max(u * ksps * rel, 0.1)
    too_long_rows = [k for k, f in row_fit.items() if f > 1.0]
    log(f"  Before fitting: {len(too_long_rows)} of {len(row_fit)} paragraph(s) longer than their time")

    if v2:
        blocks, notes = _dubfit_two_pass(rows, info, seg_row, chunks, avg, spk_sps, client, model_id, base_prompt, log)
    else:
        blocks, notes = [], []
    for ci, ks in enumerate([] if v2 else chunks, 1):
        kset = set(ks)
        cinfo = [x for x in info if seg_row[x["n"] - 1] in kset]
        if not cinfo:
            continue
        lo, hi = cinfo[0]["n"], cinfo[-1]["n"]
        en_lines, prev = [], None
        for x in cinfo:
            if x["en_speaker"] != prev:
                en_lines.append(("" if prev is None else "\n") + f"{x['en_speaker']}:")
                prev = x["en_speaker"]
            en_lines.append(f"S{x['n']} [{x['dur']:.2f}s][{x['gap']:.2f}s][{x['gap'] / x['dur'] * 100:.0f}%]"
                            f"[{x['dur'] + x['gap']:.2f}s][{x['syl']}][{x['sps']:.2f}][{x['rel']:.2f}]"
                            f"[{x['words']}] {x['text']}")
        pre = [f"S{x['n']}: usable {x['usable']:.2f}s, syllable budget {x['budget']:.1f}" for x in cinfo]
        gu_lines, prev = [], None
        for k in ks:
            r = rows[k]
            if not r["gujarati"]:
                continue
            if r["speaker"] != prev:
                gu_lines.append(f"{r['speaker']}:")
                prev = r["speaker"]
            gu_lines.append(r["gujarati"] + "\n")
        source_gu = "\n".join(r["gujarati"] for r in (rows[k] for k in ks) if r["gujarati"])
        prompt = (base_prompt + "\n" + ("" if v2 else DUBFIT_OUTPUT_CONTRACT) +
                  ("\n## INPUT 3: PRECOMPUTED (at this voice's speed)\n" if v2 else
                   "\n## PRECOMPUTED (at this voice's speed)\n") + "\n".join(pre) +
                  "\n\n## INPUT 1: ENGLISH SEGMENTS\n" + "\n".join(en_lines) +
                  "\n\n## INPUT 2: FULL GUJARATI SCRIPT\n" + "\n".join(gu_lines))
        tag = f"piece {ci}/{len(chunks)} (S{lo}–S{hi}, {_clock(cinfo[0]['start'])}–{_clock(cinfo[-1]['end'])})"
        if not any(k in too_long_rows for k in ks if k in row_segs) and all(
                rows[k]["gujarati"] == "" or k in row_segs for k in ks):
            log(f"  Dub Fit {tag}: every paragraph already fits, no model call")
            for k in ks:
                xs = row_segs.get(k)
                if xs:
                    blocks.append({"segments": f"S{xs[0]['n']}-S{xs[-1]['n']}", "_range": (xs[0]["n"], xs[-1]["n"]),
                                   "team_gujarati": rows[k]["gujarati"], "final_gujarati": rows[k]["gujarati"],
                                   "fix": "fits", "meaning": "same", "what_changed": ""})
            continue
        reply = None
        for attempt in (1, 2):
            log(f"  Dub Fit {tag}{'' if attempt == 1 else ' — again (the answer was not valid JSON)'}…")
            raw = client.models.generate_content(model=model_id, contents=prompt).text
            try:
                reply = _parse_json_reply(raw).get("blocks")
            except (ValueError, AttributeError):
                reply = None
            if isinstance(reply, list) and reply:
                break
        if not isinstance(reply, list) or not reply:
            raise RuntimeError(f"The model's answer for {tag} could not be read.")

        covered, prev_end = [], lo - 1
        for b in reply:
            rng = _seg_range(str(b.get("segments", "")), lo, hi)
            if not rng:
                if not str(b.get("team_gujarati") or b.get("final_gujarati") or "").strip():
                    continue
                at = min(max(prev_end, lo), hi)        # keep the text, next to the block before it
                b["_range"] = (at, at)
                b["_no_segment"] = True
                blocks.append(b)
                notes.append(f"{tag}: the model gave no segment number for "
                             f"\"{str(b.get('team_gujarati'))[:60]}\"; kept it at S{at} and flagged it")
                continue
            covered += list(range(rng[0], rng[1] + 1))
            prev_end = rng[1]
            b["_range"] = rng
            blocks.append(b)
        missing = sorted(set(range(lo, hi + 1)) - set(covered))
        twice = sorted({n for n in covered if covered.count(n) > 1})
        if missing:
            notes.append(f"{tag}: the model left out segment(s) " + ", ".join(f"S{n}" for n in missing))
        if twice:
            notes.append(f"{tag}: segment(s) in two blocks: " + ", ".join(f"S{n}" for n in twice))
        import difflib
        team = "".join(_squash(b.get("team_gujarati")) for b in reply if b.get("_range"))
        ratio = difflib.SequenceMatcher(None, _squash(source_gu), team, autojunk=False).ratio()
        if ratio < 0.97:
            notes.append(f"{tag}: the model's 'team Gujarati' matches the document only {ratio:.0%} "
                         f"(text dropped, added or changed while aligning)")

    # Code check of every block.
    flagged = 0
    stretch = DUBFIT_V2_STRETCH if v2 else DUBFIT_MAX_STRETCH
    for b in blocks:
        a, z = b["_range"]
        xs = info[a - 1: z]
        bsps = spk_sps[xs[0]["en_speaker"]]
        cnt = (lambda t, _f=_free_pauses(xs), _s=bsps: gu_load(t, _s, _f)) if v2 else gu_syllables
        usable, rel = _usable_and_rel(xs, avg, v2)
        budget = max(usable * bsps * rel, 0.1)
        team, final = str(b.get("team_gujarati") or ""), str(b.get("final_gujarati") or "")
        b.update(start=xs[0]["start"], usable=usable, budget=budget, english=" ".join(x["text"] for x in xs),
                 speaker_gu=xs[0]["speaker"], speaker_en=xs[0]["en_speaker"],
                 fit_before=cnt(team) / budget, fit_after=cnt(final) / budget)
        fit = b["fit_after"]
        b["status"] = ("too short" if fit < 0.75 else "fits" if fit <= 1.0
                       else "fits with stretch" if fit <= 1 + stretch else "too long")
        b["speed_up"] = math.ceil((fit - 1) * 100) if 1.0 < fit <= 1 + stretch else 0
        if v2:
            b["status"] = {"too short": "fits", "fits with stretch": "fits (a little fast)",
                           "too long": "still long"}.get(b["status"], b["status"])
        fix = str(b.get("fix") or "").lower()
        reasons = []
        if b.get("_no_segment"):
            reasons.append("the model gave this line no English segment: check where it belongs and its timing")
        if fix in ("needs_translator", "mismatch"):
            reasons.append(str(b.get("review_reason") or fix.replace("_", " ")))
        if v2 and b["status"] == "still long":
            reasons.append(f"still about {(fit - 1) * 100:.0f}% long" +
                           (" after shortening" if b.get("fix") == "shortened" else
                            ": could not be shortened without changing the meaning"))
        if not v2 and b["status"] == "too long" and fix not in ("needs_translator", "mismatch"):
            reasons.append(f"still too long by the code's count (fit {fit:.2f}: {cnt(final):.0f} "
                           f"syllables for a budget of {budget:.1f}); the model marked it '{fix or '?'}'")
        if re.search(r"સદ્?ગુરુ", final) and "સદ્‍ગુરુ" not in final:
            reasons.append("spelling: write સદ્‍ગુરુ (rule 11)")
        if "જાતને" in final:
            reasons.append("uses જાતને: write પોતાને (rule 12)")
        meaning = str(b.get("meaning") or "same")
        if meaning.strip().lower() not in ("same", "✅ same", "✅", ""):
            reasons.append("meaning: " + meaning)
        b["reasons"] = reasons
        b["changed"] = re.sub(r"\s+", "", team) != re.sub(r"\s+", "", final)   # a tag or "…" counts
        flagged += bool(reasons)

    out_base = os.path.join(out_dir or folder, re.sub(r"(?:_| - )Proofreading.*$", "", stem))
    if not v2:
        out_base += "_PromptV1"
    title = os.path.basename(out_base)
    made = (f"Made with: Dub Fit prompt {plabel}  ·  model {model_id}  ·  thinking {THINKING_MODE}  ·  "
            f"voice {voice_desc or '?'} at {sps:.2f}" + (f" / {sps_other:.2f}" if sps_other else "") +
            f" syllables/sec  ·  {time.strftime('%Y-%m-%d %H:%M')}")
    doc_path = (write_dubfit_into_doc(docx_path, out_base + DUBFIT_DOC_SUFFIX, rows, blocks, made) if v2 else
                write_dubfit_doc(out_base + DUBFIT_DOC_SUFFIX, title, made, blocks, notes, stretch))
    if v2:
        el_path, _, _, others = dubbing_text_from_doc(doc_path, out_base + "_DubFit_ForElevenLabs.txt")
        log(f"  Clean Gujarati for ElevenLabs (all changes accepted): Sadhguru → {el_path}")
        for op, sp, n in others:
            log(f"    {sp} ({n} line(s)) → {op}")
    txt_path = out_base + DUBFIT_TXT_SUFFIX
    with open(txt_path, "w", encoding="utf-8") as f:
        need = [b for b in blocks if b["reasons"]]
        num = {id(b): i for i, b in enumerate(need, 1)}
        f.write(made + (f"\n\n{len(need)} line(s) still long, left as they are: marked ⚠ #n (list at the end)."
                        if v2 else f"\n\n{len(need)} line(s) need a human: marked ⚠ #n in the Check column "
                                   f"(reasons at the end).") +
                "\n\nS# | Speaker | Max seconds | Speed-up % | Check | Final Gujarati\n")
        for b in blocks:
            a, z = b["_range"]
            seg = f"S{a}" if a == z else f"S{a}-S{z}"
            chk = f"⚠ #{num[id(b)]}" if id(b) in num else "OK"
            f.write(f"{seg} | {b['speaker_gu']} | {b['usable']:.2f} | {b['speed_up']} | {chk} | "
                    f"{' '.join(str(b.get('final_gujarati') or '').split())}\n")
        if need:
            f.write("\nSTILL LONG\n" if v2 else "\nNEEDS A HUMAN\n")
            for b in need:
                a, z = b["_range"]
                f.write(f"⚠ #{num[id(b)]}  S{a}{'' if a == z else f'-S{z}'}  ({_clock(b['start'])}, "
                        f"{b['speaker_gu']}): {'; '.join(b['reasons'])}\n")
    counts = {}
    for b in blocks:
        counts[b["status"]] = counts.get(b["status"], 0) + 1
    log(f"  {len(blocks)} block(s): " + ", ".join(f"{v} {k}" for k, v in counts.items()) +
        f"  ·  {sum(b['changed'] for b in blocks)} changed  ·  {flagged} " + ("still long" if v2 else "need a human"))
    for n in notes:
        log("  ⚠ " + n)
    log(f"  Dub Fit doc → {doc_path}")
    log(f"  Script for voice generation → {txt_path}")
    return doc_path, txt_path


def write_dubfit_into_doc(src_docx, out_path, rows, blocks, made):
    """v2: a copy of the team's proofreading document (English, time, everything)
    with Dub Fit's changes in the ગુજરાતી column as real Word suggestions
    (Review → Accept / Reject), and a comment on every line that is still long."""
    import copy
    import difflib
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph
    from docx.text.run import Run

    doc = Document(src_docx)
    table = next(t for t in doc.tables if len(t.columns) >= 3 and "ગુજરાતી" in
                 "".join(_para_text(p) for p in t.rows[0]._tr.iter(qn("w:p"))))
    head = [" ".join(_para_text(p) for p in c._tc.iter(qn("w:p"))) for c in table.rows[0].cells]
    gcol = next(i for i, h in enumerate(head) if "ગુજરાતી" in h)
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    sid = [90000]
    KEEP = {qn("w:pPr"), qn("w:commentRangeStart"), qn("w:commentRangeEnd"), qn("w:bookmarkStart"), qn("w:bookmarkEnd")}

    def new_run(rpr, text, deleted=False):
        r = OxmlElement("w:r")
        if rpr is not None:
            r.append(copy.deepcopy(rpr))
        t = OxmlElement("w:delText" if deleted else "w:t")
        t.set(qn("xml:space"), "preserve")
        t.text = text
        r.append(t)
        return r

    def suggestion(kind, rpr, text):
        sid[0] += 1
        el = OxmlElement("w:" + kind)
        el.set(qn("w:id"), str(sid[0])); el.set(qn("w:author"), "Dub Fit"); el.set(qn("w:date"), stamp)
        el.append(new_run(rpr, text, deleted=kind == "del"))
        return el

    by_row = {}
    for b in blocks:
        by_row.setdefault(b.get("_row"), []).append(b)
    changed_rows = long_rows = 0
    for k, bs in by_row.items():
        if k is None or k >= len(rows):
            continue
        tc = table.rows[rows[k]["_ti"]]._tr.findall(qn("w:tc"))[gcol]
        ps = tc.findall(qn("w:p"))
        first = ps[0]
        anchor = next(first.iter(qn("w:r")), None)
        old = rows[k]["gujarati"]
        new = " ".join(" ".join(str(b.get("final_gujarati") or "").split()) for b in bs)
        if _squash(old) != _squash(new):
            changed_rows += 1
            rpr = next(tc.iter(qn("w:rPr")), None)
            keep_tail = []                         # comment anchors and their reference runs stay
            for p in ps:
                for ch in list(p):
                    if ch.tag in KEEP and ch.tag != qn("w:pPr"):
                        keep_tail.append(ch)
                    elif ch.tag == qn("w:r") and ch.find(qn("w:commentReference")) is not None:
                        keep_tail.append(ch)
                    if ch.tag != qn("w:pPr"):
                        p.remove(ch)
            for p in ps[1:]:
                tc.remove(p)
            a, b2 = old.split(), new.split()
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b2, autojunk=False).get_opcodes():
                if op == "equal":
                    first.append(new_run(rpr, " ".join(a[i1:i2]) + " "))
                    continue
                if i2 > i1:
                    first.append(suggestion("del", rpr, " ".join(a[i1:i2]) + " "))
                if j2 > j1:
                    first.append(suggestion("ins", rpr, " ".join(b2[j1:j2]) + " "))
            for ch in keep_tail:
                first.append(ch)
            anchor = next((r for r in first.iter(qn("w:r")) if r.find(qn("w:t")) is not None), None)
        still = [b for b in bs if b.get("status") == "still long"]
        if still and anchor is not None:
            long_rows += 1
            worst = max((b["fit_after"] - 1) * 100 for b in still)
            done = any(b.get("fix") == "shortened" for b in still)
            try:
                doc.add_comment(Run(anchor, Paragraph(first, None)), author="Dub Fit", initials="DF",
                                text=f"⏱ Still about {worst:.0f}% longer than Sadhguru's time"
                                     f"{' after shortening' if done else ''}: it could not be shortened more "
                                     f"without changing the meaning, so it is left for you.")
            except Exception:
                pass
    note = doc.paragraphs[0].insert_paragraph_before(
        f"Dub Fit: {changed_rows} paragraph(s) shortened (shown as suggestions in the ગુજરાતી column: "
        f"Review → Accept / Reject) · {long_rows} paragraph(s) still long (comment ⏱).  {made}")
    for r in note.runs:
        r.font.size = docx_pt(8)
    doc.save(out_path)
    return out_path


def docx_pt(n):
    from docx.shared import Pt
    return Pt(n)


def write_dubfit_doc(path, title, made, blocks, notes, stretch=DUBFIT_MAX_STRETCH):
    """<name>_DubFit.docx: summary, lines for a human, lines that changed, and
    the final script for voice generation (one row per block)."""
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, Cm, RGBColor

    GU_FONT = "Noto Sans Gujarati"
    INK, GREY, ACCENT_C = RGBColor(0x1E, 0x1B, 0x4B), RGBColor(0x64, 0x74, 0x8B), RGBColor(0x31, 0x2E, 0x81)
    RED_FILL, YELLOW_FILL, HEAD_FILL = "FDE2E2", "FEF9C3", "E0E7FF"

    def shade(cell, fill):
        tcPr = cell._tc.get_or_add_tcPr()
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
        tcPr.append(sh)

    def run(par, text, name="Arial", size=9.5, color=INK, bold=False, italic=False):
        r = par.add_run(text)
        r.font.name, r.font.size, r.font.bold, r.font.italic = name, Pt(size), bold, italic
        r.font.color.rgb = color
        rpr = r._element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.append(rf)
        for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rf.set(qn(k), name)
        return r

    def cell_text(cell, text, gu=False, size=None, color=INK, bold=False):
        p = cell.paragraphs[0]
        for i, line in enumerate(str(text or "").split("\n")):
            if i:
                p = cell.add_paragraph()
            run(p, line, GU_FONT if gu else "Arial", size or (10.5 if gu else 9), color, bold)

    def table(headers, widths):
        t = doc.add_table(rows=1, cols=len(headers))
        t.style = "Table Grid"
        for c, h, w in zip(t.rows[0].cells, headers, widths):
            c.width = w
            shade(c, HEAD_FILL)
            cell_text(c, h, size=9, bold=True)
        trPr = t.rows[0]._tr.get_or_add_trPr()
        rh = OxmlElement("w:tblHeader"); rh.set(qn("w:val"), "true"); trPr.append(rh)
        return t

    def add_row(t, values, widths, gu_cols=(), fill=None):
        cells = t.add_row().cells
        for i, (c, v, w) in enumerate(zip(cells, values, widths)):
            c.width = w
            cell_text(c, v, gu=i in gu_cols)
            if fill:
                shade(c, fill)

    def seg_name(b):
        a, z = b["_range"]
        return f"S{a}" if a == z else f"S{a}–S{z}"

    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(1.4))
    sec.top_margin = sec.bottom_margin = Cm(1.3)

    run(doc.add_paragraph(), f"{title}  ·  Dub Fit (Gujarati fitted to Sadhguru's timing)", size=17, color=ACCENT_C, bold=True)
    run(doc.add_paragraph(), made, size=8.5, color=GREY)
    run(doc.add_paragraph(),
        "Fit = Gujarati syllables ÷ syllable budget (usable time × voice speed × how fast Sadhguru speaks "
        "there). Counted by the pipeline's code, not the model. Below 0.75 too short · up to 1.00 fits · "
        f"up to {1 + stretch:.2f} fits with a speed-up · up to {DUBFIT_FAST_MAX:.2f} with [fast] · above that too long. "
        "A '...' at a real pause costs no time.", size=8.5, color=GREY)

    need = [b for b in blocks if b["reasons"]]
    mark = {id(b): f"⚠ #{i}" for i, b in enumerate(need, 1)}
    RED = RGBColor(0xB9, 0x1C, 0x1C)

    # Needs human review — first, so nobody misses it
    p = doc.add_paragraph()
    if need:
        run(p, f"⚠  {len(need)} line(s) need a human.", size=13, color=RED, bold=True)
        run(p, "  Each is listed here with the reason, and marked ⚠ #n (red row) in the tables below "
               "and in the 'Check' column of the final script.", size=9.5, color=RED)
    else:
        run(p, "✓  No line needs a human: every block fits and kept its meaning.", size=13,
            color=RGBColor(0x16, 0x65, 0x34), bold=True)
    for b in need:
        p = doc.add_paragraph()
        run(p, f"{mark[id(b)]}   {seg_name(b)}  ({_clock(b['start'])}, {b['speaker_gu']}):  ", color=RED, bold=True)
        run(p, "; ".join(b["reasons"]))
        q = doc.add_paragraph()
        run(q, "      now:  ", color=GREY)
        run(q, str(b.get("final_gujarati") or ""), GU_FONT, 10.5)
        for o in (b.get("options") or [])[:2]:
            if str(o).strip():
                q = doc.add_paragraph()
                run(q, "      option:  ", color=GREY)
                run(q, str(o), GU_FONT, 10.5)

    # Part D: summary
    run(doc.add_paragraph(), "Summary", size=13, color=ACCENT_C, bold=True)
    st = {}
    for b in blocks:
        st[b["status"]] = st.get(b["status"], 0) + 1
    fixes = {}
    for b in blocks:
        f = str(b.get("fix") or "?").lower()
        fixes[f] = fixes.get(f, 0) + 1
    p = doc.add_paragraph()
    run(p, f"{len(blocks)} blocks  ·  " + "  ·  ".join(f"{v} {k}" for k, v in st.items()) +
        f"  ·  {sum(b['changed'] for b in blocks)} changed  ·  {len(need)} need a human", size=10, bold=True)
    run(doc.add_paragraph(), "Model's fixes: " + ", ".join(f"{k} {v}" for k, v in sorted(fixes.items())), size=9, color=GREY)
    for n in notes:
        run(doc.add_paragraph(), "⚠ " + n, size=9, color=RGBColor(0xB9, 0x1C, 0x1C))

    # Part A: lines that needed attention
    att = [b for b in blocks if b["changed"] or b["reasons"] or b["status"] != "fits"]
    run(doc.add_paragraph(), f"Lines that needed attention ({len(att)})", size=13, color=ACCENT_C, bold=True)
    wA = (Cm(2.6), Cm(5.6), Cm(5.4), Cm(5.4), Cm(2.6), Cm(5.3))
    tA = table(("Block", "English", "Team Gujarati", "Final Gujarati", "Fit", "What changed · meaning"), wA)
    for b in att:
        fit = f"{b['fit_before']:.2f} → {b['fit_after']:.2f}\n{b['status']}"
        if b["speed_up"]:
            fit += f"\nspeed-up {b['speed_up']}%"
        add_row(tA, ((mark[id(b)] + "\n" if id(b) in mark else "") +
                     f"{seg_name(b)}\n{_clock(b['start'])}\n{b['speaker_gu']}\n{b['usable']:.2f} s",
                     b["english"], b.get("team_gujarati"), b.get("final_gujarati"), fit,
                     f"{b.get('fix') or ''}: {b.get('what_changed') or '—'}\nMeaning: {b.get('meaning') or 'same'}"),
                wA, gu_cols=(2, 3), fill=RED_FILL if b["reasons"] else (YELLOW_FILL if b["changed"] else None))

    # Part C: final script for voice generation
    doc.add_page_break()
    run(doc.add_paragraph(), "Final script for voice generation", size=13, color=ACCENT_C, bold=True)
    wC = (Cm(2.3), Cm(2.3), Cm(1.5), Cm(1.6), Cm(1.3), Cm(1.9), Cm(16.0))
    tC = table(("Block · time", "Speaker", "Max s", "Speed-up", "Fit", "Check", "Final Gujarati"), wC)
    for b in blocks:
        add_row(tC, (f"{seg_name(b)}\n{_clock(b['start'])}", b["speaker_gu"], f"{b['usable']:.2f}",
                     f"{b['speed_up']}%" if b["speed_up"] else "—", f"{b['fit_after']:.2f}",
                     mark.get(id(b), "OK"), b.get("final_gujarati")),
                wC, gu_cols=(1, 6), fill=RED_FILL if b["reasons"] else None)
    doc.save(path)
    return path


# ═════════════════════════════════════════════════════════════════════════════
#  Window: waveform + Translation Regions + Run Pipeline (like the Telugu tab)
# ═════════════════════════════════════════════════════════════════════════════

SETTINGS_FILE = os.path.join(SCRIPT_DIR, "gujarati_pipeline_settings.json")


def _load_settings():
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_settings(**values):
    data = _load_settings()
    data.update(values)
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
    except OSError:
        pass


# ── Self-update (via Git) ────────────────────────────────────────────────────
APP_DIR = os.path.dirname(os.path.abspath(__file__))


def _git(*args, timeout=40):
    """Run a git command inside the pipeline folder; returns (ok, output)."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(["git", "-C", APP_DIR, *args], capture_output=True,
                           text=True, timeout=timeout, creationflags=flags)
    except FileNotFoundError:
        return False, "Git is not installed (get it from https://git-scm.com)."
    except subprocess.TimeoutExpired:
        return False, "Timed out - check your internet / VPN."
    return r.returncode == 0, (r.stdout + r.stderr).strip()


GITHUB_REPO = "nachiketabhanderi/gujarati-pipeline"
# Files that belong to the user and must survive an update.
_KEEP = {".env", "gujarati_pipeline_settings.json"}


def _is_git_clone():
    ok, _ = _git("rev-parse", "--is-inside-work-tree")
    return ok


def _gh_request(url, accept="application/vnd.github+json", timeout=60):
    """GET from GitHub. Uses GITHUB_TOKEN from .env when the repo is private."""
    headers = {"Accept": accept, "User-Agent": "gujarati-pipeline-updater"}
    token = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, headers=headers)
    return urllib.request.urlopen(req, timeout=timeout)


def _local_version():
    try:
        with open(os.path.join(APP_DIR, "VERSION"), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def _ver_tuple(v):
    return tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.\-]", v.strip().lstrip("v")))


def check_for_update():
    """Returns (state, text). state: 'current' | 'available' | 'error'.
    For 'available', text is the new version number (or '').
    Works with a Git clone, and also with a plain downloaded ZIP (no Git needed)."""
    if _is_git_clone():
        ok, out = _git("fetch", "--quiet")
        if not ok:
            return "error", "Could not reach GitHub:\n" + out
        ok, out = _git("rev-list", "--count", "HEAD..@{u}")
        if not ok:
            return "error", "No update source is set for this copy:\n" + out
        if out.strip() == "0":
            return "current", ""
        ok, ver = _git("show", "@{u}:VERSION")
        return "available", ver.strip() if ok else ""
    # ZIP install: compare the VERSION file on GitHub with ours.
    try:
        with _gh_request(f"https://api.github.com/repos/{GITHUB_REPO}/contents/VERSION",
                         accept="application/vnd.github.raw") as r:
            remote = r.read().decode("utf-8").strip()
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            return "error", ("GitHub refused access (error %d). Ask the pipeline owner for a "
                             "GITHUB_TOKEN line to put in your .env file." % e.code)
        return "error", "GitHub error %d" % e.code
    except Exception as e:
        return "error", "Could not reach GitHub:\n%s" % e
    if _ver_tuple(remote) > _ver_tuple(_local_version() or "0"):
        return "available", remote
    return "current", ""


def _zip_update():
    import tempfile
    tmp = tempfile.mkdtemp(prefix="gujpipe_upd_")
    try:
        zpath = os.path.join(tmp, "new.zip")
        with _gh_request(f"https://api.github.com/repos/{GITHUB_REPO}/zipball/main",
                         timeout=180) as r, open(zpath, "wb") as f:
            shutil.copyfileobj(r, f)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        roots = [d for d in os.listdir(tmp) if os.path.isdir(os.path.join(tmp, d))]
        if len(roots) != 1:
            return False, "Unexpected download layout."
        src = os.path.join(tmp, roots[0])
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames[:] = [d for d in dirnames if d != ".git"]
            rel = os.path.relpath(dirpath, src)
            for name in filenames:
                if name.lower() in _KEEP and rel == ".":
                    continue
                dest_dir = APP_DIR if rel == "." else os.path.join(APP_DIR, rel)
                os.makedirs(dest_dir, exist_ok=True)
                shutil.copy2(os.path.join(dirpath, name), os.path.join(dest_dir, name))
        return True, "Updated from the downloaded ZIP."
    except Exception as e:
        return False, "Update failed:\n%s" % e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def apply_update():
    """Get the latest version and refresh the Python packages. Returns (ok, text)."""
    if _is_git_clone():
        ok, out = _git("pull", "--ff-only", timeout=120)
        if not ok:
            return False, ("Update failed. If you edited files in this folder, "
                           "ask the pipeline owner.\n\n" + out)
    else:
        ok, out = _zip_update()
        if not ok:
            return False, out
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                        os.path.join(APP_DIR, "requirements.txt")],
                       capture_output=True, text=True, timeout=600, creationflags=flags)
    except Exception:
        pass  # code is updated; packages can be refreshed with Install.bat
    return True, out


def run_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    try:
        import sounddevice as sd
    except Exception:
        sd = None

    ACCENT = "#7c3aed"
    REG_FILL, REG_EDGE, REG_SEL = "#ddd6fe", "#7c3aed", "#c4b5fd"
    EDGE_PX = 7           # how close (pixels) a click must be to grab a box edge
    MIN_REGION = 0.05     # a box can't be dragged smaller than this

    root = tk.Tk()
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "VERSION"),
                  encoding="utf-8") as _vf:
            _ver = " v" + _vf.read().strip()
    except OSError:
        _ver = ""
    root.title("Gujarati Script Pipeline" + _ver)
    root.geometry("1180x820")

    st = {"input": None, "audio": None, "temp": False, "y": None, "sr": None,
          "dur": 0.0, "regions": [], "busy": False, "edited": False,
          "view_start": 0.0, "view_len": 30.0, "cursor": 0.0,
          "playing": False, "play_from": 0.0, "play_t0": 0.0,
          "drag": None, "hover_edge": False, "undo": [], "redo": []}

    mode_var = tk.StringVar(value=detect_gemini_mode())
    _saved_model = _load_settings().get("model") if mode_var.get() == "OPENROUTER" else None
    model_var = tk.StringVar(value=model_choice_label(_saved_model or DEFAULT_MODEL[mode_var.get()]))
    keep_var = tk.BooleanVar(value=False)
    proof_var = tk.BooleanVar(value=True)
    think_var = tk.StringVar(value=THINKING_MODE)
    saved_gw = _load_settings().get("gateway", GATEWAY_CHOICE)
    gw_var = tk.StringVar(value=saved_gw if saved_gw in GATEWAYS else GATEWAY_CHOICE)
    reuse_var = tk.BooleanVar(value=True)
    if not _load_settings().get("v17_defaults"):     # v1.7: V2 prompts become everyone's default once
        _save_settings(prompts="v2", v17_defaults=True)
    _saved_prompts = _load_settings().get("prompts", PROMPT_SET)
    prompts_key = tk.StringVar(value=_saved_prompts if _saved_prompts in PROMPT_SETS else PROMPT_SET)
    sheet_var = tk.BooleanVar(value=True)          # the proofreading doc is always made
    thr_var = tk.DoubleVar(value=TR_THR_DB)
    hys_var = tk.DoubleVar(value=TR_HYS_DB)
    min_var = tk.IntVar(value=TR_MIN_MS)

    # ── Row 1: file ──────────────────────────────────────────────────────────
    top = tk.Frame(root, padx=10, pady=8)
    top.pack(fill="x")
    open_btn = tk.Button(top, text="Open audio / video…")
    open_btn.pack(side="left")
    file_lbl = tk.Label(top, text="No file selected", anchor="w", fg="#475569")
    file_lbl.pack(side="left", padx=10, fill="x", expand=True)

    # ── Update button (checks GitHub on start-up; click to update) ──────────
    upd = {"state": "unknown", "ver": ""}
    update_btn = tk.Button(top, text="⟳ Check for updates")
    update_btn.pack(side="right")

    def _set_update_btn(state, ver=""):
        upd["state"], upd["ver"] = state, ver
        if state == "available":
            update_btn.config(text="⬇ Update available" + (f" (v{ver})" if ver else "")
                              + " - click to update", bg="#fed7aa", fg="#9a3412")
        else:
            update_btn.config(text="⟳ Check for updates", bg="SystemButtonFace", fg="black")

    def _bg_check(manual):
        state, text = check_for_update()

        def done():
            if state == "available":
                _set_update_btn("available", text)
                if manual:
                    _do_update()
            else:
                _set_update_btn("current" if state == "current" else "unknown")
                if manual:
                    if state == "current":
                        messagebox.showinfo("Updates", "You already have the latest version.")
                    else:
                        messagebox.showerror("Updates", text)
        try:
            root.after(0, done)
        except Exception:
            pass

    def _do_update():
        if not messagebox.askyesno(
                "Update", "A new version is available"
                + (f" (v{upd['ver']})" if upd["ver"] else "") + ".\n\n"
                "Update now? The window will restart.\n(Finish any running job first.)"):
            return
        update_btn.config(state="disabled", text="Updating…")

        def work():
            ok, text = apply_update()

            def done():
                update_btn.config(state="normal")
                if ok:
                    messagebox.showinfo("Updated", "Update complete. Restarting…")
                    subprocess.Popen([sys.executable, os.path.abspath(__file__)] + sys.argv[1:],
                                     cwd=APP_DIR)
                    root.destroy()
                else:
                    _set_update_btn("available", upd["ver"])
                    messagebox.showerror("Update", text)
            root.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    def _on_update_click():
        if upd["state"] == "available":
            _do_update()
        else:
            update_btn.config(text="Checking…")
            threading.Thread(target=_bg_check, args=(True,), daemon=True).start()

    update_btn.config(command=_on_update_click)
    root.after(1500, lambda: threading.Thread(target=_bg_check, args=(False,),
                                              daemon=True).start())

    # ── Output folder (empty = next to the video; remembered between runs) ──
    outrow = tk.Frame(root, padx=10)
    outrow.pack(fill="x", pady=(0, 6))
    out_var = tk.StringVar(value=_load_settings().get("out_dir", ""))
    tk.Label(outrow, text="Output folder:").pack(side="left")
    out_entry = tk.Entry(outrow, textvariable=out_var, width=70)
    out_entry.pack(side="left", padx=6, fill="x", expand=True)

    def pick_out():
        d = filedialog.askdirectory(title="Choose the output folder",
                                    initialdir=out_var.get() or None)
        if d:
            out_var.set(os.path.normpath(d))
            _save_settings(out_dir=out_var.get())

    def same_as_video():
        out_var.set("")
        _save_settings(out_dir="")

    tk.Button(outrow, text="Browse…", command=pick_out).pack(side="left")
    tk.Button(outrow, text="Same as video", command=same_as_video).pack(side="left", padx=(6, 0))
    out_hint = tk.Label(outrow, text="", fg="#64748b", font=("Segoe UI", 8))
    out_hint.pack(side="left", padx=8)

    def show_out_hint(*_):
        out_hint.config(text="" if out_var.get().strip() else "(empty = files go next to the video)")
    out_var.trace_add("write", show_out_hint)
    show_out_hint()

    # ── Row 2: Translation Regions panel ─────────────────────────────────────
    rp = tk.Frame(root, bg="#ede9fe", highlightbackground="#a78bfa", highlightthickness=1)
    rp.pack(fill="x", padx=10)
    tk.Label(rp, text="TRANSLATION REGIONS", bg="#ede9fe", fg=ACCENT,
             font=("Consolas", 9, "bold")).pack(side="left", padx=(10, 12), pady=8)

    def spin(label, var, lo, hi, inc, width):
        tk.Label(rp, text=label, bg="#ede9fe", font=("Consolas", 9)).pack(side="left", padx=(0, 4))
        sb = tk.Spinbox(rp, from_=lo, to=hi, increment=inc, textvariable=var, width=width,
                        font=("Consolas", 10))
        sb.pack(side="left", padx=(0, 12))
        # Enter in the box = Re-Apply
        sb.bind("<Return>", lambda e: reapply_btn.invoke())
        sb.bind("<KP_Enter>", lambda e: reapply_btn.invoke())

    spin("Threshold (dBFS)", thr_var, -80.0, 0.0, 1.0, 6)
    spin("Hysteresis (dB)", hys_var, 0.0, 40.0, 0.5, 6)
    spin("Min silence (ms)", min_var, 10, 5000, 10, 7)
    reapply_btn = tk.Button(rp, text="Re-Apply", bg="#ddd6fe", fg="#6d28d9")
    reapply_btn.pack(side="left", padx=(0, 6))
    suggest_btn = tk.Button(rp, text="Suggest", bg="#e0f2fe", fg="#0369a1")
    suggest_btn.pack(side="left", padx=(0, 10))
    count_lbl = tk.Label(rp, text="", bg="#ede9fe", fg=ACCENT, font=("Consolas", 9, "bold"))
    count_lbl.pack(side="left", padx=4)

    # ── Row 3: transport (play / zoom) ───────────────────────────────────────
    tp = tk.Frame(root, padx=10, pady=4)
    tp.pack(fill="x")
    home_btn = tk.Button(tp, text="⏮", width=3)
    home_btn.pack(side="left")
    play_btn = tk.Button(tp, text="▶  Play", width=9, bg="#dcfce7", fg="#166534")
    play_btn.pack(side="left", padx=4)
    time_lbl = tk.Label(tp, text="00:00.000 / 00:00.000", font=("Consolas", 10))
    time_lbl.pack(side="left", padx=10)
    tk.Label(tp, text="Zoom:").pack(side="left", padx=(16, 2))
    zoom_out_btn = tk.Button(tp, text="−", width=3)
    zoom_out_btn.pack(side="left")
    zoom_in_btn = tk.Button(tp, text="+", width=3)
    zoom_in_btn.pack(side="left", padx=2)
    fit_btn = tk.Button(tp, text="Fit all")
    fit_btn.pack(side="left", padx=2)
    undo_btn = tk.Button(tp, text="↶  Undo", state="disabled")
    undo_btn.pack(side="left", padx=(20, 2))
    redo_btn = tk.Button(tp, text="↷  Redo", state="disabled")
    redo_btn.pack(side="left", padx=2)

    # ── Waveform + scrollbar ─────────────────────────────────────────────────
    wf = tk.Frame(root, padx=10)
    wf.pack(fill="both", expand=True)
    fig = Figure(figsize=(10, 2.6), dpi=100)
    ax = fig.add_subplot(111)
    fig.subplots_adjust(left=0.02, right=0.995, top=0.88, bottom=0.16)
    canvas = FigureCanvasTkAgg(fig, master=wf)
    cw = canvas.get_tk_widget()
    cw.pack(fill="both", expand=True)
    cw.configure(cursor="crosshair")
    hbar = ttk.Scrollbar(wf, orient="horizontal")
    hbar.pack(fill="x")
    tk.Label(wf, fg="#64748b", font=("Segoe UI", 8), anchor="w",
             text="Click = place cursor  ·  Space = play/pause  ·  Wheel = scroll  ·  "
                  "Ctrl+Wheel = zoom  ·  Drag a box edge = adjust it  ·  "
                  "Ctrl+Z = undo  ·  Ctrl+Y = redo").pack(fill="x")
    artists = {"play": None}

    # ── Main row: quality + Run (everything else is under ⚙ Advanced) ────────
    BEST_MODEL, CHEAP_MODEL = "vertex_ai/gemini-3.1-pro-preview", "vertex_ai/gemini-3.7-flash"
    runrow = tk.Frame(root, padx=10)
    runrow.pack(fill="x", pady=(6, 2))
    tk.Label(runrow, text="Quality:", font=("Segoe UI", 10, "bold")).pack(side="left")
    quality_var = tk.StringVar()

    def _sync_quality(*_):
        m = model_id_from_choice(model_var.get())
        quality_var.set("best" if m == BEST_MODEL else "cheap" if m == CHEAP_MODEL else "none")
    model_var.trace_add("write", _sync_quality)

    def _quality_chosen():
        m = BEST_MODEL if quality_var.get() == "best" else CHEAP_MODEL
        model_var.set(model_choice_label(m))
        _save_settings(model=m)
    tk.Radiobutton(runrow, text="Best (Gemini 3.1 Pro)", variable=quality_var, value="best",
                   tristatevalue="other", command=_quality_chosen).pack(side="left", padx=(6, 0))
    tk.Radiobutton(runrow, text="Save credits (Gemini 3.7 Flash, about ¼ the cost)", variable=quality_var,
                   value="cheap", tristatevalue="other", command=_quality_chosen).pack(side="left", padx=(6, 0))
    run_btn = tk.Button(runrow, text="▶  Run Pipeline", bg=ACCENT, fg="white",
                        font=("Segoe UI", 11, "bold"), padx=16)
    run_btn.pack(side="left", padx=(18, 0))
    dub_btn = tk.Button(runrow, text="📋  Gujarati for ElevenLabs…", bg="#dcfce7", fg="#166534")
    dub_btn.pack(side="left", padx=(18, 0))
    adv_btn = tk.Button(runrow, text="⚙ Advanced ▸")
    adv_btn.pack(side="right")

    # ── Dub Fit (only for scripts that are too long for Sadhguru's timing) ──
    _ds = _load_settings()
    dfdir_var = tk.StringVar(value=_ds.get("dubfit_dir", ""))
    dfdoc_var = tk.StringVar()
    voice_var = tk.StringVar(value=_ds.get("dubfit_voice", ""))
    tts_var = tk.StringVar(value=_ds.get("tts_model", TTS_MODELS[0]))
    sps_var = tk.StringVar()
    all_voices = []
    dfbox = tk.LabelFrame(root, text="✂ Dub Fit: shorten Gujarati lines that are longer than Sadhguru's time",
                          padx=8, pady=3)
    dfbox.pack(fill="x", padx=10, pady=(4, 4))
    dfr1 = tk.Frame(dfbox)
    dfr1.pack(fill="x")
    tk.Label(dfr1, text="Folder:").pack(side="left")
    tk.Entry(dfr1, textvariable=dfdir_var, width=34).pack(side="left", padx=4)
    dfbrowse_btn = tk.Button(dfr1, text="Browse…")
    dfbrowse_btn.pack(side="left")
    tk.Label(dfr1, text="Doc:").pack(side="left", padx=(10, 0))
    dfdoc_box = ttk.Combobox(dfr1, textvariable=dfdoc_var, state="readonly", width=36)
    dfdoc_box.pack(side="left", padx=4)
    dfrun_btn = tk.Button(dfr1, text="▶  Run Dub Fit", bg=ACCENT, fg="white",
                          font=("Segoe UI", 9, "bold"), padx=8)
    dfrun_btn.pack(side="left", padx=(10, 0))
    dfr2 = tk.Frame(dfbox)
    dfr2.pack(fill="x", pady=(3, 0))
    voice2_var = tk.StringVar(value=_ds.get("dubfit_voice2", ""))
    _saved_voices = [voice_label(*v) for v in _ds.get("voices", [])]
    # Type part of a name to search all voices of the account, then pick it with ▾ or the Down key.
    tk.Label(dfr2, text="Sadhguru's voice:").pack(side="left")
    voice_box = ttk.Combobox(dfr2, textvariable=voice_var, width=34, values=_saved_voices)
    voice_box.pack(side="left", padx=4)
    voice_lbl = tk.Label(dfr2, text="", fg="#64748b", width=24, anchor="w")
    voice_lbl.pack(side="left")
    tk.Label(dfr2, text="Other speaker's voice:").pack(side="left", padx=(8, 0))
    voice2_box = ttk.Combobox(dfr2, textvariable=voice2_var, width=30, values=_saved_voices)
    voice2_box.pack(side="left", padx=4)
    voice2_lbl = tk.Label(dfr2, text="", fg="#64748b", width=22, anchor="w")
    voice2_lbl.pack(side="left")
    voices_btn = tk.Button(dfr2, text="↻", width=2)
    voices_btn.pack(side="right")

    # ── ⚙ Advanced (hidden until clicked) ───────────────────────────────────
    adv = tk.LabelFrame(root, text="⚙ Advanced (the normal settings are already right; change only if you know why)",
                        padx=8, pady=3, fg="#475569")
    a1 = tk.Frame(adv)
    a1.pack(fill="x")
    tk.Label(a1, text="Gemini access:").pack(side="left")
    mode_box = ttk.Combobox(a1, textvariable=mode_var, state="readonly", width=12,
                            values=["OPENROUTER", "JSON", "API"])
    mode_box.pack(side="left", padx=4)
    mode_box.bind("<<ComboboxSelected>>",
                  lambda e: model_var.set(model_choice_label(DEFAULT_MODEL[mode_var.get()])))
    tk.Label(a1, text="Prompts:").pack(side="left", padx=(8, 0))
    prompts_box = ttk.Combobox(a1, state="readonly", width=24,
                               values=[v["label"] for v in PROMPT_SETS.values()])
    prompts_box.set(PROMPT_SETS[prompts_key.get()]["label"])
    prompts_box.pack(side="left", padx=4)

    def _prompts_chosen(_e=None):
        for k, v in PROMPT_SETS.items():
            if v["label"] == prompts_box.get():
                prompts_key.set(k)
                _save_settings(prompts=k)
    prompts_box.bind("<<ComboboxSelected>>", _prompts_chosen)
    tk.Label(a1, text="Gemini thinking:").pack(side="left", padx=(8, 0))
    ttk.Combobox(a1, textvariable=think_var, state="readonly", width=6,
                 values=THINKING_CHOICES).pack(side="left", padx=4)
    tk.Checkbutton(a1, text="Proofing step", variable=proof_var).pack(side="left", padx=6)
    tk.Checkbutton(a1, text="Reuse finished parts", variable=reuse_var).pack(side="left", padx=6)
    tk.Checkbutton(a1, text="Keep intermediate files", variable=keep_var).pack(side="left")
    a2 = tk.Frame(adv)
    a2.pack(fill="x", pady=(3, 0))
    tk.Label(a2, text="Model:").pack(side="left")
    # Editable: pick from the list, or type any model id the gateway knows.
    model_box = ttk.Combobox(a2, textvariable=model_var, width=58,
                             values=[model_choice_label(m) for m, _ in GATEWAY_MODEL_CHOICES])
    model_box.pack(side="left", padx=(4, 0))
    model_box.bind("<<ComboboxSelected>>",
                   lambda e: _save_settings(model=model_id_from_choice(model_var.get())))
    models_btn = tk.Button(a2, text="↻", width=2)
    models_btn.pack(side="left", padx=(2, 8))
    gwtest_btn = tk.Button(a2, text="Test gateway")
    gwtest_btn.pack(side="left", padx=4)
    sheet_btn = tk.Button(a2, text="Make proofreading doc for an earlier run…")
    sheet_btn.pack(side="left", padx=4)
    a3 = tk.Frame(adv)
    a3.pack(fill="x", pady=(3, 0))
    tk.Label(a3, text="Dub Fit prompt:").pack(side="left")
    dfprompt_var = tk.StringVar(value=DUBFIT_PROMPTS.get(_ds.get("dubfit_prompt", "v2"), DUBFIT_PROMPTS["v2"])[1])
    dfprompt_box = ttk.Combobox(a3, textvariable=dfprompt_var, state="readonly", width=26,
                                values=[v[1] for v in DUBFIT_PROMPTS.values()])
    dfprompt_box.pack(side="left", padx=4)
    tk.Label(a3, text="Voice model:").pack(side="left", padx=(10, 0))
    tts_box = ttk.Combobox(a3, textvariable=tts_var, state="readonly", width=15, values=TTS_MODELS)
    tts_box.pack(side="left", padx=4)
    tk.Label(a3, text="Voice speed:").pack(side="left", padx=(10, 0))
    tk.Entry(a3, textvariable=sps_var, width=6).pack(side="left", padx=2)
    tk.Label(a3, text="syllables/sec (measured once per voice, by itself)").pack(side="left")
    measure_btn = tk.Button(a3, text="Measure again")
    measure_btn.pack(side="left", padx=6)

    def toggle_advanced():
        if adv.winfo_ismapped():
            adv.pack_forget()
            adv_btn.config(text="⚙ Advanced ▸")
        else:
            adv.pack(fill="x", padx=10, pady=(0, 4), before=log_box)
            adv_btn.config(text="⚙ Advanced ▾")
    adv_btn.config(command=toggle_advanced)
    _sync_quality()

    log_box = scrolledtext.ScrolledText(root, height=10, font=("Consolas", 9))
    log_box.pack(fill="both", expand=False, padx=10, pady=(0, 10))

    def log(msg):
        root.after(0, lambda: (log_box.insert("end", msg + "\n"), log_box.see("end")))

    def fmt(t):
        m, s = divmod(max(0.0, t), 60)
        return f"{int(m):02d}:{s:06.3f}"

    # ── Drawing ──────────────────────────────────────────────────────────────
    def clamp_view():
        dur = st["dur"]
        st["view_len"] = max(0.5, min(st["view_len"], dur if dur else 30.0))
        st["view_start"] = max(0.0, min(st["view_start"], max(0.0, dur - st["view_len"])))

    def play_pos():
        if st["playing"]:
            return min(st["dur"], st["play_from"] + (time.time() - st["play_t0"]))
        return st["cursor"]

    def update_time():
        time_lbl.config(text=f"{fmt(play_pos())} / {fmt(st['dur'])}")

    def draw():
        ax.clear()
        y, sr = st["y"], st["sr"]
        artists["play"] = None
        if y is None:
            ax.set_yticks([])
            ax.set_xticks([])
            ax.text(0.5, 0.5, "Open an audio or video file", ha="center", va="center",
                    transform=ax.transAxes, color="#94a3b8")
            canvas.draw_idle()
            hbar.set(0, 1)
            return
        clamp_view()
        v0, v1 = st["view_start"], st["view_start"] + st["view_len"]
        i0, i1 = int(v0 * sr), min(len(y), int(v1 * sr))
        chunk = y[i0:i1]
        if len(chunk) > 0:
            step = max(1, len(chunk) // 2000)
            frames = len(chunk) // step
            if frames:
                tr = chunk[:frames * step].reshape(frames, step)
                t = v0 + np.arange(frames) * step / sr
                ax.fill_between(t, tr.min(axis=1), tr.max(axis=1), color="#475569",
                                linewidth=0, zorder=2)
        visible = [(i, a, b) for i, (a, b) in enumerate(st["regions"]) if b >= v0 and a <= v1]
        for i, a, b in visible:
            ax.axvspan(a, b, color=REG_FILL, alpha=0.7, zorder=1)
            ax.axvline(a, color=REG_EDGE, linewidth=1.0, zorder=3)
            ax.axvline(b, color=REG_EDGE, linewidth=1.0, zorder=3)
            if len(visible) <= 60:
                ax.text(max(a, v0), 1.0, f" R{i + 1}", fontsize=7, color=REG_EDGE, va="bottom",
                        transform=ax.get_xaxis_transform(), clip_on=False)
        ax.axvline(st["cursor"], color="#dc2626", linewidth=1.2, zorder=4)
        artists["play"] = ax.axvline(play_pos(), color="#16a34a", linewidth=1.6, zorder=5,
                                     visible=st["playing"])
        peak = st.get("peak") or 1.0
        ax.set_xlim(v0, v1)
        ax.set_ylim(-peak * 1.05, peak * 1.05)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=8)
        canvas.draw_idle()
        if st["dur"]:
            hbar.set(v0 / st["dur"], v1 / st["dur"])
        update_time()

    def on_hbar(*args):
        if not st["dur"]:
            return
        if args[0] == "moveto":
            st["view_start"] = float(args[1]) * st["dur"]
        elif args[0] == "scroll":
            n = int(args[1])
            st["view_start"] += n * st["view_len"] * (0.9 if args[2] == "pages" else 0.1)
        draw()

    hbar.config(command=on_hbar)

    def zoom(factor, center=None):
        if st["y"] is None:
            return
        c = center if center is not None else st["view_start"] + st["view_len"] / 2
        frac = (c - st["view_start"]) / st["view_len"] if st["view_len"] else 0.5
        st["view_len"] *= factor
        clamp_view()
        st["view_start"] = c - frac * st["view_len"]
        draw()

    def fit_all():
        st["view_start"], st["view_len"] = 0.0, st["dur"] or 30.0
        draw()

    # ── Playback ─────────────────────────────────────────────────────────────
    def stop_play(keep_pos=True):
        if not st["playing"]:
            return
        pos = play_pos()
        st["playing"] = False
        try:
            sd.stop()
        except Exception:
            pass
        if keep_pos:
            st["cursor"] = pos
        play_btn.config(text="▶  Play")
        draw()

    def start_play():
        if st["y"] is None:
            return
        if sd is None:
            messagebox.showerror("Playback", "sounddevice is not installed (pip install sounddevice).")
            return
        if st["cursor"] >= st["dur"] - 0.05:
            st["cursor"] = 0.0
        try:
            sd.play(st["y"][int(st["cursor"] * st["sr"]):], st["sr"])
        except Exception as e:
            messagebox.showerror("Playback", str(e))
            return
        st.update(playing=True, play_from=st["cursor"], play_t0=time.time())
        play_btn.config(text="⏸  Pause")
        draw()
        tick()

    def toggle_play(event=None):
        if event is not None and isinstance(event.widget, (tk.Entry, tk.Spinbox, ttk.Entry)):
            return  # typing a space in a box
        stop_play() if st["playing"] else start_play()
        return "break"

    def tick():
        if not st["playing"]:
            return
        pos = play_pos()
        if pos >= st["dur"]:
            st["cursor"] = st["dur"]
            stop_play(keep_pos=False)
            st["cursor"] = 0.0
            draw()
            return
        v0, v1 = st["view_start"], st["view_start"] + st["view_len"]
        if pos > v1 or pos < v0:          # follow the playhead page by page
            st["view_start"] = pos - st["view_len"] * 0.05
            draw()
        elif artists["play"] is not None:
            artists["play"].set_xdata([pos, pos])
            artists["play"].set_visible(True)
            canvas.draw_idle()
        update_time()
        root.after(60, tick)

    def go_home():
        was = st["playing"]
        stop_play(keep_pos=False)
        st["cursor"] = 0.0
        st["view_start"] = 0.0
        draw()
        if was:
            start_play()

    # ── Editing boxes with the mouse ─────────────────────────────────────────
    def px(t):
        return ax.transData.transform((t, 0))[0]

    def edge_at(event):
        """(region index, 0=start/1=end) of the box edge under the mouse."""
        best, best_d = None, EDGE_PX + 1
        v0, v1 = st["view_start"], st["view_start"] + st["view_len"]
        for i, (a, b) in enumerate(st["regions"]):
            if b < v0 or a > v1:
                continue
            for side, t in ((0, a), (1, b)):
                d = abs(px(t) - event.x)
                if d < best_d:
                    best, best_d = (i, side), d
        return best

    # ── Undo / Redo: every change to the boxes saves the previous set ────────
    def snapshot():
        return (list(st["regions"]), st["edited"])

    def push_undo():
        st["undo"].append(snapshot())
        del st["undo"][:-200]          # keep the last 200 steps
        st["redo"].clear()
        update_undo_buttons()

    def update_undo_buttons():
        undo_btn.config(state="normal" if st["undo"] and not st["busy"] else "disabled")
        redo_btn.config(state="normal" if st["redo"] and not st["busy"] else "disabled")

    def undo(event=None):
        if isinstance(getattr(event, "widget", None), (tk.Entry, tk.Spinbox)):
            return  # let the text box use its own Ctrl+Z
        if st["drag"] is None and st["undo"] and not st["busy"]:
            st["redo"].append(snapshot())
            st["regions"], st["edited"] = st["undo"].pop()
            log("Undo.")
            show_count(); draw(); update_undo_buttons()
        return "break"

    def redo(event=None):
        if isinstance(getattr(event, "widget", None), (tk.Entry, tk.Spinbox)):
            return
        if st["drag"] is None and st["redo"] and not st["busy"]:
            st["undo"].append(snapshot())
            st["regions"], st["edited"] = st["redo"].pop()
            log("Redo.")
            show_count(); draw(); update_undo_buttons()
        return "break"

    def on_press(event):
        if st["y"] is None or event.inaxes != ax or event.xdata is None or event.button != 1:
            return
        t = max(0.0, min(event.xdata, st["dur"]))
        e = edge_at(event)
        if e is not None:              # start dragging a box edge
            st["drag"] = e
            st["drag_before"] = snapshot()
            return
        was = st["playing"]            # otherwise: just move the cursor
        stop_play(keep_pos=False)
        st["cursor"] = t
        draw()
        if was:
            start_play()

    def on_motion(event):
        if st["y"] is None:
            return
        if st["drag"] is not None and event.xdata is not None:
            i, side = st["drag"]
            r = st["regions"]
            a, b = r[i]
            t = max(0.0, min(event.xdata, st["dur"]))
            if side == 0:
                lo = r[i - 1][1] + 0.01 if i > 0 else 0.0
                a = max(lo, min(t, b - MIN_REGION))
            else:
                hi = r[i + 1][0] - 0.01 if i + 1 < len(r) else st["dur"]
                b = min(hi, max(t, a + MIN_REGION))
            r[i] = (a, b)
            draw()
            return
        if event.inaxes == ax:
            near = edge_at(event) is not None
            if near != st["hover_edge"]:
                st["hover_edge"] = near
                cw.configure(cursor="sb_h_double_arrow" if near else "crosshair")

    def on_release(event):
        if st["drag"] is not None:
            i, _ = st["drag"]
            st["drag"] = None
            before = st.pop("drag_before", None)
            if before is None or before[0] == st["regions"]:
                return                 # clicked an edge without moving it
            st["undo"].append(before)
            del st["undo"][:-200]
            st["redo"].clear()
            st["edited"] = True
            a, b = st["regions"][i]
            log(f"R{i + 1} adjusted to {fmt(a)} – {fmt(b)}.")
            show_count(); draw(); update_undo_buttons()

    canvas.mpl_connect("button_press_event", on_press)
    canvas.mpl_connect("motion_notify_event", on_motion)
    canvas.mpl_connect("button_release_event", on_release)

    def on_wheel(event):
        if st["y"] is None:
            return
        up = getattr(event, "delta", 0) > 0 or getattr(event, "num", 0) == 4
        if event.state & 0x4:   # Ctrl held → zoom around the mouse
            w = max(1, cw.winfo_width())
            frac = min(1.0, max(0.0, event.x / w))
            zoom(0.8 if up else 1.25, st["view_start"] + frac * st["view_len"])
        else:
            st["view_start"] += (-0.1 if up else 0.1) * st["view_len"]
            draw()
        return "break"

    for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        cw.bind(seq, on_wheel)

    # ── Regions panel actions ────────────────────────────────────────────────
    def set_busy(b):
        st["busy"] = b
        s = "disabled" if b else "normal"
        for w in (open_btn, reapply_btn, suggest_btn, run_btn, sheet_btn):
            w.config(state=s)
        update_undo_buttons()

    def show_count():
        r = st["regions"]
        warn = regions_warning(r, st["dur"]) if st["y"] is not None else ""
        count_lbl.config(text=f"{len(r)} region{'s' if len(r) != 1 else ''}"
                              + (" (edited)" if st["edited"] else "")
                              + ("   ⚠ too few — raise threshold" if warn else ""),
                         fg="#dc2626" if warn else ACCENT)

    def flash_count():
        """Briefly highlight the region count so a Re-Apply is visibly noticed."""
        count_lbl.config(bg="#fde68a")
        root.after(600, lambda: count_lbl.config(bg="#ede9fe"))

    def read_params():
        try:
            return float(thr_var.get()), float(hys_var.get()), int(min_var.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Regions", "Threshold, hysteresis and min silence must be numbers.")
            return None

    def reapply():
        if st["y"] is None:
            messagebox.showwarning("No audio", "Open an audio or video file first.")
            return
        p = read_params()
        if p is None:
            return
        new = detect_regions(st["y"], st["sr"], *p)
        old_n = len(st["regions"])
        changed = new != st["regions"]
        if changed:
            push_undo()                # Ctrl+Z brings the previous boxes back
        st["regions"] = new
        st["edited"] = False
        show_count()
        draw()
        # Always say what Re-Apply did, so "nothing changed" never looks broken.
        msg = (f"Re-Apply ({p[0]:g} dB / {p[1]:g} dB / {p[2]} ms): {old_n} → {len(new)} regions"
               + ("" if changed else " — no change"))
        if regions_warning(new, st["dur"]):
            msg += ("\n   ⚠ The threshold is below the background noise, so the whole "
                    "audio counts as speech and Min silence has no effect. Raise the "
                    "threshold (or click Suggest) first, then change Min silence.")
        log(msg)
        flash_count()

    def suggest():
        if st["y"] is None:
            return
        p = read_params()
        if p is None:
            return
        thr_var.set(suggest_threshold(st["y"], st["sr"], p[1], p[2]))
        reapply()
        log(f"Suggested threshold {thr_var.get():g} dB → {len(st['regions'])} regions. "
            f"Play it and check the boxes split at the pauses; adjust if needed.")

    def cleanup_temp():
        if st["temp"] and st["audio"] and not keep_var.get():
            try:
                os.remove(st["audio"])
            except OSError:
                pass
        st["temp"] = False

    def open_file():
        path = filedialog.askopenfilename(
            title="Choose English audio/video",
            filetypes=[("Audio/Video", "*.mp3 *.wav *.m4a *.aac *.flac *.ogg "
                        + " ".join("*" + e for e in VIDEO_EXTS)), ("All files", "*.*")])
        if not path:
            return
        stop_play(keep_pos=False)
        cleanup_temp()
        set_busy(True)
        file_lbl.config(text=f"Loading {os.path.basename(path)}…")

        def worker():
            try:
                audio, is_temp = prepare_audio(path)
                y, sr = librosa.load(audio, sr=None, mono=True)
            except Exception as e:
                err = str(e)
                root.after(0, lambda: (messagebox.showerror("Open", err),
                                       file_lbl.config(text="No file selected"), set_busy(False)))
                return

            def done():
                dur = len(y) / sr
                st.update(input=path, audio=audio, temp=is_temp, y=y, sr=sr, dur=dur,
                          peak=float(np.max(np.abs(y))) if len(y) else 1.0,
                          cursor=0.0, view_start=0.0, view_len=min(dur, 60.0), edited=False)
                file_lbl.config(text=f"{os.path.basename(path)}   ({fmt(dur)})")
                set_busy(False)
                p = read_params()
                st["regions"] = detect_regions(y, sr, *p) if p else []
                st["undo"].clear()
                st["redo"].clear()
                update_undo_buttons()
                show_count()
                draw()
                rs = st["regions"]
                if regions_warning(rs, dur) or not rs or max(b - a for a, b in rs) > SUGGEST_MAX_REGION_SEC:
                    log("The speech pieces were too long with the normal setting (background noise "
                        "hides the pauses), so Suggest was used automatically.")
                    suggest()
            root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    def run():
        if st["input"] is None:
            messagebox.showwarning("No file", "Open an audio or video file first.")
            return
        if not st["regions"]:
            messagebox.showwarning("No Regions", "No translation regions detected. Adjust the "
                                   "Translation Regions settings and Re-Apply first.")
            return
        warn = regions_warning(st["regions"], st["dur"])
        if warn and not messagebox.askyesno("Few regions", warn + "\n\nRun anyway?"):
            return
        problems = check_setup(mode_var.get(), proof_var.get(), gw_var.get(), prompts_key.get())
        if problems:
            messagebox.showerror("Setup", "Fix these first:\n\n• " + "\n• ".join(problems))
            return
        _save_settings(gateway=gw_var.get())
        if out_var.get().strip():
            try:
                os.makedirs(out_var.get().strip(), exist_ok=True)
            except OSError as e:
                messagebox.showerror("Output folder", f"Can't use that output folder:\n{e}")
                return
        _save_settings(out_dir=out_var.get().strip())
        set_busy(True)
        _save_settings(model=model_id_from_choice(model_var.get()))
        args = dict(mode=mode_var.get(), model=model_id_from_choice(model_var.get()),
                    thinking=think_var.get(), reuse=reuse_var.get(),
                    gateway=gw_var.get(), make_sheet=sheet_var.get(), prompts=prompts_key.get(),
                    out_dir=out_var.get().strip() or None,
                    keep_intermediate=keep_var.get(), proofing=proof_var.get(),
                    audio_path=st["audio"], regions=sorted(st["regions"]),
                    y=st["y"], sr=st["sr"])

        def worker():
            log(f"\n=== {os.path.basename(st['input'])} ===")
            try:
                run_pipeline(st["input"], log=log, **args)
            except Exception as e:
                log(f"ERROR: {e}\n{traceback.format_exc()}")
            root.after(0, lambda: set_busy(False))

        threading.Thread(target=worker, daemon=True).start()

    def sheet_for_earlier():
        if st["busy"]:
            return
        path = filedialog.askopenfilename(
            title="Choose the finished script (…_Proofed.txt)",
            initialdir=out_var.get().strip() or None,
            filetypes=[("Gujarati script", "*_Proofed.txt *_ReviewedScript.txt"), ("Text", "*.txt")])
        if not path:
            return
        problems = check_setup(mode_var.get(), False, gw_var.get())
        problems = [p for p in problems if "ELEVENLABS" not in p and "librosa" not in p]
        if problems:
            messagebox.showerror("Setup", "Fix these first:\n\n• " + "\n• ".join(problems))
            return
        set_busy(True)
        mode, model, gw = mode_var.get(), model_id_from_choice(model_var.get()), gw_var.get()

        def worker():
            log(f"\n=== Proofreading doc for {os.path.basename(path)} ===")
            try:
                doc_for_earlier_run(path, mode, model, log, gateway=gw)
            except Exception as e:
                log(f"ERROR: {e}")
            root.after(0, lambda: set_busy(False))

        threading.Thread(target=worker, daemon=True).start()

    def dubbing_text():
        path = filedialog.askopenfilename(
            title="Choose the proofread document (downloaded from Google Docs as .docx)",
            initialdir=out_var.get().strip() or None,
            filetypes=[("Word / Google Docs download", "*.docx")])
        if not path:
            return
        try:
            out, text, skipped, others = dubbing_text_from_doc(path)
        except Exception as e:
            messagebox.showerror("Gujarati for ElevenLabs", str(e))
            return
        root.clipboard_clear()
        root.clipboard_append(text)
        n = text.count("\n\n") + 1
        log(f"\nGujarati for ElevenLabs: Sadhguru, {n} paragraph(s) → {out}\n"
            f"  Copied to the clipboard — paste it into ElevenLabs with Sadhguru's voice (Ctrl+V).")
        extra = ""
        for op, sp, k in others:
            log(f"  {sp}: {k} line(s) → {op}  (paste with that speaker's voice)")
            extra += f"\n• {sp} ({k} lines):\n   {op}"
        messagebox.showinfo("Gujarati for ElevenLabs",
                            f"Sadhguru's {n} paragraphs are copied to the clipboard: paste them into "
                            f"ElevenLabs with Sadhguru's voice (Ctrl+V).\nSaved as:\n   {out}" +
                            (f"\n\nThe other speaker(s) have their own file, for their voice:{extra}" if extra else ""))

    def on_close():
        if st["busy"] and not messagebox.askyesno("Running", "The pipeline is still running. Quit anyway?"):
            return
        stop_play(keep_pos=False)
        cleanup_temp()
        root.destroy()

    open_btn.config(command=open_file)
    reapply_btn.config(command=reapply)
    suggest_btn.config(command=suggest)
    run_btn.config(command=run)

    # ── Dub Fit actions ──────────────────────────────────────────────────────
    df = {"pairs": {}}

    def df_scan(folder=None, quiet=False):
        folder = folder or dfdir_var.get().strip()
        df["pairs"] = {}
        if folder and os.path.isdir(folder):
            for d, _t in dubfit_pairs(folder):
                df["pairs"][os.path.basename(d)] = d
        names = list(df["pairs"])
        dfdoc_box.config(values=names)
        dfdoc_var.set(names[0] if names else "")
        if folder and not names and not quiet:
            log(f"Dub Fit: no proofreading .docx with its <name>_transcript.json in {folder}")

    def df_browse():
        d = filedialog.askdirectory(
            title="Folder with <name>_transcript.json and the Gujarati proofreading .docx",
            initialdir=dfdir_var.get().strip() or out_var.get().strip() or None)
        if d:
            dfdir_var.set(d)
            _save_settings(dubfit_dir=d)
            df_scan(d)

    def _voice_name():
        return voice_var.get().split("  ·  ")[0].split("  [")[0].strip()

    known = {}                        # label -> True for every voice seen (loaded or found by search)
    for v in voice_box.cget("values") or []:
        known[v] = True

    def speed_of(label):
        sp = (_load_settings().get("voice_speeds") or {}).get(
            voice_speed_key(voice_id_from_label(label), tts_var.get())) if label else None
        return sp["sps"] if sp else None

    def name_of(label):
        return label.split("  ·  ")[0].split("  [")[0].strip()

    def show_speed(_e=None):
        for var, lbl, opt in ((voice_var, voice_lbl, False), (voice2_var, voice2_lbl, True)):
            lab = var.get()
            if lab in known:
                sp = speed_of(lab)
                lbl.config(text=f"✓ speed {sp:.2f} syllables/sec" if sp else "✓ speed measured on first run")
            elif not lab:
                lbl.config(text="(empty = same voice)" if opt else "")
        sp = speed_of(voice_var.get())
        sps_var.set(f"{sp:.2f}" if sp else "")
        _save_settings(dubfit_voice=voice_var.get() if voice_var.get() in known else "",
                       dubfit_voice2=voice2_var.get() if voice2_var.get() in known else "",
                       tts_model=tts_var.get())

    def save_speed(sps, how, label=None):
        label = label or voice_var.get()
        vid = voice_id_from_label(label)
        if not vid:
            return
        allsp = _load_settings().get("voice_speeds") or {}
        allsp[voice_speed_key(vid, tts_var.get())] = {
            "name": name_of(label), "sps": round(sps, 3), "how": how, "date": time.strftime("%Y-%m-%d")}
        _save_settings(voice_speeds=allsp)
        show_speed()

    def refresh_voices():
        voices_btn.config(state="disabled")

        def work():
            try:
                vs = list_voices()
                _save_settings(voices=[list(v) for v in vs])
                labs = [voice_label(*v) for v in vs]

                def done():
                    for l in labs:
                        known[l] = True
                    voice_box.config(values=labs)
                    voice2_box.config(values=labs)
                root.after(0, done)
                log(f"Voices: {len(vs)} in your ElevenLabs account (Gujarati ones first).")
            except Exception as e:
                log(f"Voices could not be loaded: {e}")
            root.after(0, lambda: voices_btn.config(state="normal"))
        threading.Thread(target=work, daemon=True).start()

    def make_search(box, var, lbl):
        timer = {"id": None, "q": ""}

        def local(q):
            import difflib
            words = q.lower().split()
            hits = [v for v in known if all(w in name_of(v).lower() for w in words)]
            if not hits and words:                       # misspelt ("vinayk"): close names
                names = {name_of(v).lower(): v for v in known}
                close = set()
                for w in words:
                    for n in names:
                        if any(difflib.SequenceMatcher(None, w, t).ratio() >= 0.8 for t in n.split()):
                            close.add(names[n])
                hits = sorted(close, key=lambda v: -sum(
                    max((difflib.SequenceMatcher(None, w, t).ratio() for t in name_of(v).lower().split()), default=0)
                    for w in words))
            return hits

        def ask_elevenlabs(q):
            import difflib
            try:
                found = [voice_label(*v) for v in search_voices(q)]
                if not found:                            # misspelt: search again with the closest known words
                    vocab = {t for v in list(known) for t in name_of(v).lower().split() if len(t) >= 3}
                    fixed = [(difflib.get_close_matches(w, vocab, 1, 0.75) or [w])[0] for w in q.lower().split()]
                    if fixed != q.lower().split():
                        found = [voice_label(*v) for v in search_voices(" ".join(fixed))]
            except Exception:
                found = []

            def done():
                if var.get().strip() != q:
                    return                               # the user typed on
                for l in found:
                    known[l] = True
                hits = list(dict.fromkeys(found + local(q)))
                box.config(values=hits or ["(no voice found)"])
                lbl.config(text=f"{len(hits)} found · press ↓ to pick" if hits else "no voice found")
            root.after(0, done)

        def on_key(e):
            if e.keysym in ("Down", "Up", "Escape", "Tab"):
                return
            if e.keysym == "Return":
                pick(box, var)
                return
            q = var.get().strip()
            if timer["id"]:
                root.after_cancel(timer["id"])
            if not q:
                box.config(values=list(known))
                show_speed()
                return
            hits = local(q)
            box.config(values=hits)
            lbl.config(text=f"{len(hits)} found · searching all…")
            if len(q) >= 3:
                timer["id"] = root.after(500, lambda: threading.Thread(
                    target=ask_elevenlabs, args=(q,), daemon=True).start())
        box.bind("<KeyRelease>", on_key)
        box.bind("<<ComboboxSelected>>", lambda e: (box.config(values=list(known)), show_speed()))
        box.bind("<FocusOut>", lambda e: pick(box, var, only_if_one=True))

    def pick(box, var, only_if_one=False):
        """Typed text that is not a full voice name becomes the best match
        (when leaving the box: only if exactly one voice matches)."""
        t = var.get().strip()
        if not t or t in known:
            show_speed()
            return
        vals = [v for v in (box.cget("values") or []) if v in known]
        if only_if_one and len(vals) != 1:
            return
        if vals:
            var.set(vals[0])
            box.config(values=list(known))
        show_speed()

    make_search(voice_box, voice_var, voice_lbl)
    make_search(voice2_box, voice2_var, voice2_lbl)

    def measure():
        if voice_var.get() not in known:
            messagebox.showinfo("Measure", "Choose Sadhguru's voice first.")
            return
        label, model_t = voice_var.get(), tts_var.get()
        measure_btn.config(state="disabled")

        def work():
            log(f"\n=== Measuring the speed of {name_of(label)} ({model_t}): about 300 characters of ElevenLabs credit ===")
            try:
                sps = measure_voice_speed(voice_id_from_label(label), model_t, log)
                root.after(0, lambda: save_speed(sps, "measured", label))
                log(f"  {name_of(label)}: {sps:.2f} syllables/sec (saved for this voice)")
            except Exception as e:
                log(f"  Measuring failed: {e}")
            root.after(0, lambda: measure_btn.config(state="normal"))
        threading.Thread(target=work, daemon=True).start()

    def run_dubfit():
        path = df["pairs"].get(dfdoc_var.get())
        if not path:
            messagebox.showinfo("Dub Fit", "Choose a folder that has <name>_transcript.json and the "
                                           "Gujarati proofreading .docx, then pick the document.")
            return
        pick(voice_box, voice_var)
        pick(voice2_box, voice2_var)
        if voice_var.get() not in known:
            messagebox.showinfo("Dub Fit", "Choose Sadhguru's voice: type part of its name (e.g. guj) "
                                           "and pick it from the list.")
            return
        if voice2_var.get().strip() and voice2_var.get() not in known:
            messagebox.showinfo("Dub Fit", "Pick the other speaker's voice from its list (press ↓), "
                                           "or leave that box empty to use Sadhguru's voice.")
            return
        lab1 = voice_var.get()
        lab2 = voice2_var.get() if voice2_var.get() in known and voice2_var.get() != lab1 else ""
        try:                                   # a speed typed in ⚙ Advanced wins for Sadhguru's voice
            typed = float(sps_var.get().strip())
            if abs((speed_of(lab1) or 0) - typed) > 0.005:
                save_speed(typed, "typed", lab1)
        except ValueError:
            pass
        pver = next((k for k, v in DUBFIT_PROMPTS.items() if v[1] == dfprompt_var.get()), "v2")
        _save_settings(dubfit_prompt=pver)
        if not find_prompt_file(DUBFIT_PROMPTS[pver][0]):
            messagebox.showerror("Dub Fit", f"{DUBFIT_PROMPTS[pver][0]}.txt is not in the pipeline folder.")
            return
        problems = [p for p in check_setup(mode_var.get(), False)
                    if "ELEVENLABS" not in p and "librosa" not in p]
        if problems:
            messagebox.showerror("Setup", "Fix these first:\n\n• " + "\n• ".join(problems))
            return
        set_busy(True)
        dfrun_btn.config(state="disabled")
        model, thinking, tts_m = model_id_from_choice(model_var.get()), think_var.get(), tts_var.get()
        voice_desc = name_of(lab1) + (f" + {name_of(lab2)} (other speaker)" if lab2 else "") + f" ({tts_m})"

        def worker():
            log(f"\n=== Dub Fit: {os.path.basename(path)} ===")
            try:
                speeds = []
                for lab in [lab1] + ([lab2] if lab2 else []):
                    sp = speed_of(lab)
                    if not sp:
                        log(f"  First time with {name_of(lab)}: measuring how fast it speaks (once, about 300 characters)…")
                        sp = measure_voice_speed(voice_id_from_label(lab), tts_m, log)
                        root.after(0, lambda v=sp, l=lab: save_speed(v, "measured", l))
                    speeds.append(sp)
                run_dub_fit(path, speeds[0], sps_other=speeds[1] if lab2 else None, model=model,
                            voice_desc=voice_desc, log=log, thinking=thinking, prompt_ver=pver)
            except Exception as e:
                log(f"ERROR: {e}")
            root.after(0, lambda: (set_busy(False), dfrun_btn.config(state="normal")))
        threading.Thread(target=worker, daemon=True).start()

    dfbrowse_btn.config(command=df_browse)
    voices_btn.config(command=refresh_voices)
    measure_btn.config(command=measure)
    dfrun_btn.config(command=run_dubfit)
    tts_box.bind("<<ComboboxSelected>>", show_speed)
    df_scan(quiet=True)
    show_speed()
    sheet_btn.config(command=sheet_for_earlier)
    dub_btn.config(command=dubbing_text)

    def gateway_check():
        gwtest_btn.config(state="disabled")
        log("\n=== Test gateway (send this text to whoever helps you; no keys are shown) ===")

        def work():
            try:
                res = test_gateways(log)
                summary = "  ·  ".join(f"{GATEWAY_LABELS[k].split(' ')[0]}: "
                                       f"{'works' if v else 'NOT working'}" for k, v in res.items())
                log("Result: " + summary)
                root.after(0, lambda: messagebox.showinfo(
                    "Test gateway", summary + "\n\nDetails (and the reason if one fails) are in the log."))
            except Exception as e:
                log(f"Test failed: {e}")
            finally:
                root.after(0, lambda: gwtest_btn.config(state="normal"))
        threading.Thread(target=work, daemon=True).start()
    gwtest_btn.config(command=gateway_check)

    def refresh_models():
        """Add every chat model the chosen gateway offers to the dropdown."""
        models_btn.config(state="disabled")
        gw = gw_var.get()

        def work():
            try:
                live = list_gateway_models(gw)
                known = [m for m, _ in GATEWAY_MODEL_CHOICES]
                extra = [m for m in live if m not in known and "vertex_ai/" + m not in known]
                gone = [m for m in known if m not in live]
                vals = [model_choice_label(m) for m in known] + [f"{m}   — not tested" for m in extra]
                root.after(0, lambda: model_box.config(values=vals))
                log(f"Models on {GATEWAY_LABELS[gw]}: {len(live)} chat models for your key "
                    f"({len(extra)} not tested, shown at the end of the list)."
                    + (f" Not offered now: {', '.join(gone)}." if gone else ""))
            except Exception as e:
                log(f"Couldn't fetch the model list: {e}")
            finally:
                root.after(0, lambda: models_btn.config(state="normal"))
        threading.Thread(target=work, daemon=True).start()
    models_btn.config(command=refresh_models)
    play_btn.config(command=lambda: toggle_play())
    home_btn.config(command=go_home)
    zoom_in_btn.config(command=lambda: zoom(0.5))
    zoom_out_btn.config(command=lambda: zoom(2.0))
    fit_btn.config(command=fit_all)
    undo_btn.config(command=undo)
    redo_btn.config(command=redo)
    root.bind("<space>", toggle_play)
    root.bind("<Control-z>", undo)
    root.bind("<Control-y>", redo)
    root.bind("<Control-Z>", redo)     # Ctrl+Shift+Z
    root.protocol("WM_DELETE_WINDOW", on_close)

    draw()
    problems = check_setup(mode_var.get(), True, gw_var.get())
    log("Ready. Open a file, play and check the region boxes, then Run Pipeline." if not problems
        else "Setup check:\n  • " + "\n  • ".join(problems))
    if sd is None:
        log("Note: sounddevice is not installed, so Play is unavailable (pip install sounddevice).")
    root.mainloop()


def main():
    if len(sys.argv) == 1:
        run_gui()
        return
    ap = argparse.ArgumentParser(description="English audio/video → final Gujarati dubbing script")
    ap.add_argument("inputs", nargs="*", help="audio or video file(s)")
    ap.add_argument("--prompts", choices=list(PROMPT_SETS), default=PROMPT_SET,
                    help="v1 = 4 prompt layers (default); v2 = the 3 prompts in 'Prompt V2' (no Step 3)")
    ap.add_argument("--test-gateway", action="store_true",
                    help="check the gateway from this PC and say what is wrong")
    ap.add_argument("--threshold", type=float, default=TR_THR_DB, help="dBFS (default -42)")
    ap.add_argument("--hysteresis", type=float, default=TR_HYS_DB, help="dB (default 10)")
    ap.add_argument("--min-silence", type=int, default=TR_MIN_MS, help="ms (default 500)")
    ap.add_argument("--mode", choices=["OPENROUTER", "JSON", "API"], default=detect_gemini_mode())
    ap.add_argument("--model", default=None)
    ap.add_argument("--keep-intermediate", action="store_true")
    ap.add_argument("--no-proofing", action="store_true")
    ap.add_argument("--out-dir", default=None,
                    help="folder for the output files (default: next to each video)")
    ap.add_argument("--no-reuse", action="store_true",
                    help="redo everything instead of reusing the saved transcription and finished parts")
    ap.add_argument("--thinking", choices=THINKING_CHOICES, default=THINKING_MODE,
                    help="Gemini thinking on the gateway: auto (default), low, full, "
                         "high (thinks more, ~1.5x cost)")
    ap.add_argument("--gateway", choices=list(GATEWAYS), default=GATEWAY_CHOICE,
                    help=argparse.SUPPRESS)   # only "public" now (office gateway closed)
    ap.add_argument("--no-doc", "--no-sheet", dest="no_sheet", action="store_true",
                    help="don't make the <name>_Proofreading.docx document")
    ap.add_argument("--doc-only", "--sheet-only", dest="sheet_only", action="store_true",
                    help="inputs are finished <name>_Proofed.txt scripts: only make their "
                         "proofreading documents (needs <name>_transcript.json next to each)")
    ap.add_argument("--dub-text", action="store_true",
                    help="inputs are proofread documents (.docx downloaded from Google Docs): "
                         "write only Sadhguru's Gujarati text to <name>_ForDubbing.txt for ElevenLabs")
    ap.add_argument("--all-speakers", action="store_true",
                    help="with --dub-text: keep the audience lines too")
    ap.add_argument("--dubfit", action="store_true",
                    help="inputs are Gujarati proofreading documents (.docx, with <name>_transcript.json "
                         "in the same folder): fit them to Sadhguru's timing (<name>_DubFit.docx)")
    ap.add_argument("--dubfit-prompt", choices=list(DUBFIT_PROMPTS), default="v2",
                    help="with --dubfit: v2 (long scripts, default) or v1 (the original prompt)")
    ap.add_argument("--sps", type=float, help="with --dubfit: the voice's Gujarati syllables per second")
    ap.add_argument("--voice", help="ElevenLabs voice name or id (for --measure-voice, or the saved speed for --dubfit)")
    ap.add_argument("--tts-model", default=TTS_MODELS[0], choices=TTS_MODELS, help="ElevenLabs model (default eleven_v4)")
    ap.add_argument("--measure-voice", action="store_true",
                    help="measure --voice's speed (syllables/sec, about 300 characters of credit) and save it")
    a = ap.parse_args()
    if a.measure_voice or (a.dubfit and a.voice):
        vs = list_voices()
        hit = [v for v in vs if a.voice and (a.voice == v[1] or a.voice.lower() == v[0].lower())] or \
              [v for v in vs if a.voice and a.voice.lower() in v[0].lower()]
        if not hit:
            ap.error(f"voice '{a.voice}' not found in your ElevenLabs account")
        vname, vid, _l = hit[0]
        key = voice_speed_key(vid, a.tts_model)
        if a.measure_voice:
            print(f"Measuring {vname} ({a.tts_model})…")
            sps = measure_voice_speed(vid, a.tts_model)
            allsp = _load_settings().get("voice_speeds") or {}
            allsp[key] = {"name": vname, "sps": round(sps, 3), "how": "measured", "date": time.strftime("%Y-%m-%d")}
            _save_settings(voice_speeds=allsp)
            print(f"{vname}: {sps:.2f} syllables/sec (saved)")
            if not a.dubfit:
                sys.exit(0)
        saved = (_load_settings().get("voice_speeds") or {}).get(key)
        if not a.sps and saved:
            a.sps = saved["sps"]
        a.voice = f"{vname} ({a.tts_model})"
    if a.dubfit:
        if not a.sps:
            ap.error("--dubfit needs --sps N, or --voice with a measured speed")
        for f in a.inputs:
            print(f"=== Dub Fit: {os.path.basename(f)} ===")
            run_dub_fit(f, a.sps, model=a.model if hasattr(a, "model") else None,
                        voice_desc=a.voice or "", thinking=a.thinking, prompt_ver=a.dubfit_prompt)
        return
    if a.test_gateway:
        res = test_gateways()
        sys.exit(0 if all(res.values()) else 1)
    if not a.inputs:
        ap.error("give at least one input file")
    if a.dub_text:
        for f in a.inputs:
            out, text, skipped, others = dubbing_text_from_doc(f, sadhguru_only=not a.all_speakers)
            print(f"{os.path.basename(f)} → {out}  ({text.count(chr(10) * 2) + 1} paragraphs"
                  + (f", {skipped} audience line(s) left out)" if skipped else ")"))
            for op, sp, k in others:
                print(f"    {sp} ({k} lines) → {op}")
        return
    if a.sheet_only:
        bad = 0
        for f in a.inputs:
            try:
                doc_for_earlier_run(f, a.mode, a.model, gateway=a.gateway)
            except Exception as e:
                bad += 1
                print(f"ERROR ({os.path.basename(f)}): {e}")
        sys.exit(1 if bad else 0)
    problems = check_setup(a.mode, not a.no_proofing, a.gateway, a.prompts)
    if problems:
        sys.exit("Fix these first:\n  • " + "\n  • ".join(problems))
    failed = 0
    for f in a.inputs:
        print(f"\n=== {os.path.basename(f)} ===")
        try:
            run_pipeline(f, a.mode, a.model, a.keep_intermediate, not a.no_proofing,
                         thinking=a.thinking, reuse=not a.no_reuse, out_dir=a.out_dir,
                         gateway=a.gateway, make_sheet=not a.no_sheet, prompts=a.prompts,
                         thr_db=a.threshold, hys_db=a.hysteresis, min_ms=a.min_silence)
        except Exception as e:
            failed += 1
            print(f"ERROR: {e}")
            traceback.print_exc()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    main()
