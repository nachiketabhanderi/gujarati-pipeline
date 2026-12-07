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

VERTEX_LOCATION = "global"
# Gateway: retry busy/timeout errors (524 = Cloudflare gave up waiting).
GATEWAY_RETRIES = 3
GATEWAY_524_TRIES = 2        # a 524 rarely clears on retry; the part is split instead

# Gemini thinking (gateway only). Measured on a 10-minute part: full thinking
# hit Cloudflare's 524 (no word for >100 s); "low" started writing after 52 s
# with the same pause marks and comparable Gujarati.
#   auto - full thinking; a step that times out is redone with low thinking
#   low  - always low (fastest; best for long videos)
#   full - always full (may time out on long parts)
THINKING_CHOICES = ["auto", "low", "full"]
THINKING_MODE = "auto"
RETRY_HTTP_CODES = {429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529, 530}
# The gateway's server itself is down / unreachable (Cloudflare can't reach it)
GATEWAY_DOWN_CODES = {500, 502, 503, 504, 520, 521, 522, 523, 530}
GATEWAY_READ_TIMEOUT = 900   # seconds between bytes before giving up
# URL + key + model of the AI gateway come from .env (GEMINI_BASE_URL etc.).
OPENROUTER_BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://offeringschat.isha.in/")

# Two ways to reach the same gateway (chosen in the window or with --gateway):
#   public - offeringschat.isha.in, works anywhere, but Cloudflare cuts a step
#            off after ~100 s of silent thinking (524)
#   office - the internal address, no Cloudflare (no 524); office network / VPN
#            only. It needs its own key (GEMINI_OFFICE_API_KEY).
GATEWAYS = {
    "public": ("GEMINI_BASE_URL", "GEMINI_API_KEY", "https://offeringschat.isha.in/"),
    "office": ("GEMINI_OFFICE_BASE_URL", "GEMINI_OFFICE_API_KEY", "http://172.18.1.17:14005/v1"),
}
GATEWAY_LABELS = {"public": "Public (offeringschat.isha.in)",
                  "office": "Office (172.18.1.17:14005)"}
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


def _is_internal_url(url):
    """True for office addresses (10.x, 172.16-31.x, 192.168.x, localhost)."""
    import ipaddress
    host = urllib.parse.urlsplit(url).hostname or ""
    try:
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return host == "localhost"


# Office PCs often have a Windows proxy set (Internet Options). Python then
# sends 172.18.1.17 to that proxy too, which can't reach it. Internal
# addresses always go direct.
_DIRECT_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=_SSL_CTX))


def gateway_open(req, timeout):
    if _is_internal_url(req.full_url):
        return _DIRECT_OPENER.open(req, timeout=timeout)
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
            log(f"  ✗ network: can't connect to {host}:{port} — {e}. "
                + ("The address may be mistyped in .env, or IT blocks it for this PC."
                   if choice == "office" else "Check the internet connection."))
            results[choice] = False
            continue
        if proxies and _is_internal_url(url):
            log("  (the Windows proxy is skipped for this internal address)")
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
        fields=[("model_id", STT_MODEL)],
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


def subtitles_from_regions(regions, words):
    """[(start, end, text)] — exactly the subtitles build_subtitle_srt writes."""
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
    subs = []
    for (rs, re_), bucket in zip(regions, buckets):
        text = " ".join(t for t in (w.get("text", "").strip() for w in bucket) if t)
        if text:
            subs.append((rs, re_, text))
    return subs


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
            """Like _generate, but when the PUBLIC gateway is down (Cloudflare
            502/521/522/523/530, server errors, no connection) and an office
            key is set, the rest of the run moves to the Office gateway."""
            try:
                return self._generate(model, contents)
            except GatewayTimeout:
                raise
            except RuntimeError as e:
                if not self._switch_to_office(e):
                    raise
            return self._generate(model, contents)

        def _switch_to_office(self, err):
            global GATEWAY_CHOICE
            code = getattr(err, "http_code", None)
            down = code in GATEWAY_DOWN_CODES or (code is None and "connection failed" in str(err))
            if not down or GATEWAY_CHOICE != "public":
                return False
            try:
                key, url = gateway_key("office"), gateway_url("office")
            except Exception:
                return False                       # no office key in .env
            url = url.rstrip("/")
            self._url = (url if url.endswith("/v1") else url + "/v1") + "/chat/completions"
            self._key = key
            GATEWAY_CHOICE = "office"
            self.notice(f"the Public gateway is down ({str(err).splitlines()[0][:90]}) — switching to "
                        f"the Office gateway (172.18.1.17) for the rest of this run. "
                        f"(Office works only on the office network / VPN.)")
            return True

        def _generate(self, model, contents):
            """Streams the answer (SSE) so long answers keep the connection
            alive. Busy errors are retried. A Cloudflare 524 (no word for
            ~100 s while Gemini thinks) is redone with low thinking in "auto"
            mode; if that also times out, GatewayTimeout tells the pipeline to
            split the part."""
            # After one timeout in "auto", the rest of the run stays on low
            # thinking, so a long video doesn't lose ~2 min on every step.
            effort = "low" if (THINKING_MODE == "low" or self.stay_low) else None
            # The office gateway (older LiteLLM) lets Gemini think only about a
            # quarter as much by default (Step 1: ~2k thinking tokens vs ~8k on
            # the public one). "high" brings it level, so ask for it there.
            if effort is None and GATEWAY_CHOICE == "office":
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
                                 "(not a problem with your file or the pipeline; try again later "
                                 "or choose Gateway: Office)")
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
    log("Step 1/3: Translating…")
    p1 = load_prompt(PROMPT_STEP1)
    tr = client.models.generate_content(
        model=model, contents=f"{p1}\n\n=== Formatted SRT Content ===\n{formatted_srt}").text

    log("Step 2/3: Reviewing…")
    p2 = load_prompt(PROMPT_STEP2)
    rev = client.models.generate_content(
        model=model,
        contents=f"{p2}\n\nEnglish text\n{formatted_srt}\n\n{LANGUAGE} Script for Tuning\n{tr}").text

    log("Step 3/3: Punctuating…")
    p3 = load_prompt(PROMPT_STEP3)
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
    prompt = load_prompt(PROMPT_PROOF) + PROOF_OUTPUT_CONTRACT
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


def write_proofed_file(path, english, proofed, items, note=""):
    located = [i for i in items if i.get("span")]
    up = LANGUAGE.upper()
    lines = [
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


def find_finished_part(parts_dir, part_en, proofing):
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
                if _norm_text(d.get("english")) == want and (d.get("proofed") is not None or not proofing):
                    return {**d, "name": name}
            elif name.endswith(REVIEWED_SUFFIX):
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

def check_setup(mode: str, proofing: bool = True, gateway: str = None):
    """List of problems that would stop a run (empty = ready)."""
    problems = []
    if librosa is None:
        problems.append("librosa not installed (pip install librosa)")
    if not _has_secret("api.txt"):
        problems.append("ELEVENLABS_API_KEY is not set in .env")
    if mode == "OPENROUTER":
        gw = gateway or GATEWAY_CHOICE
        if gw == "office":
            if not _clean_key(os.environ.get("GEMINI_OFFICE_API_KEY", "")):
                problems.append("GEMINI_OFFICE_API_KEY is not set in .env (needed for the Office gateway)")
        else:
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
    prompts = [PROMPT_STEP1, PROMPT_STEP2, PROMPT_STEP3] + ([PROMPT_PROOF] if proofing else [])
    for p in prompts:
        if find_prompt_file(p) is None:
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
                 thinking=None, reuse=True, out_dir=None, gateway=None, make_sheet=True):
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

        global THINKING_MODE, GATEWAY_CHOICE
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
        proofed_path = base + PROOFED_SUFFIX

        # ── Long video → parts (Telugu "Long Video" rule) ───────────────────
        subs = subtitles_from_regions(regions, words)
        if not subs:
            raise ValueError("No English subtitles could be built from the regions.")
        parts = plan_parts(subs, en_dur)
        if len(parts) > 1:
            lens = ", ".join(f"{(p[-1][1] - p[0][0]) / 60:.1f}" for p in parts)
            log(f"Long video ({en_dur / 60:.1f} min) → {len(parts)} parts of {lens} min, "
                f"each cut at a pause (like the Telugu Long Video).")
            parts_dir = base + "_Parts"
            os.makedirs(parts_dir, exist_ok=True)
        if keep_intermediate:
            with open(base + ".srt", "w", encoding="utf-8") as f:
                f.write(subtitles_to_srt(subs))
        log(f"Gemini: mode {mode}, model {model_id}")

        all_en, all_punc, all_proofed, all_items, notes = [], [], [], [], []
        queue = [(f"{i:02d}", p) for i, p in enumerate(parts, 1)]
        parts_dir = base + "_Parts"
        done = 0
        while queue:
            label, part = queue.pop(0)
            multi = len(parts) > 1 or label != "01" or bool(queue)
            minutes = (part[-1][1] - part[0][0]) / 60
            tag = f"Part {label} ({minutes:.1f} min): " if multi else ""
            if multi:
                os.makedirs(parts_dir, exist_ok=True)
            pbase = (os.path.join(parts_dir, os.path.basename(base) + f"_Part{label}")
                     if multi else base)
            part_srt = subtitles_to_srt(part)
            formatted = srt_to_analysis_format(part_srt)
            part_en = " ".join(t for _, _, t in part) if multi else english
            if keep_intermediate:
                with open(pbase + "_analyzed.txt", "w", encoding="utf-8") as f:
                    f.write(formatted)
                if multi:
                    with open(pbase + ".srt", "w", encoding="utf-8") as f:
                        f.write(part_srt)
            reused = find_finished_part(parts_dir, part_en, proofing) if (reuse and multi) else None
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
            log(f"  {tag}'...' pauses after Step 3: {punc.count('...') + punc.count('…')}")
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
        reviewed_path = base + REVIEWED_SUFFIX
        with open(reviewed_path, "w", encoding="utf-8") as f:
            f.write(f"=== ENGLISH TRANSCRIPTION ===\n{english}\n\n"
                    f"=== {LANGUAGE.upper()} TRANSLATION ===\n" + join_parts(all_punc))
        last = reviewed_path
        if proofing:
            write_proofed_file(proofed_path, english, join_parts(all_proofed),
                               all_items, "; ".join(notes))
            last = proofed_path
            if len(parts) > 1:
                log(f"  All {len(parts)} parts joined → {os.path.basename(proofed_path)} "
                    f"(each part also in {os.path.basename(parts_dir)})")

        if make_sheet:
            # A document problem never costs the finished script.
            try:
                make_proof_doc(base, join_parts(all_proofed if proofing else all_punc),
                                 words, all_items, client, model_id, log,
                                 title=os.path.basename(base))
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
                if s and not re.fullmatch(r"[\d:\s–\-]+", s):     # not the row number / time
                    speaker, any_speaker = s, True
        lines = [_para_text(p).strip() for p in tcs[col].iter(qn("w:p"))]
        text = "\n".join(l for l in lines if l)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        if not text:
            continue
        if sadhguru_only and any_speaker and not _is_sadhguru(speaker):
            skipped += 1
            continue
        blocks.append(text)
    if not blocks:
        raise ValueError("No Sadhguru lines found in the ગુજરાતી column." if sadhguru_only
                         else "The ગુજરાતી column is empty.")
    return "\n\n".join(blocks), skipped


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
    return out_path, text, skipped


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
    sheet_var = tk.BooleanVar(value=bool(_load_settings().get("make_sheet", True)))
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

    # ── Options + Run + log ──────────────────────────────────────────────────
    opts = tk.Frame(root, padx=10, pady=4)
    opts.pack(fill="x")
    tk.Label(opts, text="Gemini access:").pack(side="left")
    mode_box = ttk.Combobox(opts, textvariable=mode_var, state="readonly", width=12,
                            values=["OPENROUTER", "JSON", "API"])
    mode_box.pack(side="left", padx=4)
    mode_box.bind("<<ComboboxSelected>>",
                  lambda e: model_var.set(model_choice_label(DEFAULT_MODEL[mode_var.get()])))
    tk.Checkbutton(opts, text="Proofing step", variable=proof_var).pack(side="left", padx=8)
    tk.Label(opts, text="Gemini thinking:").pack(side="left", padx=(8, 0))
    ttk.Combobox(opts, textvariable=think_var, state="readonly", width=6,
                 values=THINKING_CHOICES).pack(side="left", padx=4)
    tk.Checkbutton(opts, text="Reuse finished parts", variable=reuse_var).pack(side="left", padx=8)
    tk.Checkbutton(opts, text="Keep intermediate files", variable=keep_var).pack(side="left")

    # ── Gateway choice (remembered between runs) ─────────────────────────────
    gwrow = tk.Frame(root, padx=10)
    gwrow.pack(fill="x", pady=(2, 0))
    tk.Label(gwrow, text="Gateway:").pack(side="left")
    for key in GATEWAYS:
        tk.Radiobutton(gwrow, text=GATEWAY_LABELS[key], value=key, variable=gw_var,
                       command=lambda: _save_settings(gateway=gw_var.get())).pack(side="left", padx=6)
    gwtest_btn = tk.Button(gwrow, text="Test gateways")
    gwtest_btn.pack(side="left", padx=6)
    tk.Label(gwrow, text="Model:").pack(side="left", padx=(18, 0))
    # Editable: pick from the list, or type any model id the gateway knows.
    model_box = ttk.Combobox(gwrow, textvariable=model_var, width=62,
                             values=[model_choice_label(m) for m, _ in GATEWAY_MODEL_CHOICES])
    model_box.pack(side="left", padx=(4, 0))
    model_box.bind("<<ComboboxSelected>>",
                   lambda e: _save_settings(model=model_id_from_choice(model_var.get())))
    models_btn = tk.Button(gwrow, text="↻", width=2)
    models_btn.pack(side="left", padx=(2, 4))

    runrow = tk.Frame(root, padx=10)
    runrow.pack(fill="x", pady=6)
    run_btn = tk.Button(runrow, text="▶  Run Pipeline", bg=ACCENT, fg="white",
                        font=("Segoe UI", 10, "bold"), padx=12)
    run_btn.pack(side="left")
    tk.Checkbutton(runrow, text="Make proofreading doc (.docx for Google Docs)",
                   variable=sheet_var,
                   command=lambda: _save_settings(make_sheet=sheet_var.get())).pack(side="left", padx=12)
    sheet_btn = tk.Button(runrow, text="Make proofreading doc for an earlier run…")
    sheet_btn.pack(side="left", padx=4)
    dub_btn = tk.Button(runrow, text="📋  Gujarati for ElevenLabs (from proofread doc)…",
                        bg="#dcfce7", fg="#166534")
    dub_btn.pack(side="left", padx=(12, 0))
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
                if regions_warning(st["regions"], dur):
                    log("⚠ Few regions with the current threshold — background noise is "
                        "probably hiding the pauses. Click 'Suggest' or raise the "
                        "threshold and Re-Apply.")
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
        problems = check_setup(mode_var.get(), proof_var.get(), gw_var.get())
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
                    gateway=gw_var.get(), make_sheet=sheet_var.get(),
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
            out, text, skipped = dubbing_text_from_doc(path)
        except Exception as e:
            messagebox.showerror("Gujarati for ElevenLabs", str(e))
            return
        root.clipboard_clear()
        root.clipboard_append(text)
        n = text.count("\n\n") + 1
        left = f" ({skipped} audience line(s) left out)" if skipped else ""
        log(f"\nGujarati for ElevenLabs: {n} Sadhguru paragraph(s){left}, {len(text)} characters → {out}\n"
            f"  Also copied to the clipboard — paste it into ElevenLabs with Ctrl+V.")
        messagebox.showinfo("Gujarati for ElevenLabs",
                            f"{n} Sadhguru paragraphs copied to the clipboard{left} — "
                            f"paste into ElevenLabs with Ctrl+V.\n\nAlso saved as:\n{out}")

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
    sheet_btn.config(command=sheet_for_earlier)
    dub_btn.config(command=dubbing_text)

    def gateway_check():
        gwtest_btn.config(state="disabled")
        log("\n=== Test gateways (send this text to whoever helps you; no keys are shown) ===")

        def work():
            try:
                res = test_gateways(log)
                summary = "  ·  ".join(f"{GATEWAY_LABELS[k].split(' ')[0]}: "
                                       f"{'works' if v else 'NOT working'}" for k, v in res.items())
                log("Result: " + summary)
                root.after(0, lambda: messagebox.showinfo(
                    "Test gateways", summary + "\n\nDetails (and the reason if one fails) are in the log."))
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
    ap.add_argument("--test-gateway", action="store_true",
                    help="check the Public and Office gateways from this PC and say what is wrong")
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
                    help="Gemini thinking on the gateway: auto (default), low, full")
    ap.add_argument("--gateway", choices=list(GATEWAYS), default=GATEWAY_CHOICE,
                    help="public = offeringschat.isha.in (default); office = 172.18.1.17:14005 "
                         "(office network / VPN only)")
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
    a = ap.parse_args()
    if a.test_gateway:
        res = test_gateways()
        sys.exit(0 if all(res.values()) else 1)
    if not a.inputs:
        ap.error("give at least one input file")
    if a.dub_text:
        for f in a.inputs:
            out, text, skipped = dubbing_text_from_doc(f, sadhguru_only=not a.all_speakers)
            print(f"{os.path.basename(f)} → {out}  ({text.count(chr(10) * 2) + 1} paragraphs"
                  + (f", {skipped} audience line(s) left out)" if skipped else ")"))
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
    problems = check_setup(a.mode, not a.no_proofing, a.gateway)
    if problems:
        sys.exit("Fix these first:\n  • " + "\n  • ".join(problems))
    failed = 0
    for f in a.inputs:
        print(f"\n=== {os.path.basename(f)} ===")
        try:
            run_pipeline(f, a.mode, a.model, a.keep_intermediate, not a.no_proofing,
                         thinking=a.thinking, reuse=not a.no_reuse, out_dir=a.out_dir,
                         gateway=a.gateway, make_sheet=not a.no_sheet,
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
