"""Speech I/O for the text2hugs pipeline.

STT: OpenAI Whisper (local)
TTS: HiggsAudio v2 by Boson AI (local)
LLM prompt refinement: Ollama (local)

Dependencies (install into the environment that runs run_text2hugs.py):
  pip install openai-whisper sounddevice scipy

  # HiggsAudio v2:
  git clone https://github.com/boson-ai/higgs-audio
  cd higgs-audio && pip install -e .

  # Ollama (prompt refinement):
  curl -fsSL https://ollama.com/install.sh | sh
  ollama pull llama3.2          # or mistral, phi3, etc.
  pip install ollama
"""

import tempfile
from pathlib import Path
from typing import Optional

# Module-level cache so model weights are loaded only once per process.
_higgs_engine = None

# ── Browser recording page ────────────────────────────────────────────────────
_HTML_RECORD_PAGE = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Whisper Input</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: sans-serif;
      display: flex; flex-direction: column;
      align-items: center; justify-content: center;
      min-height: 100vh;
      background: #1a1a2e; color: #eee;
      gap: 1.2rem; padding: 2rem;
    }
    h1 { font-size: 1.6rem; }
    #btn {
      font-size: 1.4rem; padding: 0.9rem 2.2rem;
      border-radius: 2rem; border: none; cursor: pointer;
      background: #e94560; color: white;
      transition: background 0.2s;
    }
    #btn:disabled { background: #555; cursor: not-allowed; }
    #btn.recording { background: #c0392b; animation: pulse 1s infinite; }
    @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.6} }
    #status { font-size: 1.1rem; color: #a8dadc; text-align: center; }
    #transcript { font-size: 1rem; color: #f1c40f; max-width: 500px; text-align: center; }
  </style>
</head>
<body>
  <h1>&#127908; Speak your motion prompt</h1>
  <button id="btn">&#9654; Start Recording</button>
  <p id="status">Click the button and describe the motion you want to generate.</p>
  <p id="transcript"></p>
  <script>
    let mediaRecorder, chunks = [];
    const btn    = document.getElementById('btn');
    const status = document.getElementById('status');
    const trans  = document.getElementById('transcript');

    btn.onclick = async () => {
      if (mediaRecorder && mediaRecorder.state === 'recording') {
        mediaRecorder.stop();
        btn.disabled = true;
        btn.textContent = 'Uploading\u2026';
        btn.classList.remove('recording');
        return;
      }
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      } catch(e) {
        status.textContent = '\u274c Mic access denied: ' + e.message;
        return;
      }
      mediaRecorder = new MediaRecorder(stream);
      chunks = [];
      mediaRecorder.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
      mediaRecorder.onstop = async () => {
        const blob = new Blob(chunks, { type: mediaRecorder.mimeType || 'audio/webm' });
        status.textContent = 'Uploading to server\u2026';
        try {
          const resp = await fetch('/upload', {
            method: 'POST',
            body: blob,
            headers: { 'Content-Type': blob.type }
          });
          if (resp.ok) {
            status.textContent = '\u2713 Audio received! Whisper is transcribing\u2026';
          } else {
            status.textContent = '\u274c Upload failed (HTTP ' + resp.status + ')';
            btn.disabled = false;
            btn.textContent = '\u25b6 Record Again';
          }
        } catch(e) {
          status.textContent = '\u274c Network error: ' + e.message;
          btn.disabled = false;
          btn.textContent = '\u25b6 Record Again';
        }
        stream.getTracks().forEach(t => t.stop());
      };
      mediaRecorder.start();
      btn.textContent = '\u23f9 Stop & Submit';
      btn.classList.add('recording');
      status.textContent = 'Recording\u2026 click Stop when done speaking.';
      trans.textContent = '';
    };
  </script>
</body>
</html>"""


# ── STT (Whisper) ─────────────────────────────────────────────────────────────

def record_via_browser(port: int = 9876) -> Path:
    """Start a local HTTP server, serve a recording page, and wait for audio upload.

    The user opens http://<lab-pc-ip>:<port> in their local browser, records
    from their local microphone, and clicks Stop. The audio is POSTed back and
    saved to a temp file which is returned.

    Works from any remote device (AnyDesk, SSH, VPN) because the browser
    captures from the client-side microphone — no audio forwarding needed.
    """
    import http.server
    import socket
    import threading

    received = threading.Event()
    result: dict = {}

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # suppress per-request noise

        def do_GET(self):
            if self.path == '/':
                body = _HTML_RECORD_PAGE.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path == '/upload':
                length = int(self.headers.get('Content-Length', 0))
                audio_bytes = self.rfile.read(length)
                ct = self.headers.get('Content-Type', 'audio/webm')
                # Pick extension based on MIME type reported by the browser
                if 'ogg' in ct:
                    ext = '.ogg'
                elif 'wav' in ct:
                    ext = '.wav'
                else:
                    ext = '.webm'
                tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
                tmp.write(audio_bytes)
                tmp.close()
                result['path'] = Path(tmp.name)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'OK')
                received.set()
            else:
                self.send_response(404)
                self.end_headers()

    server = http.server.HTTPServer(('0.0.0.0', port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    # Show the URL the user should open on their local machine
    try:
        local_ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        local_ip = '0.0.0.0'

    print(f"\n[STT] Open this URL in your LOCAL browser (on your own device):")
    print(f"[STT]   http://{local_ip}:{port}")
    print(f"[STT] Record your motion prompt and click Stop when done.")
    print(f"[STT] Waiting for audio upload...")

    received.wait()
    server.shutdown()
    print(f"[STT] Audio received from browser.")
    return result['path']


def record_audio(
    duration: float = 8.0,
    samplerate: int = 16000,
    alsa_device: str = "plughw:0,0",
) -> Path:
    """Record from the local microphone and save to a temporary WAV file.

    Tries sounddevice first (needs PortAudio); falls back to arecord with
    the specified ALSA device (bypasses PulseAudio, which on many Linux
    systems defaults to a monitor/loopback source rather than the mic).
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav_path = Path(tmp.name)
    tmp.close()

    try:
        import sounddevice as sd
        import scipy.io.wavfile as wav

        print(f"\n[STT] Listening for {duration:.0f} seconds — speak now!")
        audio = sd.rec(
            int(duration * samplerate),
            samplerate=samplerate,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        print("[STT] Recording finished.")
        wav.write(str(wav_path), samplerate, audio)

    except (ImportError, OSError):
        # PortAudio not available — use arecord with an explicit ALSA device.
        import subprocess
        print(f"\n[STT] Listening for {duration:.0f} seconds — speak now!"
              f" (arecord, device={alsa_device})")
        subprocess.run(
            [
                "arecord",
                "-D", alsa_device,
                "-d", str(int(duration)),
                "-r", str(samplerate),
                "-c", "1",
                "-f", "S16_LE",
                str(wav_path),
            ],
            check=True,
        )
        print("[STT] Recording finished.")

    return wav_path


# Per-word compute-time record of the most recent transcribe() call, so callers
# (run_text2hugs.py) can write it to CSV without changing transcribe()'s return type.
last_stt_timing: Optional[dict] = None


def _decode_with_word_timing(model, audio_path: Path):
    """Single-window Whisper decode that records when each word's last token
    became available, in seconds of *compute* (wall-clock) since decoding began.

    Whisper's decoder is autoregressive: it emits one token per step, and a
    word is one or more tokens. A LogitFilter is called once per step, so a
    filter that stamps perf_counter() acts as a per-token stopwatch. The first
    word's time includes the encoder pass and language detection (a fixed cost);
    later words only add decoder steps.
    """
    import time

    import torch
    import whisper
    from whisper.decoding import DecodingOptions, DecodingTask, LogitFilter

    class _StepTimer(LogitFilter):
        def __init__(self):
            self.t = []

        def apply(self, logits, tokens):
            if logits.is_cuda:
                torch.cuda.synchronize()  # CUDA is async; without this the stamps are meaningless
            self.t.append(time.perf_counter())

    audio = whisper.load_audio(str(audio_path))
    mel = whisper.log_mel_spectrogram(audio, model.dims.n_mels).to(model.device)
    mel = whisper.pad_or_trim(mel, whisper.audio.N_FRAMES)

    task = DecodingTask(model, DecodingOptions(without_timestamps=True, fp16=(model.device.type == "cuda")))
    timer = _StepTimer()
    task.logit_filters.append(timer)

    if model.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = task.run(mel.unsqueeze(0))[0]
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t0

    # Group token ids into words (a token starting with a space begins a new word),
    # decoding per word so multi-byte characters split across tokens stay intact.
    tok = task.tokenizer
    words, cur_ids, cur_t = [], [], None
    for token_id, t in zip(result.tokens, timer.t):
        if cur_ids and tok.decode([token_id]).startswith(" "):
            words.append((tok.decode(cur_ids).strip(), len(cur_ids), cur_t - t0))
            cur_ids = []
        cur_ids.append(token_id)
        cur_t = t
    if cur_ids:
        words.append((tok.decode(cur_ids).strip(), len(cur_ids), cur_t - t0))

    rows, prev = [], 0.0
    for i, (w, n_tok, ready) in enumerate(words):
        rows.append({"word_idx": i, "word": w, "n_tokens": n_tok,
                     "ready_at_s": ready, "delta_s": ready - prev})
        prev = ready
    return result.text.strip(), rows, total_s


def transcribe(audio_path: Path, model_size: str = "base") -> str:
    """Transcribe an audio file with Whisper and return the text.

    Accepts any format ffmpeg can decode (wav, webm, ogg, mp3, etc.).
    Also fills ``last_stt_timing`` with per-word compute times (see
    save_stt_timing_csv). Audio longer than one 30 s window falls back to
    model.transcribe() and records only the total time.
    """
    global last_stt_timing
    import time

    import whisper

    t_load = time.perf_counter()
    print(f"[STT] Loading Whisper '{model_size}' model...")
    model = whisper.load_model(model_size)
    load_s = time.perf_counter() - t_load

    print(f"[STT] Transcribing {audio_path.name}...")
    audio_s = len(whisper.load_audio(str(audio_path))) / whisper.audio.SAMPLE_RATE
    if audio_s <= whisper.audio.CHUNK_LENGTH:
        text, rows, total_s = _decode_with_word_timing(model, audio_path)
    else:
        print(f"[STT] Audio is {audio_s:.1f}s (> {whisper.audio.CHUNK_LENGTH}s window): "
              "per-word timing unavailable, recording total time only.")
        t0 = time.perf_counter()
        text = model.transcribe(str(audio_path))["text"].strip()
        total_s, rows = time.perf_counter() - t0, []

    last_stt_timing = {
        "audio_file": audio_path.name, "model": model_size, "device": str(model.device),
        "audio_duration_s": audio_s, "model_load_s": load_s,
        "transcribe_total_s": total_s, "words": rows,
    }
    print(f"[STT] Transcription: {text!r}  ({total_s:.3f}s compute for {audio_s:.1f}s audio)")
    return text


def save_stt_timing_csv(run_dir: Path, summary_csv: Optional[Path] = None) -> Optional[Path]:
    """Write last_stt_timing to <run_dir>/stt_word_timing.csv (one row per word).

    If ``summary_csv`` is given, also append one row for this run to it, so runs
    can be compared in a single file. Returns the per-run CSV path, or None if
    there is no timing (e.g. plain --prompt input).
    """
    import csv

    t = last_stt_timing
    if not t:
        return None
    run_dir = Path(run_dir)
    out = run_dir / "stt_word_timing.csv"
    cols = ["word_idx", "word", "n_tokens", "ready_at_s", "delta_s"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in t["words"]:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    if summary_csv:
        summary_csv = Path(summary_csv)
        new = not summary_csv.exists()
        words = t["words"]
        with open(summary_csv, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run", "audio_file", "model", "device", "audio_duration_s",
                            "n_words", "model_load_s", "first_word_s",
                            "mean_next_word_s", "transcribe_total_s"])
            rest = [r["delta_s"] for r in words[1:]]
            w.writerow([run_dir.name, t["audio_file"], t["model"], t["device"],
                        round(t["audio_duration_s"], 2), len(words), round(t["model_load_s"], 3),
                        round(words[0]["ready_at_s"], 4) if words else "",
                        round(sum(rest) / len(rest), 4) if rest else "",
                        round(t["transcribe_total_s"], 4)])
    return out


def record_and_transcribe(
    duration: float = 8.0,
    samplerate: int = 16000,
    model_size: str = "base",
    alsa_device: str = "plughw:0,0",
) -> str:
    """Record from the local mic (ALSA) and return Whisper transcription."""
    wav_path = record_audio(duration=duration, samplerate=samplerate, alsa_device=alsa_device)
    try:
        return transcribe(wav_path, model_size=model_size)
    finally:
        wav_path.unlink(missing_ok=True)


def browser_record_and_transcribe(
    port: int = 9876,
    model_size: str = "base",
) -> str:
    """Capture audio from the user's remote browser and return Whisper transcription."""
    audio_path = record_via_browser(port=port)
    try:
        return transcribe(audio_path, model_size=model_size)
    finally:
        audio_path.unlink(missing_ok=True)


# ── Prompt refinement (Ollama) ───────────────────────────────────────────────

_NORMALIZE_SYSTEM = (
    "You are a prompt formatter for a 3D human motion generation model. "
    "The model only accepts prompts that start with 'a person'. "
    "Your job is to rewrite ANY user input into that format. "
    "Rules:\n"
    "- The output MUST start with exactly 'a person'\n"
    "- Strip any imperative/request prefix (show me, give me, generate, make, I want to see, can you, please, etc.)\n"
    "- Describe only the body motion, keep it under 15 words\n"
    "- Use present continuous tense (e.g. 'a person dancing', 'a person walking forward')\n"
    "- Output ONLY the rewritten prompt — no explanation, no quotes\n"
    "Examples:\n"
    "  'show me a person is dancing' → 'a person dancing'\n"
    "  'generate someone running fast' → 'a person running fast'\n"
    "  'a person jumping' → 'a person jumping'"
)

_REFINE_SYSTEM = (
    "You are a prompt engineer for a 3D human motion generation model. "
    "Your job is to rewrite raw speech transcriptions into clean, concise motion prompts. "
    "Rules:\n"
    "- Start with 'a person'\n"
    "- Describe only the body motion (no camera, no scene, no emotion backstory)\n"
    "- Keep it under 15 words\n"
    "- Remove filler words (um, uh, like, you know, so, basically)\n"
    "- Use present continuous tense (e.g. 'walking forward', 'jumping in place')\n"
    "- Output ONLY the refined prompt, nothing else"
)


# Accumulated Ollama model-load time (seconds) across normalize_prompt/refine_prompt
# calls, from the "load_duration" field of Ollama's response. ~0 if the model is
# already resident in Ollama; run_text2hugs.py resets it before stage 2.
last_llm_timing: dict = {"load_s": 0.0}


def _record_llm_load(response) -> None:
    try:
        ns = response["load_duration"]
    except (KeyError, TypeError):
        return
    last_llm_timing["load_s"] += (ns or 0) / 1e9


def normalize_prompt(
    raw_text: str,
    model: str = "llama3.2",
    host: str = "http://localhost:11434",
) -> str:
    """Normalize any user-typed prompt into the 'a person ...' format MDM expects.

    Always safe to call — falls back to the original text if Ollama is unavailable.
    Input:  'show me a person is dancing'
    Output: 'a person dancing'
    """
    try:
        import ollama
    except ImportError:
        print("[LLM] ollama not installed — skipping prompt normalization.")
        return raw_text

    try:
        client = ollama.Client(host=host)
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": _NORMALIZE_SYSTEM},
                {"role": "user", "content": raw_text},
            ],
        )
        _record_llm_load(response)
        normalized = response["message"]["content"].strip().strip('"').strip("'")
        # Hard guarantee: output must start with "a person"
        if not normalized.lower().startswith("a person"):
            normalized = "a person " + normalized
        if normalized != raw_text:
            print(f"[LLM] Input prompt:      {raw_text!r}")
            print(f"[LLM] Normalized prompt: {normalized!r}")
        return normalized
    except Exception as exc:
        print(f"[LLM] Ollama error ({exc}) — using prompt as-is.")
        return raw_text


def refine_prompt(
    raw_text: str,
    model: str = "llama3.2",
    host: str = "http://localhost:11434",
) -> str:
    """Use a local Ollama LLM to rewrite a raw Whisper transcription into a
    clean MDM motion prompt.

    Args:
        raw_text:  Raw transcription from Whisper.
        model:     Ollama model name (default: llama3.2). Run 'ollama list' to see
                   what is installed; alternatives: mistral, phi3, llama3.1.
        host:      Ollama server URL (default: http://localhost:11434).

    Returns:
        Refined prompt string, or the original text if Ollama is unavailable.
    """
    try:
        import ollama
    except ImportError:
        print("[LLM] ollama package not installed — skipping refinement.")
        print("[LLM]   pip install ollama")
        return raw_text

    try:
        client = ollama.Client(host=host)
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": _REFINE_SYSTEM},
                {"role": "user", "content": raw_text},
            ],
        )
        _record_llm_load(response)
        refined = response["message"]["content"].strip().strip('"').strip("'")
        print(f"[LLM] Raw Whisper:    {raw_text!r}")
        print(f"[LLM] Refined prompt: {refined!r}")
        return refined
    except Exception as exc:
        print(f"[LLM] Ollama error ({exc}) — using raw Whisper text.")
        return raw_text


# ── TTS (HiggsAudio v2 with espeak fallback) ─────────────────────────────────

def _speak_espeak(text: str, out_wav: "Optional[str]" = None) -> bool:
    """Speak text with espeak (lightweight fallback). Returns True on success."""
    import shutil
    import subprocess

    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if not espeak:
        return False

    print(f"[TTS] espeak: {text!r}")
    if out_wav:
        subprocess.run([espeak, "-w", out_wav, text], check=True)
        print(f"[TTS] Audio saved to: {out_wav}")
    else:
        subprocess.run([espeak, text], check=True)
    return True


def speak_text(
    text: str,
    model_path: str = "bosonai/higgs-audio-v2-generation-3B-base",
    tokenizer_path: str = "bosonai/higgs-audio-v2-tokenizer",
    out_wav: "Optional[str]" = None,
) -> None:
    """Synthesize speech and play/save it.

    Tries HiggsAudio v2 first; falls back to espeak/espeak-ng if HiggsAudio is
    not installed (espeak is always available on a standard Linux system).

    Args:
        text:           Text to speak.
        model_path:     HuggingFace model ID or local directory for HiggsAudio.
        tokenizer_path: HuggingFace tokenizer ID or local directory for HiggsAudio.
        out_wav:        If given, save the audio to this WAV path instead of playing.
    """
    global _higgs_engine

    try:
        import torch
        import torchaudio
        from boson_multimodal.data_types import ChatMLSample, Message
        from boson_multimodal.serve.serve_engine import HiggsAudioServeEngine
    except ImportError as exc:
        print(f"[TTS] HiggsAudio v2 not available ({exc}). Trying espeak fallback...")
        if not _speak_espeak(text, out_wav=out_wav):
            print("[TTS] espeak not found either. No audio output.")
            print("[TTS] Install espeak:  sudo apt install espeak-ng")
            print("[TTS] Install HiggsAudio:  git clone https://github.com/boson-ai/higgs-audio && cd higgs-audio && pip install -e .")
        return

    if _higgs_engine is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[TTS] Loading HiggsAudio v2 on {device} (first call only)...")
        _higgs_engine = HiggsAudioServeEngine(model_path, tokenizer_path, device=device)

    system_prompt = (
        "Generate audio following instruction.\n\n"
        "<|scene_desc_start|>\nAudio is recorded from a quiet room.\n<|scene_desc_end|>"
    )
    output = _higgs_engine.generate(
        chat_ml_sample=ChatMLSample(messages=[
            Message(role="system", content=system_prompt),
            Message(role="user", content=text),
        ]),
        max_new_tokens=2048,
        temperature=0.3,
        top_p=0.95,
        top_k=50,
        stop_strings=["<|end_of_text|>", "<|eot_id|>"],
    )

    audio_tensor = torch.from_numpy(output.audio)[None, :]
    print(f"[TTS] Speaking: {text!r}")

    if out_wav:
        torchaudio.save(out_wav, audio_tensor, output.sampling_rate)
        print(f"[TTS] Audio saved to: {out_wav}")
        return

    # Play back through speakers; fall back to a system player if sounddevice missing.
    try:
        import sounddevice as sd
        sd.play(output.audio, output.sampling_rate)
        sd.wait()
    except (ImportError, OSError):
        import os
        tmp_wav = tempfile.mktemp(suffix=".wav")
        torchaudio.save(tmp_wav, audio_tensor, output.sampling_rate)
        os.system(f"aplay '{tmp_wav}' 2>/dev/null || paplay '{tmp_wav}' 2>/dev/null")
        Path(tmp_wav).unlink(missing_ok=True)
