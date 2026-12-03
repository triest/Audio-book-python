"""Auto-repair of Silero sound artifacts by ASR (hum "Ммм" in place of a word, a stretched word, a swallowed piece).

After a chunk is synthesised, a long-lived whisper worker (tools/asr_worker.py in .venv_cosyvoice3) transcribes it; the transcript is aligned with
the source words (difflib). If it has defects, the chunk is re-synthesised with a tweaked SSML:
  1. the comma pause right before the damaged word is dropped (the case that fixed "курортом, но там" -> "Ммм, на том");
  2. all comma pauses of the chunk are dropped;
and the attempt with the fewest defects wins (the original stays if nothing is better). Any ASR failure leaves the chunk as it was.
ASR does not judge stress; this only finds and retries places where the text was not spoken as written.
Enabled by run_silero_rest(asr_repair=True) / --asr-repair. Env: AUDIOBOOK_ASR_PYTHON (python of the ASR venv), AUDIOBOOK_ASR_MODEL."""
import difflib
import io
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import wave
from collections import deque
from pathlib import Path

import app_paths

ROOT = app_paths.app_dir()   # next to the .py files, or next to the .exe when frozen
ASR_MODEL = os.environ.get("AUDIOBOOK_ASR_MODEL", "medium")
MODEL_URLS_SHA256 = {"medium": "345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1"}


def asr_python() -> Path:
    if os.environ.get("AUDIOBOOK_ASR_PYTHON"):
        return Path(os.environ["AUDIOBOOK_ASR_PYTHON"])
    # Source files may live in _app while the virtual environments remain
    # beside that folder in the user-facing application directory.
    candidates = [ROOT / ".venv_cosyvoice3" / "Scripts" / "python.exe",
                  ROOT.parent / ".venv_cosyvoice3" / "Scripts" / "python.exe"]
    return next((p for p in candidates if p.exists()), candidates[-1])


def asr_worker_script() -> Path:
    return app_paths.resolve_asset("tools/asr_worker.py")


def whisper_cache_file(model: str) -> Path:
    return Path.home() / ".cache" / "whisper" / f"{model}.pt"


def asr_status() -> tuple:
    """-> (state, text) for the GUI: 'ok' (medium), 'degraded' (small only), 'off' (no ASR environment)."""
    if not asr_python().exists() or not asr_worker_script().exists():
        return "off", "Проверка ASR недоступна: нет окружения .venv_cosyvoice3 (запустите install.bat)"
    if ASR_MODEL != "small" and whisper_cache_file(ASR_MODEL).exists():
        return "ok", f"Проверка ASR готова: модель {ASR_MODEL}"
    if whisper_cache_file("small").exists():
        return "degraded", (f"Проверка ASR: нет модели {ASR_MODEL}, будет small (слабее; "
                            f"tools\\fetch_whisper_model.py {ASR_MODEL} или install.bat)")
    return "off", "Проверка ASR недоступна: нет моделей whisper (запустите install.bat)"
STRETCH_S = 2.5          # one word longer than this (Whisper may also stretch a word over a pause: only a trigger for a retry)
MISSING_SEC_PER_WORD = 0.2   # a "missing" run is real only if the audio between its neighbours is shorter than this per source word
MISSING_WORDS = 8        # swallowed run of source words
_HUM_RE = re.compile(r"^(м+|э+м*|хм+|ам+|ы+|а{4,}|у{4,}|о{4,})$")
_COMMA_BREAK_RE = re.compile(r',<break time="\d+ms"/>')
_PROSODY_RE = re.compile(r"</?prosody[^>]*>")
_BREAK_BEFORE_WORD_RE = re.compile(r',<break time="\d+ms"/>(\s*)([^\s<,.!?;:—]+)')


def norm(w: str) -> str:
    return re.sub(r"[^а-я]", "", w.lower().replace("ё", "е"))


def source_words(text: str) -> list:
    import fb2_reader as f
    body = f.numbers_to_words_ru(f.strip_footnote_markers(text)) if hasattr(f, "strip_footnote_markers") else f.numbers_to_words_ru(text)
    return [w for w in (norm(x) for x in body.split()) if w]


# Longest normal pause between two neighbouring words inside a chunk, by what the source has after the first word
# (99.9th percentile over the 50 chapters of the sample book: '' 0.16, ',' 0.64, '.' 0.98, paragraph 1.6 s).
# A longer silence-or-sound that Whisper did not write down is a hum / stretched onset ("Ммм" before "на").
GAP_LIMIT_S = {"": 0.35, "c": 0.75, "s": 0.95, "p": 1.35}   # 'p': ~99.7th percentile (p99.9 is 1.6, but a hum before "На" was 1.6 s)
GAP_TYPICAL_S = {"": 0.0, "c": 0.26, "s": 0.42, "p": 0.82}   # median pause by boundary type: what a cut leaves behind


def source_boundaries(text: str):
    """-> (normalised words, kinds): kind[i] is what follows word i in the source: 'p' paragraph end, 's' sentence end,
    'c' comma / colon / dash, '' nothing. Aligned 1:1 with source_words(text)."""
    import fb2_reader as f
    body = f.numbers_to_words_ru(f.strip_footnote_markers(text)) if hasattr(f, "strip_footnote_markers") else f.numbers_to_words_ru(text)
    words, kinds = [], []
    paras = [p for p in body.split("\n") if p.strip()]
    for pi, para in enumerate(paras):
        toks = para.split()
        for ti, t in enumerate(toks):
            n = norm(t)
            if not n:
                if kinds and kinds[-1] == "" and re.search(r"[—–-]", t):
                    kinds[-1] = "c"
                continue
            last = ti == len(toks) - 1
            if last and pi < len(paras) - 1:
                k = "p"
            elif re.search(r"[.!?…][\"'»)]*$", t):
                k = "s"
            elif re.search(r"[,;:][\"'»)]*$", t):
                k = "c"
            else:
                k = ""
            words.append(n)
            kinds.append(k)
    return words, kinds


_ORD_STEMS = ("перв|втор|трет|четвёрт|четверт|пят|шест|седьм|восьм|девят|десят|одиннадцат|двенадцат|тринадцат|четырнадцат|пятнадцат|"
              "шестнадцат|семнадцат|восемнадцат|девятнадцат|двадцат|тридцат|сороков|сотн|сот|тысячн|миллионн|пятидесят|шестидесят|"
              "семидесят|восьмидесят|девяност")
_NUMERAL_RE = re.compile(
    rf"^(?:(?:{_ORD_STEMS})(?:ый|ий|ой|ого|ому|ым|ом|ая|ей|ую|ое|ые|ых|ыми|ье|ья|ьего|ьему|ьим|ьем)|"
    r"один|одна|одно|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|"
    r"четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|"
    r"семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|"
    r"тысяча|тысячи|тысяч|миллион|миллиона|миллионов|целых|целая|десятых|сотых|тысячных)$")


def _asr_without_numbers(words: list) -> list:
    """Whisper writes numbers as digits ("с 8 -м флотом", "23 минуты"), the source has them as words (and the cut-down "-м" would look
    like a hum): numerals are not compared at all - digit tokens, their "-м/-го" suffixes and numeral words are dropped on the ASR side
    (and numeral words on the source side, see chunk_defects). The sound of numerals is checked by ear, not by this detector."""
    out, dropped_digit = [], False
    for x in words:
        w = x["w"]
        if re.search(r"\d", w):
            dropped_digit = True
            continue
        if dropped_digit and w.startswith("-"):
            continue
        dropped_digit = False
        if _NUMERAL_RE.match(norm(w)):
            continue
        out.append(x)
    return out


def chunk_defects(src: list, words: list, lead_ok: bool = False, kinds: "list | None" = None,
                  vad_intervals: "list | None" = None) -> list:
    """Numerals are excluded from the comparison (see _asr_without_numbers); src_index always refers to the full `src`."""
    keep = [i for i, w in enumerate(src) if not _NUMERAL_RE.match(w)]
    if len(keep) == len(src):
        return _chunk_defects(src, _asr_without_numbers(words), lead_ok, kinds, vad_intervals=vad_intervals)
    kinds_f = [kinds[i] for i in keep] if kinds is not None and len(kinds) == len(src) else None
    out = _chunk_defects([src[i] for i in keep], _asr_without_numbers(words), lead_ok, kinds_f, keep,
                         vad_intervals=vad_intervals)
    for d in out:
        d["src_index"] = keep[min(d["src_index"], len(keep) - 1)] if keep else d["src_index"]
    return out


def asr_matches_source(src: list, words: list) -> bool:
    """True only when ASR hears the same non-numeric word sequence as the source.

    Automatic repair may change pauses or retry the same text, but an ASR guess
    must never authorize a candidate that appears to add, drop, or replace words.
    Numerals retain the existing policy: they are checked by listening, not ASR.
    """
    expected = [w for w in src if not _NUMERAL_RE.match(w)]
    actual = [norm(x["w"]) for x in _asr_without_numbers(words) if norm(x["w"])]
    return actual == expected


def _chunk_defects(src: list, words: list, lead_ok: bool = False, kinds: "list | None" = None, keep: "list | None" = None,
                   vad_intervals: "list | None" = None) -> list:
    """src — normalised source words, words — ASR items {"w","s","e"}. -> [{"kind","src_index","text"}]
    lead_ok — first chunk of a chapter: its first words (the title) are followed by a long pause that Whisper
    glues to the word ("ладно (3.3s)"), so a stretch there is not a defect.
    kinds — source_boundaries() kinds: enables the "gap" check (an unexplained long pause between two correctly
    recognised neighbouring words: the hum that Whisper did not transcribe)."""
    kept = [(norm(x["w"]), x) for x in words if norm(x["w"])]
    asr = [k for k, _ in kept]
    out = []
    sm = difflib.SequenceMatcher(None, src, asr, autojunk=False)
    to_src = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for d in range(i2 - i1):
                to_src[j1 + d] = i1 + d
            continue
        src_hum = any(_HUM_RE.match(s) for s in src[i1:i2])
        # a lone "м" in place of a word that ends in "м" ("Восьмым флотом" -> "м флотом") is Whisper cutting the word short, not a hum
        clipped = any(len(s) >= 4 and s.endswith("м") for s in src[i1:i2])
        for j in range(j1, j2):
            if _HUM_RE.match(asr[j]) and not src_hum and not (asr[j] == "м" and clipped):
                out.append({"kind": "hum", "src_index": min(i1, len(src) - 1), "text": " ".join(asr[max(j1 - 1, 0):j2 + 1]),
                            "t0": kept[j][1]["s"], "t1": kept[j][1]["e"]})
                break
        if tag in ("delete", "replace") and i2 - i1 >= MISSING_WORDS and j2 - j1 < (i2 - i1) / 2:
            # time the audio really spends between the recognised words around the gap: swallowed text leaves (almost) none,
            # a passage Whisper merely misheard (digits, names, a mangled word) is still spoken for its natural duration
            t_prev = kept[j1 - 1][1]["e"] if j1 > 0 else None
            t_next = kept[j2][1]["s"] if j2 < len(kept) else None
            if t_prev is not None and t_next is not None and t_next - t_prev >= MISSING_SEC_PER_WORD * (i2 - i1):
                continue
            out.append({"kind": "missing", "src_index": i1, "text": " ".join(src[i1:i2])[:100],
                        "t": kept[min(j1, len(kept) - 1)][1]["s"] if kept else 0.0})
    for j, (w, x) in enumerate(kept):
        if x["e"] - x["s"] > STRETCH_S and len(w) <= 14 and j in to_src and not (lead_ok and j < 4):
            out.append({"kind": "stretch", "src_index": to_src[j], "text": f"{w} ({x['e'] - x['s']:.1f}s)", "t": x["s"]})
    if kinds is not None and len(kinds) == len(src):
        for j in range(len(kept) - 1):
            if j in to_src and j + 1 in to_src and to_src[j + 1] == to_src[j] + 1:
                if keep is not None and keep[to_src[j + 1]] != keep[to_src[j]] + 1:
                    continue          # a numeral stood between these two words: the pause would include the spoken number
                a, b = kept[j][1], kept[j + 1][1]
                gap = b["s"] - a["e"]
                kind = kinds[to_src[j]]
                if lead_ok and a["e"] < TITLE_ZONE_S:      # the title lines of a chapter are followed by long pauses by design
                    continue
                if gap > GAP_LIMIT_S[kind]:
                    defect = {"kind": "gap", "src_index": to_src[j + 1], "text": f"{kept[j][0]} ({gap:.1f}s) {kept[j + 1][0]}",
                              "t0": a["e"], "t1": b["s"], "typical": GAP_TYPICAL_S[kind]}
                    if vad_intervals:
                        # VAD v6.3 helps distinguish an unexplained voiced artifact
                        # inside the gap from an actually silent pause.
                        defect["vad_spans"] = [[max(a["e"], s), min(b["s"], e)]
                                               for s, e in vad_intervals
                                               if min(b["s"], e) - max(a["e"], s) >= 0.08]
                    out.append(defect)
    for d in out:
        d.setdefault("t", d.get("t0", 0.0))      # where in the audio (seconds) the GUI should take the listener
    return out


def loud_frames(wav_bytes: bytes):
    """Boolean array, one value per 10 ms frame: is the frame loud (a voiced sound, not the silence of a planned pause)."""
    import numpy as np
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    a = np.frombuffer(raw, dtype={1: np.uint8, 2: np.int16, 4: np.int32}[sw]).reshape(-1, ch).astype(np.float64).mean(axis=1)
    a = a - a.mean()
    hop = max(int(sr * 0.01), 1)
    nfr = len(a) // hop
    if nfr < 4:
        return np.zeros(0, dtype=bool)
    rms = np.sqrt((a[: nfr * hop].reshape(nfr, hop) ** 2).mean(axis=1))
    return rms > max(float(np.percentile(rms, 95)) * 0.08, 1e-9)


def voiced_spans(wav_bytes, t0: float, t1: float, margin_s: float = 0.03, min_s: float = 0.08) -> list:
    """Sound inside the window [t0, t1] of a wav: runs of loud 10 ms frames (a hum), with margin_s kept away from the window edges
    so the neighbouring words are not clipped. Silence (the planned pause) is left alone."""
    loud = loud_frames(wav_bytes) if isinstance(wav_bytes, (bytes, bytearray)) else wav_bytes   # or a precomputed loud_frames()
    nfr = len(loud)
    if nfr < 4:
        return []
    f0, f1 = int((t0 + margin_s) / 0.01), int((t1 - margin_s) / 0.01)
    spans, start = [], None
    for i in range(max(f0, 0), min(f1, nfr)):
        if loud[i] and start is None:
            start = i
        if (not loud[i] or i == min(f1, nfr) - 1) and start is not None:
            end = i + 1 if loud[i] else i
            if (end - start) * 0.01 >= min_s:
                spans.append((start * 0.01, end * 0.01))
            start = None
    return spans


def cut_spans(wav_bytes: bytes, spans: list, fade_s: float = 0.012) -> bytes:
    """Removes the time spans [(t0, t1), ...] from a PCM wav and joins the rest with a short crossfade (no clicks)."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        params = w.getparams()
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    import numpy as np
    dt = {1: np.uint8, 2: np.int16, 4: np.int32}[sw]
    a = np.frombuffer(raw, dtype=dt).reshape(-1, ch).astype(np.float64)
    n = a.shape[0]
    cuts = sorted((max(int(t0 * sr), 0), min(int(t1 * sr), n)) for t0, t1 in spans if t1 > t0)
    fade = max(int(fade_s * sr), 1)
    parts, pos = [], 0
    for c0, c1 in cuts:
        if c0 > pos:
            parts.append(a[pos:c0])
        pos = max(pos, c1)
    parts.append(a[pos:])
    out = parts[0]
    for nxt in parts[1:]:
        k = min(fade, len(out), len(nxt))
        if k > 0:
            ramp = np.linspace(0.0, 1.0, k)[:, None]
            blend = out[-k:] * (1.0 - ramp) + nxt[:k] * ramp
            out = np.concatenate([out[:-k], blend, nxt[k:]])
        else:
            out = np.concatenate([out, nxt])
    info = np.iinfo(dt)
    pcm = np.clip(np.rint(out), info.min, info.max).astype(dt).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams(params)
        w.writeframes(pcm)
    return buf.getvalue()


def join_wavs(parts: list, gap_ms: int = 270) -> bytes:
    """Joins PCM wavs of the same format with gap_ms of silence between them."""
    frames, params = [], None
    for b in parts:
        with wave.open(io.BytesIO(b), "rb") as w:
            params = params or w.getparams()
            frames.append(w.readframes(w.getnframes()))
    silence = bytes(int(params.framerate * gap_ms / 1000) * params.sampwidth * params.nchannels)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setparams(params)
        w.writeframes(silence.join(frames))
    return buf.getvalue()


class SplitSsml(list):
    """SSML documents to be synthesised as separate requests and joined (gap_ms of silence between them)."""
    gap_ms = 270


_TAG_RE = re.compile(r"<(/?)([a-zA-Z]+)([^>]*?)(/?)>")
_TOKEN_RE = re.compile(r"<[^>]+>|[^<\s]+")


def split_before_word(ssml: str, src: list, src_index: int):
    """Splits the SSML at the start of the sentence that holds the src_index-th source word, re-opening the same enclosing tags
    (speak/p/prosody) in the second part. Returns a SplitSsml, or the unchanged ssml when the word is in the first sentence
    or cannot be located (then the attempt is simply a repeat)."""
    if not (0 <= src_index < len(src)):
        return ssml
    target = src[src_index]
    k = src[:src_index].count(target)
    pos, seen = None, 0
    for m in _TOKEN_RE.finditer(ssml):
        tok = m.group(0)
        if tok.startswith("<") or norm(tok) != target:
            continue
        if seen == k:
            pos = m.start()
            break
        seen += 1
    if pos is None:
        return ssml
    s_open = ssml.rfind("<s>", 0, pos)
    if s_open <= 0:
        return ssml
    head_raw, tail_raw = ssml[:s_open], ssml[s_open:]
    stack = []
    for m in _TAG_RE.finditer(head_raw):
        closing, name, _attrs, selfclosing = m.groups()
        if selfclosing or name == "break":
            continue
        if closing:
            if stack and stack[-1][0] == name:
                stack.pop()
        else:
            stack.append((name, m.group(0)))
    gap = 270
    tm = re.search(r'<break time="(\d+)ms"/>\s*$', head_raw)
    if tm:
        gap = int(tm.group(1))
        head_raw = head_raw[:tm.start()]
    head = head_raw + "".join("</%s>" % n for n, _ in reversed(stack))
    tail = "".join(t for _, t in stack) + tail_raw
    if "<s>" not in head or "<s>" not in tail:
        return ssml
    out = SplitSsml([head, tail])
    out.gap_ms = gap
    return out


_RATE_RE = re.compile(r'rate="(\d+)%"')


def nudge_rate(ssml: str, delta: int = 5) -> str:
    """A small change of the speaking rate: a different input for the model, the same text."""
    if "<prosody" in ssml:
        return _RATE_RE.sub(lambda m: 'rate="%d%%"' % (int(m.group(1)) + delta), ssml)
    return ssml.replace("<p>", '<p><prosody rate="%d%%">' % (100 + delta), 1).replace("</p>", "</prosody></p>", 1) if "<p>" in ssml else ssml


def tweaks_for(defects: list, src: list):
    """Ordered list of (name, function ssml -> ssml)."""
    targets = {src[d["src_index"]] for d in defects if 0 <= d["src_index"] < len(src)}

    def drop_before_targets(ssml: str) -> str:
        def sub(m):
            return "," + m.group(1) + m.group(2) if norm(m.group(2)) in targets else m.group(0)
        return _BREAK_BEFORE_WORD_RE.sub(sub, ssml)

    def drop_all_commas(ssml: str) -> str:
        return _COMMA_BREAK_RE.sub(",", ssml)

    def drop_prosody(ssml: str) -> str:
        # smart-emotion <prosody rate pitch> shifts can make Silero hum at the start of a word
        return _PROSODY_RE.sub("", ssml)

    first = next((d["src_index"] for d in defects if 0 <= d["src_index"] < len(src)), -1)

    def split_sentence(ssml: str):
        return split_before_word(ssml, src, first)

    return [("drop pause before the damaged word", drop_before_targets),
            ("synthesise the damaged sentence separately", split_sentence),
            ("speaking rate -5", lambda t: nudge_rate(t, -5)),
            ("drop all comma pauses", drop_all_commas),
            ("drop emotion prosody", lambda t: drop_prosody(t)),
            ("drop emotion prosody and all comma pauses", lambda t: drop_all_commas(drop_prosody(t))),
            ("speaking rate +5", lambda t: nudge_rate(t, 5))]


TITLE_ZONE_S = 14.0   # the chapter title at the start of a chapter is read once but stands twice in the text: no verdicts there


CHAPTER_SCAN_MODEL = "small"   # whole-chapter transcripts: small is stable on 25-minute files and is what GAP_LIMIT_S was calibrated on;
                               # medium skips pieces of text there (27 false "missing" runs in one chapter). Per-chunk checks use medium.


def scan_chapter(worker, wav_path, text: str) -> list:
    """Whole-chapter ASR check of a finished chapter file: -> defects (see chunk_defects) with "t" = seconds from the start.
    The chapter-level transcript records a hum as a word much more reliably than the transcript of a single chunk."""
    src, kinds = source_boundaries(text)
    try:
        with wave.open(str(wav_path), "rb") as w:
            frames, rate, channels, width = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
            if frames <= 0 or rate <= 0 or channels <= 0 or width not in (1, 2, 4):
                return [{"kind": "invalid_audio", "t": 0.0, "text": "Пустой WAV или неподдерживаемый PCM-формат"}]
            seconds = frames / float(rate)
            import numpy as np
            peak = 0.0
            clipped = total = 0
            silent_frames = longest_silence = silence_run = processed_frames = 0
            silence_start = longest_silence_start = 0.0
            hop = max(1, rate // 10)  # 100 ms windows
            left = frames
            while left:
                count = min(left, rate * 10)
                raw = w.readframes(count)
                dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
                samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
                if width == 1:
                    samples = (samples - 128.0) / 128.0
                else:
                    samples /= float(2 ** (8 * width - 1))
                if channels > 1:
                    samples = samples[:len(samples) // channels * channels].reshape(-1, channels).mean(axis=1)
                if len(samples):
                    peak = max(peak, float(np.max(np.abs(samples))))
                    clipped += int(np.count_nonzero(np.abs(samples) >= 0.999))
                    total += len(samples)
                    usable = len(samples) // hop * hop
                    if usable:
                        rms = np.sqrt(np.mean(samples[:usable].reshape(-1, hop) ** 2, axis=1))
                        for window_no, is_quiet in enumerate(rms < 0.005):
                            if is_quiet:
                                if silence_run == 0:
                                    silence_start = processed_frames / float(rate) + window_no / 10.0
                                silence_run += 1
                                silent_frames += 1
                                if silence_run > longest_silence:
                                    longest_silence = silence_run
                                    longest_silence_start = silence_start
                            else:
                                silence_run = 0
                    processed_frames += count
                left -= count
    except (OSError, EOFError, wave.Error, ValueError) as exc:
        return [{"kind": "invalid_audio", "t": 0.0, "text": f"Не удалось прочитать WAV: {exc}"}]

    audio_flags = []
    silence_share = silent_frames / max(total / hop, 1)
    if peak < 0.005 or (seconds >= 10 and silence_share >= 0.8):
        audio_flags.append({"kind": "silent_audio", "t": 0.0, "text": "В файле почти нет звука"})
    if longest_silence >= 300:  # 30 s; excludes ordinary pauses and scene breaks
        audio_flags.append({"kind": "long_silence", "t": longest_silence_start,
                            "text": f"Найдена тишина длиной около {longest_silence / 10:.0f} с"})
    if total and clipped / total >= 0.001:
        audio_flags.append({"kind": "clipping", "t": 0.0,
                            "text": f"Возможное цифровое перегружение: {clipped} отсчётов у предела"})
    if peak < 0.005 or (seconds >= 10 and silence_share >= 0.8):
        return audio_flags
    # small decodes ~8 s per minute of audio (a 45-minute chapter: 376 s) - far over the 180 s of a single chunk
    words = worker.transcribe(str(wav_path), timeout=300.0 + seconds * 0.6)
    defects = chunk_defects(src, words, lead_ok=True, kinds=kinds)

    # Keep a conservative chapter-level review queue for substantial text
    # mismatches that are too short to trigger chunk auto-repair. Require both
    # a multiword gap and insufficient audio time so ordinary ASR spelling or
    # inflection errors do not look like swallowed speech.
    src_keep = [i for i, word in enumerate(src) if not _NUMERAL_RE.match(word)]
    src_check = [src[i] for i in src_keep]
    asr_check = _asr_without_numbers(words)
    asr_check = [x for x in asr_check if norm(x.get("w", ""))]
    sm = difflib.SequenceMatcher(None, src_check, [norm(x["w"]) for x in asr_check], autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        missing_count = i2 - i1
        if tag in ("delete", "replace") and 3 <= missing_count < MISSING_WORDS:
            t_prev = asr_check[j1 - 1]["e"] if j1 > 0 else None
            t_next = asr_check[j2]["s"] if j2 < len(asr_check) else None
            if (t_prev is not None and t_next is not None
                    and t_next - t_prev < MISSING_SEC_PER_WORD * missing_count
                    and t_next > TITLE_ZONE_S):
                expected = " ".join(src_check[i1:i2])[:120]
                heard = " ".join(norm(x["w"]) for x in asr_check[j1:j2])[:80]
                defects.append({"kind": "alignment", "t": round(float(t_next), 2),
                                "text": f"Ожидалось: {expected}; распознано: {heard or 'ничего'}"})
        elif tag == "insert" and j2 > j1:
            inserted = [norm(x["w"]) for x in asr_check[j1:j2]]
            repeated_word = ((j1 > 0 and inserted[0] == norm(asr_check[j1 - 1]["w"]))
                             or (j2 < len(asr_check) and inserted[-1] == norm(asr_check[j2]["w"])))
            if len(inserted) >= 3 or repeated_word:
                t = float(asr_check[j1]["s"])
                if t > TITLE_ZONE_S:
                    expected = " ".join(src_check[max(0, i1 - 3):i1 + 3])[:120]
                    defects.append({"kind": "alignment", "t": round(t, 2),
                                    "text": f"Лишнее/повтор в распознавании: {' '.join(inserted)[:80]}; "
                                            f"окрестность текста: {expected}"})

    def real(d):
        if d["kind"] == "gap" and kinds[d["src_index"]] == "p" and d["t1"] - d["t0"] < 1.6:
            return False   # paragraph pause up to the 99.9th percentile (1.6 s) is normal: chunk joins add silence the chunk check never sees
        return d.get("t", 0.0) > TITLE_ZONE_S or d["kind"] == "hum"
    return audio_flags + [d for d in defects if real(d)]


def cut_clip(wav_path, t: float, before: float = 3.0, after: float = 4.0, dst: "str | None" = None) -> str:
    """A short wav around the second t of a chapter file (for «listen to this place»); returns the path."""
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        w.setpos(max(int((t - before) * sr), 0))
        frames = w.readframes(int((before + after) * sr))
        params = w.getparams()
    if dst is None:
        fd, dst = tempfile.mkstemp(suffix=".wav", prefix="asr_clip_")
        os.close(fd)
    with wave.open(dst, "wb") as o:
        o.setparams(params)
        o.writeframes(frames)
    return dst


class AsrWorker:
    def __init__(self, log=print, python: "str | None" = None, model: "str | None" = None):
        self.log = log
        self.model = model        # None -> AUDIOBOOK_ASR_MODEL / medium (tools/asr_worker.py decides, falls back to small)
        self.proc = None
        self._q: "queue.Queue[str]" = queue.Queue()
        self._python = python or str(asr_python())
        self.ok = False
        self._stderr_tail = deque(maxlen=40)

    def start(self, timeout: float = 300.0) -> bool:
        worker = asr_worker_script()
        if not Path(self._python).exists() or not worker.exists():
            self.log(f"asr_repair: ASR-окружение не найдено ({self._python}) — автопочинка отключена.")
            return False
        try:
            env = dict(os.environ)
            env["AUDIOBOOK_PARENT_PID"] = str(os.getpid())
            if self.model:
                env["AUDIOBOOK_ASR_MODEL"] = self.model
            self.proc = subprocess.Popen([self._python, str(worker)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as e:
            self.log(f"asr_repair: не удалось запустить ASR ({e}) — автопочинка отключена.")
            return False
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        try:
            line = self._q.get(timeout=timeout)
        except queue.Empty:
            line = ""
        self.ok = line == "@@ready"
        if not self.ok:
            code = self.proc.poll() if self.proc else None
            detail = "\n".join(self._stderr_tail).strip()
            status = f"код завершения {code}" if code is not None else f"таймаут {timeout:g} с"
            suffix = f"\n{detail}" if detail else "\nstderr пуст; проверьте таймаут загрузки модели или зависание импорта."
            self.log(f"asr_repair: ASR не сообщил о готовности ({status}); автопочинка отключена.{suffix}")
            self.close()
        return self.ok

    def _read_stderr(self):
        try:
            for line in self.proc.stderr:
                line = line.rstrip()
                if line:
                    self._stderr_tail.append(line)
        except Exception:  # noqa: BLE001
            pass

    def _read(self):
        try:
            for line in self.proc.stdout:
                if line.startswith("@@"):
                    self._q.put(line.rstrip("\n"))
        except Exception:  # noqa: BLE001
            pass
        finally:
            self._q.put("@@eof")

    def transcribe(self, wav_path: str, timeout: float = 180.0, include_vad: bool = False) -> list:
        self.proc.stdin.write(json.dumps({"wav": wav_path}) + "\n")
        self.proc.stdin.flush()
        line = self._q.get(timeout=timeout)
        if line == "@@eof":
            self.ok = False
            raise RuntimeError("ASR-процесс завершился")
        data = json.loads(line[2:])
        if "error" in data:
            raise RuntimeError(data["error"])
        return (data["words"], data.get("vad", [])) if include_vad else data["words"]

    def close(self):
        self.ok = False
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self.proc.kill()


# Один worker надёжнее на Windows: параллельный импорт torch двумя процессами
# может зависнуть до @@ready и GUI отключит автопочинку. Параллельность можно
# вернуть через AUDIOBOOK_ASR_WORKERS=2 на машине с достаточным запасом RAM/VRAM.
ASR_WORKERS = max(1, int(os.environ.get("AUDIOBOOK_ASR_WORKERS", "1")))


class AsrRepair:
    """Checks chunks with ASR and re-synthesises the damaged ones. Several workers (processes) and a thread pool let the check of chunk N run
    while chunk N+1 is being synthesised (submit()); check_and_fix() is the same thing done synchronously."""

    def __init__(self, outdir: Path, log=print, max_attempts: int = 4, workers: int = ASR_WORKERS):
        from concurrent.futures import ThreadPoolExecutor
        self.log = log
        self.max_attempts = max_attempts
        self.report = Path(outdir) / "asr_repairs.jsonl"
        # Learn which SSML variant has actually helped this book across runs.
        # A few observations are not enough to reorder the safe default ladder.
        self._wins = {}
        try:
            for line in self.report.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                winner = row.get("winner")
                if winner and len(row.get("after", [])) < len(row.get("before", [])):
                    for kind in {d.get("kind", "unknown") for d in row.get("before", [])}:
                        self._wins[(kind, winner)] = self._wins.get((kind, winner), 0) + 1
        except (OSError, ValueError):
            pass
        self.stats = {"checked": 0, "defective": 0, "fixed": 0, "kept_defect": 0}
        self._lock = threading.Lock()
        self.workers: list[AsrWorker] = []
        self.ok = False
        self._closed = False
        self._not_ready_logged = False
        self._free: "queue.Queue[AsrWorker]" = queue.Queue()
        self._pool = ThreadPoolExecutor(max_workers=max(workers, 1))

        def boot():
            # Whisper's first torch import/model load can take several
            # minutes. Keep it off the chapter path so Silero starts speaking
            # immediately; chunks synthesized before @@ready simply skip
            # their optional ASR repair.
            for _ in range(max(workers, 1)):
                worker = AsrWorker(log=log)
                # Whisper's first CUDA import/model load can exceed five
                # minutes on Windows; do not abandon repair during warm-up.
                if not worker.start(timeout=900.0):
                    continue
                with self._lock:
                    if self._closed:
                        worker.close()
                        return
                    self.workers.append(worker)
                    self._free.put(worker)
                    self.ok = True
                self.log("asr_repair: Whisper готов; проверка следующих фрагментов включена.")

        self._boot_thread = threading.Thread(
            target=boot, name="asr-repair-warmup", daemon=True
        )
        self._boot_thread.start()

    @property
    def parallelism(self) -> int:
        return len(self.workers)

    def submit(self, plain_chunk: str, wav_bytes: bytes, resynth, tag: str = "", first_chunk: bool = False):
        """Starts check_and_fix in the background -> Future of the (possibly repaired) wav bytes; it never raises."""
        if not self.ok or self._closed:
            if not self._not_ready_logged:
                self._not_ready_logged = True
                self.log("asr_repair: Whisper ещё загружается; первые фрагменты озвучиваются без перепроверки.")
            return wav_bytes
        return self._pool.submit(self.check_and_fix, plain_chunk, wav_bytes, resynth, tag, first_chunk)

    def _bump(self, key: str, n: int = 1):
        with self._lock:
            self.stats[key] += n

    def _defects(self, src, kinds, wav_bytes, lead_ok: bool = False, words_out=None) -> list:
        fd, tmp = tempfile.mkstemp(suffix=".wav")
        worker = self._free.get()
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(wav_bytes)
            # On Windows the ASR subprocess can observe a just-created temp
            # file a moment later than the parent process. Retry once by
            # rewriting the file instead of silently skipping the check.
            for attempt in range(2):
                try:
                    words, vad_intervals = worker.transcribe(tmp, include_vad=True)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 0 and "FileNotFoundError" in str(e):
                        with open(tmp, "wb") as fh:
                            fh.write(wav_bytes)
                        continue
                    raise
            if words_out is not None:
                words_out.extend(words)
            return chunk_defects(src, words, lead_ok=lead_ok, kinds=kinds, vad_intervals=vad_intervals)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
            # Return the worker only after the request's temp file is gone;
            # this avoids a second concurrent request racing with cleanup.
            self._free.put(worker)

    def check_and_fix(self, plain_chunk: str, wav_bytes: bytes, resynth, tag: str = "", first_chunk: bool = False) -> bytes:
        """resynth(tweak) -> new wav bytes, tweak: function ssml -> ssml. Returns the best wav (the original if nothing is better or ASR fails)."""
        if not self.ok:
            return wav_bytes
        try:
            src, kinds = source_boundaries(plain_chunk)
            if len(src) < 3:
                return wav_bytes
            self._bump("checked")
            base = self._defects(src, kinds, wav_bytes, first_chunk)
            if not base:
                return wav_bytes
            self._bump("defective")
            best, best_defects, tried, seen = wav_bytes, base, [], {}
            tweaks = tweaks_for(base, src)
            default_order = {name: i for i, (name, _) in enumerate(tweaks)}
            kinds = {d.get("kind", "unknown") for d in base}
            if len(kinds) == 1:
                kind = next(iter(kinds))
                wins = {name: self._wins.get((kind, name), 0) for name, _ in tweaks}
                if max(wins.values(), default=0) >= 3:
                    tweaks.sort(key=lambda item: (-wins[item[0]], default_order[item[0]]))
            for attempt_no, (name, fn) in enumerate(tweaks[: self.max_attempts], 1):
                self.log(f"asr_repair {tag}: итерация {attempt_no}/{self.max_attempts} — «{name}»")
                def capture(ssml, fn=fn):
                    seen.setdefault("ssml", ssml)
                    return fn(ssml)
                try:
                    cand = resynth(capture)
                    candidate_words = []
                    d = self._defects(src, kinds, cand, first_chunk, words_out=candidate_words)
                except Exception as e:  # noqa: BLE001
                    self.log(f"asr_repair {tag}: попытка «{name}» не удалась ({e})")
                    continue
                faithful = asr_matches_source(src, candidate_words)
                tried.append({"tweak": name, "defects": len(d), "source_words_match": faithful})
                if not faithful:
                    self.log(f"asr_repair {tag}: вариант «{name}» отклонён — распознавание не подтвердило исходную последовательность слов.")
                    continue
                if len(d) < len(best_defects):
                    best, best_defects = cand, d
                if not best_defects:
                    break
            has_number_words = any(_NUMERAL_RE.match(w) for w in src)
            cut_from = ([] if has_number_words else
                        [d for d in best_defects if d["kind"] in ("hum", "gap") and "t0" in d])
            if has_number_words and any(d["kind"] in ("hum", "gap") and "t0" in d for d in best_defects):
                self.log(f"asr_repair {tag}: не вырезаю звук из фрагмента с числительными — Whisper не проверяет их целиком.")
            if cut_from:
                # last resort: cut the hum out of the best candidate (a transcribed hum: its own words; an untranscribed one:
                # the loud runs inside the unexplained pause), kept only if ASR confirms it is better
                try:
                    spans = []
                    for d in cut_from:
                        if d["kind"] == "hum":
                            spans.append((d["t0"], d["t1"]))
                        elif d.get("vad_spans"):
                            spans += [tuple(x) for x in d["vad_spans"]]
                        else:
                            spans += voiced_spans(best, d["t0"], d["t1"])
                    if not spans:
                        raise ValueError("нет звонких участков для вырезания")
                    cut = cut_spans(best, spans)
                    cut_words = []
                    dc = self._defects(src, kinds, cut, first_chunk, words_out=cut_words)
                    faithful = asr_matches_source(src, cut_words)
                    tried.append({"tweak": "cut the hum out of the audio", "defects": len(dc), "source_words_match": faithful})
                    if faithful and len(dc) < len(best_defects):
                        best, best_defects = cut, dc
                except Exception as e:  # noqa: BLE001
                    self.log(f"asr_repair {tag}: вырезание гула не удалось ({e})")
            self._bump("fixed" if len(best_defects) < len(base) else "kept_defect")
            winner = next((item["tweak"] for item in tried
                           if item["defects"] == len(best_defects)
                           and item.get("source_words_match", False)
                           and len(best_defects) < len(base)), None)
            what = "; ".join(d["kind"] + ": " + d["text"] for d in base[:3])
            self.log(f"asr_repair {tag}: дефектов {len(base)} -> {len(best_defects)} ({what})")
            with self._lock, open(self.report, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"tag": tag, "before": base, "after": best_defects, "tried": tried, "winner": winner,
                                     "text": plain_chunk[:120], "ssml": seen.get("ssml", "")}, ensure_ascii=False) + "\n")
            if winner and len(kinds) == 1:
                key = (next(iter(kinds)), winner)
                self._wins[key] = self._wins.get(key, 0) + 1
            return best
        except queue.Empty:
            self.log(f"asr_repair {tag}: проверка пропущена (таймаут ответа ASR-worker)")
            return wav_bytes
        except Exception as e:  # noqa: BLE001
            self.log(f"asr_repair {tag}: проверка пропущена ({type(e).__name__}: {e})")
            return wav_bytes

    def chapter_done(self, idx) -> str:
        """One-line summary of what the check did in the chapter that has just been written (also written to the log)."""
        cur = dict(self.stats)
        prev = getattr(self, "_chapter_prev", {k: 0 for k in cur})
        self._chapter_prev = cur
        d = {k: cur[k] - prev.get(k, 0) for k in cur}
        line = (f"ASR-проверка гл.{idx}: кусков {d['checked']}, с дефектом {d['defective']}, "
                f"исправлено {d['fixed']}, осталось {d['kept_defect']}")
        self.log(line)
        return line

    def close(self):
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=True)
        for w in self.workers:
            w.close()
        if self.ok:
            self.log(f"asr_repair: проверено {self.stats['checked']}, с дефектом {self.stats['defective']}, "
                     f"исправлено {self.stats['fixed']}, осталось с дефектом {self.stats['kept_defect']}.")
