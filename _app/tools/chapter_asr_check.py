r"""ASR check of FINISHED chapters (faster-whisper, installed by install.bat). Run from the project root:

  .venv\Scripts\python.exe tools\chapter_asr_check.py audiobook_output5 28 45
  .venv\Scripts\python.exe tools\chapter_asr_check.py audiobook_output5 28 45 --watch одержат,ввергла --model large-v3

Chapter number N = "Глава N" of the book (preface = 0); the file is NNN_*.wav with NNN = N + 1 (as the synthesis names it).
Per chapter: transcript with word timestamps (cached next to the wav in <outdir>\_asr\chN.json), coverage / WER / CER against the
source text (numbers -> words, footnote markers stripped, the same as the synthesis input), missing and extra runs >= 6 words,
a loop ratio, and the places of the --watch words with a short clip around each (<outdir>\_asr\clips\) for a quick listen.
ASR does NOT judge stress (it normalises words): it proves the text was spoken whole; stress is confirmed by ear only."""
import argparse
import difflib
import json
import re
import statistics
import sys
import wave
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CER_LIMIT = 0.05
LOOP_LIMIT = 3.0
norm = lambda w: re.sub(r"[^а-я]", "", w.lower().replace("ё", "е"))


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def repeated_phrase(asr, n=12, max_gap=160):
    """Return a repeated word run, or None.

    Compression ratio is useful as a diagnostic, but it is not proof of a
    TTS loop: Russian prose with many short words can compress very well.
    Require the same sequence of words to occur twice before flagging it.
    """
    if len(asr) < n * 2:
        return None
    seen = {}
    for i in range(len(asr) - n + 1):
        key = tuple(asr[i:i + n])
        if key in seen and n <= i - seen[key] <= max_gap:
            return " ".join(key)
        seen[key] = i
    return None


def compare(src, asr):
    """Word alignment of the source text against the ASR words -> metrics dict."""
    sm = difflib.SequenceMatcher(None, src, asr, autojunk=False)
    matched = sum(b.size for b in sm.get_matching_blocks())
    w_err = c_err = 0
    missing, extra = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        w_err += max(i2 - i1, j2 - j1)
        c_err += lev(" ".join(src[i1:i2]), " ".join(asr[j1:j2]))
        if tag in ("delete", "replace") and i2 - i1 >= 6 and j2 - j1 < (i2 - i1) / 2:
            missing.append((i1, i2))
        if tag in ("insert", "replace") and j2 - j1 >= 6 and i2 - i1 < (j2 - j1) / 2:
            extra.append((j1, j2))
    n_chars = sum(len(w) for w in src) + max(len(src) - 1, 0)
    best = 0.0
    for i in range(0, max(len(asr) - 60, 0) + 1, 30):
        t = " ".join(asr[i:i + 60]).encode("utf-8")
        if len(t) > 100:
            best = max(best, len(t) / len(zlib.compress(t, 9)))
    cer = c_err / max(n_chars, 1)
    repeated = repeated_phrase(asr)
    # A single long diff with a low CER is commonly a numeric/abbreviation
    # alignment difference (for example, ``ЛАК-1906`` versus its spoken form).
    # Keep it in the report for review, but do not start another synthesis loop
    # unless the chapter has broader corruption or several missing runs.
    number_words = {
        "ноль", "один", "одна", "две", "два", "три", "четыре", "пять", "шесть",
        "семь", "восемь", "девять", "десять", "сто", "сот", "тысяча", "тысяч",
        "тысячи", "миллион", "миллиона", "миллионов", "девятнадцатого",
    }
    numeric_alignment = any(
        any(w in number_words or w.isdigit() for w in src[i1:i2])
        for i1, i2 in missing
    )
    hard_missing = bool(missing) and (
        cer > CER_LIMIT or (len(missing) >= 2 and not numeric_alignment)
    )
    return {
        "source_words": len(src), "asr_words": len(asr), "coverage": round(matched / max(len(src), 1), 3),
        "wer": round(w_err / max(len(src), 1), 4), "cer": round(cer, 4), "loop_ratio": round(best, 2),
        "missing_runs": [" ".join(src[i1:i2])[:90] for i1, i2 in missing[:20]],
        "extra_runs": [" ".join(asr[j1:j2])[:90] for j1, j2 in extra[:20]],
        "repeated_phrase": repeated,
        "resynth": bool(cer > CER_LIMIT or hard_missing or repeated),
    }


def review_issues(src, words, context_words=5):
    """Build listen-first candidates from source/ASR alignment.

    This is deliberately a review queue, not an automatic quality verdict:
    Whisper can misrecognise names, numbers, and inflected forms. In
    particular, ASR cannot verify Russian stress.
    """
    kept = [(norm(x.get("w", "")), x) for x in words if norm(x.get("w", ""))]
    asr = [w for w, _ in kept]
    sm = difflib.SequenceMatcher(None, src, asr, autojunk=False)
    issues = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if j1 < len(kept):
            t = float(kept[j1][1].get("s", 0.0))
        elif kept:
            t = float(kept[-1][1].get("e", 0.0))
        else:
            t = 0.0
        before = " ".join(src[max(0, i1 - context_words):i1])
        expected = " ".join(src[i1:i2])
        after = " ".join(src[i2:i2 + context_words])
        heard = " ".join(asr[j1:j2])
        kind = {"delete": "Не распознано", "insert": "Лишнее в распознавании",
                "replace": "Текст отличается"}.get(tag, "Проверить")
        issues.append({"kind": kind, "time_s": round(t, 2), "before": before,
                       "expected": expected, "heard": heard, "after": after})
    return issues


def write_review_html(path, report):
    """Write a compact clickable listening queue for all checked chapters."""
    import html
    rows = []
    summaries = []
    for chapter, data in report.items():
        wav_name = data.get("audio", "")
        health = data.get("audio_health")
        if health:
            flags = ", ".join(health.get("flags", [])) or "—"
            summaries.append(
                f"<tr><td>{html.escape(chapter)}</td><td>{health['duration_s']:.1f} с</td>"
                f"<td>{health['silence_share']:.1%}</td><td>{health['peak']:.3f}</td>"
                f"<td>{health['clipped_samples']}</td><td>{html.escape(flags)}</td></tr>"
            )
        elif data.get("audio_error"):
            summaries.append(f"<tr><td>{html.escape(chapter)}</td><td colspan=\"5\">"
                             f"Ошибка чтения аудио: {html.escape(data['audio_error'])}</td></tr>")
        for issue in data.get("issues", []):
            t = float(issue.get("time_s", 0))
            context = " ".join(x for x in (issue.get("before"), issue.get("expected"), issue.get("after")) if x)
            rows.append(
                "<tr>"
                f"<td>{html.escape(chapter)}</td><td>{html.escape(issue.get('kind', ''))}</td>"
                f"<td><button data-audio=\"{html.escape(wav_name, quote=True)}\" data-time=\"{t}\">"
                f"{int(t // 60):02d}:{int(t % 60):02d}</button></td>"
                f"<td>{html.escape(context)}</td><td>{html.escape(issue.get('heard') or '—')}</td></tr>"
            )
    body = "".join(rows) or '<tr><td colspan="5">Нет расхождений для проверки.</td></tr>'
    summary_body = "".join(summaries) or '<tr><td colspan="6">Нет данных по аудио.</td></tr>'
    doc = f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Проверка озвучки</title><style>
body{{font:16px system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #ddd;padding:.55rem;text-align:left;vertical-align:top}}
button{{cursor:pointer;padding:.35rem .55rem}}audio{{width:min(100%,700px)}}.note{{color:#555}}
</style><h1>Места для прослушивания</h1>
<p class="note">Расхождения ASR — только подсказки: Whisper может ошибаться на именах, числах и формах слов. Отчёт не оценивает ударения. Ударения проверяются по аудио; автоматическая расстановка остаётся за silero-stress.</p>
<h2>Состояние файлов</h2><table><thead><tr><th>Глава</th><th>Длительность</th><th>Тишина</th><th>Пик</th><th>Клиппинг</th><th>Сигналы для проверки</th></tr></thead><tbody>{summary_body}</tbody></table>
<h2>Расхождения текста</h2>
<audio id="player" controls preload="metadata"></audio>
<table><thead><tr><th>Глава</th><th>Тип</th><th>Позиция</th><th>Ожидалось</th><th>Распознано</th></tr></thead><tbody>{body}</tbody></table>
<script>const p=document.getElementById('player');document.querySelectorAll('button[data-audio]').forEach(b=>b.onclick=()=>{{const seek=()=>{{p.currentTime=Number(b.dataset.time);p.play();}};p.src='../'+b.dataset.audio;if(p.readyState>=1)seek();else p.onloadedmetadata=seek;}});</script>
</html>'''
    path.write_text(doc, encoding="utf-8")


def source_words(title, text):
    import fb2_reader as f
    body = f.numbers_to_words_ru(f.strip_footnote_markers(text)) if hasattr(f, "strip_footnote_markers") else f.numbers_to_words_ru(text)
    return [w for w in (norm(x) for x in (title + "\n" + body).split()) if w]


def load_16k(wav):
    """wav -> mono float32 16 kHz array. faster-whisper's own decoder needs a newer PyAV than the venv has, so decode here."""
    import numpy as np
    with wave.open(str(wav)) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    a = np.frombuffer(raw, dtype={1: np.uint8, 2: np.int16, 4: np.int32}[sw]).astype(np.float32)
    a = (a - 128.0) / 128.0 if sw == 1 else a / float(2 ** (8 * sw - 1))
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    if sr % 16000 == 0:                                 # 48000 -> 16000: mean of each group is a crude low-pass
        k = sr // 16000
        a = a[: len(a) // k * k].reshape(-1, k).mean(axis=1)
    elif sr != 16000:
        a = np.interp(np.arange(0, len(a) / sr, 1 / 16000), np.arange(len(a)) / sr, a).astype(np.float32)
    return a.astype(np.float32)


def audio_health(wav, silence_threshold=0.005):
    """Measure basic PCM health without changing the source audio."""
    import numpy as np
    with wave.open(str(wav), "rb") as src:
        frames, rate, channels, width = src.getnframes(), src.getframerate(), src.getnchannels(), src.getsampwidth()
        if frames <= 0 or rate <= 0:
            raise ValueError("empty or invalid WAV")
        raw = src.readframes(frames)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise ValueError(f"unsupported PCM sample width: {width}")
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        samples = (samples - 128.0) / 128.0
    else:
        samples /= float(2 ** (8 * width - 1))
    if channels > 1:
        samples = samples[:len(samples) // channels * channels].reshape(-1, channels).mean(axis=1)
    if not len(samples):
        raise ValueError("WAV contains no decodable samples")
    hop = max(1, rate // 50)
    frame_count = len(samples) // hop
    if frame_count:
        rms = np.sqrt(np.mean(samples[:frame_count * hop].reshape(frame_count, hop) ** 2, axis=1))
        silent = rms < silence_threshold
        longest, run = 0, 0
        for value in silent:
            run = run + 1 if value else 0
            longest = max(longest, run)
        silence_share = float(np.mean(silent))
    else:
        silence_share, longest = 0.0, 0
    peak = float(np.max(np.abs(samples)))
    clipped = int(np.count_nonzero(np.abs(samples) >= 0.999))
    duration = len(samples) / float(rate)
    flags = []
    if peak < 0.005:
        flags.append("почти нет звука")
    if silence_share >= 0.8:
        flags.append("много тишины")
    if longest / 50 >= 30:
        flags.append("длинная тишина")
    if clipped / len(samples) >= 0.001:
        flags.append("возможный клиппинг")
    return {"duration_s": round(duration, 1), "silence_share": round(silence_share, 3),
            "longest_silence_s": round(longest / 50, 2), "peak": round(peak, 4),
            "clipped_samples": clipped, "flags": flags}


def transcribe(wav, model_name, chunk_s=300):
    """Whole chapter in slices of chunk_s seconds (limits peak RAM; word times are shifted back by the slice offset)."""
    # faster-whisper/CTranslate2 may need CUDA DLLs from the main venv even
    # when Windows has no system-wide CUDA installation.  Add torch's bundled
    # DLL directory before importing the recognizer so CUDA is used instead of
    # silently falling back to CPU.
    import os
    try:
        import torch
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists():
            os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(torch_lib))
    except Exception:
        pass
    from faster_whisper import WhisperModel
    audio = load_16k(wav)
    try:
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        list(model.transcribe(audio[:32000], language="ru")[0])   # the generator is lazy: consume it so missing CUDA libs fail HERE
    except Exception as e:                              # no CUDA / cuDNN / cuBLAS libs: fall back to CPU
        print(f"  GPU unavailable ({type(e).__name__}: {str(e)[:80]}), using CPU", file=sys.stderr)
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
    out, step = [], chunk_s * 16000
    for off in range(0, len(audio), step):
        segs, _ = model.transcribe(audio[off:off + step], language="ru", word_timestamps=True, temperature=0.0,
                                   condition_on_previous_text=False, vad_filter=False)
        t0 = off / 16000
        out += [{"w": w.word.strip(), "s": round(w.start + t0, 2), "e": round(w.end + t0, 2)} for s in segs for w in (s.words or [])]
    return out


def cut_clip(wav, start, end, dst):
    with wave.open(str(wav)) as w:
        sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
        w.setpos(max(int(start * sr), 0))
        frames = w.readframes(int((end - start) * sr))
    with wave.open(str(dst), "wb") as o:
        o.setnchannels(ch)
        o.setsampwidth(sw)
        o.setframerate(sr)
        o.writeframes(frames)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("chapters", nargs="+", type=int)
    ap.add_argument("--book", default="pepel-pobedy.fb2")
    ap.add_argument("--model", default="medium", help="faster-whisper model (small/medium/large-v3), default medium")
    ap.add_argument("--watch", default="", help="comma-separated words: timestamps + short clips around each")
    ap.add_argument("--redo", action="store_true", help="ignore the cached transcript")
    a = ap.parse_args()

    import fb2_reader as f
    out = Path(a.outdir).resolve()
    book = Path(a.book)
    if not book.is_absolute():
        book = Path.cwd() / book
    _, chapters = f.parse_fb2(book)
    asr_dir = out / "_asr"
    (asr_dir / "clips").mkdir(parents=True, exist_ok=True)
    watch = [norm(w) for w in a.watch.split(",") if norm(w)]
    report, cers = {}, []
    for n in a.chapters:
        wavs = sorted(out.glob(f"{n + 1:03d}_*.wav"))
        if not wavs:
            print(f"ch{n}: no {n + 1:03d}_*.wav in {out}")
            continue
        wav = wavs[0]
        try:
            health = audio_health(wav)
        except Exception as exc:
            print(f"ch{n}: invalid audio ({type(exc).__name__}: {exc})")
            report[f"ch{n}"] = {"audio": wav.name, "audio_error": str(exc), "issues": []}
            continue
        cache = asr_dir / f"ch{n}.json"
        if cache.exists() and not a.redo and cache.stat().st_mtime >= wav.stat().st_mtime:
            words = json.loads(cache.read_text(encoding="utf-8"))["words"]
        else:
            print(f"ch{n}: transcribing {wav.name} ({a.model}) ...", flush=True)
            words = transcribe(wav, a.model)
            cache.write_text(json.dumps({"file": str(wav), "model": a.model, "words": words}, ensure_ascii=False), encoding="utf-8")
        kept = [(norm(x["w"]), x) for x in words if norm(x["w"])]
        m = compare(source_words(*chapters[n]), [k for k, _ in kept])
        m["audio"] = wav.name
        m["audio_health"] = health
        m["issues"] = review_issues(source_words(*chapters[n]), words)
        hits = []
        for w in watch:
            for k, x in kept:
                if k == w:
                    hits.append((w, x["s"]))
        m["watch"] = [{"word": w, "t": t} for w, t in hits]
        for i, (w, t) in enumerate(hits[:12]):
            clip = asr_dir / "clips" / f"ch{n}_{w}_{i + 1}_{t:.0f}s.wav"
            cut_clip(wav, t - 2.5, t + 3.0, clip)
            m.setdefault("clips", []).append(clip.name)
        report[f"ch{n}"] = m
        cers.append(m["cer"])
        print(f"ch{n}: {health['duration_s']}s  silence {health['silence_share']:.1%}  "
              f"clipped {health['clipped_samples']}  coverage {m['coverage']}  WER {m['wer']}  CER {m['cer']}  loop {m['loop_ratio']}  "
              f"missing {len(m['missing_runs'])}  extra {len(m['extra_runs'])}  {'RESYNTH' if m['resynth'] else 'ok'}")
        if health["flags"]:
            print("   audio flags:", ", ".join(health["flags"]))
        for r in m["missing_runs"][:5]:
            print("   missing:", r)
        for r in m["extra_runs"][:5]:
            print("   extra:  ", r)
        if watch:
            print("   watch:", ", ".join(f"{w}@{t:.0f}s" for w, t in hits[:12]) or "not found")
    (asr_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_review_html(asr_dir / "review.html", report)
    if cers:
        print(f"\nchapters: {len(cers)}  median CER {statistics.median(cers):.4f}  (differences below ~0.01 are ASR noise)")
        print(f"report: {asr_dir / 'report.json'}   listen: {asr_dir / 'review.html'}")
        print("ASR does not judge stress - listen to the clips for that.")


if __name__ == "__main__":
    main()
