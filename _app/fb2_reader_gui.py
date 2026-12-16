#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Графический интерфейс для fb2_reader.py — выбор книги, голоса и параметров озвучки."""

from __future__ import annotations

import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from fb2_reader import (
    DEFAULT_ATTRIBUTION_MODEL, ATTRIBUTION_PROVIDERS, DEFAULT_ATTRIBUTION_PROVIDER,
    TTS_MODES, TTS_MODE_HINTS,
    YANDEX_VOICES,
    YANDEX_LIVETTS_ROLES,
    PIPER_VOICES,
    PIPER_DEFAULT_VOICE,
    COSYVOICE_DEFAULT_REST_URL,
    VOXCPM_DEFAULT_REST_URL,
    KOKORO_DEFAULT_REST_URL,
    QWEN_TTS_VOICES,
    QWEN_TTS_DEFAULT_VOICE,
    QWEN_TTS_LOCAL_DEFAULT_URL,
    QWEN_TTS_LOCAL_VOICES,
    QWEN_TTS_LOCAL_DEFAULT_VOICE,
    LIBRA_TTS_DEFAULT_URL,
    LIBRA_TTS_DEFAULT_VOICE,
    LIBRA_TTS_VOICES,
    LIBRA_TTS_STYLE_LABELS,
    SUPERTONIC3_DEFAULT_URL,
    KITTEN_MINI_DEFAULT_URL, KITTEN_MINI_VOICES, QWEN_RU_STRESS_DEFAULT_URL,
    SUPERTONIC3_DEFAULT_VOICE,
    SUPERTONIC3_VOICES,
    MAT_TTS_DEFAULT_URL, MAT_TTS_VOICES, MAT_TTS_DEFAULT_VOICE, run_mat_tts,
    book_manual_stress_overrides_path,
    stress_dry_run,
    _load_character_voice_map,
    _save_character_voice_map,
    cosyvoice_list_voices,
    list_offline_voices,
    parse_book,
    play_file,
    run_cosyvoice,
    run_offline,
    run_online,
    run_piper,
    run_silero,
    run_silero_rest,
    run_yandex,
    run_genvoice,
    run_qwen_tts,
    run_qwen_tts_local,
    run_libra_tts,
    run_supertonic3,
    run_kitten_mini, run_qwen_ru_stress,
)
from silero_config import (
    DEFAULT_SILERO_MODEL,
    SILERO_MODELS,
    SPEAKER_LABELS,
    add_model_to_config,
    check_for_model_updates,
    fetch_package_url,
    speaker_choices,
)

# Общие константы/функции вынесены в gui_shared.py (см. его docstring) —
# специально, чтобы у миксинов (gui_service_management.py,
# gui_voice_profiles.py, gui_player.py, gui_ui_builder.py) не было обратного
# импорта из fb2_reader_gui, который ломался при запуске программы напрямую
# (python fb2_reader_gui.py) циклической ошибкой импорта.
#
# import gui_shared (модуль целиком, не только from...import) нужен отдельно,
# потому что _log_file_open_failed - изменяемая глобальная переменная внутри
# gui_shared (её меняет gui_shared._write_log_file через global). Если бы мы
# сделали `from gui_shared import _log_file_open_failed`, то получили бы
# независимую копию значения на момент импорта (всегда False) и не увидели
# бы более позднее изменение - поэтому ниже в _install_error_logging нужно
# обращаться именно как gui_shared._log_file_open_failed.
import gui_shared
from gui_mode_capabilities import ModeCapabilities
from gui_shared import (
    LOGS_DIR,
    LOG_FILE_PATH,
    LOG_FILE_MAX_BYTES,
    COSYVOICE_EXPECTED_SERVICE_VERSION,
    COSYVOICE_ENGINE_LABELS,
    COSYVOICE_ENGINE_CODES,
    COSYVOICE_DEFAULT_ENGINE,
    COSYVOICE3_DEFAULT_REST_URL,
    COSYVOICE3_EXPECTED_SERVICE_VERSION,
    VOXCPM_EXPECTED_SERVICE_VERSION,
    VOXCPM_MODEL_BASE,
    KOKORO_EXPECTED_SERVICE_VERSION,
    LIBRA_EXPECTED_SERVICE_VERSION,
    SUPERTONIC3_EXPECTED_SERVICE_VERSION,
    _app_dir,
    _write_log_file,
    _log_exception_to_file,
    add_context_menu,
)


class TextRedirector(io.TextIOBase):
    """Перенаправляет print() в текстовое поле GUI (и дублирует в файл
    журнала — см. _write_log_file)."""

    def __init__(self, widget: tk.Text, post_ui, tag: str = "log"):
        self.widget = widget
        self.post_ui = post_ui
        self.tag = tag

    def write(self, s: str) -> int:
        if not s:
            return 0
        _write_log_file(s)
        self.post_ui(self._append, s)
        return len(s)

    def _append(self, s: str):
        self.widget.configure(state="normal")
        self.widget.insert("end", s, (self.tag,))
        self.widget.see("end")
        self.widget.configure(state="disabled")

    def flush(self):
        pass


SETTINGS_PATH = _app_dir() / "config.json"
# older versions kept the same data in fb2_reader_settings.json: it is read once (when
# config.json does not exist yet) and the next save writes config.json.
LEGACY_SETTINGS_PATH = _app_dir() / "fb2_reader_settings.json"

# Какие поля запоминаются между запусками программы (имя атрибута-переменной
# -> ничего больше не нужно, tk.Variable сама знает свой тип через .get()).
SETTINGS_FIELDS = [
    "mode_var", "model_var", "start_var", "outdir_var", "play_var",
    "sample_rate_var", "rest_url_var", "auto_start_rest_var", "rate_var",
    "cosyvoice_rest_url_var", "cosyvoice_engine_var", "voxcpm_model_var",
    "voxcpm_reference_audio_var", "voxcpm_reference_text_var",
    "sentence_break_var", "paragraph_break_var", "comma_break_var",
    "dash_break_var", "colon_break_var", "semicolon_break_var", "silero_ab_var",
    "accent_var", "yo_var", "emphasis_var", "stress_engine_var", "kokoro_stress_mode_var",
    "smart_emotion_var",
    "yandex_api_key_var", "yandex_folder_id_var", "yandex_voice_var", "yandex_speed_var",
    "yandex_emotion_var", "yandex_smart_emotion_var",
    "yandex_livetts_voice_var", "yandex_livetts_speed_var", "yandex_livetts_role_var",
    "genvoice_api_key_var", "genvoice_voice_id_var", "genvoice_speed_var",
    "qwen_api_key_var", "qwen_voice_var",
    "qwen_local_url_var", "qwen_local_start_cmd_var", "qwen_local_auto_stop_var",
    "qwen_local_instruct_var", "qwen_local_seed_var",
    "libra_voice_var", "libra_style_var", "libra_pace_var", "libra_seed_var",
    "supertonic3_voice_var", "supertonic3_speed_var", "supertonic3_steps_var",
    "mat_voice_var",
    "kitten_mini_voice_var", "qwen_ru_reference_audio_var", "qwen_ru_reference_text_var",
    "dialogue_var", "attribution_var", "attribution_provider_var",
    "attribution_api_key_var", "attribution_model_var", "attribution_folder_id_var",
    "ollama_host_var", "sv_llm_backend_var", "sv_llm_model_var",
    # accentuation pipeline (Oct 2026) + service recycle
    "stress_review_var",
    "strip_mono_var", "recycle_services_var", "asr_repair_var",
]


from gui_service_management import ServiceManagementMixin
from gui_voice_profiles import CosyVoiceVoicesMixin
from gui_player import PlayerMixin
from gui_ui_builder import UIBuilderMixin
from gui_stress_editor import StressEditorMixin
from gui_stress_review import StressReviewMixin
from gui_audio_check import AudioCheckMixin


class AudiobookApp(ServiceManagementMixin, CosyVoiceVoicesMixin, PlayerMixin, UIBuilderMixin,
                   StressEditorMixin, StressReviewMixin, AudioCheckMixin, tk.Tk):
    def __init__(self, initial_book: Path | None = None):
        super().__init__()
        self.title("FB2 Audiobook — озвучивание книг")
        self.minsize(920, 640)
        self.geometry("1120x780")

        self.book_path: Path | None = None
        self.book_title = ""
        self.chapters: list[tuple[str, str]] = []
        self._worker: threading.Thread | None = None
        self._ui_tasks = queue.SimpleQueue()
        self._stop_requested = False
        self._offline_voices: list[dict] = []
        self._cosyvoice_voices: list[str] = []
        self._cosyvoice_refresh_scheduled = False
        self._piper_voice_keys: list[str] = []
        self._rest_proc: subprocess.Popen | None = None
        self._cosyvoice_proc: subprocess.Popen | None = None
        self._cosyvoice3_proc: subprocess.Popen | None = None
        self._qwen_local_proc: subprocess.Popen | None = None
        self._qwen_local_started_by_us = False
        self._libra_proc: subprocess.Popen | None = None
        self._supertonic3_proc: subprocess.Popen | None = None
        self._mat_tts_proc = None
        self._kitten_mini_proc: subprocess.Popen | None = None
        self._qwen_ru_stress_proc: subprocess.Popen | None = None
        self._mixer_ready = False

        # Запоминаем последнюю папку, открытую в каждом отдельном диалоге
        # выбора файла/папки (книга, папка вывода, образец голоса CosyVoice
        # и т.п.) - каждый ключ своей собственный, независимо от остальных,
        # чтобы не приходилось каждый раз заново переходить в нужную папку.
        # Сохраняется в fb2_reader_settings.json вместе с остальными
        # настройками (см. _load_settings/_save_settings).
        self._last_dirs: dict = {}

        # --- состояние встроенного плеера ---
        self._player_path: Path | None = None
        self._player_duration = 0.0     # секунд
        self._player_position = 0.0     # секунд — сохранённая позиция (когда не играет)
        self._player_state = "stopped"  # "stopped" | "paused" | "playing"
        self._player_play_wall_start = 0.0
        self._player_seek_dragging = False
        self._player_tick_job: str | None = None
        self._player_block_event: threading.Event | None = None
        self._player_load_token = 0     # чтобы отбросить устаревший расчёт длительности,
                                         # если пользователь успел выбрать другую главу
        self._player_updating_scale = False  # True, пока сама программа двигает ползунок

        self._rest_svc_lock = threading.RLock()   # see _ensure_rest_service_running / recycle

        self._build_ui()
        self._bind_events()
        self._load_settings()
        self._lock_llm_features()

        if initial_book and initial_book.exists():
            self.load_book(initial_book)
        else:
            self._restore_last_book()

        # Recycle Silero REST on launch only when Silero REST is the selected mode.
        self.after(800, self._startup_recycle_services)
        # periodic autosave so a crash / kill does not lose the interface state
        self.after(60_000, self._autosave_tick)
        # Only the Tk thread touches Tcl/Tk. Worker threads enqueue UI work;
        # this poll was registered here on the main thread before mainloop.
        self.after(25, self._drain_ui_tasks)

    def _post_ui(self, callback, *args, **kwargs):
        """Queue a UI callback without calling Tcl/Tk from worker threads."""
        self._ui_tasks.put((callback, args, kwargs))

    def _drain_ui_tasks(self):
        """Run queued worker callbacks on Tk's main thread."""
        for _ in range(200):
            try:
                callback, args, kwargs = self._ui_tasks.get_nowait()
            except queue.Empty:
                break
            try:
                callback(*args, **kwargs)
            except Exception:
                self.report_callback_exception(*sys.exc_info())
        try:
            self.after(25, self._drain_ui_tasks)
        except tk.TclError:
            pass

    def _load_settings(self):
        """Восстанавливает сохранённые настройки (в т.ч. API-ключ Yandex,
        Folder ID и остальные поля) из предыдущего запуска, если файл
        настроек существует. Ошибки чтения тихо игнорируются — при первом
        запуске файла ещё нет, это нормально."""
        src = SETTINGS_PATH if SETTINGS_PATH.exists() else (
            LEGACY_SETTINGS_PATH if LEGACY_SETTINGS_PATH.exists() else None)
        if src is None:
            return
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self._saved_voice = data.get("voice_var")
        self._saved_book = data.get("_last_book")
        self._restore_geometry(data.get("_geometry"))
        recycle_setting_migrated = data.get("_silero_recycle_default_migrated") is True
        if not recycle_setting_migrated:
            # This checkbox used to default to True, so old settings files
            # contain a value the user may never have chosen.  Migrate that
            # legacy default once to False; from this release onward an
            # explicit user choice is preserved normally.
            if data.get("recycle_services_var") is True:
                data["recycle_services_var"] = False
            data["_silero_recycle_default_migrated"] = True
            recycle_setting_migrated = False
        for name in SETTINGS_FIELDS:
            if name not in data:
                continue
            var = getattr(self, name, None)
            if var is None:
                continue
            try:
                var.set(data[name])
            except Exception:
                pass
        last_dirs = data.get("_last_dirs")
        if isinstance(last_dirs, dict):
            self._last_dirs = {str(k): str(v) for k, v in last_dirs.items()}
        # mode_var/model_var могли поменяться — обновить зависящие от них
        # виджеты (список голосов, доступность полей и т.п.)
        # Legacy attribution providers and stress engine values -> current modes.
        if self.attribution_provider_var.get() not in self._attribution_provider_by_title:
            self.attribution_provider_var.set(self._attribution_title_by_provider[DEFAULT_ATTRIBUTION_PROVIDER])
            self.attribution_model_var.set(ATTRIBUTION_PROVIDERS[DEFAULT_ATTRIBUTION_PROVIDER]["default_model"])
            self.ollama_host_var.set("")
        if self.stress_engine_var.get() not in ("native", "silero", "none"):
            self.stress_engine_var.set("native")
        self._on_model_changed()
        self._on_mode_changed()
        self._on_dialogue_toggle()
        self._on_attribution_toggle()
        self._on_attribution_provider_change(reset_model=False)
        self._on_stress_engine_change()
        self._lock_llm_features()
        # the voice list is rebuilt by the handlers above, so the saved voice is applied last
        try:
            if self._saved_voice and self._saved_voice in tuple(self.voice_combo["values"]):
                self.voice_var.set(self._saved_voice)
        except Exception:
            pass
        if src is LEGACY_SETTINGS_PATH:
            self._save_settings()          # migrate: create config.json right away
        elif not recycle_setting_migrated:
            self._save_settings()          # persist the one-time Silero recycle migration

    def _restore_geometry(self, geo):
        """Restores the window size/position if it is still on a visible part of the screen."""
        try:
            import re as _re
            m = _re.fullmatch(r"(\d+)x(\d+)([+-]-?\d+)([+-]-?\d+)", str(geo or ""))
            if not m:
                return
            w, h, x, y = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            if w < 600 or h < 400:
                return
            if not (-w + 100 < x < self.winfo_screenwidth() - 100 and 0 <= y < self.winfo_screenheight() - 100):
                self.geometry(f"{w}x{h}")          # size only
                return
            self.geometry(geo)
        except Exception:
            pass

    def _restore_last_book(self):
        p = getattr(self, "_saved_book", None)
        try:
            if p and Path(p).is_file():
                self.load_book(Path(p))
        except Exception:
            _log_exception_to_file("restoring the last opened book")

    def _autosave_tick(self):
        try:
            self._save_settings()
        finally:
            self.after(60_000, self._autosave_tick)

    def _set_optimal_settings(self):
        """"Set Optimal Settings": the best FREE, fully local configuration (no LLM, no cloud API). Nothing local-LLM
        is touched (no port 1234 probing, no `lms load`)."""
        # --- stress: 100% local, no LLM ---
        self.stress_engine_var.set("native")
        self.stress_review_var.set(True)      # review list -> review_list.json
        self.strip_mono_var.set(True)         # no "+" on one-vowel words
        self.accent_var.set(True)
        self.yo_var.set(True)
        # --- no LLM / cloud features: attribution and smart emotions stay OFF ---
        self._lock_llm_features()
        self.dialogue_var.set(False)          # single narrator: no voice rotation between quotes
        try:
            self.dialogue_check.configure(state="disabled")
        except Exception:
            pass
        self._on_dialogue_toggle()
        self._on_attribution_toggle()
        self._on_attribution_provider_change(reset_model=False)
        self._on_stress_engine_change()
        self.log("Optimal settings applied (100% local/free, single process): forced dictionary -> "
                 "silero-stress -> slovnet grammar gate; review list ON (review_list.json), monosyllable "
                 "stress OFF (stripped); speaker attribution and smart emotions disabled.")
        self._save_settings()

    def _apply_silero_ab_profile(self, _event=None):
        """Keep a repeatable A/B comparison focused on the stress pipeline."""
        profile = self.silero_ab_var.get()
        if profile.startswith("A"):
            self.stress_engine_var.set("native")
        elif profile.startswith("B"):
            self.stress_engine_var.set("silero")
        if profile != "off":
            self.log(
                f"A/B-профиль {profile[0]}: режим ударений «{self.stress_engine_var.get()}». "
                "Один и тот же текст будет сохранён в отдельную папку профиля."
            )

    def _save_settings(self):
        """Сохраняет текущие настройки в JSON-файл рядом со скриптом —
        вызывается при закрытии окна и перед стартом озвучки, чтобы
        API-ключ и остальные поля не терялись между запусками программы."""
        data = {}
        for name in SETTINGS_FIELDS:
            var = getattr(self, name, None)
            if var is None:
                continue
            try:
                data[name] = var.get()
            except Exception:
                pass
        data["_last_dirs"] = self._last_dirs
        data["_silero_recycle_default_migrated"] = True
        try:
            data["voice_var"] = self.voice_var.get()
            data["_last_book"] = str(self.book_path) if self.book_path else (getattr(self, "_saved_book", None) or "")
            data["_geometry"] = self.geometry()
        except Exception:
            pass
        try:
            tmp = SETTINGS_PATH.with_name(SETTINGS_PATH.name + ".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, SETTINGS_PATH)
        except OSError as e:
            self.log(f"Не удалось сохранить настройки: {e}")




    def log(self, message: str):
        _write_log_file(message + "\n")
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _copy_log_to_clipboard(self):
        """Копирует весь текст журнала в буфер обмена одной кнопкой — на
        случай, если выделение мышью в самом окне журнала работает
        неудобно (так бывает в некоторых версиях tkinter, когда текст в
        поле переведён в состояние "только для чтения")."""
        text = self.log_text.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(text)
        self.log("(Весь журнал скопирован в буфер обмена.)")

    def _open_log_file(self):
        """Открывает файл журнала (fb2_reader_gui.log рядом с программой)
        в обычной программе для просмотра текста, откуда его можно
        свободно выделять и копировать — в отличие от окна журнала внутри
        программы."""
        handle = gui_shared._log_file_handle      # re-bound by gui_shared at runtime: read it through the module
        if handle:
            try:
                handle.flush()
            except Exception:
                pass
        if not LOG_FILE_PATH.exists():
            messagebox.showinfo("Файл журнала", f"Файл ещё не создан: {LOG_FILE_PATH}")
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(LOG_FILE_PATH))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(LOG_FILE_PATH)])
            else:
                subprocess.Popen(["xdg-open", str(LOG_FILE_PATH)])
        except Exception as e:
            messagebox.showerror("Файл журнала", f"Не удалось открыть файл:\n{LOG_FILE_PATH}\n\n{e}")

    def _get_last_dir(self, key: str) -> str:
        """Последняя папка, открытая в диалоге с этим ключом (свой для
        каждого отдельного диалога — книга, папка вывода, образец голоса и
        т.п.), или пустая строка, если такого диалога ещё не открывали."""
        return self._last_dirs.get(key, "")

    def _remember_last_dir(self, key: str, path: str):
        d = os.path.dirname(path) if os.path.isfile(path) or not os.path.isdir(path) else path
        if d:
            self._last_dirs[key] = d

    def browse_book(self):
        path = filedialog.askopenfilename(
            title="Выберите FB2-книгу",
            initialdir=self._get_last_dir("book") or None,
            filetypes=[
                ("Книги (FB2, EPUB, TXT, HTML, DOCX)", "*.fb2 *.fb2.zip *.zip *.epub *.txt *.text *.html *.htm *.xhtml *.docx"),
                ("Все файлы", "*.*"),
            ],
        )
        if path:
            self._remember_last_dir("book", path)
            self.book_var.set(path)
            self.reload_book()

    def _browse_qwen_local_start_cmd(self):
        path = filedialog.askopenfilename(
            title="Выберите файл запуска локального сервера Qwen3-TTS (.bat/.exe/.cmd)",
            initialdir=self._get_last_dir("qwen_local_start_cmd") or None,
            filetypes=[
                ("Исполняемые файлы", "*.bat *.cmd *.exe"),
                ("Все файлы", "*.*"),
            ],
        )
        if path:
            self._remember_last_dir("qwen_local_start_cmd", path)
            self.qwen_local_start_cmd_var.set(path)

    def browse_outdir(self):
        path = filedialog.askdirectory(
            title="Папка для сохранения аудио",
            initialdir=self._get_last_dir("outdir") or None,
        )
        if path:
            self._remember_last_dir("outdir", path)
            self.outdir_var.set(path)

    def reload_book(self):
        path_str = self.book_var.get().strip()
        if not path_str:
            messagebox.showwarning("Книга", "Укажите путь к файлу книги.")
            return
        path = Path(path_str)
        if not path.exists():
            messagebox.showerror("Книга", f"Файл не найден:\n{path}")
            return
        self.load_book(path)

    def load_book(self, path: Path):
        try:
            title, chapters = parse_book(path)
        except Exception as e:
            messagebox.showerror("Ошибка чтения", str(e))
            return

        self.book_path = path
        self.book_title = title
        self.chapters = chapters
        self.book_var.set(str(path))
        self.title_label.configure(text=title)
        self.chapters_info.configure(text=f"Глав: {len(chapters)}")
        self.chapters_list.delete(0, "end")
        for i, (ch_title, text) in enumerate(chapters, 1):
            self.chapters_list.insert("end", f"{i:3d}. {ch_title}  ({len(text)} симв.)")
        self.start_spin.configure(to=max(1, len(chapters)))
        self._on_chapters_selection_change()
        self.log(f"Загружена книга «{title}» — {len(chapters)} глав.")

    def _on_chapters_selection_change(self, event=None):
        """Включает/выключает поля "кусок главы" в зависимости от того,
        выделена ли ровно одна глава в списке, и подгоняет их границы под
        длину выбранной главы."""
        sel = self.chapters_list.curselection()
        widgets = (self.char_from_spin, self.char_to_spin)
        if len(sel) == 1 and self.chapters:
            idx = sel[0] + 1
            _, text = self.chapters[idx - 1]
            n = len(text)
            for w in widgets:
                w.configure(state="normal", to=n)
            # a different chapter was selected -> the fragment range always restarts as "whole chapter"
            # (a stale "до символа" from a shorter chapter used to cut the next chapter short)
            if getattr(self, "_range_chapter_idx", None) != idx:
                self._range_chapter_idx = idx
                self.char_from_var.set(0)
                self.char_to_var.set(n)
            elif self.char_to_var.get() in (0,) or self.char_to_var.get() > n:
                self.char_to_var.set(n)
            self.char_from_spin.configure(to=n)
            self.char_range_hint.configure(
                text=f"Глава «{self.chapters[idx - 1][0]}»: символов {n}. "
                     f"Оставьте 0 и {n}, чтобы озвучить целиком."
            )
        else:
            self._range_chapter_idx = None
            self.char_from_var.set(0)
            self.char_to_var.set(0)
            for w in widgets:
                w.configure(state="disabled")
            self.char_range_hint.configure(
                text="Выделите ровно одну главу, чтобы включить."
                if len(sel) != 1 else self.char_range_hint.cget("text")
            )
        self.start_var.set(1)
        self.refresh_player_for_selection()

    def _populate_silero_voices(self, model_id: str | None = None):
        if model_id is None:
            model_id = self._selected_model_id()
        choices = speaker_choices(model_id)
        self._silero_voice_labels = [f"{k} — {v}" for k, v in choices.items()]
        self._silero_voice_keys = list(choices.keys())

    def _selected_model_id(self) -> str:
        label = self.model_var.get()
        try:
            idx = self._model_labels.index(label)
            return self._model_keys[idx]
        except ValueError:
            return DEFAULT_SILERO_MODEL

    def _on_model_changed(self):
        self._populate_silero_voices()
        if self._current_mode() in ("silero", "silero_rest"):
            self._set_silero_voices()
            self._populate_dialogue_list()

    def _current_mode(self) -> str:
        label = self.mode_var.get()
        try:
            idx = self._mode_labels.index(label)
            return self._mode_keys[idx]
        except ValueError:
            return "silero"

    def refresh_offline_voices(self):
        try:
            self._offline_voices = list_offline_voices()
        except Exception as e:
            messagebox.showerror("Голоса", f"Не удалось получить системные голоса:\n{e}")
            return
        if self._current_mode() == "offline":
            self._set_offline_voices()
            self._populate_dialogue_list()
        self.log(f"Найдено системных голосов: {len(self._offline_voices)}")

    def _set_silero_voices(self):
        self.voice_combo.configure(values=self._silero_voice_labels, state="readonly")
        default_idx = self._silero_voice_keys.index("xenia") if "xenia" in self._silero_voice_keys else 0
        self.voice_combo.current(default_idx)

    def check_model_updates(self):
        """Проверяет на GitHub, не появилась ли более новая модель Silero,
        чем те, что уже есть в списке. Ничего не скачивает — только
        сообщает в журнал; сама проверка идёт в фоновом потоке, чтобы не
        подвешивать окно на время сетевого запроса."""
        self.check_updates_btn.configure(state="disabled")
        self.log("Проверяю обновления моделей Silero…")

        def worker():
            result = check_for_model_updates()
            self._post_ui( lambda: self._on_model_updates_checked(result))

        threading.Thread(target=worker, daemon=True).start()

    def _on_model_updates_checked(self, result: dict):
        if not result.get("ok"):
            self.check_updates_btn.configure(state="normal")
            self.log(f"Не удалось проверить обновления: {result.get('error')}")
            return
        new_models = result.get("new_models") or []
        if not new_models:
            self.check_updates_btn.configure(state="normal")
            self.log(f"Новых моделей нет — используется актуальная ({', '.join(result.get('checked', []))}).")
            return

        self.log("Найдены новые модели Silero, которых ещё нет в этой программе: " + ", ".join(new_models))
        add_now = messagebox.askyesno(
            "Обновления моделей",
            "Найдены новые версии модели: " + ", ".join(new_models) +
            "\n\nДобавить их автоматически в программу прямо сейчас?\n\n"
            "Ссылка на файл модели будет взята из GitHub, а список голосов "
            f"по умолчанию скопирован от «{DEFAULT_SILERO_MODEL}» — если у "
            "новой модели голоса другие, это будет видно сразу при первой "
            "попытке озвучить ими (лишний голос просто не сработает, "
            "программа не сломается). Изменение сохранится в silero_config.py "
            "и останется после перезапуска.",
        )
        if not add_now:
            self.check_updates_btn.configure(state="normal")
            return

        self.log("Добавляю новые модели…")

        def worker():
            added, failed = [], []
            for model_id in new_models:
                url = fetch_package_url(model_id)
                if not url:
                    failed.append(model_id)
                    continue
                try:
                    add_model_to_config(model_id, url)
                    added.append(model_id)
                except OSError as e:
                    failed.append(f"{model_id} ({e})")
            self._post_ui( lambda: self._on_models_added(added, failed))

        threading.Thread(target=worker, daemon=True).start()

    def _on_models_added(self, added: list, failed: list):
        self.check_updates_btn.configure(state="normal")
        if added:
            # SILERO_MODELS уже обновлён add_model_to_config — перечитываем
            # списки моделей в интерфейсе, чтобы новые модели сразу
            # появились в выпадающем списке без перезапуска программы
            self._model_keys = list(SILERO_MODELS.keys())
            self._model_labels = [SILERO_MODELS[k]["title"] for k in self._model_keys]
            self.model_combo.configure(values=self._model_labels)
            self.log(
                f"Добавлены модели: {', '.join(added)}. Теперь доступны в списке «Модель» "
                "(файл silero_config.py обновлён, менять руками не нужно). "
                "Проверьте список голосов для новой модели при первой озвучке."
            )
            messagebox.showinfo(
                "Модели добавлены", "Добавлены модели: " + ", ".join(added) +
                "\n\nОни уже доступны в списке «Модель»."
            )
        if failed:
            self.log(f"Не удалось добавить: {', '.join(failed)}")
            messagebox.showerror("Модели", "Не удалось добавить: " + ", ".join(failed))

    def _set_offline_voices(self):
        if not self._offline_voices:
            self.refresh_offline_voices()
        labels = []
        for v in self._offline_voices:
            mark = "★ " if v["is_russian"] else ""
            labels.append(f"{mark}{v['name']}")
        if not labels:
            labels = ["(голоса не найдены — будет использован по умолчанию)"]
        self.voice_combo.configure(values=labels, state="readonly")
        self.voice_combo.current(0)

    def _set_online_voice(self):
        self.voice_combo.configure(values=["Google TTS — русский (выбор голоса недоступен)"], state="disabled")
        self.voice_combo.current(0)

    def _set_piper_voices(self):
        self._piper_voice_keys = list(PIPER_VOICES.keys())
        labels = [f"{k} — {v}" for k, v in PIPER_VOICES.items()]
        self.voice_combo.configure(values=labels, state="readonly")
        default_idx = self._piper_voice_keys.index(PIPER_DEFAULT_VOICE) if PIPER_DEFAULT_VOICE in self._piper_voice_keys else 0
        self.voice_combo.current(default_idx)

    def _selected_piper_voice(self) -> str:
        idx = self.voice_combo.current()
        if idx < 0 or idx >= len(self._piper_voice_keys):
            return PIPER_DEFAULT_VOICE
        return self._piper_voice_keys[idx]

















    def _set_yandex_voice_placeholder(self):
        self.voice_combo.configure(values=["см. блок «Yandex SpeechKit» ниже"], state="disabled")
        self.voice_combo.current(0)

    def _on_mode_changed(self, prewarm: bool = False):
        mode = self._current_mode()
        if mode == "libra_tts" or (
            mode in ("shtorm_voxcpm2", "supertonic3", "mat_tts") and self.stress_engine_var.get() == "native"
        ):
            self.stress_engine_var.set("silero")
        self.mode_desc.configure(text=TTS_MODE_HINTS.get(mode, TTS_MODES.get(mode, "")))
        self._update_mode_dependent_widgets()
        if mode in ("cosyvoice", "voxcpm2", "shtorm_voxcpm2", "f5_tts", "kokoro_ru"):
            self._on_cosyvoice_engine_changed()
        elif prewarm and mode == "silero_rest":
            # Start the cold PyTorch import while the user is still adjusting
            # synthesis settings, not after they press the synthesis button.
            self.after(900, self._prewarm_silero_rest_service)

    def _refresh_cosyvoice_voices_on_idle(self):
        self._cosyvoice_refresh_scheduled = False
        if self._current_mode() in ("cosyvoice", "f5_tts") and not self._cosyvoice_voices:
            self.refresh_cosyvoice_voices()

    def _show_row(self, *widgets, show):
        """Показывает или полностью убирает из сетки (grid_remove/grid)
        группу виджетов одной строки настроек — используется, чтобы под
        текущий режим озвучки не показывались неактуальные для него поля
        (grid_remove, в отличие от grid_forget, запоминает позицию и
        параметры, так что виджет потом можно просто показать снова)."""
        for w in widgets:
            if show:
                w.grid()
            else:
                w.grid_remove()

    def _update_mode_dependent_widgets(self):
        mode = self._current_mode()
        capabilities = ModeCapabilities.for_mode(mode)
        model_service_mode = capabilities.model_service
        libra_mode = capabilities.libra
        supertonic3_mode = capabilities.supertonic3
        mat_mode = capabilities.mat_tts
        silero_like = capabilities.silero
        shtorm_stress_supported = capabilities.shtorm_reference
        pauses_supported = capabilities.pauses
        kitten_mode = capabilities.kitten_mini
        qwen_ru_mode = capabilities.qwen_ru_stress
        silero_stress_supported = capabilities.silero_stress
        kokoro_stress_supported = capabilities.kokoro_stress
        stress_controls_supported = capabilities.stress_controls
        asr_repair_supported = capabilities.asr_repair
        self.model_combo.configure(state="readonly" if silero_like else "disabled")
        self.rest_url_entry.configure(state="normal" if mode == "silero_rest" else "disabled")
        self.auto_start_rest_check.configure(state="normal" if mode == "silero_rest" else "disabled")
        self.emphasis_check.configure(state="normal" if mode == "silero_rest" else "disabled")
        self.accent_check.configure(state="normal" if silero_stress_supported else "disabled")
        self.yo_check.configure(state="normal" if silero_like else "disabled")
        self.stress_engine_combo.configure(
            state="readonly" if silero_stress_supported and not libra_mode else "disabled"
        )
        self.kokoro_stress_combo.configure(state="readonly" if kokoro_stress_supported else "disabled")
        self.stress_review_check.configure(
            state="normal" if silero_stress_supported or kokoro_stress_supported else "disabled"
        )
        self.strip_mono_check.configure(
            state="normal" if silero_stress_supported or kokoro_stress_supported else "disabled"
        )
        self.asr_repair_check.configure(state="normal" if asr_repair_supported else "disabled")
        self.recycle_services_check.configure(
            state="normal" if mode == "silero_rest" else "disabled"
        )
        self.smart_emotion_check.configure(state="normal" if mode == "silero_rest" else "disabled")
        self.yandex_smart_emotion_check.configure(state="normal" if mode == "yandex" else "disabled")
        if hasattr(self, "voxcpm_model_combo"):
            self.voxcpm_model_combo.configure(state="disabled")
        if hasattr(self, "voxcpm_model_hint"):
            self.voxcpm_model_hint.configure(state="disabled")
        for widget_name in ("voxcpm_reference_audio_entry", "voxcpm_reference_text_entry",
                            "voxcpm_reference_browse"):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.configure(state="normal" if shtorm_stress_supported else "disabled")
        self.optimal_settings_button.configure(state="normal" if silero_stress_supported else "disabled")
        self.open_stress_dict_button.configure(
            state="normal" if silero_stress_supported or kokoro_stress_supported else "disabled"
        )
        for pause_widget in (self.comma_break_spin, self.sentence_break_spin, self.paragraph_break_spin):
            pause_widget.configure(state="normal" if pauses_supported else "disabled")
        for pause_widget in (self.colon_break_spin, self.semicolon_break_spin):
            pause_widget.configure(state="normal" if mode == "silero_rest" else "disabled")
        # Attribution is currently not wired to an active provider in the GUI;
        # keeping it disabled prevents a checked but ignored option.
        self.attribution_check.configure(state="disabled")

        is_yandex = mode == "yandex"
        is_livetts = mode == "yandex_livetts"
        self._yandex_frame.configure(text="Yandex LiveTTS (API v3)" if is_livetts else "Yandex SpeechKit (режим yandex)")
        yandex_field_state = "normal" if is_yandex or is_livetts else "disabled"
        self.yandex_api_key_entry.configure(state=yandex_field_state)
        self.yandex_folder_id_entry.configure(state=yandex_field_state)
        self.yandex_voice_combo.configure(state="readonly" if is_yandex else "disabled")
        self.yandex_livetts_voice_combo.configure(state="readonly" if is_livetts else "disabled")
        self.yandex_livetts_speed_spin.configure(state="normal" if is_livetts else "disabled")
        self.yandex_livetts_role_combo.configure(state="readonly" if is_livetts else "disabled")
        for row in (2, 3, 4, 5, 6, 7, 8):
            for widget in self._yandex_frame.grid_slaves(row=row):
                col = int(widget.grid_info().get("column", 0))
                if is_livetts:
                    hide = (row in (2, 6, 7, 8) or (row == 4 and col == 1))
                else:
                    hide = (row in (3, 5) or (row == 4 and col == 2))
                if hide:
                    widget.grid_remove()
                else:
                    widget.grid()

        genvoice_field_state = "normal" if mode == "genvoice" else "disabled"
        self.genvoice_api_key_entry.configure(state=genvoice_field_state)
        self.genvoice_voice_id_entry.configure(state=genvoice_field_state)

        qwen_field_state = "normal" if mode == "qwen_tts" else "disabled"
        self.qwen_api_key_entry.configure(state=qwen_field_state)
        qwen_local_field_state = "normal" if mode == "qwen_tts_local" else "disabled"
        self.qwen_local_url_entry.configure(state=qwen_local_field_state)
        self.qwen_local_start_cmd_entry.configure(state=qwen_local_field_state)
        self.qwen_local_start_cmd_btn.configure(state=qwen_local_field_state)
        self.qwen_local_auto_stop_check.configure(state=qwen_local_field_state)
        self.qwen_local_instruct_entry.configure(state=qwen_local_field_state)
        self.qwen_local_seed_spin.configure(state=qwen_local_field_state)
        self.qwen_local_builtin_btn.configure(state=qwen_local_field_state)
        self.qwen_voice_combo.configure(
            state="readonly" if mode in ("qwen_tts", "qwen_tts_local") else "disabled"
        )
        self.libra_style_combo.configure(state="readonly" if libra_mode else "disabled")
        self.libra_pace_combo.configure(state="readonly" if libra_mode else "disabled")
        self.libra_seed_spin.configure(state="normal" if libra_mode else "disabled")
        self.supertonic3_speed_spin.configure(state="normal" if supertonic3_mode else "disabled")
        self.supertonic3_steps_spin.configure(state="normal" if supertonic3_mode else "disabled")
        self.mat_voice_combo.configure(state="readonly" if mat_mode else "disabled")
        for widget_name in ("qwen_ru_reference_audio_entry", "qwen_ru_reference_text_entry", "qwen_ru_reference_browse"):
            widget=getattr(self,widget_name,None)
            if widget is not None: widget.configure(state="normal" if qwen_ru_mode else "disabled")
        self.dialogue_check.configure(state="disabled" if kitten_mode or qwen_ru_mode else "normal")
        if mode in ("qwen_tts", "qwen_tts_local"):
            self._refresh_qwen_voice_list(mode)

        # Прячем строки настроек, неактуальные для текущего режима, чтобы
        # не перегружать интерфейс полями, которые всё равно ни на что не
        # влияют в этом режиме.
        self._show_row(self.model_label, self.model_row, show=silero_like)
        self._show_row(self.sample_rate_label, self.sample_rate_combo, show=silero_like or model_service_mode)
        self._show_row(self.rest_url_label, self.rest_url_entry, show=mode == "silero_rest")
        self._show_row(self.auto_start_rest_check, show=mode == "silero_rest")
        self._show_row(self.rate_label, self.rate_spin, show=mode == "offline")
        self._show_row(self.cosyvoice_tab_hint, show=model_service_mode)

        # Блок Yandex SpeechKit и блок интонации/пауз (для Silero и
        # CosyVoice — у CosyVoice нет SSML, но паузы вставляются вручную
        # между кусками текста, см. run_cosyvoice) — целиком показываются/
        # прячутся вместе с рамкой.
        self._yandex_frame.pack_forget()
        self._genvoice_frame.pack_forget()
        self._qwen_frame.pack_forget()
        self._libra_frame.pack_forget()
        self._supertonic3_frame.pack_forget()
        self._mat_frame.pack_forget()
        self._qwen_ru_frame.pack_forget()
        self._shtorm_reference_frame.pack_forget()
        self._intonation_frame.pack_forget()
        self._intonation_frame.configure(
            text="Ударения Supertonic 3" if supertonic3_mode else "Интонация, ударения и паузы"
        )
        if mode in ("yandex", "yandex_livetts"):
            self._yandex_frame.pack(fill="x", pady=(8, 0))
        elif mode == "genvoice":
            self._genvoice_frame.pack(fill="x", pady=(8, 0))
        if mode in ("qwen_tts", "qwen_tts_local"):
            self._qwen_frame.pack(fill="x", pady=(8, 0))
        if qwen_ru_mode:
            self._qwen_ru_frame.pack(fill="x", pady=(8, 0))
        if libra_mode:
            self._libra_frame.pack(fill="x", pady=(8, 0))
        if supertonic3_mode:
            self._supertonic3_frame.pack(fill="x", pady=(8, 0))
        if mat_mode:
            self._mat_frame.pack(fill="x", pady=(8, 0))
        if shtorm_stress_supported:
            self._shtorm_reference_frame.pack(fill="x", pady=(8, 0))
        if pauses_supported or stress_controls_supported:
            self._intonation_frame.pack(fill="x", pady=(8, 0))
        self._show_row(
            self.comma_break_label, self.comma_break_spin,
            self.sentence_break_label, self.sentence_break_spin,
            self.paragraph_break_label, self.paragraph_break_spin,
            show=pauses_supported,
        )
        self._show_row(self.colon_break_label, self.colon_break_spin,
                       self.semicolon_break_label, self.semicolon_break_spin,
                       show=mode == "silero_rest")
        self._show_row(self.dash_break_label, self.dash_break_spin, show=False)
        self._show_row(self.silero_ab_combo, self.silero_ab_hint, show=silero_like)
        # "Усиливать интонацию «?!»" — это SSML-фича самого Silero REST;
        # ударения/"ё" — фичи самого Silero — у CosyVoice ничего этого нет,
        # прячем эти конкретные строки внутри общей рамки интонации.
        # The mode specific controls keep Silero's and Kokoro's accentors distinct.
        self._show_row(
            self.stress_engine_label, self.stress_engine_combo, self.stress_engine_hint,
            show=silero_stress_supported,
        )
        self._show_row(
            self.kokoro_stress_label, self.kokoro_stress_combo, self.kokoro_stress_hint,
            show=kokoro_stress_supported,
        )
        self._show_row(
            self.stress_review_check, self.strip_mono_check,
            self.optimal_settings_button, self.open_stress_dict_button,
            show=stress_controls_supported,
        )
        self._show_row(self.yo_check, show=silero_like)
        self._show_row(self.emphasis_check, show=mode == "silero_rest")
        self._show_row(
            self.smart_emotion_check, self.smart_emotion_description,
            show=mode == "silero_rest",
        )

        if mode in ("silero", "silero_rest"):
            self._set_silero_voices()
        elif mode == "offline":
            self._set_offline_voices()
        elif mode == "yandex":
            self._set_yandex_voice_placeholder()
        elif mode == "yandex_livetts":
            self.voice_combo.configure(values=["см. блок «Yandex LiveTTS» ниже"], state="disabled")
            self.voice_combo.current(0)
        elif mode in ("qwen_tts", "qwen_tts_local"):
            self._set_qwen_voice_placeholder()
        elif qwen_ru_mode:
            self.voice_combo.configure(values=["Голос задаётся WAV-образцом ниже"],state="disabled")
            self.voice_combo.current(0)
        elif kitten_mode:
            self._set_kitten_mini_voices()
        elif libra_mode:
            self._set_libra_voices()
        elif supertonic3_mode:
            self._set_supertonic3_voices()
        elif mat_mode:
            self._set_mat_voices()
        elif model_service_mode:
            self._set_cosyvoice_voices()
            if not self._cosyvoice_voices and not self._cosyvoice_refresh_scheduled:
                # Mode widgets are also initialized before mainloop starts.
                # Start the background service/voice lookup only from Tk's
                # event loop, so its worker can safely post UI callbacks.
                self._cosyvoice_refresh_scheduled = True
                self.after_idle(self._refresh_cosyvoice_voices_on_idle)
        elif mode == "piper":
            self._set_piper_voices()
        elif mode == "genvoice":
            self.voice_combo.configure(values=["Голос задаётся по ID в блоке GenVoice"], state="disabled")
            self.voice_combo.current(0)
        else:
            self._set_online_voice()

        self._populate_dialogue_list()

    def _selected_silero_speaker(self) -> str:
        idx = self.voice_combo.current()
        if idx < 0:
            return "xenia"
        return self._silero_voice_keys[idx]

    def _selected_offline_voice_id(self) -> str:
        idx = self.voice_combo.current()
        if idx < 0 or idx >= len(self._offline_voices):
            return ""
        return self._offline_voices[idx]["id"]

    def _selected_yandex_voice(self) -> str:
        idx = self.yandex_voice_combo.current()
        if idx < 0:
            return "alena"
        return self._yandex_voice_keys[idx]

    def _selected_yandex_livetts_voice(self) -> str:
        return self.yandex_livetts_voice_var.get().split(" — ", 1)[0].strip()

    def _update_livetts_role_options(self, _event=None):
        voice = self._selected_yandex_livetts_voice()
        roles = ["(по умолчанию)", *YANDEX_LIVETTS_ROLES.get(voice, ())]
        self.yandex_livetts_role_combo.configure(values=roles)
        if self.yandex_livetts_role_var.get() not in roles:
            self.yandex_livetts_role_var.set("(по умолчанию)")

    def _set_qwen_voice_placeholder(self):
        self.voice_combo.configure(values=["см. блок «Qwen3-TTS» ниже"], state="disabled")
        self.voice_combo.current(0)

    def _set_kitten_mini_voices(self):
        self._kitten_voice_keys=list(KITTEN_MINI_VOICES)
        labels=[f"{key} — {KITTEN_MINI_VOICES[key]}" for key in self._kitten_voice_keys]
        self.voice_combo.configure(values=labels,state="readonly")
        selected=self.kitten_mini_voice_var.get()
        self.voice_combo.current(self._kitten_voice_keys.index(selected) if selected in self._kitten_voice_keys else 0)

    def _selected_kitten_mini_voice(self):
        keys=getattr(self,"_kitten_voice_keys",list(KITTEN_MINI_VOICES))
        idx=self.voice_combo.current()
        return keys[idx] if 0<=idx<len(keys) else "anastasia"

    def _on_kitten_voice_selected(self,_event=None):
        if self._current_mode()=="kitten_mini":
            self.kitten_mini_voice_var.set(self._selected_kitten_mini_voice())

    def _set_libra_voices(self):
        self._libra_voice_keys = list(LIBRA_TTS_VOICES)
        labels = [f"{key} — {LIBRA_TTS_VOICES[key]}" for key in self._libra_voice_keys]
        self.voice_combo.configure(values=labels, state="readonly")
        selected = self.libra_voice_var.get()
        index = self._libra_voice_keys.index(selected) if selected in self._libra_voice_keys else self._libra_voice_keys.index("nina")
        self.voice_combo.current(index)

    def _on_libra_voice_selected(self, _event=None):
        if self._current_mode() == "libra_tts":
            self.libra_voice_var.set(self._selected_libra_voice())

    def _selected_libra_voice(self) -> str:
        keys = getattr(self, "_libra_voice_keys", list(LIBRA_TTS_VOICES))
        index = self.voice_combo.current()
        return keys[index] if 0 <= index < len(keys) else "nina"

    def _selected_libra_style(self) -> str:
        index = self.libra_style_combo.current()
        keys = self._libra_style_keys
        return keys[index] if 0 <= index < len(keys) else "warm"

    def _selected_libra_pace(self) -> str:
        return {"Обычный": "", "Медленный": "slow", "Быстрый": "fast"}.get(
            self.libra_pace_var.get(), ""
        )

    def _set_supertonic3_voices(self):
        self._supertonic3_voice_keys = list(SUPERTONIC3_VOICES)
        labels = [f"{key} — {SUPERTONIC3_VOICES[key]}" for key in self._supertonic3_voice_keys]
        self.voice_combo.configure(values=labels, state="readonly")
        selected = self.supertonic3_voice_var.get()
        index = self._supertonic3_voice_keys.index(selected) if selected in self._supertonic3_voice_keys else self._supertonic3_voice_keys.index(SUPERTONIC3_DEFAULT_VOICE)
        self.voice_combo.current(index)

    def _on_supertonic3_voice_selected(self, _event=None):
        if self._current_mode() == "supertonic3":
            self.supertonic3_voice_var.set(self._selected_supertonic3_voice())

    def _selected_supertonic3_voice(self) -> str:
        keys = getattr(self, "_supertonic3_voice_keys", list(SUPERTONIC3_VOICES))
        index = self.voice_combo.current()
        return keys[index] if 0 <= index < len(keys) else SUPERTONIC3_DEFAULT_VOICE

    def _set_mat_voices(self):
        keys = list(MAT_TTS_VOICES)
        labels = [f"{key} — {MAT_TTS_VOICES[key]}" for key in keys]
        self.voice_combo.configure(values=labels, state="readonly")
        current = self.mat_voice_var.get()
        self.voice_combo.current(keys.index(current) if current in keys else 0)
        self.mat_voice_combo.current(keys.index(current) if current in keys else 0)

    def _on_mat_voice_selected(self, _event=None):
        if self._current_mode() == "mat_tts":
            widget = self.mat_voice_combo if _event and _event.widget == self.mat_voice_combo else self.voice_combo
            idx = widget.current()
            keys = list(MAT_TTS_VOICES)
            if 0 <= idx < len(keys):
                self.mat_voice_var.set(keys[idx])
                self.voice_combo.current(idx)
                self.mat_voice_combo.current(idx)

    def _selected_mat_voice(self) -> str:
        value = self.mat_voice_var.get()
        return value if value in MAT_TTS_VOICES else MAT_TTS_DEFAULT_VOICE

    def _refresh_qwen_voice_list(self, mode: str):
        """Список голосов у облачного (DashScope) и локального (свой
        Gradio-сервер) Qwen3-TTS РАЗНЫЙ — при переключении режима
        перезаполняем self.qwen_voice_combo под нужный список, иначе можно
        было бы выбрать голос, которого у текущего сервера просто нет."""
        voices = QWEN_TTS_LOCAL_VOICES if mode == "qwen_tts_local" else QWEN_TTS_VOICES
        default_voice = QWEN_TTS_LOCAL_DEFAULT_VOICE if mode == "qwen_tts_local" else QWEN_TTS_DEFAULT_VOICE
        new_keys = list(voices.keys())
        if new_keys == getattr(self, "_qwen_voice_keys", None):
            return  # уже тот список — не сбрасываем выбор пользователя зря
        self._qwen_voice_keys = new_keys
        labels = [f"{k} — {v}" for k, v in voices.items()]
        self.qwen_voice_combo.configure(values=labels)
        default_idx = self._qwen_voice_keys.index(default_voice) if default_voice in self._qwen_voice_keys else 0
        self.qwen_voice_var.set(labels[default_idx])

    def _selected_qwen_voice(self) -> str:
        idx = self.qwen_voice_combo.current()
        if idx < 0 or idx >= len(self._qwen_voice_keys):
            return QWEN_TTS_LOCAL_DEFAULT_VOICE if self._current_mode() == "qwen_tts_local" else QWEN_TTS_DEFAULT_VOICE
        return self._qwen_voice_keys[idx]

    def _dialogue_voice_keys(self):
        """Ключи голосов, которые сейчас показаны в списке «Разные голоса
        для диалогов» — зависят от текущего режима: спикеры Silero,
        системные голоса offline или голоса Yandex. Порядок соответствует
        порядку строк в self.dialogue_list."""
        mode = self._current_mode()
        if mode in ("silero", "silero_rest"):
            return list(self._silero_voice_keys)
        if mode == "offline":
            return [v["id"] for v in self._offline_voices]
        if mode == "yandex":
            return list(self._yandex_voice_keys)
        if mode in ("qwen_tts", "qwen_tts_local"):
            return list(self._qwen_voice_keys)
        if mode == "libra_tts":
            return list(LIBRA_TTS_VOICES)
        if mode == "supertonic3":
            return list(SUPERTONIC3_VOICES)
        if mode == "mat_tts":
            return list(MAT_TTS_VOICES)
        if mode in ("cosyvoice", "voxcpm2", "shtorm_voxcpm2", "f5_tts", "kokoro_ru"):
            return list(self._cosyvoice_voices)
        if mode == "piper":
            return list(self._piper_voice_keys) or list(PIPER_VOICES.keys())
        return []

    def _populate_dialogue_list(self):
        """Перезаполняет список голосов для диалогов под текущий режим
        (модель Silero тоже влияет на список спикеров) и включает/выключает
        сам блок в зависимости от того, поддерживает ли режим вообще
        несколько голосов (Google TTS — нет)."""
        mode = self._current_mode()
        self.dialogue_list.delete(0, "end")
        supported = mode in (
            "silero", "silero_rest", "offline", "yandex", "qwen_tts", "qwen_tts_local", "libra_tts", "supertonic3", "mat_tts",
            "cosyvoice", "voxcpm2", "shtorm_voxcpm2", "f5_tts", "kokoro_ru", "piper",
        )

        if mode in ("silero", "silero_rest"):
            for k in self._silero_voice_keys:
                self.dialogue_list.insert("end", f"{k} — {SPEAKER_LABELS.get(k, k)}")
        elif mode == "offline":
            if not self._offline_voices:
                try:
                    self._offline_voices = list_offline_voices()
                except Exception:
                    pass
            for v in self._offline_voices:
                mark = "★ " if v["is_russian"] else ""
                self.dialogue_list.insert("end", f"{mark}{v['name']}")
        elif mode == "yandex":
            for k, v in YANDEX_VOICES.items():
                self.dialogue_list.insert("end", f"{k} — {v}")
        elif mode in ("qwen_tts", "qwen_tts_local"):
            qwen_voices = QWEN_TTS_LOCAL_VOICES if mode == "qwen_tts_local" else QWEN_TTS_VOICES
            for k, v in qwen_voices.items():
                self.dialogue_list.insert("end", f"{k} — {v}")
        elif mode == "libra_tts":
            for k, v in LIBRA_TTS_VOICES.items():
                self.dialogue_list.insert("end", f"{k} — {v}")
        elif mode == "supertonic3":
            for k, v in SUPERTONIC3_VOICES.items():
                self.dialogue_list.insert("end", f"{k} — {v}")
        elif mode == "mat_tts":
            for k, v in MAT_TTS_VOICES.items():
                self.dialogue_list.insert("end", f"{k} — {v}")
        elif mode in ("cosyvoice", "voxcpm2", "shtorm_voxcpm2", "f5_tts", "kokoro_ru"):
            for k in self._cosyvoice_voices:
                self.dialogue_list.insert("end", k)
            if len(self._cosyvoice_voices) < 2:
                supported = False
        elif mode == "piper":
            for k, v in PIPER_VOICES.items():
                self.dialogue_list.insert("end", f"{k} — {v}")
            if len(PIPER_VOICES) < 2:
                supported = False

        if supported:
            self.dialogue_unavailable_label.pack_forget()
            self.dialogue_check.configure(state="normal")
            self._attribution_section.pack(fill="x")
            # по умолчанию выделены все голоса — реальный набор всё равно
            # отфильтруется в _selected_dialogue_voices (основной голос
            # исключается, недоступные голоса модели отсеются в run_*)
            for i in range(self.dialogue_list.size()):
                self.dialogue_list.selection_set(i)
        else:
            self.dialogue_var.set(False)
            self.dialogue_check.configure(state="disabled")
            self.dialogue_unavailable_label.pack(anchor="w", pady=(2, 0))
            self._attribution_section.pack_forget()

        self._on_dialogue_toggle()

    def _on_dialogue_toggle(self):
        self.dialogue_list.configure(
            state="normal" if self.dialogue_var.get() else "disabled"
        )

    def _open_stress_dictionary(self):
        """Opens forced_stress_words.json (absolute-priority manual stress dictionary) in the
        system's default editor. Entries look like "слово": "сл+ово" ('+' BEFORE the stressed
        vowel); the file is re-read at the start of every synthesis run."""
        try:
            from fb2_reader import ensure_forced_stress_file
            path = ensure_forced_stress_file()
            if sys.platform == "win32":
                # Notepad explicitly: the default .json handler may be an IDE (e.g. Cursor) that asks to sign in
                try:
                    subprocess.Popen(["notepad.exe", str(path)])
                except OSError:
                    os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
            self.log("Словарь открыт. После редактирования сохраните файл и перезапустите главу. "
                     "Каждая форма слова пишется с новой строки.")
        except Exception as e:
            messagebox.showerror("Словарь ударений", f"Не удалось открыть файл: {e}")

    def _lock_llm_features(self):
        """Fully local/free mode: speaker attribution and the cloud smart emotions (Yandex) are
        switched off and their controls greyed out. The Silero smart emotion stays available: it
        uses only the built-in local LLM (provider "builtin", see _builtin_emotion_credentials)."""
        for name in ("attribution_var", "yandex_smart_emotion_var"):
            var = getattr(self, name, None)
            if var is not None:
                var.set(False)
        for name in ("attribution_check",):
            w = getattr(self, name, None)
            if w is not None:
                try:
                    w.configure(state="disabled")
                except Exception:
                    pass
        self._on_attribution_toggle()

    def _on_attribution_toggle(self):
        state = "normal" if self.attribution_var.get() else "disabled"
        self.attribution_api_key_entry.configure(state=state)
        self.attribution_model_entry.configure(state=state)
        self.attribution_folder_id_entry.configure(state=state)
        self.attribution_ollama_host_entry.configure(state=state)
        self.attribution_use_yandex_btn.configure(state=state)
        self.attribution_provider_combo.configure(state="readonly" if self.attribution_var.get() else "disabled")

    def _on_stress_engine_change(self):
        # Stress is LLM-free; legacy values map to the layered silero mode.
        if self.stress_engine_var.get() not in ("native", "silero", "none"):
            self.stress_engine_var.set("native")
        # The visible choice is the single source of truth. Keep the hidden
        # legacy variable in sync for old settings and synthesis call sites.
        self.accent_var.set(self.stress_engine_var.get() != "none")

    def _current_attribution_provider_key(self):
        return self._attribution_provider_by_title.get(
            self.attribution_provider_var.get(), DEFAULT_ATTRIBUTION_PROVIDER
        )

    def _on_attribution_provider_change(self, reset_model=True):
        provider = self._current_attribution_provider_key()
        info = ATTRIBUTION_PROVIDERS[provider]
        if reset_model:
            self.attribution_model_var.set(info["default_model"])
        self.attribution_key_hint_label.configure(text=info["key_hint"])
        key_labels = {
            "yandexgpt": "Yandex API-ключ:", "gemini": "Google API-ключ:",
            "anthropic": "Anthropic API-ключ:",
        }
        self.attribution_key_label.configure(text=key_labels.get(provider, "API-ключ:"))
        needs_folder = provider == "yandexgpt"
        if needs_folder:
            self.attribution_folder_label.master.pack(fill="x", pady=(2, 2))
            self.attribution_use_yandex_btn.pack(anchor="w", pady=(2, 2))
        else:
            self.attribution_folder_label.master.pack_forget()
            self.attribution_use_yandex_btn.pack_forget()
        if provider in ("ollama", "lmstudio"):
            self.attribution_ollama_host_label.master.pack(fill="x", pady=(2, 2))
        else:
            self.attribution_ollama_host_label.master.pack_forget()

    def _attribution_effective_key(self, provider=None) -> str:
        """Attribution key; for Yandex it falls back to the Yandex SpeechKit key field and then
        to the YANDEX_API_KEY environment variable."""
        provider = provider or self._current_attribution_provider_key()
        key = self.attribution_api_key_var.get().strip()
        if not key and provider == "yandexgpt":
            key = (self.yandex_api_key_var.get().strip()
                   or os.environ.get("YANDEX_API_KEY", "").strip())
        return key

    def _attribution_effective_folder(self) -> str:
        return (self.attribution_folder_id_var.get().strip()
                or self.yandex_folder_id_var.get().strip()
                or os.environ.get("YANDEX_FOLDER_ID", "").strip())

    @staticmethod
    def _builtin_emotion_credentials() -> dict:
        """Smart emotion of Silero REST in the local/free mode: only the built-in local LLM
        (llm_rest_service.py, started on demand by stress_llm.ensure_builtin_service)."""
        return {"api_key": "", "model": "builtin", "provider": "builtin", "folder_id": "", "ollama_host": ""}

    def _selected_attribution(self, ignore_checkbox: bool = False):
        """{"api_key":..., "model":..., "provider":..., "folder_id":...,
        "ollama_host":...}, если включена галочка «Определять, какой
        персонаж говорит» и (есть ключ, либо провайдер — локальный Ollama,
        которому ключ не нужен) — иначе None (тогда голоса для диалогов
        просто чередуются по кругу, без LLM).

        ignore_checkbox=True — использовать те же поля ключа/модели/провайдера
        независимо от этой галочки: нужно для «умной эмоции» Yandex/Silero
        (--yandex-smart-emotion/--smart-emotion), которая пользуется тем же
        LLM-ключом, но не обязана требовать одновременно включённой
        атрибуции говорящих."""
        return None   # local/free mode: no LLM attribution / emotions (see _lock_llm_features)
        if not ignore_checkbox and not self.attribution_var.get():
            return None
        provider = self._current_attribution_provider_key()
        api_key = self._attribution_effective_key(provider)
        if not api_key:
            return None
        model = self.attribution_model_var.get().strip() \
            or ATTRIBUTION_PROVIDERS[provider]["default_model"]
        folder_id = self._attribution_effective_folder()
        ollama_host = self.ollama_host_var.get().strip()
        return {"api_key": api_key, "model": model, "provider": provider,
                "folder_id": folder_id, "ollama_host": ollama_host}

    def _open_character_voices_dialog(self):
        """Окно ручной привязки голоса к персонажу: редактирует
        dialogue_characters.json в папке вывода (тот же файл, который
        автоматически заполняет атрибуция говорящих) — имя персонажа ->
        голос текущего режима. Привязка действует на все главы, которые
        озвучиваются после сохранения (уже готовые файлы не перезаписываются)."""
        keys = self._dialogue_voice_keys()
        if not keys:
            messagebox.showinfo(
                "Голоса персонажей",
                "В текущем режиме нет нескольких голосов для диалогов — выберите режим "
                "с набором голосов (Silero, Yandex, Qwen, Piper, CosyVoice).",
            )
            return
        labels = [self.dialogue_list.get(i) for i in range(self.dialogue_list.size())]
        if len(labels) != len(keys):
            labels = list(keys)
        label_by_key = dict(zip(keys, labels))
        key_by_label = {v: k for k, v in label_by_key.items()}

        outdir = Path(self.outdir_var.get().strip() or "audiobook_output")
        mapping = _load_character_voice_map(outdir)

        win = tk.Toplevel(self)
        win.title("Голоса персонажей")
        win.geometry("560x420")
        win.transient(self)

        ttk.Label(
            win, wraplength=520, foreground="#555", justify="left",
            text=f"Файл: {outdir / 'dialogue_characters.json'}\n"
                 "Имя персонажа (как его определяет LLM, в нижнем регистре) -> голос. Новые "
                 "персонажи получают голос автоматически (по полу имени, если он понятен); "
                 "здесь можно закрепить конкретный голос вручную.",
        ).pack(anchor="w", padx=10, pady=(10, 6))

        tree = ttk.Treeview(win, columns=("name", "voice"), show="headings", height=10)
        tree.heading("name", text="Персонаж")
        tree.heading("voice", text="Голос")
        tree.column("name", width=220)
        tree.column("voice", width=300)
        tree.pack(fill="both", expand=True, padx=10)

        def refresh():
            tree.delete(*tree.get_children())
            for name in sorted(mapping):
                tree.insert("", "end", iid=name, values=(name, label_by_key.get(mapping[name], mapping[name])))

        form = ttk.Frame(win)
        form.pack(fill="x", padx=10, pady=8)
        name_var = tk.StringVar()
        voice_var = tk.StringVar()
        ttk.Entry(form, textvariable=name_var, width=22).pack(side="left")
        voice_combo = ttk.Combobox(form, textvariable=voice_var, values=labels, state="readonly", width=32)
        voice_combo.pack(side="left", padx=6)

        def on_select(_e=None):
            sel = tree.selection()
            if sel:
                name_var.set(sel[0])
                voice_var.set(label_by_key.get(mapping[sel[0]], mapping[sel[0]]))

        tree.bind("<<TreeviewSelect>>", on_select)

        def set_binding():
            name = name_var.get().strip().lower()
            voice = key_by_label.get(voice_var.get())
            if not name or not voice:
                return
            mapping[name] = voice
            refresh()

        def delete_binding():
            for iid in tree.selection():
                mapping.pop(iid, None)
            refresh()

        def save_and_close():
            outdir.mkdir(parents=True, exist_ok=True)
            _save_character_voice_map(outdir, mapping)
            win.destroy()

        ttk.Button(form, text="Привязать", command=set_binding).pack(side="left")
        btns = ttk.Frame(win)
        btns.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(btns, text="Удалить выбранного", command=delete_binding).pack(side="left")
        ttk.Button(btns, text="Сохранить и закрыть", command=save_and_close).pack(side="right")
        ttk.Button(btns, text="Отмена", command=win.destroy).pack(side="right", padx=6)
        refresh()

    def _selected_dialogue_voices(self):
        """Список ключей голосов для диалогов в текущем режиме, если
        включена галочка «Разные голоса для диалогов» — иначе None (значит,
        диалоги звучат тем же голосом, что и вся книга, как раньше).
        Основной голос («Голос:» / голос Yandex) исключается из списка,
        чтобы диалог не совпадал по тембру с авторской речью."""
        if not self.dialogue_var.get():
            return None
        mode = self._current_mode()
        if mode in ("kitten_mini", "qwen_ru_stress"):
            return None
        if mode == "yandex":
            main_voice = self._selected_yandex_voice()
        elif mode == "yandex_livetts":
            main_voice = "irina"
        elif mode in ("qwen_tts", "qwen_tts_local"):
            main_voice = self._selected_qwen_voice()
        elif mode in ("silero", "silero_rest"):
            main_voice = self._selected_silero_speaker()
        elif mode == "offline":
            main_voice = self._selected_offline_voice_id()
        elif mode in ("cosyvoice", "voxcpm2", "shtorm_voxcpm2", "f5_tts", "kokoro_ru"):
            main_voice = self._selected_cosyvoice_voice()
        elif mode == "libra_tts":
            main_voice = self._selected_libra_voice()
        elif mode == "mat_tts":
            main_voice = self._selected_mat_voice()
        elif mode == "supertonic3":
            main_voice = self._selected_supertonic3_voice()
        elif mode == "kitten_mini":
            main_voice = self._selected_kitten_mini_voice()
        elif mode == "piper":
            main_voice = self._selected_piper_voice()
        else:
            return None
        keys = self._dialogue_voice_keys()
        sel = self.dialogue_list.curselection()
        voices = [keys[i] for i in sel if i < len(keys) and keys[i] != main_voice]
        return voices or None

    def _set_busy(self, busy: bool):
        state = "disabled" if busy else "normal"
        self.start_btn.configure(state=state)
        self.stop_btn.configure(state="normal" if busy else "disabled")
        if busy:
            self.progress.configure(value=0)
            self.progress_label.configure(text="Подготовка…")
        else:
            self.progress.configure(value=0)
            self.progress_label.configure(text="")

    def _on_synthesis_progress(self, chapter_pos: int, chapters_total: int,
                                fragment_done: int, fragments_total: int):
        """Колбэк из run_silero/run_silero_rest/run_online/run_offline —
        считает реальный процент выполнения (не "бегающую" полоску) и
        обновляет прогресс-бар и подпись под ним. Вызывается из рабочего
        потока, поэтому обновление виджетов идёт через self.after."""
        chapters_total = max(1, chapters_total)
        fragments_total = max(1, fragments_total)
        fraction = ((chapter_pos - 1) + (fragment_done / fragments_total)) / chapters_total
        fraction = min(1.0, max(0.0, fraction))
        percent = fraction * 100

        def update():
            self.progress.configure(value=fraction * 1000)
            self.progress_label.configure(
                text=f"Глава {chapter_pos}/{chapters_total} · фрагмент {fragment_done}/{fragments_total} "
                     f"· {percent:.0f}%"
            )
            self.ac_on_synthesis_progress(chapter_pos, chapters_total, fragment_done, fragments_total)

        self._post_ui( update)











    def request_stop(self):
        self._stop_requested = True
        self.log("Запрошена остановка после текущей главы…")

    def check_ambiguous_stress(self):
        """Кнопка «Показать текст главы с ударениями» (вкладка «Проверка ударений»): сухой прогон ТОЙ ЖЕ цепочки, что получает озвучка (числа -> слова,
        словарь forced_stress_words.json -> silero-stress -> грамматический шлюз slovnet ->
        global_prose_sanitizer), но без синтеза звука. Результат — текст с «+» в окне."""
        if self._worker and self._worker.is_alive():
            messagebox.showinfo("Проверка ударений", "Дождитесь окончания текущей озвучки.")
            return
        if not self.chapters:
            messagebox.showwarning("Проверка ударений", "Сначала загрузите книгу.")
            return
        sel = self.chapters_list.curselection()
        idx = sel[0] if sel else 0
        try:                                    # tab «Проверка ударений»: a single chapter typed in its «Главы» field wins
            from gui_stress_review import _parse_chapters
            only = _parse_chapters(self.sv_chapters_var.get(), len(self.chapters))
            if only and len(only) == 1:
                idx, sel = next(iter(only)), ()
        except Exception:
            pass
        title, text = self.chapters[idx]
        if len(sel) == 1:                       # a single chapter with a fragment range -> only that fragment
            try:
                a, b = int(self.char_from_var.get()), int(self.char_to_var.get())
                a = max(0, min(a, len(text)))
                b = max(a, min(b, len(text))) if b > 0 else len(text)
                text = text[a:b]
            except (ValueError, tk.TclError):
                pass
        strip_mono = self.strip_mono_var.get()
        book_overrides = book_manual_stress_overrides_path(self.book_path) if self.book_path else None
        self.log(f"\n--- Проверка ударений (сухой прогон, без звука): «{title}», {len(text)} символов ---")
        self.check_stress_btn.configure(state="disabled")

        def worker():
            try:
                marked, info = stress_dry_run(
                    text, strip_monosyllables=strip_mono, book_overrides_path=book_overrides,
                    progress_cb=lambda msg: self._post_ui( self.log, msg))
            except Exception as e:
                self._post_ui( self.log, f"Проверка ударений не удалась: {type(e).__name__}: {e}")
                self._post_ui( messagebox.showerror, "Проверка ударений", f"{type(e).__name__}: {e}")
                self._post_ui( lambda: self.check_stress_btn.configure(state="normal"))
                return

            def done():
                self.check_stress_btn.configure(state="normal")
                report_path = ""
                if self.book_path:
                    try:
                        from stress_postcheck import save_report
                        report_path = save_report(
                            str(Path(self.book_path).with_suffix(".stress_postcheck.json")),
                            text=text, items=info.get("postcheck", []))
                    except Exception as e:
                        self.log(f"Отчёт постпроверки не сохранён: {type(e).__name__}: {e}")
                self.log(f"Готово за {info['seconds']:.1f} с. "
                         f"меток «+»: {info['marks']}; слов из словаря в базе: {info['dictionary_words']}; "
                         f"замен е→ё: {info['yo_swapped']}; проставлено silero-stress: {info['silero_filled']}; "
                         f"подозрительных мест после проверки: {info.get('postcheck_count', 0)}.")
                if report_path:
                    self.log(f"Отчёт постпроверки: {report_path}")
                for item in info.get("postcheck", [])[:10]:
                    self.log(f"  review: {item['word']} — {', '.join(item['reasons'])} "
                             f"({', '.join(item['readings'])})")
                self._show_stress_preview(title, marked, info)

            self._post_ui( done)

        threading.Thread(target=worker, daemon=True).start()

    def _show_stress_preview(self, title: str, marked: str, info: dict):
        """Окно с текстом главы после всех слоёв ударений («+» подсвечены); можно копировать/сохранять."""
        win = tk.Toplevel(self)
        win.title(f"Ударения: {title}")
        win.geometry("980x640")
        head = (f"silero-stress: {'да' if info['silero_stress'] else 'нет'}  |  "
                f"меток «+»: {info['marks']}  |  е→ё: {info['yo_swapped']}  |  {info['seconds']:.1f} с")
        ttk.Label(win, text=head).pack(anchor="w", padx=8, pady=(8, 2))
        ttk.Label(win, text="Ошибку правьте в forced_stress_words.json (кнопка «Открыть словарь ударений»): "
                            "«слово»: «сл+ово», затем снова «Показать текст главы с ударениями» (вкладка «Проверка ударений»).",
                  foreground="#555").pack(anchor="w", padx=8)
        frame = ttk.Frame(win)
        frame.pack(fill="both", expand=True, padx=8, pady=6)
        txt = tk.Text(frame, wrap="word", font=("Consolas", 12))
        sb = ttk.Scrollbar(frame, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        txt.pack(side="left", fill="both", expand=True)
        txt.insert("1.0", marked)
        txt.tag_configure("mark", background="#ffe08a", foreground="#7a1f00")
        for m in re.finditer(r"\+[А-Яа-яЁё]", marked):
            txt.tag_add("mark", f"1.0+{m.start()}c", f"1.0+{m.end()}c")
        txt.configure(state="disabled")
        row = ttk.Frame(win)
        row.pack(fill="x", padx=8, pady=(0, 8))

        def copy():
            self.clipboard_clear()
            self.clipboard_append(marked)

        def save():
            safe_title = re.sub(r"[^\w-]+", "_", title).strip("_") or "chapter"
            path = filedialog.asksaveasfilename(parent=win, defaultextension=".txt",
                                                initialfile=f"{safe_title}_ударения.txt",
                                                filetypes=[("Text", "*.txt")])
            if path:
                Path(path).write_text(marked, encoding="utf-8")
                self.log(f"Текст с ударениями сохранён: {path}")

        ttk.Button(row, text="Копировать", command=copy).pack(side="left")
        ttk.Button(row, text="Сохранить…", command=save).pack(side="left", padx=6)
        ttk.Button(row, text="Закрыть", command=win.destroy).pack(side="right")

    def _open_file_externally(self, path: Path):
        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as e:
            messagebox.showerror("Не удалось открыть файл", f"{path}\n\n{e}")

    def start_synthesis(self):
        if self._worker and self._worker.is_alive():
            messagebox.showinfo("Озвучка", "Озвучка уже выполняется.")
            return
        if not self.chapters:
            messagebox.showwarning("Озвучка", "Сначала загрузите книгу.")
            return

        mode = self._current_mode()
        outdir = Path(self.outdir_var.get().strip() or "audiobook_output")
        if mode in ("silero", "silero_rest"):
            ab_profile = self.silero_ab_var.get()
            if ab_profile.startswith("A"):
                outdir = outdir / "Silero_AB_A_native"
            elif ab_profile.startswith("B"):
                outdir = outdir / "Silero_AB_B_layered"
        start = max(1, int(self.start_var.get()))
        play = self.play_var.get()

        sel = self.chapters_list.curselection()
        chapter_indices = sorted(i + 1 for i in sel) if sel else None
        char_ranges = None
        if chapter_indices and len(chapter_indices) == 1:
            idx = chapter_indices[0]
            n = len(self.chapters[idx - 1][1])
            a, b = int(self.char_from_var.get()), int(self.char_to_var.get())
            a = max(0, min(a, n))
            b = max(a, min(b, n)) if b > 0 else n
            if a > 0 or b < n:
                char_ranges = {idx: (a, b)}

        dialogue_voices = self._selected_dialogue_voices()

        attribution = self._selected_attribution()

        self._save_settings()

        self._stop_requested = False
        self._set_busy(True)
        if chapter_indices:
            self.log(f"\n--- Старт озвучки: режим {mode}, главы {chapter_indices}"
                      f"{' (кусок)' if char_ranges else ''} ---")
        else:
            self.log(f"\n--- Старт озвучки: режим {mode}, с главы {start} ---")

        def worker():
            old_stdout = sys.stdout
            sys.stdout = TextRedirector(self.log_text, self._post_ui)
            self._synthesis_had_failures = None
            try:
                if mode == "online":
                    run_online(self.chapters, outdir, play, start, voice_lang="ru",
                               on_progress=self._on_synthesis_progress,
                               chapter_indices=chapter_indices, char_ranges=char_ranges,
                               dialogue_voices=dialogue_voices,
                               should_stop=lambda: self._stop_requested,
                               play_fn=self._embedded_play,
                               book_stress_overrides_path=(
                                   book_manual_stress_overrides_path(self.book_path) if self.book_path else None
                               ))
                elif mode == "silero":
                    run_silero(
                        self.chapters,
                        outdir,
                        start,
                        self._selected_silero_speaker(),
                        int(self.sample_rate_var.get()),
                        play,
                        model_id=self._selected_model_id(),
                        sentence_break_ms=int(self.sentence_break_var.get()),
                        paragraph_break_ms=int(self.paragraph_break_var.get()),
                        comma_break_ms=int(self.comma_break_var.get()),
                        dash_break_ms=int(self.dash_break_var.get()),
                        colon_break_ms=int(self.colon_break_var.get()),
                        semicolon_break_ms=int(self.semicolon_break_var.get()),
                        put_accent=self.accent_var.get(),
                        put_yo=self.yo_var.get(),
                        stress_engine=self.stress_engine_var.get(),
                        strip_monosyllables=self.strip_mono_var.get(),
                        stress_review=self.stress_review_var.get(),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices,
                        char_ranges=char_ranges,
                        dialogue_speakers=dialogue_voices,
                        attribution=attribution,
                        should_stop=lambda: self._stop_requested,
                        play_fn=self._embedded_play,
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path)
                            if self.book_path else None
                        ),
                    )
                elif mode == "silero_rest":
                    rest_url = self.rest_url_var.get().strip()
                    if self.auto_start_rest_var.get() and self._rest_url_is_local(rest_url):
                        if not self._ping_rest_service(rest_url):
                            self._post_ui( lambda: self.log(
                                "Сервис Silero REST не отвечает — запускаю его автоматически "
                                "(без отдельной консоли)…"
                            ))
                            if not self._ensure_rest_service_running(rest_url):
                                raise RuntimeError(
                                    "Не удалось автоматически запустить сервис Silero REST. "
                                    "Подробности — в журнале выше. Можно также запустить его "
                                    "вручную (см. README) или выбрать режим «Silero (локально)»."
                                )
                    run_silero_rest(
                        self.chapters,
                        outdir,
                        start,
                        self._selected_silero_speaker(),
                        int(self.sample_rate_var.get()),
                        play,
                        rest_url,
                        int(self.sentence_break_var.get()),
                        int(self.paragraph_break_var.get()),
                        int(self.comma_break_var.get()),
                        emphasize=self.emphasis_var.get(),
                        model_id=self._selected_model_id(),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices,
                        char_ranges=char_ranges,
                        dialogue_speakers=dialogue_voices,
                        attribution=attribution,
                        should_stop=lambda: self._stop_requested,
                        play_fn=self._embedded_play,
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path)
                            if self.book_path else None
                        ),
                        stress_engine=self.stress_engine_var.get(),
                        put_accent=self.accent_var.get(),
                        smart_emotion=self.smart_emotion_var.get(),
                        emotion_attribution=(self._builtin_emotion_credentials()
                                             if self.smart_emotion_var.get() else None),
                        strip_monosyllables=self.strip_mono_var.get(),
                        stress_review=self.stress_review_var.get(),
                        asr_repair=self.asr_repair_var.get(),
                    )
                elif mode in ("yandex", "yandex_livetts"):
                    is_livetts = mode == "yandex_livetts"
                    run_yandex(
                        self.chapters,
                        outdir,
                        start,
                        play,
                        self.yandex_api_key_var.get().strip(),
                        self.yandex_folder_id_var.get().strip(),
                        voice=(self._selected_yandex_livetts_voice() if is_livetts
                               else self._selected_yandex_voice()),
                        speed=float(self.yandex_livetts_speed_var.get() if is_livetts
                                    else self.yandex_speed_var.get()),
                        emotion=self.yandex_emotion_var.get().strip(),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices,
                        char_ranges=char_ranges,
                        dialogue_voices=dialogue_voices,
                        attribution=attribution,
                        should_stop=lambda: self._stop_requested,
                        play_fn=self._embedded_play,
                        smart_emotion=False,
                        emotion_attribution=self._selected_attribution(ignore_checkbox=True),
                        livetts=is_livetts,
                        livetts_role=(self.yandex_livetts_role_var.get()
                                      if self.yandex_livetts_role_var.get() != "(по умолчанию)" else ""),
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path) if self.book_path else None
                        ),
                    )
                elif mode == "genvoice":
                    run_genvoice(
                        self.chapters, outdir, start, play,
                        self.genvoice_api_key_var.get().strip(),
                        self.genvoice_voice_id_var.get().strip(),
                        speed=float(self.genvoice_speed_var.get()),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices, char_ranges=char_ranges,
                        should_stop=lambda: self._stop_requested,
                        play_fn=self._embedded_play,
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path)
                            if self.book_path else None
                        ),
                        strip_monosyllables=self.strip_mono_var.get(),
                    )
                elif mode == "qwen_tts":
                    run_qwen_tts(
                        self.chapters,
                        outdir,
                        start,
                        play,
                        self.qwen_api_key_var.get().strip(),
                        voice=self._selected_qwen_voice(),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices,
                        char_ranges=char_ranges,
                        dialogue_voices=dialogue_voices,
                        attribution=attribution,
                        should_stop=lambda: self._stop_requested,
                        play_fn=self._embedded_play,
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path) if self.book_path else None
                        ),
                    )
                elif mode == "qwen_tts_local":
                    q_local_url = self.qwen_local_url_var.get().strip() or QWEN_TTS_LOCAL_DEFAULT_URL
                    self._post_ui( lambda: self.log(
                        "Проверяю локальный сервер Qwen3-TTS (при необходимости запущу "
                        "автоматически, без отдельной консоли)…"
                    ))
                    if not self._ensure_qwen_local_service_running(
                        q_local_url, self.qwen_local_start_cmd_var.get().strip()
                    ):
                        raise RuntimeError(
                            "Не удалось автоматически запустить локальный сервер Qwen3-TTS. "
                            "Подробности — в журнале выше и в logs\\fb2_reader_gui.log. "
                            "Проверьте команду автозапуска в блоке «Qwen3-TTS» справа."
                        )
                    try:
                        run_qwen_tts_local(
                            self.chapters,
                            outdir,
                            start,
                            play,
                            q_local_url,
                            voice=self._selected_qwen_voice(),
                            instruct=self.qwen_local_instruct_var.get().strip(),
                            seed=self.qwen_local_seed_var.get(),
                            on_progress=self._on_synthesis_progress,
                            chapter_indices=chapter_indices,
                            char_ranges=char_ranges,
                            dialogue_voices=dialogue_voices,
                            attribution=attribution,
                            should_stop=lambda: self._stop_requested,
                            play_fn=self._embedded_play,
                            book_stress_overrides_path=(
                                book_manual_stress_overrides_path(self.book_path) if self.book_path else None
                            ),
                        )
                    finally:
                        if self.qwen_local_auto_stop_var.get():
                            self._stop_qwen_local_service()
                elif mode == "qwen_ru_stress":
                    self._post_ui(lambda:self.log("Проверяю локальный Qwen Ru-Stress-CF…"))
                    if not self._ensure_qwen_ru_stress_service_running():
                        raise RuntimeError("Не удалось запустить Qwen Ru-Stress-CF. Проверьте install.bat qwen-ru-stress и журнал.")
                    run_qwen_ru_stress(
                        self.chapters,outdir,start,play,QWEN_RU_STRESS_DEFAULT_URL,
                        reference_audio=self.qwen_ru_reference_audio_var.get().strip(),
                        reference_text=self.qwen_ru_reference_text_var.get().strip(),seed=42,
                        on_progress=self._on_synthesis_progress,chapter_indices=chapter_indices,
                        char_ranges=char_ranges,should_stop=lambda:self._stop_requested,
                        play_fn=self._embedded_play,stress_engine=self.stress_engine_var.get(),
                        stress_review=self.stress_review_var.get(),strip_monosyllables=self.strip_mono_var.get(),
                        book_stress_overrides_path=book_manual_stress_overrides_path(self.book_path) if self.book_path else None)
                elif mode == "kitten_mini":
                    self._post_ui(lambda:self.log("Проверяю локальный KittenTTS 2 Mini…"))
                    if not self._ensure_kitten_mini_service_running():
                        raise RuntimeError("Не удалось запустить KittenTTS 2 Mini. Проверьте install.bat kitten-mini и журнал.")
                    run_kitten_mini(
                        self.chapters,outdir,start,play,KITTEN_MINI_DEFAULT_URL,
                        voice=self._selected_kitten_mini_voice(),on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices,char_ranges=char_ranges,
                        should_stop=lambda:self._stop_requested,play_fn=self._embedded_play,
                        book_stress_overrides_path=book_manual_stress_overrides_path(self.book_path) if self.book_path else None,
                        stress_engine=self.stress_engine_var.get(),stress_review=self.stress_review_var.get(),
                        strip_monosyllables=self.strip_mono_var.get())
                elif mode == "libra_tts":
                    self._post_ui(lambda: self.log(
                        "Проверяю локальный сервис Libra-TTS (первая загрузка модели может занять несколько минут)…"
                    ))
                    if not self._ensure_libra_service_running():
                        raise RuntimeError(
                            "Не удалось запустить Libra-TTS. Проверьте install.bat libra и "
                            "последние строки журнала сервиса."
                        )
                    style = self._selected_libra_style()
                    run_libra_tts(
                        self.chapters, outdir, start, play, LIBRA_TTS_DEFAULT_URL,
                        voice=self._selected_libra_voice(), style=style,
                        pace=self._selected_libra_pace(), seed=self.libra_seed_var.get(),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices, char_ranges=char_ranges,
                        dialogue_voices=dialogue_voices, attribution=attribution,
                        should_stop=lambda: self._stop_requested, play_fn=self._embedded_play,
                        stress_engine=self.stress_engine_var.get(),
                        strip_monosyllables=self.strip_mono_var.get(),
                        stress_review=self.stress_review_var.get(),
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path) if self.book_path else None
                        ),
                    )
                elif mode == "supertonic3":
                    self._post_ui(lambda: self.log(
                        "Проверяю локальный сервис Supertonic 3 (первая загрузка может занять несколько минут)…"
                    ))
                    if not self._ensure_supertonic3_service_running():
                        raise RuntimeError(
                            "Не удалось запустить Supertonic 3. Проверьте install.bat supertonic и "
                            "последние строки журнала сервиса."
                        )
                    run_supertonic3(
                        self.chapters, outdir, start, play, SUPERTONIC3_DEFAULT_URL,
                        voice=self._selected_supertonic3_voice(),
                        speed=float(self.supertonic3_speed_var.get()),
                        steps=int(self.supertonic3_steps_var.get()),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices, char_ranges=char_ranges,
                        dialogue_voices=dialogue_voices, attribution=attribution,
                        should_stop=lambda: self._stop_requested, play_fn=self._embedded_play,
                        stress_engine=self.stress_engine_var.get(),
                        strip_monosyllables=self.strip_mono_var.get(),
                        stress_review=self.stress_review_var.get(),
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path) if self.book_path else None
                        ),
                    )
                elif mode == "mat_tts":
                    self._post_ui(lambda: self.log("Загружаю Mat-TTS v2; первая загрузка модели может занять несколько минут…"))
                    if not self._ensure_mat_tts_service_running():
                        raise RuntimeError("Не удалось запустить Mat-TTS v2. Проверьте install.bat mat-tts и журнал сервиса.")
                    run_mat_tts(
                        self.chapters, outdir, start, play, MAT_TTS_DEFAULT_URL,
                        voice=self._selected_mat_voice(), on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices, char_ranges=char_ranges,
                        dialogue_voices=dialogue_voices, attribution=attribution,
                        should_stop=lambda: self._stop_requested, play_fn=self._embedded_play,
                        stress_engine=self.stress_engine_var.get(),
                        strip_monosyllables=self.strip_mono_var.get(),
                        stress_review=self.stress_review_var.get(),
                        book_stress_overrides_path=(book_manual_stress_overrides_path(self.book_path) if self.book_path else None),
                    )
                elif mode in ("cosyvoice", "voxcpm2", "shtorm_voxcpm2", "f5_tts", "kokoro_ru"):
                    cv_rest_url = self.cosyvoice_rest_url_var.get().strip() or COSYVOICE_DEFAULT_REST_URL
                    if mode == "shtorm_voxcpm2" and not self.voxcpm_reference_audio_var.get().strip():
                        raise RuntimeError(
                            "Для стабильного тембра Shtorm выберите образец голоса 5–15 секунд "
                            "в настройках отдельного режима Shtorm VoxCPM2. Без него модель "
                            "сэмплирует новый голос для каждого фрагмента."
                        )
                    if self._rest_url_is_local(cv_rest_url):
                        service_label = {
                            "voxcpm2": "VoxCPM2",
                            "shtorm_voxcpm2": "Shtorm-VoxCPM2-RU",
                            "f5_tts": "F5-TTS",
                            "kokoro_ru": "Kokoro-RU",
                        }.get(mode, "CosyVoice")
                        # Не просто "не отвечает вообще" - вызываем всегда,
                        # т.к. _ensure_cosyvoice_service_running сам умеет
                        # отличить "сервис отвечает, но модель не
                        # загрузилась" (зомби-процесс с прошлого раза) от
                        # по-настоящему готового сервиса, и перезапускает
                        # его в первом случае.
                        self._post_ui( lambda: self.log(
                            f"Проверяю сервис {service_label} (при необходимости запущу/перезапущу "
                            "его автоматически, без отдельной консоли)…"
                        ))
                        if not self._ensure_cosyvoice_service_running(cv_rest_url):
                            raise RuntimeError(
                                f"Не удалось автоматически запустить сервис {service_label}. "
                                "Подробности — в журнале выше и в logs\\fb2_reader_gui.log. "
                                f"Проверьте, что install.bat успешно поставил {service_label}."
                            )
                    cv_stats = run_cosyvoice(
                        self.chapters,
                        outdir,
                        start,
                        self._selected_cosyvoice_voice(),
                        int(self.sample_rate_var.get()),
                        play,
                        cv_rest_url,
                        sentence_break_ms=int(self.sentence_break_var.get()),
                        paragraph_break_ms=int(self.paragraph_break_var.get()),
                        comma_break_ms=int(self.comma_break_var.get()),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices,
                        char_ranges=char_ranges,
                        dialogue_voices=dialogue_voices,
                        attribution=attribution,
                        should_stop=lambda: self._stop_requested,
                        play_fn=self._embedded_play,
                        stress_engine=self.stress_engine_var.get(),
                        strip_monosyllables=self.strip_mono_var.get(),
                        stress_review=self.stress_review_var.get(),
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path) if self.book_path else None
                        ),
                        reference_audio=(self.voxcpm_reference_audio_var.get().strip()
                                         if mode == "shtorm_voxcpm2" else ""),
                        reference_text=(self.voxcpm_reference_text_var.get().strip()
                                        if mode == "shtorm_voxcpm2" else ""),
                    )
                    if cv_stats:
                        total_bad = cv_stats.get("failed_fragments", 0) + cv_stats.get("silent_fragments", 0)
                        if total_bad > 0:
                            self._synthesis_had_failures = (
                                f"{total_bad} фрагмент(ов) не удалось озвучить "
                                f"({cv_stats.get('failed_fragments', 0)} ошибок синтеза, "
                                f"{cv_stats.get('silent_fragments', 0)} беззвучных ответов) "
                                f"в {cv_stats.get('chapters_with_failures', 0)} глав(ах) — "
                                "там в файле тишина вместо озвучки. Подробности в журнале выше "
                                "и в logs\\fb2_reader_gui.log."
                            )
                elif mode == "piper":
                    run_piper(
                        self.chapters,
                        outdir,
                        start,
                        self._selected_piper_voice(),
                        play,
                        sentence_break_ms=int(self.sentence_break_var.get()),
                        paragraph_break_ms=int(self.paragraph_break_var.get()),
                        comma_break_ms=int(self.comma_break_var.get()),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices,
                        char_ranges=char_ranges,
                        dialogue_voices=dialogue_voices,
                        attribution=attribution,
                        should_stop=lambda: self._stop_requested,
                        play_fn=self._embedded_play,
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path) if self.book_path else None
                        ),
                    )
                else:
                    run_offline(
                        self.chapters,
                        start,
                        int(self.rate_var.get()),
                        "",
                        voice_id=self._selected_offline_voice_id(),
                        on_progress=self._on_synthesis_progress,
                        chapter_indices=chapter_indices,
                        char_ranges=char_ranges,
                        dialogue_voice_ids=dialogue_voices,
                        attribution=attribution,
                        outdir=outdir,
                        should_stop=lambda: self._stop_requested,
                        book_stress_overrides_path=(
                            book_manual_stress_overrides_path(self.book_path) if self.book_path else None
                        ),
                    )
                if not self._stop_requested:
                    if self._synthesis_had_failures:
                        warn_text = self._synthesis_had_failures
                        self._post_ui( lambda t=warn_text: self.log(
                            f"--- Озвучка завершена С ОШИБКАМИ: {t} ---"
                        ))
                        self._post_ui( lambda t=warn_text: messagebox.showwarning(
                            "Озвучка завершена с ошибками", t
                        ))
                    else:
                        self._post_ui( lambda: self.log("--- Озвучка завершена ---"))
            except Exception as e:
                # Важно: захватываем e через значение по умолчанию (e=e), а
                # не просто по имени из замыкания - Python неявно удаляет
                # переменную except-блока при выходе из него, и к моменту,
                # когда self.after() вызовет эту лямбду асинхронно, имя "e"
                # снаружи уже не будет существовать (NameError).
                import traceback as _tb
                err_text = str(e) or repr(e)   # EOFError()/AssertionError() have an empty str()
                _full_tb = _tb.format_exc()
                self._post_ui( lambda t=_full_tb: self.log("Полный traceback ошибки озвучки:\n" + t))
                self._post_ui( lambda t=err_text: messagebox.showerror("Ошибка", t))
                self._post_ui( lambda t=err_text: self.log(f"ОШИБКА: {t}"))
            finally:
                sys.stdout = old_stdout
                self._post_ui( lambda: self._set_busy(False))
                self._post_ui( self.refresh_player_for_selection)

        self._worker = threading.Thread(target=worker, daemon=True)
        self._worker.start()

    # --- встроенный плеер (pygame.mixer) ------------------------------------
    #
    # Единое состояние плеера используется в двух сценариях: (1) ручное
    # прослушивание уже озвученной главы, выбранной в списке слева —
    # трек подгружается автоматически при выборе главы (см.
    # _on_chapters_selection_change), кнопка "Играть" включается только
    # если для выбранной главы уже есть аудиофайл; (2) автопроигрывание
    # сразу после озвучки очередной главы (галочка "Проигрывать после
    # озвучки каждой главы") — передаётся в run_* как play_fn и блокирует
    # вызвавший поток (поток озвучки), пока не доиграет или не нажали
    # "Стоп" — так же, как раньше, только теперь управляемо.
    #
    # Модель позиции: play/pause не используют pygame.mixer.music.pause(),
    # а всегда останавливают и заново запускают трек с нужной позиции
    # (play(start=позиция)) — это немного грубее, чем настоящая пауза, но
    # одинаково надёжно работает и для WAV, и для MP3, и делает перемотку
    # (тот же механизм) тривиальной. Для WAV сама SDL_mixer не всегда
    # умеет начинать не с начала — тогда перемотка/возобновление тихо
    # срабатывает как проигрывание с начала (ограничение библиотеки, не
    # ошибка программы).


















    def _on_close(self):
        if self._worker and self._worker.is_alive():
            if not messagebox.askyesno("Выход", "Озвучка ещё идёт. Закрыть приложение?"):
                return
        self._save_settings()
        if self._libra_proc is not None and self._libra_proc.poll() is None:
            try:
                self._libra_proc.terminate()
            except Exception:
                pass
        if self._supertonic3_proc is not None and self._supertonic3_proc.poll() is None:
            try:
                self._supertonic3_proc.terminate()
            except Exception:
                pass
        if self._mat_tts_proc is not None and self._mat_tts_proc.poll() is None:
            self._mat_tts_proc.terminate()
        for proc in (self._kitten_mini_proc, self._qwen_ru_stress_proc):
            if proc is not None and proc.poll() is None:
                try: proc.terminate()
                except Exception: pass
        if self._rest_proc is not None and self._rest_proc.poll() is None:
            if messagebox.askyesno(
                "Сервис Silero REST",
                "Сервис Silero REST был запущен этой программой и всё ещё работает "
                "в фоне. Остановить его тоже?",
            ):
                try:
                    self._rest_proc.terminate()
                except Exception:
                    pass
        self.destroy()


def _install_error_logging(app: "AudiobookApp"):
    """Ловит и пишет в logs/fb2_reader_gui.log ЛЮБЫЕ ошибки, включая те,
    что раньше проходили мимо — а именно исключения внутри обработчиков
    событий tkinter (нажатия кнопок, выбор в списках и т.п.): tkinter по
    умолчанию просто печатает их в консоль и на этом всё, а в run_gui.bat
    / собранном .exe консоль пользователь обычно не видит, так что такие
    ошибки были фактически невидимы. Теперь любая такая ошибка попадает и
    в окно «Журнал», и в файл журнала — с полным traceback."""

    def on_tk_error(exc_type, exc_value, exc_tb):
        _log_exception_to_file("обработчик события интерфейса", (exc_type, exc_value, exc_tb))
        try:
            app.log(f"ОШИБКА (см. подробности в файле журнала logs\\{LOG_FILE_PATH.name}): {exc_value}")
        except Exception:
            pass

    app.report_callback_exception = on_tk_error

    def on_thread_excepthook(args):
        # Ошибки в фоновых потоках (threading.Thread) тоже раньше были
        # видны только в консоли (или вообще нигде, если её нет) - здесь
        # они точно так же попадают в файл журнала.
        _log_exception_to_file(
            f"фоновый поток {args.thread.name if args.thread else '?'}",
            (args.exc_type, args.exc_value, args.exc_traceback),
        )

    if hasattr(threading, "excepthook"):
        threading.excepthook = on_thread_excepthook

    def on_sys_excepthook(exc_type, exc_value, exc_tb):
        _log_exception_to_file("необработанное исключение", (exc_type, exc_value, exc_tb))
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = on_sys_excepthook

    if gui_shared._log_file_open_failed:
        try:
            app.log(
                f"ПРЕДУПРЕЖДЕНИЕ: не удалось создать файл журнала в {LOGS_DIR} — "
                "проверьте права на запись в эту папку."
            )
        except Exception:
            pass


def run_gui(initial_book: Path | None = None):
    app = AudiobookApp(initial_book=initial_book)
    _install_error_logging(app)
    app.log(f"Файл журнала: {LOG_FILE_PATH}")
    app.mainloop()


if __name__ == "__main__":
    initial = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    run_gui(initial_book=initial)
