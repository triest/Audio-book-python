"""Graphical model picker for install.bat (standard-library Tkinter only)."""

from __future__ import annotations

import os
import queue
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk


ROOT = Path(__file__).resolve().parent

MODEL_CHOICES = {
    "mat-tts": ("Mat-TTS v2", "Русская модель OpenRAIL, отдельное окружение с CUDA при наличии.", False),
    "voxcpm": ("VoxCPM2", "Базовая модель; отдельное локальное окружение.", True),
    "kokoro": ("Kokoro-RU", "Русская локальная модель; отдельное окружение.", True),
    "libra": ("Libra-TTS", "Локальный режим; установщик выберет CUDA или ONNX/CPU backend.", False),
    "shtorm": ("Shtorm VoxCPM2-RU", "Отдельный режим; русская модель хранится отдельно.", False),
    "supertonic": ("Supertonic 3", "Отдельный ONNX-режим; устанавливает модель и выбирает доступный backend.", False),
    "qwen": ("Qwen3-TTS (локальный)", "Отдельное Python-окружение и локальные веса.", False),
    "qwen-ru-stress": ("Qwen Ru-Stress-CF", "Русские ударения и клонирование голоса; CUDA при наличии, иначе CPU.", False),
    "kitten-mini": ("KittenTTS 2 Mini", "Компактный голос с IPA-ударениями; CUDA при наличии, иначе CPU.", False),
    "cosyvoice3": ("CosyVoice3", "Большое отдельное окружение и веса модели.", False),
    "llm": ("Локальный LLM", "Для Smart Emotion и кнопки «Спросить LLM».", False),
}


class InstallerWindow:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("FB2 Audiobook Reader — установка")
        root.geometry("820x660")
        root.minsize(720, 560)

        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.running = False
        self.hidden_while_running = False
        self.supported = self.read_supported_models()
        self.vars = {
            key: tk.BooleanVar(value=MODEL_CHOICES[key][2])
            for key in self.supported
            if key in MODEL_CHOICES
        }

        body = ttk.Frame(root, padding=18)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Установка Audio-book-python", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(
            body,
            text=(
                "Базовая установка обновляет приложение и сохраняет Silero и ESpeech как обязательную основу. "
                "Выберите локальные TTS-модели и дополнительные компоненты."
            ),
            wraplength=760,
            justify="left",
        ).pack(anchor="w", pady=(6, 14))

        choices = ttk.LabelFrame(body, text="Дополнительные TTS-модели", padding=12)
        choices.pack(fill="x")
        for key in ("voxcpm", "kokoro", "libra", "shtorm", "supertonic", "qwen", "qwen-ru-stress", "kitten-mini", "mat-tts"):
            self._show_choice(choices, key)

        optional = ttk.LabelFrame(body, text="Дополнительные компоненты", padding=12)
        optional.pack(fill="x", pady=(12, 0))
        for key in ("cosyvoice3", "llm"):
            self._show_choice(optional, key)

        ttk.Label(
            body,
            text=(
                "Установка может занять долгое время и скачать несколько гигабайт. "
                "Для Shtorm автоматически устанавливается VoxCPM2 runtime, если его ещё нет."
                " Он также нужен моделям Qwen Ru-Stress-CF и KittenTTS 2 Mini."
            ),
            wraplength=760,
            justify="left",
        ).pack(anchor="w", pady=(12, 8))

        self.log = tk.Text(body, height=14, wrap="word", state="disabled", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True)
        buttons = ttk.Frame(body)
        buttons.pack(fill="x", pady=(12, 0))
        self.status = tk.StringVar(value="Готово к установке")
        ttk.Label(buttons, textvariable=self.status).pack(side="left", fill="x", expand=True)
        self.start_button = ttk.Button(buttons, text="Установить выбранное", command=self.start)
        self.start_button.pack(side="right")
        self.close_button = ttk.Button(buttons, text="Закрыть", command=self.close)
        self.close_button.pack(side="right", padx=(0, 8))
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll_events)

    @staticmethod
    def read_supported_models() -> set[str]:
        result = subprocess.run(
            ["cmd.exe", "/d", "/c", "install.bat", "--list-models"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="ascii",
            errors="ignore",
            check=True,
        )
        return {line.strip().lower() for line in result.stdout.splitlines() if line.strip()}

    def _show_choice(self, parent: ttk.Frame, key: str) -> None:
        if key not in self.vars:
            return
        title, description, _default = MODEL_CHOICES[key]
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=3)
        ttk.Checkbutton(row, text=title, variable=self.vars[key]).pack(anchor="w")
        ttk.Label(row, text=description, padding=(24, 0, 0, 0)).pack(anchor="w")

    def append_log(self, value: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", value)
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self) -> None:
        if self.running:
            return
        if not messagebox.askyesno(
            "Подтверждение установки",
            "Запустить установку? Она может скачать несколько гигабайт и работать длительное время.",
            parent=self.root,
        ):
            return
        self.running = True
        self.start_button.configure(state="disabled")
        self.close_button.configure(state="normal", text="Свернуть")
        self.status.set("Установка выполняется…")
        selected = [key for key, value in self.vars.items() if value.get()]
        threading.Thread(target=self.run_installation, args=(selected,), daemon=True).start()

    def run_command(self, args: list[str], env: dict[str, str], title: str) -> int:
        self.events.put(("log", f"\n===== {title} =====\n"))
        process = subprocess.Popen(
            ["cmd.exe", "/d", "/c", *args],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert process.stdout is not None
        for line in process.stdout:
            self.events.put(("log", line))
        return process.wait()

    def run_installation(self, selected: list[str]) -> None:
        try:
            env = os.environ.copy()
            env["AUDIOBOOK_INSTALLER_CONSOLE"] = "1"
            env["AUDIOBOOK_INSTALLER_SELECTED"] = "1"
            env.setdefault("AUDIOBOOK_INSTALL_UPGRADE", "1")
            for name in (
                "AUDIOBOOK_INSTALL_VOXCPM",
                "AUDIOBOOK_INSTALL_KOKORO",
                "AUDIOBOOK_INSTALL_COSYVOICE3",
                "AUDIOBOOK_INSTALL_LLM",
                "AUDIOBOOK_INSTALL_LLM_ONLY",
                "AUDIOBOOK_INSTALL_KOKORO_ONLY",
                "AUDIOBOOK_INSTALL_KITTEN_MINI",
                "AUDIOBOOK_INSTALL_QWEN_RU_STRESS",
            ):
                env.pop(name, None)
            if "voxcpm" in selected or "shtorm" in selected or "qwen-ru-stress" in selected or "kitten-mini" in selected:
                env["AUDIOBOOK_INSTALL_VOXCPM"] = "1"
            if "kokoro" in selected:
                env["AUDIOBOOK_INSTALL_KOKORO"] = "1"
            if "cosyvoice3" in selected:
                env["AUDIOBOOK_INSTALL_COSYVOICE3"] = "1"
            if "llm" in selected:
                env["AUDIOBOOK_INSTALL_LLM"] = "1"
            if "kitten-mini" in selected:
                env["AUDIOBOOK_INSTALL_KITTEN_MINI"] = "1"
            if "qwen-ru-stress" in selected:
                env["AUDIOBOOK_INSTALL_QWEN_RU_STRESS"] = "1"

            steps: list[tuple[list[str], str]] = [(["install.bat", "--console"], "Основная установка")]
            for key, arg, label in (
                ("libra", "libra", "Libra-TTS"),
                ("shtorm", "voxcpm-shtorm", "Shtorm VoxCPM2-RU"),
                ("mat-tts", "mat-tts", "Mat-TTS v2"),
                ("supertonic", "supertonic", "Supertonic 3"),
                ("qwen", "qwen", "Qwen3-TTS"),
                ("qwen-ru-stress", "qwen-ru-stress", "Qwen Ru-Stress-CF"),
                ("kitten-mini", "kitten-mini", "KittenTTS 2 Mini"),
            ):
                if key in selected:
                    steps.append((["install.bat", arg], label))

            for args, title in steps:
                result = self.run_command(args, env, title)
                if result != 0:
                    self.events.put(("done", (False, f"Ошибка в шаге «{title}» (код {result}).")))
                    return
            self.events.put(("done", (True, "Установка успешно завершена.")))
        except Exception as exc:  # noqa: BLE001
            self.events.put(("log", f"\nОшибка установщика: {type(exc).__name__}: {exc}\n"))
            self.events.put(("done", (False, "Установщик завершился с ошибкой. Подробности — в журнале выше.")))

    def poll_events(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self.append_log(str(value))
                else:
                    success, message = value  # type: ignore[misc]
                    self.running = False
                    self.start_button.configure(state="normal")
                    self.close_button.configure(state="normal", text="Закрыть")
                    self.status.set(message)
                    if self.hidden_while_running:
                        self.root.destroy()
                        return
                    (messagebox.showinfo if success else messagebox.showerror)("Установка", message, parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_events)

    def close(self) -> None:
        if self.running:
            self.hidden_while_running = True
            self.root.withdraw()
            return
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    InstallerWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
