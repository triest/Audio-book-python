"""Pure mode policy for the synthesis settings panel.

This module contains no Tkinter code: it answers which features each TTS mode
supports so the GUI can apply that policy in one place.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeCapabilities:
    """Feature availability derived from a TTS mode key."""

    model_service: bool = False
    libra: bool = False
    supertonic3: bool = False
    mat_tts: bool = False
    silero: bool = False
    shtorm_reference: bool = False
    pauses: bool = False
    kitten_mini: bool = False
    qwen_ru_stress: bool = False
    silero_stress: bool = False
    kokoro_stress: bool = False
    stress_controls: bool = False
    asr_repair: bool = False

    @classmethod
    def for_mode(cls, mode: str) -> "ModeCapabilities":
        """Return the supported controls for a registered synthesis mode."""
        silero = mode in {"silero", "silero_rest"}
        shtorm_reference = mode == "shtorm_voxcpm2"
        libra = mode == "libra_tts"
        supertonic3 = mode == "supertonic3"
        mat_tts = mode == "mat_tts"
        kitten_mini = mode == "kitten_mini"
        qwen_ru_stress = mode == "qwen_ru_stress"
        kokoro_stress = mode == "kokoro_ru"
        silero_stress = (
            silero or shtorm_reference or supertonic3 or libra
            or kitten_mini or qwen_ru_stress or mat_tts
        )
        model_service = mode in {
            "cosyvoice", "voxcpm2", "shtorm_voxcpm2", "f5_tts", "kokoro_ru"
        }
        pauses = mode in {
            "silero", "silero_rest", "cosyvoice", "voxcpm2",
            "shtorm_voxcpm2", "f5_tts", "kokoro_ru", "piper",
        }
        stress_controls = silero_stress or kokoro_stress
        return cls(
            model_service=model_service,
            libra=libra,
            supertonic3=supertonic3,
            mat_tts=mat_tts,
            silero=silero,
            shtorm_reference=shtorm_reference,
            pauses=pauses,
            kitten_mini=kitten_mini,
            qwen_ru_stress=qwen_ru_stress,
            silero_stress=silero_stress,
            kokoro_stress=kokoro_stress,
            stress_controls=stress_controls,
            asr_repair=mode == "silero_rest",
        )
