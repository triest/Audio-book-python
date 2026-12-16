"""Speech rendering of generic alphanumeric identifiers."""
import re

_RU = dict(zip("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЭЮЯ",
               "а бэ вэ гэ дэ е ё жэ зэ и йэ ка эль эм эн о пэ эр эс тэ у эф ха цэ че ша ща э ю я".split()))
_RU["Й"] = "и краткое"
_EN = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
               ("эй", "би", "си", "ди", "и", "эф", "джи", "эйч", "ай", "джей", "кей",
                "эл", "эм", "эн", "оу", "пи", "кью", "ар", "эс", "ти", "ю", "ви",
                "дабл-ю", "икс", "уай", "зет")))
_INDEX = re.compile(r"(?<![\w])([А-ЯЁA-Z][А-Яа-яЁёA-Za-z]{0,5})(?:[ \t]*[-‐‑‒–—−/][ \t]*)?(\d{1,5})([А-ЯЁA-Z]?)(?![\w])")
_INITIALISMS = {
    "СССР": "эс эс эс эр", "США": "сэ шэ а", "ООН": "о о эн",
    "РФ": "эр эф", "ЕС": "е эс", "ДНК": "дэ эн ка",
}
_INITIALISM_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(_INITIALISMS) + r")(?!\w)")


def render_indices(text: str) -> str:
    def render(match):
        letters, digits, suffix = match.groups()
        if len(letters) > 1 and sum(c.isupper() for c in letters) < 2:
            return match[0]
        if any(c.upper() not in _RU and c.upper() not in _EN for c in letters + suffix):
            return match[0]
        spoken = [(_RU | _EN)[c.upper()] for c in letters]
        if digits.startswith("0") and len(digits) > 1:
            spoken.extend(("ноль один два три четыре пять шесть семь восемь девять".split()[int(d)] for d in digits))
        else:
            from num2words import num2words
            spoken.append(num2words(int(digits), lang="ru"))
        if suffix:
            spoken.append((_RU | _EN)[suffix])
        return " ".join(spoken)
    return _INDEX.sub(render, text)


_LETTER_NAMES = dict(zip(
    "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЭЮЯ",
    ("а бэ вэ гэ дэ е ё жэ зэ и йэ ка эль эм эн о пэ эр эс тэ у эф ха цэ че ша ща э ю я").split()
))
_LETTER_NAMES["Й"] = "и краткое"
_INITIALS = re.compile(r"(?<![\w.])([А-ЯЁ])\.\s*([А-ЯЁ])\.?(?!\w)")
_ABBREVIATIONS = {
    "т.е.": "то есть", "т.д.": "так далее", "т.п.": "тому подобное",
    "т.к.": "так как", "т.н.": "так называемый", "и др.": "и другие",
    "и пр.": "и прочее", "напр.": "например", "рис.": "рисунок",
    "тыс.": "тысяч", "млн.": "миллионов", "млрд.": "миллиардов",
    "см.": "смотри", "стр.": "страница",
}
_ABBR_PATTERN = re.compile(
    r"(?<!\w)(?:[Тт]\.\s*[едпкн]\.|и\s+(?:др|пр)\.|[Нн]апр\.|[Рр]ис\.|тыс\.|млн\.|млрд\.|см\.|стр\.)(?!\w)")


def expand_initials(text: str) -> str:
    def expand_abbreviation(match):
        value = re.sub(r"\s+", "", match[0].lower())
        if value in ("идр.", "ипр."):
            value = "и " + value[1:]
        result = _ABBREVIATIONS.get(value, match[0])
        result = result.capitalize() if match[0][0].isupper() else result
        following = text[match.end():].lstrip()
        return result + ("." if not following or following[0].isupper() else "")
    text = _ABBR_PATTERN.sub(expand_abbreviation, text)
    def pronounce(match):
        first = _LETTER_NAMES.get(match[1])
        second = _LETTER_NAMES.get(match[2])
        if not first or not second:
            return match[0]
        following = text[match.end():].lstrip()
        stop = "." if not following or following[0].isupper() else ""
        return f"{first.capitalize()} {second}{stop}"
    return _INITIALS.sub(pronounce, text)


def normalize_mat_text(text: str) -> str:
    text = _INITIALISM_PATTERN.sub(lambda m: _INITIALISMS[m[0]], text)
    text = re.sub(r'(?<=\d)\s*гг\.', ' годы', text)
    text = re.sub(r'(?<=\d)\s*г\.', ' год', text)
    return expand_initials(render_indices(text))
