import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "_app"))
from mat_tts_text import normalize_mat_text


class MatTextTest(unittest.TestCase):
    def test_initials(self):
        self.assertEqual(normalize_mat_text("Д.Г."), "Дэ гэ.")
        self.assertEqual(normalize_mat_text("Д. К. сказал"), "Дэ ка сказал")

    def test_abbreviations(self):
        self.assertEqual(normalize_mat_text("т. е. пример, и т. д."), "то есть пример, и так далее.")
        self.assertEqual(normalize_mat_text("т.к. пример"), "так как пример")

    def test_identifiers(self):
        self.assertEqual(normalize_mat_text("АБ-12"), "а бэ двенадцать")
        self.assertEqual(normalize_mat_text("AB-07"), "эй би ноль семь")
        self.assertEqual(normalize_mat_text("АБ ‑ 12"), "а бэ двенадцать")

    def test_plain_text(self):
        self.assertEqual(normalize_mat_text("Обычная речь."), "Обычная речь.")


if __name__ == "__main__":
    unittest.main()
