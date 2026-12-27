"""Store only words the user explicitly adds to the local dictionary."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata

from PyQt6.QtCore import QLockFile


ALPHABETS = {"ru": re.compile(r"[а-яё]{2,32}"), "en": re.compile(r"[a-z]{2,32}")}
MAX_WORDS = 500
MAX_FILE_BYTES = 64_000


def normalize_word(language: str, word: str) -> str:
    word = unicodedata.normalize("NFC", word).casefold()
    pattern = ALPHABETS.get(language)
    return word if pattern and pattern.fullmatch(word) else ""


class LocalDictionary:
    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path is not None else None
        self.enabled, self._entries = self._read()

    def _read(self) -> tuple[bool, dict[str, set[str]]]:
        entries = {language: set() for language in ALPHABETS}
        if self.path is None:
            return False, entries
        try:
            with self.path.open("rb") as stream:
                data = stream.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                return False, entries
            payload = json.loads(data)
        except (OSError, ValueError):
            return False, entries
        if not isinstance(payload, dict) or payload.get("version") != 1 or not isinstance(payload.get("words"), dict):
            return False, entries
        for language in entries:
            words = payload["words"].get(language)
            if isinstance(words, list):
                entries[language] = {
                    word for value in words[:MAX_WORDS]
                    if isinstance(value, str) and (word := normalize_word(language, value))
                }
        return payload.get("enabled") is True, entries

    @property
    def count(self) -> int:
        return sum(len(words) for words in self._entries.values())

    def suggestions(self, language: str) -> tuple[str, ...]:
        return tuple(sorted(self._entries.get(language, ()))) if self.enabled else ()

    def set_enabled(self, enabled: bool) -> None:
        self._change(enabled=enabled)

    def clear(self) -> None:
        self._change(clear=True)

    def add(self, language: str, value: str) -> None:
        word = normalize_word(language, value)
        if not word:
            raise ValueError("Можно добавить одно слово из 2–32 букв выбранной раскладки.")
        self._change(add=(language, word))

    def _change(self, *, enabled: bool | None = None, clear: bool = False,
                add: tuple[str, str] | None = None) -> None:
        if self.path is None:
            raise OSError("Хранилище словаря недоступно.")
        if add and not self.enabled:
            raise ValueError("Сначала включи личный словарь.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(self.path) + ".lock")
        if not lock.tryLock(150):
            raise OSError("Словарь сейчас открыт для записи в другом окне.")
        try:
            active, words = self._read()
            if enabled is not None:
                active = enabled
            if clear:
                words = {language: set() for language in words}
            if add:
                if not active:
                    self.enabled, self._entries = active, words
                    raise ValueError("Сначала включи личный словарь.")
                language, word = add
                if len(words[language]) >= MAX_WORDS and word not in words[language]:
                    raise ValueError("В словаре уже 500 слов для этой раскладки.")
                words[language].add(word)
            self._write(active, words)
            self.enabled, self._entries = active, words
        finally:
            lock.unlock()

    def _write(self, enabled: bool, words: dict[str, set[str]]) -> None:
        payload = {"version": 1, "enabled": enabled, "words": {lang: sorted(values) for lang, values in words.items()}}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             prefix=self.path.name + ".", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(payload, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
