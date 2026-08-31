"""Define the benchmark suite associated with each experiment language.

The CLI uses ISO 639-1 codes. The same codes currently name local MultiBLiMP
directories, while an explicit mapping keeps this data-layout contract visible.
"""

from typing import Optional, Set

LANG_TO_MULTIBLIMP: dict[str, str] = {
    "en": "en",
    "de": "de",
    "ru": "ru",
}

LANG_AVAILABLE_BENCHMARKS: dict[str, Set[str]] = {
    "en": {"multiblimp", "clams"},
    "ja": {"jblimp"},
    "de": {"multiblimp", "clams"},
    "ru": {"multiblimp", "clams"},
}

def get_available_benchmarks(lang: str) -> Set[str]:
    """Return the benchmark set prescribed for an ISO 639-1 language code."""
    return LANG_AVAILABLE_BENCHMARKS.get(lang, set())


def get_multiblimp_lang(lang: str) -> str:
    """Return the local MultiBLiMP directory name for a language."""
    return LANG_TO_MULTIBLIMP.get(lang, lang)


def get_clams_lang(lang: str) -> Optional[str]:
    """Return the unchanged ISO 639-1 code expected by the CLAMS layout."""
    return lang
