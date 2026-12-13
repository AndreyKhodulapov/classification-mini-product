from functools import lru_cache

from simplemma import text_lemmatizer


@lru_cache(maxsize=20_000)
def lemmatize(text: str) -> str:
    return " ".join(text_lemmatizer(text, lang="en"))
