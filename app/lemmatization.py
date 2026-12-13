from functools import cache, lru_cache

from simplemma import text_lemmatizer


@lru_cache(maxsize=20_000)
def lemmatize(text: str) -> str:
    return " ".join(text_lemmatizer(text, lang="en"))


@cache
def load_spacy_model():
    import spacy

    return spacy.load("en_core_web_sm")


@lru_cache(maxsize=20_000)
def lemmatize_spacy(text: str) -> str:
    nlp = load_spacy_model()
    return " ".join(token.lemma_ for token in nlp(text) if not token.is_space)
