import re
from zlib import crc32

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")


def stable_hash(text: str) -> int:
    return crc32(text.encode("utf-8"))


class Word2VecVectorizer(TransformerMixin, BaseEstimator):
    def __init__(
        self, *, vector_size=100, window=5, min_count=2, epochs=15, seed=42,
        preprocessor=None,
    ):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.epochs = epochs
        self.seed = seed
        self.preprocessor = preprocessor

    def _tokenize(self, text: str) -> list[str]:
        prepared = self.preprocessor(text) if self.preprocessor is not None else text.lower()
        return TOKEN_PATTERN.findall(prepared)

    def fit(self, texts, y=None):
        from gensim.models import Word2Vec

        sentences = [self._tokenize(text) for text in texts]
        model = Word2Vec(
            vector_size=self.vector_size, window=self.window, min_count=self.min_count,
            epochs=self.epochs, seed=self.seed, workers=1, hashfxn=stable_hash,
        )
        model.build_vocab(sentences)
        if not len(model.wv):
            raise ValueError("Словарь Word2Vec пуст. Проверьте корпус и min_count.")
        model.train(sentences, total_examples=model.corpus_count, epochs=self.epochs)
        self.word_vectors_ = model.wv
        return self

    def transform(self, texts):
        check_is_fitted(self, "word_vectors_")
        vectors = self.word_vectors_
        documents = []
        for text in texts:
            words = [word for word in self._tokenize(text) if word in vectors]
            if words:
                documents.append(vectors[words].mean(axis=0))
            else:
                documents.append(np.zeros(vectors.vector_size, dtype=np.float32))
        return np.asarray(documents, dtype=np.float32).reshape(-1, vectors.vector_size)
