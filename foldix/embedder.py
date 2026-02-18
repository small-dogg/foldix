"""
Foldix embedder — 파일 메타데이터를 벡터로 변환
파일명(TF-IDF) + 확장자(one-hot) + 날짜(normalized) 결합
"""
from __future__ import annotations

import re
import numpy as np
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler

from .scanner import FileEntry


def tokenize_filename(stem: str) -> str:
    """
    파일명을 토큰화.
    camelCase, snake_case, kebab-case, 숫자 분리 처리.

    예: 'invoiceReport_2024-01' → 'invoice report 2024 01'
    """
    # camelCase 분리
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', stem)
    # 숫자-문자 경계 분리
    s = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', s)
    s = re.sub(r'(\d)([a-zA-Z])', r'\1 \2', s)
    # 구분자(_, -, ., 공백) → 공백
    s = re.sub(r'[_\-\.\s]+', ' ', s)
    return s.lower().strip()


class FileEmbedder:
    """
    FileEntry 목록을 벡터 행렬로 변환.

    벡터 구성:
        [TF-IDF 파일명 벡터] * w_filename
      + [one-hot 확장자 벡터] * w_extension
      + [normalized 날짜값] * w_date
    """

    def __init__(
        self,
        weight_filename: float = 0.6,
        weight_extension: float = 0.3,
        weight_date: float = 0.1,
    ):
        self.w_filename = weight_filename
        self.w_extension = weight_extension
        self.w_date = weight_date

        self.tfidf = TfidfVectorizer(
            min_df=1,
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z]\w+\b",  # 순수 숫자 토큰 제외
        )
        self.extensions_: list[str] = []
        self.scaler_ = MinMaxScaler()
        self.fitted_ = False

    def fit_transform(self, entries: list[FileEntry]) -> np.ndarray:
        """entries를 학습하고 벡터 행렬 반환. shape: (n_files, n_features)"""
        tokens = [tokenize_filename(e.stem) for e in entries]

        # 1. 파일명 TF-IDF
        filename_matrix = self.tfidf.fit_transform(tokens).toarray()

        # 2. 확장자 one-hot
        self.extensions_ = sorted(set(e.suffix for e in entries))
        ext_index = {ext: i for i, ext in enumerate(self.extensions_)}
        ext_matrix = np.zeros((len(entries), len(self.extensions_)))
        for i, entry in enumerate(entries):
            if entry.suffix in ext_index:
                ext_matrix[i, ext_index[entry.suffix]] = 1.0

        # 3. 날짜 normalized
        timestamps = np.array([e.modified_at.timestamp() for e in entries]).reshape(-1, 1)
        if timestamps.max() > timestamps.min():
            date_matrix = self.scaler_.fit_transform(timestamps)
        else:
            date_matrix = np.zeros_like(timestamps)

        self.fitted_ = True

        # 가중치 적용 후 결합
        return np.hstack([
            filename_matrix * self.w_filename,
            ext_matrix * self.w_extension,
            date_matrix * self.w_date,
        ])