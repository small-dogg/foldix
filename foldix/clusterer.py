"""
Foldix clusterer — 벡터 군집화 + TF-IDF 기반 폴더명 자동 추출
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict
from dataclasses import dataclass
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from sklearn.feature_extraction.text import TfidfVectorizer

from .scanner import FileEntry
from .embedder import tokenize_filename


@dataclass
class Cluster:
    id: int
    label: str          # 자동 추출된 폴더명
    entries: list[FileEntry]
    extensions: list[str]

    def __repr__(self) -> str:
        return f"Cluster('{self.label}', {len(self.entries)} files)"


def _extract_label(entries: list[FileEntry], all_entries: list[FileEntry]) -> str:
    """
    TF-IDF 기반 군집 대표 키워드 추출.
    해당 군집에서 특징적으로 등장하는 단어를 폴더명으로 사용.
    """
    if not entries:
        return "misc"

    # 군집 내 문서와 전체 문서로 TF-IDF 계산
    cluster_tokens = [tokenize_filename(e.stem) for e in entries]
    all_tokens = [tokenize_filename(e.stem) for e in all_entries]

    if len(set(all_tokens)) < 2:
        # 단어 다양성이 없으면 확장자로 폴더명 결정
        ext = entries[0].suffix.lstrip(".") if entries else "misc"
        return ext or "misc"

    try:
        vectorizer = TfidfVectorizer(
            min_df=1,
            token_pattern=r"(?u)\b[a-zA-Z]\w{1,}\b",
        )
        vectorizer.fit(all_tokens)
        cluster_matrix = vectorizer.transform(cluster_tokens)

        # 군집 내 평균 TF-IDF 점수가 높은 단어 추출
        mean_scores = cluster_matrix.mean(axis=0).A1
        top_idx = mean_scores.argsort()[::-1]
        vocab = vectorizer.get_feature_names_out()

        # 상위 키워드 최대 2개 조합
        keywords = [vocab[i] for i in top_idx[:2] if mean_scores[i] > 0]
        if keywords:
            return "_".join(keywords)
    except Exception:
        pass

    # fallback: 확장자 기반
    from collections import Counter
    ext = Counter(e.suffix.lstrip(".") for e in entries).most_common(1)
    return ext[0][0] if ext else "misc"


def cluster(
    entries: list[FileEntry],
    vectors: np.ndarray,
    algorithm: str = "dbscan",
    sensitivity: float = 0.5,
    min_cluster_size: int = 2,
) -> list[Cluster]:
    """
    벡터 행렬을 군집화해 Cluster 목록 반환.

    Args:
        entries: FileEntry 목록
        vectors: embedder가 생성한 벡터 행렬
        algorithm: dbscan | kmeans | agglomerative
        sensitivity: 0.0~1.0, 높을수록 세밀하게 분류
        min_cluster_size: 군집 최소 파일 수

    Returns:
        Cluster 목록 (노이즈는 'misc' 군집으로 통합)
    """
    labels: np.ndarray

    if algorithm == "dbscan":
        # sensitivity → eps 변환: sensitivity 높을수록 eps 작아짐 (더 세밀)
        eps = max(0.05, 1.0 - sensitivity)
        dist_matrix = cosine_distances(vectors)
        model = DBSCAN(eps=eps, min_samples=min_cluster_size, metric="precomputed")
        labels = model.fit_predict(dist_matrix)

    elif algorithm == "kmeans":
        n_clusters = max(2, int(len(entries) * sensitivity * 0.2))
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        labels = model.fit_predict(vectors)

    elif algorithm == "agglomerative":
        n_clusters = max(2, int(len(entries) * sensitivity * 0.2))
        model = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average")
        labels = model.fit_predict(vectors)

    else:
        raise ValueError(f"지원하지 않는 알고리즘: {algorithm}")

    # 군집별로 FileEntry 묶기
    groups: dict[int, list[FileEntry]] = defaultdict(list)
    for entry, label in zip(entries, labels):
        groups[label].append(entry)

    clusters: list[Cluster] = []
    misc_entries: list[FileEntry] = []

    for label_id, group_entries in sorted(groups.items()):
        if label_id == -1:
            # DBSCAN 노이즈 → misc로
            misc_entries.extend(group_entries)
            continue

        folder_label = _extract_label(group_entries, entries)
        extensions = sorted(set(e.suffix for e in group_entries))
        clusters.append(Cluster(
            id=label_id,
            label=folder_label,
            entries=group_entries,
            extensions=extensions,
        ))

    # misc 군집 추가
    if misc_entries:
        clusters.append(Cluster(
            id=-1,
            label="misc",
            entries=misc_entries,
            extensions=sorted(set(e.suffix for e in misc_entries)),
        ))

    # 폴더명 중복 처리: 같은 이름이면 _1, _2 suffix
    seen: dict[str, int] = {}
    for c in clusters:
        if c.label in seen:
            seen[c.label] += 1
            c.label = f"{c.label}_{seen[c.label]}"
        else:
            seen[c.label] = 0

    return clusters