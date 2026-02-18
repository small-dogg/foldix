# Foldix

Classify your chaos, automatically.

파일 메타데이터(파일명, 확장자, 날짜)를 벡터화하고 군집화하여 디렉터리 내 파일을 자동으로 폴더별로 분류하는 CLI 도구입니다.

## 설치

```bash
pipx install -e .
```

## 사용법

```bash
# 설정 파일 생성 (~/.foldix/config.toml)
foldix init

# 디렉터리 스캔 (현황 확인)
foldix scan <디렉터리>

# 자동 분류 (미리보기)
foldix run <디렉터리> --dry-run

# 자동 분류 (실행)
foldix run <디렉터리>
```

## 주요 옵션

| 옵션 | 설명 |
|------|------|
| `--dry-run`, `-n` | 실제 이동 없이 미리보기 |
| `--sensitivity`, `-s` | 분류 민감도 (0.0~1.0, 높을수록 세밀) |
| `--algo` | 군집화 알고리즘: `dbscan` \| `kmeans` \| `agglomerative` |
| `--ext` | 특정 확장자만 처리 (e.g. `--ext .jpg --ext .pdf`) |
| `--semantic` | 의미론적 임베딩 사용 (sentence-transformers 필요) |

## 동작 방식

1. **스캔** - 지정 디렉터리의 최상위 파일 메타데이터 수집 (하위 디렉터리는 보존)
2. **벡터화** - 파일명(TF-IDF) + 확장자(one-hot) + 날짜(normalized) 결합
3. **군집화** - DBSCAN/KMeans/Agglomerative 알고리즘으로 그룹핑
4. **폴더명 추출** - TF-IDF 기반 군집 대표 키워드를 폴더명으로 자동 생성
5. **파일 이동** - 분류 결과에 따라 폴더 생성 및 파일 이동

## 의미론적 분류 (선택)

sentence-transformers를 활용한 의미론적 분류를 사용하려면:

```bash
pip install foldix[semantic]
foldix run <디렉터리> --semantic
```

## 요구사항

- Python >= 3.11
