# Benchmark 보존본 및 진단 분석

2026년 11월 22일 기준 주문 처리 에이전트 Benchmark 프로젝트의 파일럿, v1, v2, v3 배포본과 이들을 토대로 수행한 후속 진단이다. [진단 분석](Benchmark_Diagnostic_Analysis_KO.md)에서 각 실험의 결과를 확인할 수 있다.

| 위치 | 내용 |
|---|---|
| `originals/` | 연구 자료 10개 중 9개를 개별 파일로 배포한다. v2 실험 ZIP은 v3 ZIP의 `baselines/`에 들어 있다. |
| `preservation/` | 파일별 판본, 바이트 수, SHA-256, 압축 내부 검증, 재현 결과 파일 해시 |
| `analysis/` | 저장한 결과 재집계, 반대 판정 이력 재생, 누락 기록의 복원, 기록 필드 실험 코드와 새 표본용 설계 |
| `evidence/` | 인위적으로 누락한 기록별 판정, 보류 원인, 반례, 모델·데이터별 분석, 새 기록 실험의 집계표 |

## 재현

검증한 환경은 Python 3.12.14, NumPy 2.3.5, pandas 2.2.3이다. `history/`에서 아래 명령을 실행하면 원래의 시나리오 생성기와 판정기를 임시 디렉터리에 불러와 계산하고, 산출한 파일의 해시를 보존본과 비교한다. 재현에는 CPU를 사용한다.

```bash
python reproduce.py
```

원본 대조만 하려면 `python analysis/verify_originals.py`를 실행한다. 전체 배포본의 내부 파일 해시는 최상위 `SHA256SUMS`에 있다. 원래 v3 전체 실험의 모델 구동·공개 자료 수집은 `originals/Benchmark_v3_Reproducibility.zip` 안의 별도 안내를 따른다. 모델 가중치와 일부 외부 대화 전문은 원래 설계대로 고정 출처에서 받는다.

v2 ZIP을 예전 개별 경로에 복원하려면 `history/`에서 아래 명령을 실행한다. v3 안의 파일을 꺼내 공개판 체크섬과 대조한다. 재현 명령은 필요한 자료를 자동으로 읽는다. [v2 ZIP 개별 다운로드](https://raw.githubusercontent.com/ReviveCoding/transaction-evidence-benchmark/v4.0.2/history/originals/Benchmark_v2_Experiment_Results.zip)

```bash
python analysis/verify_originals.py --export-to originals Benchmark_v2_Experiment_Results.zip
```

## 배포 파일 확인

파일럿부터 v3까지 열 개 자료의 최초 SHA-256과 크기는 [보관 당시 목록](preservation/deposited_source_sha256.json)에 있다. 이 공개판에서는 자료 인용을 저장소 경로로 바꾸고 실행 환경의 절대 경로를 정리했다. [공개판 체크섬](preservation/source_sha256.json)은 이곳에서 받는 파일에 적용된다. v4 사전등록 문서에 기록한 최초 통합 ZIP의 해시는 `6e32f33db78fd5397f9f4800cc581caf7d89f1b5bf1e2a14eca7303ecb780f5e`이다.
