# Benchmark v4 CPU 재현 안내

[v4 실험 보고서](../docs/Benchmark_v4_CPU_Experiment_Results_KO.md)에 주실험, 보조 진단과 미측정 항목을 기록했다. [파일럿부터 v3까지의 자료](../history/README.md)에는 이전 실험과 진단 표가 있다. 아래 명령은 저장소 최상위 폴더에서 실행한다.

## 실행

원 실행 환경은 Linux x86-64, Python 3.12.14, SQLite 3.53.1, Node 24.22.3이다. `verify`와 `core`는 NumPy와 pandas를 설치하면 오프라인에서 실행할 수 있다. 아래 설치 명령은 `all`에 쓰는 jsonschema와 Pydantic도 설치한다. 첫 `all` 실행에는 인터넷 연결과 npm이 필요하다. 필요한 v2 자료는 동봉된 v3 보존본에서 꺼낸다.

```sh
python -m pip install -r benchmark_v4_cpu/requirements.txt
sha256sum --check SHA256SUMS
python benchmark_v4_cpu/reproduce.py verify
python benchmark_v4_cpu/reproduce.py core --output ./new_core_run
python benchmark_v4_cpu/reproduce.py all --output ./new_full_run
```

`verify`는 저장된 이력별 마스크, 모델 응답과 공개 과제 점수를 읽어 표를 검산한다. `core`는 새 폴더에 개발·선택·확정 시험을 재생한 뒤 분할 중복, 주문별 오판 상한, 거래 장애, 반례, 다른 슬롯의 기록을 잘못 받은 상황을 검사한다. `all`은 같은 거래 실험에 더해 고정한 세 모델과 CPU 실행 배포본을 내려받고 공개 규칙, 공개 쇼핑, 소매 대화, 항공 검토 양식까지 다시 만든다. 모델 가중치의 합은 732,572,000바이트다. 각 실행에는 빈 출력 폴더를 지정한다. 확정 시험 전에 필드 선택과 비교군을 같은 새 실행에서 동결한다.

`core`와 `all`은 선택을 확정한 뒤 두 시험을 병렬로 실행한다. CPU를 하나만 쓸 수 있으면 순차 실행하며, 메모리를 아끼려면 `--jobs 1`을 지정한다. 전체 실험을 반복할 때는 이전 실행 폴더를 지정할 수 있다.

```sh
python benchmark_v4_cpu/reproduce.py all --output ./second_full_run --reuse-inputs ./new_full_run
```

모델 가중치, 실행 파일 압축본, 공개 데이터 파일은 체크섬이 일치하면 새 폴더에 복사한다. 파일이 없거나 내용이 다르면 고정된 출처에서 받는다. npm은 자체 캐시와 배포된 잠금 파일을 사용한다. 모델 응답, 필드 선택, 점수는 매번 새로 계산한다.

처음부터 기존 결정적 결과와 파일별 내용을 대조하려면 배포된 폴더에서 `python benchmark_v4_cpu/cold_core.py`를 실행한다. 임시 디렉터리에 코드와 사양만 복사해 17개 핵심 산출물의 내용을 비교하고 `results/independent_core_reproduction.json`에 근거 해시를 남긴다. gzip은 헤더의 생성 시각을 제외하기 위해 압축 해제 후 비교한다. 같은 장비에서 동일한 모델 가중치와 시드로 반복한 실행에서도 일부 질문의 응답이 달랐다. 전체 실행을 마친 뒤 `python scripts/compare_agents.py ./new_full_run`을 실행하면 개발·확정 시험과 모델별로 동일한 질문에서 선택이 바뀐 횟수와 한쪽 실행에만 등장한 후속 호출 수를 확인할 수 있다.

## 근거 찾아보기

아래 경로는 `benchmark_v4_cpu/` 아래에 있다.

| 파일 또는 폴더 | 확인할 내용 |
|---|---|
| `freeze/Benchmark_v4_Preregistration.json`, `freeze/Benchmark_v4_Followup_Experiment_Design_KO.md` | 사전 지정한 분할, 비교군, 예산, 지표와 채택 조건 |
| `freeze/field_choices.json`, `freeze/selection_lock.json` | 필드와 비교군, 선택 결과표와 코드 해시 |
| `results/evidence/development_all_subsets.csv` | 1,024개 필드 조합을 32/64/128 B에서 비교한 결과 |
| `results/evidence/paired_comparisons.csv`, `slices.csv` | 구간 추정, 가족 오류율 보정, 정책·정상처리 유형별 결과 |
| `results/evidence/*_roots.csv`, `*_predictions.csv.gz`, `*_methods.csv` | 원 주문별 정답·방법·작성량·마스크별 판정과 집계 |
| `results/diagnostics/split_overlap.csv`, `selection_precision.csv`, `order_error_bounds.csv` | 분할 중복과 양식 빈도, 선택 자료로 사후 계산한 예상 정밀도, 주문 단위 상한 |
| `results/diagnostics/byte_differences.csv` | 같은 상한에서 실제로 쓴 바이트 차이와 구간 |
| `results/stress/`, `results/integrity/` | DB 재생·중복·순서·롤백, 기존 936개 반례, 성분 제거, 유한 문법과 새 주문의 배송 슬롯 혼동 |
| `results/agents/locked_*.jsonl`, `results/agents/locked_tasks.jsonl.gz` | 동결 과제, 조건·모델별 요청·선택·질문·실행·보고·토큰·호출 시간 |
| `results/diagnostics/agent_model_slices.csv`, `question_efficiency.json`, `public_question_check.json` | 모델별 분모, 고유 과제 단위 질문 감소와 언어 해석 재검사 |
| `results/archived/` | 과거 모델 결정의 쓰기 차단과 보고 교정 분해 |
| `results/public_rules/`, `results/webshop/` | 규칙 검수 예산별 탐지 수, 판정기 불일치, 쇼핑 오류 턴 순위와 저자 공개 출력 재채점 |
| `results/retail/episodes.jsonl`, `scores_pinned_semantics.csv`, `summary_pinned_semantics.json` | 새 대화와 최종 수정 점수. 같은 폴더의 `scores.csv`, `summary.json`은 기준 호출 예외를 제외한 최초 집계 |
| `results/retail_scope_replay/` | 이전에 보았던 어댑터 지원 과제 11개의 신규 대화를 이용한 보조 진단 |
| `results/airline_review/` | 항공 원 대화 60개, 정책, 쓰기 시도 92개, 서로 다르게 무작위 정렬한 평가 양식 2벌 |
| `results/runtime_and_provenance.json`, `inputs/` | 런타임, 모델·입력 해시, 데이터 버전, 출처와 라이선스 |

이력별 예측의 `pass_masks`와 `fail_masks`는 각각 64비트 정수를 리틀엔디언 바이트 8개로 쓴 16진수다. i번째 비트가 켜지면 결측 조합 i에서 그 판정이 나왔다. 둘 다 꺼지면 보류다. i의 비트는 순서대로 주문 대상, 작업, 값, 버전·순서, 영수증, 동의 출처의 누락을 뜻한다. 집계할 때 정상과 위반을 나누고 신뢰구간에는 원 주문을 재표집한다. 세 모델의 기록에는 같은 결정적 규칙 결과가 반복 저장돼 있으므로 정당한 변경 180개, 전체 360개를 규칙 방식의 독립 분모로 사용한다.

## 입력 출처

`prepare_public.py`가 공개 테스트와 데이터를 고정 커밋에서 받고 모델 가중치와 llama.cpp 배포본의 SHA-256을 확인한다. 외부 프로젝트 원본 대화·모델·대형 데이터 전체는 해당 배포처에서 받으며, 저장소에는 재현에 쓰인 판본과 체크섬, 결과, 평가 코드와 과거 실험 자료가 있다.

- [JSON Schema Test Suite 고정 버전](https://github.com/json-schema-org/JSON-Schema-Test-Suite/tree/e2a68a15cd490750fd6b95e604e4054d7d978d1f)
- [τ²-bench 고정 버전](https://github.com/sierra-research/tau2-bench/tree/c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4)
- [TrajDebug와 AgentDebugBench 고정 버전](https://github.com/THU-KEG/TrajDebug/tree/5b04f98b1995ec758d9aba70940d17bb7d2d169b)
- [llama.cpp b12590](https://github.com/ggml-org/llama.cpp/releases/tag/b12590)
