# 두 마이크의 드릴링 소리로 공구 마모 3단계 분류

**한국생산기술연구원(KITECH) · 남주현 · 제1저자 및 포스터 발표자**<br>
한국생산제조학회 2026년도 추계학술대회

공구 사진은 28홀마다 찍지만 가공 소리는 매 홀마다 기록할 수 있습니다. CFRP와 알루미늄을 겹친 소재를 드릴링할 때, **두 번의 영상 검사 사이에도 소리로 공구 마모를 추적할 수 있을까?** 이 질문에서 출발했습니다.

| 같은 두 공구의 가공 기록에서 평가한 159홀 | 정분류 | 정확도 | 오분류 |
| --- | ---: | ---: | ---: |
| 현재 홀의 소리만 사용 | 150 | 94.3% | 9 |
| 현재 홀의 소리와 이전 예측을 함께 사용 | **154** | **96.9%** | **5** |

이전 예측을 반영하자 낮은 단계에서 1건, 중간 단계에서 3건의 오분류가 줄었습니다. **높은 마모 단계를 놓친 건수는 4건으로 같았습니다.** 실제 교체 판단에 쓰려면 전체 정확도와 함께 높은 마모를 얼마나 빨리 감지하는지도 평가해야 합니다.

## 담당한 일

- **모델 개발** · 두 채널의 소리 특징으로 마모 단계를 추정하는 모델을 공동 개발하고, 이전 예측을 반영했을 때와 현재 홀만 사용했을 때의 차이를 비교했습니다.
- **결과 분석과 발표** · 공구 사진과 주파수 분포, 단계별 분류 결과를 연결해 포스터를 구성하고 제1저자로 발표했습니다.

![이전 예측 반영 전후 오분류 건수. 단계 0은 2건에서 1건, 단계 1은 3건에서 0건, 단계 2는 4건에서 4건](assets/errors-by-stage.png)

**평가 범위** · 같은 두 공구에서 나눈 시험용 224홀 가운데 기준을 정할 수 있는 159홀을 채점했습니다. 이 중 8홀은 사진으로 직접 확인했고, 151홀은 앞뒤 검사 단계가 같아 그 사이에도 같은 단계를 적용했습니다. 새 공구에서의 성능과 실제 교체 시점은 후속 검증 과제입니다.

[연구 방법과 결과 분석](docs/research-summary.md) · [발표 질의응답](docs/preparation-notes.md) · [포스터 PDF](docs/poster.pdf)

## 이전 예측은 왜 반영했을까?

한 홀의 소리가 순간적으로 달라지면 마모가 급격히 진행된 것처럼 보일 수 있습니다. 그래서 같은 가공 구간에서 이전까지 누적한 예측과 현재 예측을 결합했습니다. 이 방식은 일시적인 변동을 줄이는 대신 실제 변화에 늦게 반응할 수도 있습니다.

Python 3.11 이상에서 저장소 최상위 폴더를 열고 아래 명령을 실행하면 별도 설치 없이 이 효과를 볼 수 있습니다.

```bash
python3 scripts/run_history_demo.py
```

| 합성 예시 | 현재 단계 2 확률 | 이전 예측 반영 후 | 단계 변화 |
| --- | ---: | ---: | --- |
| 3번째 관측 · 일시적 상승 | 59.0% | 16.3% | 현재 2 → 누적 1 |
| 5번째 관측 · 지속적 상승 시작 | 85.0% | 34.0% | 현재 2 → 누적 1 |
| 6번째 관측 · 상승 지속 | 89.0% | 53.9% | 현재 2 → 누적 2 |

[순차 추정 코드](scripts/temporal.py) · [합성 입력 7건](scripts/run_history_demo.py) · [초기화와 반응 지연 테스트](tests/test_temporal.py)

이 예시는 계산 원리를 설명하기 위해 만든 확률열입니다. 위 연구 결과는 실험 자료에서 별도로 산출했습니다.

## 저장된 모델 실행

Python 3.13.2, NumPy 2.2.6, SciPy 1.15.3에서 검증했습니다. 아래 명령은 macOS와 Linux 기준입니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/run_demo.py
python scripts/predict_current.py --features data/demo_features.npz
python -m unittest discover -s tests -v
```

- [실제 예제 4건](scripts/run_demo.py)은 저장된 소리 특징으로 [여섯 경로의 결합 모델](scripts/predict_current.py)을 실행합니다. 단계 예측은 순서대로 `0, 1, 2, 1`입니다. 마지막 예제의 기준은 0입니다. `PASS`는 그 오분류까지 보존된 예측과 일치한다는 뜻입니다.
- JSON 출력의 `indices`는 샘플 ID이며, 각 행의 `probabilities`는 단계 0·1·2 순서입니다. 입력하는 모든 특징의 행 수가 같아야 하며, ID를 넣을 때는 각 행에 고유한 정수 하나가 필요합니다.
- 전체 검증 자료 없이도 기본 테스트를 실행할 수 있습니다. 별도 자료를 사용하는 전체 평가 테스트 한 개는 이 경우 건너뜁니다.

<details>
<summary><strong>전체 159홀 평가 재현 방법과 검증 항목</strong></summary>

전체 특징과 원래의 예측값이 담긴 별도 보존 자료가 필요합니다. `KSMTE_BUNDLE`을 해당 폴더의 실제 경로로 지정합니다.

```bash
export KSMTE_BUNDLE="/path/to/모델_재현"
python scripts/run_replay.py --bundle "$KSMTE_BUNDLE"
python -O -m unittest discover -s tests -v
```

[재현 코드](scripts/run_replay.py)는 입력 파일의 SHA-256, 개발·검증·시험 간 중복, 채점 대상 ID 159개, 확률 오차, 분류 결과와 혼동행렬을 확인합니다. 224개 시험 입력을 구간별로 순서대로 처리한 뒤 기준이 있는 159홀에서 채점합니다. 공구별·기준 출처별·단계별 결과는 `results/full_replay/replay_verification.json`의 `breakdown`에서 확인할 수 있습니다.

저장소에는 전체 특징, 원음, 사전학습 모델의 원본 가중치가 없습니다. [학습·전처리 참고 코드](reference_code/REFERENCE_NOTES.txt)는 당시 연구 과정을 살펴볼 수 있는 기록이며 재현에는 `scripts/`만 사용합니다.

</details>

## 학회 발표

*CNN-based tool wear classification in CFRP/Al stack drilling using multi-sensor sound signals*

남주현 · 현규환 · 하민석 · 송경은  |  한국생산기술연구원<br>
한국생산제조학회 2026년도 추계학술대회 포스터 발표

[최종 포스터 PDF](docs/poster.pdf) · [편집용 PowerPoint](docs/poster.pptx)

<details>
<summary>전체 포스터 보기</summary>

[![학회 포스터](assets/poster-preview.png)](docs/poster.pdf)

</details>
