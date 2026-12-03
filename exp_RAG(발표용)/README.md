# exp_RAG(발표용) — 검색(RAG) 보완 아이디어 소규모 실험

| # | 환경 | 실험 | 코드 | 초안에 넣을 결과 |
|---|---|---|---|---|
| 1 | CPU + 기존 로그 | 엔트로피 임계값을 바꿔 가며 어떤 질문이 검색 대상이 되는지 비교 | `exp1_entropy_threshold.ipynb` (`.py`) | 임계값별 검색 대상 비율, 기존 오답 중 검색 대상으로 잡힌 비율 (`out/exp1/sweep.md`) |
| 2 | CPU + 기존 KB | 약어·동의어 질문 5~10개에서 원문 vs 용어 보완 질의 (BM25, 선택: BiomedCLIP 텍스트) | `exp2_query_expansion.ipynb` (`.py`) | Top-1 근거 포함 건수, 개선·악화 사례 (`out/exp2/results.md`) |
| 3 | T4 Colab + Phi3V-Med | 모호한 PathVQA 질문 5개에서 관찰문 생성 → 원문 vs 영상 단서 추가 질의로 같은 검색기 | `exp3_visual_cue.py`, `exp3_pathvqa_visual_cue_T4.ipynb` | 단서 추가 전후 Top-1 근거 포함 건수, 관찰문 오류 사례 (`out/exp3/results.md`, `review.csv`) |
| 4 | CPU + 기존 KB | 원문(A) · 용어 확장(B) · 두 순위를 RRF로 결합(C) 비교 | `exp4_rrf_fusion.ipynb` (`.py`) | 설정별 Top-1/Top-5 근거 포함·MRR, 한쪽에서만 찾은 근거를 C가 살린 수 (`out/exp4/results.md`) |

공용 로직은 `raglib.py` (의존성 없는 BM25, 약어·동의어 사전 `MED_ABBREV` / `MED_SYNONYM`, Top-1 근거 판정).
노트북은 이 폴더에서 열고 위에서부터 실행한다 (맨 위 설정 셀만 고치면 된다). 노트북은 같은 이름의 `.py`의 `main()`을 불러 쓰므로 실험 로직은 `.py` 한 곳에만 있다. 스크립트로 돌릴 때는 레포 루트에서 `python "exp_RAG(발표용)/<스크립트>"`. 1·2는 추가 설치 없이 레포에 있는 파일만으로 돈다.

## 실험 1 — 엔트로피 임계값 스윕

```bash
python "exp_RAG(발표용)/exp1_entropy_threshold.py"                       # 기본: vqa_rad-*/vqa_rad/baseline.jsonl
python "exp_RAG(발표용)/exp1_entropy_threshold.py" --rag-run rag.jsonl    # 검색 실행 결과가 있으면 고침/망가짐도
python "exp_RAG(발표용)/exp1_entropy_threshold.py" --answer-type open --thresholds 0.3 0.5 0.8
```

- 기준: 상위 p% (`common/gating.select_top_percent`와 같은 규칙)와 절대 임계값(`entropy >= H`, 기본은 분위수에서 자동).
- 오답 = `phi3cfg.evaluate.score` < 1 (기존 AUC 0.753과 같은 정의).
- `--rag-run`: 같은 id의 검색 적용 예측(JSONL, `phi3cfg.infer --mode rag` 출력 등). 전 문항을 한 번 돌려 두면 임계값마다 "선택 문항만 검색 결과로 교체"했을 때의 고침/망가짐/점수 변화를 낸다.
- `--applied-field`: 로그에 검색 적용 여부 필드가 이미 있으면 그 집합과의 겹침.

현재 로컬 로그(Phi3V-Med, VQA-RAD test 451, 오답 203) 결과 일부:

| 기준 | 검색 대상 | 대상 중 오답 | 기존 오답 중 대상 |
|---|---|---|---|
| 상위 5% | 23 (5.1%) | 82.6% | 9.4% (19/203) |
| 상위 10% | 45 (10.0%) | 77.8% | 17.2% (35/203) |
| 상위 20% | 90 (20.0%) | 70.0% | 31.0% (63/203) |
| 상위 50% | 226 (50.1%) | 66.8% | 74.4% (151/203) |

상위 5%는 대부분 open 문항(21/23)이다.

## 실험 2 — 약어·동의어 질의 보완

```bash
python "exp_RAG(발표용)/exp2_query_expansion.py"                                  # 자동 10문항, BM25, trainqa KB
python "exp_RAG(발표용)/exp2_query_expansion.py" --cases my_cases.csv             # 직접 고른 문항
python "exp_RAG(발표용)/exp2_query_expansion.py" --extra roco_train_captions.json  # 기존 KB 캡션 추가
python "exp_RAG(발표용)/exp2_query_expansion.py" --retriever dense --extra roco_train_captions.json --extra-feats roco_train_text_feats.npy
```

- KB 기본값: VQA-RAD 공통 분할 train QA를 이미지별로 합친 273개 문서 (`build_rag_testjson.py`의 trainqa와 같은 구성). ROCO·PEIR 캡션 파일은 레포에 없으니 Drive에서 받아 `--extra`로 넣는다. dense는 `build_rag_testjson.py`가 저장한 텍스트 피처 캐시(.npy)를 그대로 쓴다.
- 질의 보완: 원문을 지우지 않고 사전 확장어를 덧붙인다 (`CT` → `CT ... computed tomography`). `US`·`PA` 같은 짧은 약어는 대문자로 쓰였을 때만 확장한다. 사전 수정은 `--lexicon my.json` ({"표현": ["확장어"]}).
- 문항 고르기: 자동 선택은 약어가 든 open 질문을 먼저, 같은 용어는 반복하지 않게 고른다. 사전에 걸리는 후보 전체(222개)는 `out/exp2/candidates.csv`에 나오니, 발표용 5~10개를 골라 `id,question,answer,evidence` CSV로 주면 된다. `evidence`는 `;`로 구분한 근거 표현이고 비우면 정답이다 (정답이 긴 문장이면 핵심 표현을 적는 편이 판정이 덜 엄격하다).
- 누수 방지: VQA-RAD는 train·test 이미지가 겹치므로, 질문과 같은 이미지의 train QA 문서는 기본으로 검색에서 뺀다 (`--allow-same-image`로 끔).

자동 10문항(BM25, trainqa) 결과: Top-1 근거 포함 원문 1/10 → 보완 2/10, 개선 1 (`lung` → `pulmonary` 덧붙여 "pulmonary nodules" 문서가 1위), 악화 0. 이 KB에는 약어 질문(`PA CXR`, `MRI`, `CT`)의 근거가 거의 없어서 ROCO·PEIR을 더한 실행을 함께 보는 편이 좋다.

## 실험 3 — PathVQA 영상 단서 (T4 Colab)

`exp3_pathvqa_visual_cue_T4.ipynb`를 Colab(T4)에서 위에서부터 실행한다. 스크립트로는:

```bash
python "exp_RAG(발표용)/exp3_visual_cue.py" --stage observe --precision fp16   # GPU: 질문 5개 + 관찰문
python "exp_RAG(발표용)/exp3_visual_cue.py" --stage retrieve [--extra PEIR_openai_imgid2caption.json]
```

- 질문: PathVQA test에서 정답이 yes/no가 아니고 일반어(present, shown, image …)를 뺀 내용어가 1개 이하인 질문("what is present?" 등) 중 seed로 5개. `--ids`로 직접 지정.
- 관찰문: Phi3V-Med(`phi3cfg.model.load`, T4 fp16)에 "이 병리 이미지를 한 문장으로: 장기/조직, 염색·형태, 주요 이상 소견"을 묻는다. 비교용으로 질문 원문에 대한 모델 답도 저장한다. `--adapter none`이면 기반 Phi-3V.
- 질의: 원문 vs `질문 + 관찰문`. 검색기와 근거 판정은 실험 2와 같다 (BM25, Top-1에 정답 포함).
- KB: PathVQA train QA의 "질문? 답." 문장 ('no' 제외; HF 미러에 이미지 id가 없어 이미지별로 합치지 않음). 병리 캡션인 PEIR를 `--extra`로 더하면 논문 KB에 가까워진다.
- 관찰문 오류: `results.md`에 사례별 관찰문·Top-1 문서가 나오고, `review.csv`의 `observation_error` 열에 (없음 / 장기 오인 / 염색·형태 오인 / 환각 / 너무 일반적)을 손으로 적는다. `observation_mentions_answer`는 관찰문에 정답이 그대로 들어 있는지 자동으로 표시한 값이다.
- 관찰문 생성이 실패하면 `out/exp3/observations.jsonl`의 `observation`을 손으로 채우고 `--stage retrieve`만 돌릴 수 있다.

## 실험 4 — 원문 · 용어 확장 · RRF 순위 결합

```bash
python "exp_RAG(발표용)/exp4_rrf_fusion.py"            # 실험 2와 같은 10문항
python "exp_RAG(발표용)/exp4_rrf_fusion.py" --n 1000    # 사전에 걸리는 open 질문 전체 (71개)
```

- A = 원문 BM25, B = 실험 2의 확장 질의 BM25, C = RRF: `score(d) = Σ 1/(k + 순위)` (k=60, 각 목록 상위 100). KB·문항·누수 방지·근거 판정은 실험 2의 함수를 그대로 쓴다.
- 질의를 바꿨을 때의 손익을 따로 센다: "A만 찾음"(확장이 놓친 근거)과 "B만 찾음"(확장으로 새로 찾은 근거), 각각 C도 찾았는지.
- 노트북에는 10문항 · 전체 문항 두 실행과 RRF k 민감도(1~100)가 들어 있다.

레포 KB(train QA 273개)에서의 결과:

| 설정 | 10문항 Top-1 / Top-5 | 전체 71문항 Top-1 / Top-5 | MRR (71문항) |
|---|---|---|---|
| A. 원문 | 1 / 2 | 7 / 18 | 0.160 |
| B. 용어 확장 | 2 / 2 | 8 / 17 | 0.167 |
| C. RRF | 1 / 2 | 6 / 19 | 0.157 |

- Top-5에서는 C가 가장 많이 찾는다(19). 확장이 Top-5에서 놓친 근거 3건은 C가 모두 살렸고, 확장으로 새로 찾은 2건 중에서는 1건만 지켰다.
- Top-1에서는 C가 오히려 줄었다(6). RRF는 두 목록의 1위가 서로 다를 때, 양쪽에서 2~3위인 제3의 문서를 1위로 올린다. test:191이 그 예다: A와 B의 1위 문서에는 모두 근거('left')가 있었지만, C의 1위는 둘 다에서 상위였던 근거 없는 문서였다. 또 B만 찾은 근거(test:39, A에서는 44위)는 결합 후 15위로 내려갔다.
- k를 1~100으로 바꿔도 C의 Top-1은 6으로 같았다. 생성 모델에 Top-1 한 문서만 넣는 현재 RAG 설정에서는 결합의 이득이 작고, Top-k 여러 문서를 넣을 때 의미가 있다는 해석이 가능하다(문항 수가 작아 확정할 수는 없음).

## 해석할 때 주의

- 문항 수가 5~10개라 건수 비교는 사례 제시용이지 통계적 결론이 아니다. 초안에는 "n건 중 m건"으로 쓰고 개선·악화 사례를 함께 싣는다.
- "근거 포함"은 정답 문자열의 토큰 일치라 엄격하다(동의어·풀어쓴 표현은 놓친다). 필요하면 실험 2의 `evidence` 열로 근거 표현을 정한다.
