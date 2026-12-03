# 실험 4: 원문(A) · 용어 확장(B) · RRF 순위 결합(C)

- 검색기 bm25, KB 273개, 문항 10 (질의가 실제로 바뀐 문항 10), 같은 이미지 train QA 제외: True
- RRF: score = Σ 1/(60 + 순위), 각 목록 상위 100. 근거 포함 = 문서에 근거 표현(기본 정답)이 있음

| 설정 | Top-1 근거 포함 | Top-5 근거 포함 | MRR@100 |
|---|---|---|---|
| A. 원문 | 1/10 | 2/10 | 0.140 |
| B. 용어 확장 | 2/10 | 2/10 | 0.224 |
| C. RRF 결합 | 1/10 | 2/10 | 0.142 |

## 한쪽에서만 찾은 근거를 C 가 살리는가

| A·B 결과 | Top-1: 문항 수 | Top-1: C 도 찾음 | Top-5: 문항 수 | Top-5: C 도 찾음 |
|---|---|---|---|---|
| A만 찾음 (확장이 놓침) | 0 | 0 | 1 | 1 |
| B만 찾음 (확장으로 새로 찾음) | 1 | 0 | 1 | 0 |
| 둘 다 찾음 | 1 | 1 | 1 | 1 |
| 둘 다 못 찾음 | 8 | 0 | 7 | 0 |

## 질문별 (근거 첫 순위, - = 상위 100 안에 없음)

| id | 질문 | 덧붙인 말 | 근거 | A | B | C | Top-1 판정 |
|---|---|---|---|---|---|---|---|
| test:277 | What is better identified on a PA CXR vs a lateral CXR? | posteroanterior posterior anterior ches… | Right vs left sided p… | - | - | - | 셋 다 못 찾음 |
| test:170 | What type of MRI sequence is displayed in this image? | magnetic resonance imaging mr | T2 weighted MRI | - | - | - | 셋 다 못 찾음 |
| test:178 | In which two ventricles can calcifications be seen on … | computed tomography | The 3rd ventricle and… | - | - | - | 셋 다 못 찾음 |
| test:88 | What is the dense mass visualized in the liver? | lesion tumor hepatic | Blood vessel | - | - | - | 셋 다 못 찾음 |
| test:171 | From what structure is the large hypodense mass emanat… | low attenuation lesion tumor | The base of the cecum | - | - | - | 셋 다 못 찾음 |
| test:172 | What lobe of the brain is the lesion located in? | cerebral intracranial mass | Right frontal lobe | 3 | 7 | 4 | 셋 다 못 찾음 |
| test:241 | Where is the abnormal mass located with respect to the… | lesion tumor pulmonary | Right upper lobe | 25 | 10 | 10 | 셋 다 못 찾음 |
| test:352 | Which kidney has fluid around it? | renal effusion | Right | 1 | 1 | 1 | 셋 다 |
| test:39 | Describe the lung abnormalities? | pulmonary | Pulmonary nodules | 44 | 1 | 15 | B 이득 · C 놓침 |
| test:84 | How wide is the heart compared to the thorax? | cardiac | It is less than half … | - | - | - | 셋 다 못 찾음 |

## 확장이 놓친 근거 (A만 Top-1) (0)


## 확장으로 새로 찾은 근거 (B만 Top-1) (1)

**test:39** Describe the lung abnormalities? (근거: Pulmonary nodules) — B 이득 · C 놓침
- 확장 질의: Describe the lung abnormalities? pulmonary
- A Top-1 [trainqa] (근거 순위 44): Are the lower lung fields normal? yes. Is/Are there abnormalities in the patient's lower lung? yes. where is the cavitary lesion? Right upper lobe. Where is/are the cavitary lesion located? Right upp…
- B Top-1 [trainqa] (근거 순위 1): In what plane is the above taken? PA. Are the pulmonary nodules diffuse in the chest or lateralized to one side? Diffuse. Where are the pulmonary nodules located? Diffuse. Is the location of the pulm…
- C Top-1 [trainqa] (근거 순위 15): Are the lower lung fields normal? yes. Is/Are there abnormalities in the patient's lower lung? yes. where is the cavitary lesion? Right upper lobe. Where is/are the cavitary lesion located? Right upp…
