# 실험 2: 원문 질의 vs 용어 보완 질의

- 검색기 bm25, KB 273개, 같은 이미지 train QA 제외: True. 근거 포함 = Top-1 문서에 근거 표현(기본 정답)이 있음

|  | 원문 | 보완 |
|---|---|---|
| Top-1 근거 포함 | 1/10 | 2/10 |
| Top-5 안에 근거 | 2/10 | 2/10 |

개선 1 · 악화 0 · Top-1 문서가 바뀐 질문 7

## 질문별

| id | 질문 | 보완 질의에 추가된 말 | 근거 | 원문 Top-1 | 보완 Top-1 | 결과 | 근거 첫 순위 (원문→보완) |
|---|---|---|---|---|---|---|---|
| test:277 | What is better identified on a PA CXR vs a lateral CXR? | posteroanterior posterior anterior chest x-ray ch… | Right vs left sided path… | X | X | 동일(둘 다 없음) | - → - |
| test:170 | What type of MRI sequence is displayed in this image? | magnetic resonance imaging mr | T2 weighted MRI | X | X | 동일(둘 다 없음) | - → - |
| test:178 | In which two ventricles can calcifications be seen on this … | computed tomography | The 3rd ventricle and th… | X | X | 동일(둘 다 없음) | - → - |
| test:88 | What is the dense mass visualized in the liver? | lesion tumor hepatic | Blood vessel | X | X | 동일(둘 다 없음) | - → - |
| test:171 | From what structure is the large hypodense mass emanating f… | low attenuation lesion tumor | The base of the cecum | X | X | 동일(둘 다 없음) | - → - |
| test:172 | What lobe of the brain is the lesion located in? | cerebral intracranial mass | Right frontal lobe | X | X | 동일(둘 다 없음) | 3 → - |
| test:241 | Where is the abnormal mass located with respect to the lung… | lesion tumor pulmonary | Right upper lobe | X | X | 동일(둘 다 없음) | - → - |
| test:352 | Which kidney has fluid around it? | renal effusion | Right | O | O | 동일(둘 다 포함) | 1 → 1 |
| test:39 | Describe the lung abnormalities? | pulmonary | Pulmonary nodules | X | O | 개선 | - → 1 |
| test:84 | How wide is the heart compared to the thorax? | cardiac | It is less than half the… | X | X | 동일(둘 다 없음) | - → - |

## 개선 사례 (1)

**test:39** Describe the lung abnormalities?  (근거: Pulmonary nodules)
- 보완 질의: Describe the lung abnormalities? pulmonary
- 원문 Top-1 [trainqa]: Are the lower lung fields normal? yes. Is/Are there abnormalities in the patient's lower lung? yes. where is the cavitary lesion? Right upper lobe. Where is/are the cavitary lesion located? Right upper lobe. where is th…
- 보완 Top-1 [trainqa]: In what plane is the above taken? PA. Are the pulmonary nodules diffuse in the chest or lateralized to one side? Diffuse. Where are the pulmonary nodules located? Diffuse. Is the location of the pulmonary nodules diffus…


## 악화 사례 (0)
