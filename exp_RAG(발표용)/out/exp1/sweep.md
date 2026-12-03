# 실험 1: 엔트로피 임계값별 검색 대상

- 입력: `baseline.jsonl` (451문항, 오답 203, AUC 0.753)
- 오답 = 공식 채점(score_phi) < 1. "무작위 선택 시 recall" = 같은 수를 무작위로 골랐을 때의 기대값 (= 대상 비율)

| 기준 | 검색 대상 수 | 대상 비율 | 대상 중 오답(precision) | 기존 오답 중 대상(recall) | 무작위 선택 시 recall | open/closed |
|---|---|---|---|---|---|---|
| top 1% | 5 | 1.1% | 100.0% | 2.5% (5/203) | 1.1% | 5/0 |
| top 2% | 9 | 2.0% | 77.8% | 3.4% (7/203) | 2.0% | 9/0 |
| top 5% | 23 | 5.1% | 82.6% | 9.4% (19/203) | 5.1% | 21/2 |
| top 10% | 45 | 10.0% | 77.8% | 17.2% (35/203) | 10.0% | 33/12 |
| top 15% | 68 | 15.1% | 72.1% | 24.1% (49/203) | 15.1% | 42/26 |
| top 20% | 90 | 20.0% | 70.0% | 31.0% (63/203) | 20.0% | 52/38 |
| top 30% | 135 | 29.9% | 67.4% | 44.8% (91/203) | 29.9% | 82/53 |
| top 50% | 226 | 50.1% | 66.8% | 74.4% (151/203) | 50.1% | 132/94 |
| H >= 0.1013 | 225 | 49.9% | 66.7% | 73.9% (150/203) | 49.9% | 132/93 |
| H >= 0.2856 | 136 | 30.2% | 67.6% | 45.3% (92/203) | 30.2% | 83/53 |
| H >= 0.4976 | 90 | 20.0% | 70.0% | 31.0% (63/203) | 20.0% | 52/38 |
| H >= 0.676 | 46 | 10.2% | 78.3% | 17.7% (36/203) | 10.2% | 34/12 |
| H >= 0.8092 | 22 | 4.9% | 81.8% | 8.9% (18/203) | 4.9% | 20/2 |
| H >= 1.206 | 5 | 1.1% | 100.0% | 2.5% (5/203) | 1.1% | 5/0 |

## 상위 5% 문항

| 순위 | id | 유형 | 엔트로피 | 정답 | 예측 | 정오 | 질문 |
|---|---|---|---|---|---|---|---|
| 1 | test:410 | open | 2.344 | middle mogul | sonogram | X | which sign do you see in the aortopulmonary window in this image? |
| 2 | test:198 | open | 1.878 | right vs left sided pathology | heart size | X | what is better identified on a pa cxr vs a lateral cxr? |
| 3 | test:177 | open | 1.835 | the liver | right colon | X | what is located immediately inferior to the right hemidiaphragm? |
| 4 | test:409 | open | 1.220 | middle mogul | double arch | X | what characteristic finding do you see in the aortopulmonary window? |
| 5 | test:295 | open | 1.206 | anterior mediastinum | right lung | X | where is the location of the mass? |
| 6 | test:438 | open | 1.072 | blood vessel | a tumor | X | what is the dense mass visualized in the liver? |
| 7 | test:97 | open | 1.060 | ivc | the IVC | O | where does the l renal vein connect to |
| 8 | test:98 | open | 1.046 | ivc | the IVC | O | where does the l renal vein drain into? |
| 9 | test:320 | open | 1.040 | bilateral lungs | right | X | which side of the lungs are hyperinflated? |
| 10 | test:117 | open | 1.019 | coronal plane? | from the upper to lower poles | X | how would you measure the length of the kidneys? |
| 11 | test:351 | open | 0.992 | motion | motion | O | how is the artifact in this image categorized? |
| 12 | test:178 | closed | 0.983 | yes | yes | O | can a mass in the pancreatic head cause a liver injury? |
| 13 | test:357 | open | 0.956 | free air | right-sided pleural effusion | X | what is the abnormality by the right hemidiaphragm? |
| 14 | test:448 | open | 0.948 | a bullous lesion | a pacemaker | X | what is in the left apex? |
| 15 | test:323 | open | 0.933 | pulmonary nodules | nodules | X | describe the lung abnormalities? |
| 16 | test:41 | open | 0.921 | fat | the subcutaneous ring | X | what is the dark structure underneath the skin? |
| 17 | test:396 | closed | 0.873 | yes | no | X | is there cardiomyopathy? |
| 18 | test:379 | open | 0.857 | hypodense lesion | nothing | X | how would you describe the spleen abnormality |
| 19 | test:439 | open | 0.823 | above the clavicles bilateral… | under the right rib cage | X | where is free air trapped subcutaneously in this image? |
| 20 | test:66 | open | 0.819 | cardiomegaly with pulmonary e… | double arch | X | what is the pathology? |
| 21 | test:386 | open | 0.814 | proximal aspect of the append… | bowel | X | where is there obstruction present? |
| 22 | test:374 | open | 0.812 | cavum vergae | small amount of white matter … | X | the image probably had what incidental finding? |
| 23 | test:286 | open | 0.809 | mediport | a pacemaker | X | what is on the anterior wall of the right chest? |