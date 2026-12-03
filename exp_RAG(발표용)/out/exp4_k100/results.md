# 실험 4: 원문(A) · 용어 확장(B) · RRF 순위 결합(C)

- 검색기 bm25, KB 273개, 문항 71 (질의가 실제로 바뀐 문항 71), 같은 이미지 train QA 제외: True
- RRF: score = Σ 1/(100 + 순위), 각 목록 상위 100. 근거 포함 = 문서에 근거 표현(기본 정답)이 있음

| 설정 | Top-1 근거 포함 | Top-5 근거 포함 | MRR@100 |
|---|---|---|---|
| A. 원문 | 7/71 | 18/71 | 0.160 |
| B. 용어 확장 | 8/71 | 17/71 | 0.167 |
| C. RRF 결합 | 6/71 | 19/71 | 0.157 |

## 한쪽에서만 찾은 근거를 C 가 살리는가

| A·B 결과 | Top-1: 문항 수 | Top-1: C 도 찾음 | Top-5: 문항 수 | Top-5: C 도 찾음 |
|---|---|---|---|---|
| A만 찾음 (확장이 놓침) | 0 | 0 | 3 | 3 |
| B만 찾음 (확장으로 새로 찾음) | 1 | 0 | 2 | 1 |
| 둘 다 찾음 | 7 | 6 | 15 | 15 |
| 둘 다 못 찾음 | 63 | 0 | 51 | 0 |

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
| test:39 | Describe the lung abnormalities? | pulmonary | Pulmonary nodules | 44 | 1 | 16 | B 이득 · C 놓침 |
| test:84 | How wide is the heart compared to the thorax? | cardiac | It is less than half … | - | - | - | 셋 다 못 찾음 |
| test:89 | Where is free air trapped subcutaneously in this image? | pneumo | Above the clavicles b… | - | - | - | 셋 다 못 찾음 |
| test:186 | Where does the L renal vein connect to | kidney | IVC | - | - | - | 셋 다 못 찾음 |
| test:193 | Where is there evidence of a pleural effusion? | fluid | Right side | - | - | - | 셋 다 못 찾음 |
| test:203 | How would you measure the length of the kidneys? | renal | coronal plane? | - | - | - | 셋 다 못 찾음 |
| test:218 | The hemorrhage is adjacent to what structures? | bleed blood | Left thalamus and bas… | - | - | - | 셋 다 못 찾음 |
| test:235 | The condition in which a patient has enlarged ventricl… | enlargement megaly | Hydrocephalus | 26 | 27 | 26 | 셋 다 못 찾음 |
| test:272 | What are the hyperdense opacities located around the p… | high attenuation | Ribs | 3 | 4 | 3 | 셋 다 못 찾음 |
| test:303 | What are the bright specks in the gallbladder | biliary | Gallstones | 5 | 5 | 5 | 셋 다 못 찾음 |
| test:307 | What two tributaries of blood vessels are impacted? | hemorrhage | left ACA and MCA | - | - | - | 셋 다 못 찾음 |
| test:399 | Where is the opacity located? | opacification consolidation | Right of the midline,… | - | - | - | 셋 다 못 찾음 |
| test:389 | What type of MRI modality is used? | magnetic resonance imaging mr | DWI Diffusion weighted | - | - | - | 셋 다 못 찾음 |
| test:430 | What is the sequence of this MRI? | magnetic resonance imaging mr | T2-weighted | 5 | 5 | 4 | 셋 다 못 찾음 |
| test:191 | What side of the brain is a lesion on? | cerebral intracranial mass | Left | 1 | 1 | 2 | A·B만 (C 놓침) |
| test:220 | What major artery of the brain may be affected by the … | cerebral intracranial mass | Basilar artery | 2 | 3 | 2 | 셋 다 못 찾음 |
| test:221 | Which major artery of the brain is affected by this le… | cerebral intracranial mass | Basilar artery | 7 | 5 | 4 | 셋 다 못 찾음 |
| test:227 | In which brain area is the lesion located? | cerebral intracranial mass | Right cerebellopontin… | - | - | - | 셋 다 못 찾음 |
| test:231 | The lesion seen in the image above is isointense to wh… | mass cerebral intracranial | CSF | 54 | 30 | 39 | 셋 다 못 찾음 |
| test:232 | The lesion is isointense to what object normally found… | mass cerebral intracranial | CSF | 45 | 27 | 34 | 셋 다 못 찾음 |
| test:40 | What abnormalities are seen within the lungs? | pulmonary | Pulmonary nodules | 5 | 2 | 3 | 셋 다 못 찾음 |
| test:52 | What abnormalities are in the lung apices? | pulmonary | Nodular opacities | - | - | - | 셋 다 못 찾음 |
| test:53 | What is seen in the lung apices? | pulmonary | Nodular opacities | - | - | - | 셋 다 못 찾음 |
| test:58 | What lobe is the lesion located in? | mass | right temporal lobe | 6 | 8 | 7 | 셋 다 못 찾음 |
| test:64 | Which lung is abnormal? | pulmonary | Right lung | 3 | 8 | 3 | 셋 다 못 찾음 |
| test:80 | Which lung is clearer? | pulmonary | Left | 6 | 12 | 7 | 셋 다 못 찾음 |
| test:94 | Where is the subcutaneous air collection? | pneumo | On the right shoulder. | - | - | - | 셋 다 못 찾음 |
| test:99 | Where is the lesion located? | mass | Anterior mediastinum | - | 82 | 111 | 셋 다 못 찾음 |
| test:100 | Which side of the heart border is obscured? | cardiac | Right | 1 | 1 | 1 | 셋 다 |
| test:101 | Where are the kidney? | renal | Not seen here | - | - | - | 셋 다 못 찾음 |
| test:109 | What is this lucency amid densities in the right lung? | pulmonary | The right bronchus | - | - | - | 셋 다 못 찾음 |
| test:113 | What are these opacities anterior to the right kidney? | renal | The small intestines | - | - | - | 셋 다 못 찾음 |
| test:162 | what is the location of the cavitary lesion | mass | Right upper lobe | 1 | 1 | 1 | 셋 다 |
| test:163 | Where is the cavitary lesion located? | mass | Right upper lobe | 1 | 1 | 1 | 셋 다 |
| test:167 | what is the location of the mass? | lesion tumor | head of the pancreas | - | - | - | 셋 다 못 찾음 |
| test:168 | Where is the mass located? | lesion tumor | head of the pancreas | - | - | - | 셋 다 못 찾음 |
| test:169 | The mass is found in which part of the pancreas? | lesion tumor | The pancreatic head | - | - | - | 셋 다 못 찾음 |
| test:187 | Where does the L renal vein drain into? | kidney | IVC | - | - | - | 셋 다 못 찾음 |
| test:194 | Where is the pleural effusion located? | fluid | Right side | 43 | 55 | 45 | 셋 다 못 찾음 |
| test:208 | What is the location of the lesion? | mass | right lower lateral l… | - | - | - | 셋 다 못 찾음 |
| test:210 | How large is the mass in the right upper quadrant? | lesion tumor | 3.4 cm | - | - | - | 셋 다 못 찾음 |
| test:211 | Size of the mass in the right upper quadrant? | lesion tumor | 3.4 cm | - | - | - | 셋 다 못 찾음 |
| test:219 | What structures are located near the hemorrhage shown? | bleed blood | Left thalamus and bas… | - | - | - | 셋 다 못 찾음 |
| test:225 | Where are the brain lesions located? | cerebral intracranial | Right hemisphere | 16 | 20 | 17 | 셋 다 못 찾음 |
| test:226 | Which hemisphere of the brain are the lesions located … | cerebral intracranial | Right hemisphere | 2 | 4 | 3 | 셋 다 못 찾음 |
| test:229 | The tissue within the hyperattenuating ovoid mass adja… | lesion tumor | Adipose tissue | - | - | - | 셋 다 못 찾음 |
| test:230 | The tissue in the hyperattenuating ovoid mass on the p… | lesion tumor | Adipose tissue | - | - | - | 셋 다 못 찾음 |
| test:236 | What is the condition in which the ventricles are enla… | enlargement megaly | Hydrocephalus | 18 | 19 | 18 | 셋 다 못 찾음 |
| test:240 | In which lobe do you see an abnormal mass in the above… | lesion tumor | Right upper lobe | 5 | 2 | 3 | 셋 다 못 찾음 |
| test:250 | What is the hypodensity in the liver? | hepatic | Gallbladder | 13 | 15 | 14 | 셋 다 못 찾음 |
| test:270 | What side is the lesion on? | mass | Right | 1 | 1 | 1 | 셋 다 |
| test:308 | Which blood vessels are affected? | hemorrhage | left ACA and MCA | - | - | - | 셋 다 못 찾음 |
| test:316 | What is the mass most likely? | lesion tumor | kidney cyst | - | - | - | 셋 다 못 찾음 |
| test:334 | Which ventricle is the mass located in? | lesion tumor | 4th ventricle | 1 | 1 | 1 | 셋 다 |
| test:344 | Which lung lobe has the least opacities? | pulmonary | Upper left | - | - | - | 셋 다 못 찾음 |
| test:347 | The hyperattenuating ovoid mass is lateral to what str… | lesion tumor | ascending colon | - | - | - | 셋 다 못 찾음 |
| test:364 | Where is the location of the mass? | lesion tumor | anterior mediastinum | 32 | 9 | 15 | 셋 다 못 찾음 |
| test:368 | How large is the mass? | lesion tumor | 5mm | - | - | - | 셋 다 못 찾음 |
| test:383 | The hypointense nature of the hemorrhage signifies wha… | bleed blood | early hemorrhage | - | - | - | 셋 다 못 찾음 |
| test:387 | Which side of the lungs are hyperinflated? | pulmonary | Bilateral lungs | 2 | 3 | 2 | 셋 다 못 찾음 |
| test:401 | How big is the mass in cm? | lesion tumor | 2.5cm x 1.7cm x 1.6cm | - | - | - | 셋 다 못 찾음 |
| test:417 | What cross section of the brain is this image? | cerebral intracranial | Axial | 5 | 9 | 5 | 셋 다 못 찾음 |
| test:422 | What are the hyperdense lesions noted at the edges of … | high attenuation | Calcified atheroscler… | - | - | - | 셋 다 못 찾음 |

## 확장이 놓친 근거 (A만 Top-1) (0)


## 확장으로 새로 찾은 근거 (B만 Top-1) (1)

**test:39** Describe the lung abnormalities? (근거: Pulmonary nodules) — B 이득 · C 놓침
- 확장 질의: Describe the lung abnormalities? pulmonary
- A Top-1 [trainqa] (근거 순위 44): Are the lower lung fields normal? yes. Is/Are there abnormalities in the patient's lower lung? yes. where is the cavitary lesion? Right upper lobe. Where is/are the cavitary lesion located? Right upp…
- B Top-1 [trainqa] (근거 순위 1): In what plane is the above taken? PA. Are the pulmonary nodules diffuse in the chest or lateralized to one side? Diffuse. Where are the pulmonary nodules located? Diffuse. Is the location of the pulm…
- C Top-1 [trainqa] (근거 순위 16): Are the lower lung fields normal? yes. Is/Are there abnormalities in the patient's lower lung? yes. where is the cavitary lesion? Right upper lobe. Where is/are the cavitary lesion located? Right upp…
