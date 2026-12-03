# 실험 3b: VQA-RAD · SLAKE 모호한 질문 — 원문 vs 영상 단서(관찰문) 추가 질의

- 관찰문 작성: Claude (LLM, 이미지 직접 판독). 질문과 무관한 일반 서술(기법·단면·장기·주요 소견), 정답을 보지 않고 작성 (예외: vqarad 66, vqarad 386 는 작성자가 이전에 정답을 본 문항)
- 검색기 BM25, 같은 이미지 train QA 제외. 근거 포함 = 문서에 정답이 있음 (Top-5 까지 순위 확인)

| 데이터셋 | 문항 | Top-1 원문 | Top-1 단서 | Top-5 원문 | Top-5 단서 | 개선 | 악화 | 관찰문에 정답 포함 |
|---|---|---|---|---|---|---|---|---|
| vqarad | 5 | 0/5 | 0/5 | 0/5 | 0/5 | 0 | 0 | 0/5 |
| slake | 5 | 1/5 | 1/5 | 1/5 | 1/5 | 0 | 0 | 1/5 |
| 합계 | 10 | 1/10 | 1/10 | 1/10 | 1/10 | 0 | 0 | 1/10 |

## 질문별

| 데이터셋 | idx | 질문 | 정답 | 관찰문 | 근거 순위 (원문→단서) | 결과 |
|---|---|---|---|---|---|---|
| vqarad | 66 | what is the pathology? | cardiomegaly with pulmon… | Frontal chest x-ray showing an enlarged cardiac silhouette with left lower lung opacity, … | - → - | 동일(둘 다 없음) |
| vqarad | 386 | where is there obstruction present? | proximal aspect of the a… | Axial contrast-enhanced CT of the pelvis with oral contrast-filled small bowel loops and … | - → - | 동일(둘 다 없음) |
| vqarad | 221 | what is the condition? | diverticulitis | Axial contrast-enhanced abdominal CT with oral contrast showing wall thickening of the ri… | - → - | 동일(둘 다 없음) |
| vqarad | 313 | where are the infarcts? | basal ganglia, cerebellu… | Axial FLAIR brain MRI at the level of the posterior fossa showing patchy hyperintense sig… | - → - | 동일(둘 다 없음) |
| vqarad | 16 | what type of image is this? | plain film x-ray | Posteroanterior chest x-ray with clear lungs, normal heart size, and no focal consolidati… | - → - | 동일(둘 다 없음) |
| slake | 992 | How was this image taken? | CT | Axial contrast-enhanced CT of the pelvis showing bowel loops with gas in the rectosigmoid… | 1 → 1 | 동일(둘 다 포함) |
| slake | 1005 | Where is colon in this image? | Upper Left | Axial contrast-enhanced CT of the abdomen at the level of the lower kidneys showing both … | - → - | 동일(둘 다 없음) |
| slake | 233 | Where is the liver? | Not seen | Axial MRI of the chest at the level of the heart and mediastinum; the lungs appear dark a… | - → - | 동일(둘 다 없음) |
| slake | 842 | Where are the abnormalities in this image? | Lower Left Lobe | Axial T2-weighted brain MRI at the level of the lateral ventricles; no clear focal mass, … | - → - | 동일(둘 다 없음) |
| slake | 925 | Where is the esophagus in this image? | Center | Axial CT of the upper abdomen showing a large liver on the right, the stomach and spleen … | - → - | 동일(둘 다 없음) |

## 사례 상세

**[vqarad 66] what is the pathology?** — 정답: cardiomegaly with pulmonary edema / 동일(둘 다 없음) / 베이스라인 예측: double arch (엔트로피 0.819)
![](images/vqarad_66.png)
- 관찰문: Frontal chest x-ray showing an enlarged cardiac silhouette with left lower lung opacity, possible left pleural effusion, and increased pulmonary vascular markings.
- 원문 Top-1: this image is concerning for what lung pathology? pneumonia. what lung pathology is this image concerning for? pneumonia.
- 단서 Top-1: is this a pneumonia vs. pleural effusion? pleural effusion. is a pneumonia or pleural effusion seen in this image? pleural effusion. on what side of the body is there pathology, and what is it? right sided pleural effus…

**[vqarad 386] where is there obstruction present?** — 정답: proximal aspect of the appendix / 동일(둘 다 없음) / 베이스라인 예측: bowel (엔트로피 0.814)
![](images/vqarad_386.png)
- 관찰문: Axial contrast-enhanced CT of the pelvis with oral contrast-filled small bowel loops and inflammatory fat stranding in the right lower quadrant near the cecum with a small focus of air.
- 원문 Top-1: is there perinephric fat stranding? yes. what is the most likely explanation for a enlarged kidney in this image? ureteral obstruction. why is the right kidney enlarged? ureteral obstruction. how can you confirm contras…
- 단서 Top-1: is the small bowel filled with contrast? yes. is the cecum dilated? yes.

**[vqarad 221] what is the condition?** — 정답: diverticulitis / 동일(둘 다 없음) / 베이스라인 예측: diverticuli (엔트로피 0.512)
![](images/vqarad_221.png)
- 관찰문: Axial contrast-enhanced abdominal CT with oral contrast showing wall thickening of the right colon (cecum and ascending colon) with surrounding fat stranding.
- 원문 Top-1: what is the condition of the patient? blind loop syndrome. what abnormality is seen? blind-ending loop of bowel arising from the cecum. is there evidence of inflammation? yes. is any structure inflamed? yes.
- 단서 Top-1: is the sigmoid colon visualized at this axial section? yes. what form of contrast did the patient receive? oral and iv. what types of contrast did this patient have? oral and iv. what is located in the sigmoid colon? di…

**[vqarad 313] where are the infarcts?** — 정답: basal ganglia, cerebellum, cerebral cortex / 동일(둘 다 없음) / 베이스라인 예측: right cerebellum (엔트로피 0.322)
![](images/vqarad_313.png)
- 관찰문: Axial FLAIR brain MRI at the level of the posterior fossa showing patchy hyperintense signal in both cerebellar hemispheres.
- 원문 Top-1: in what plane is the above image? axial. the infarcts seen are most likely what type? punctate. what types of infarcts are these most likely? punctate. what is the vascular distribution of these infarcts? all three vasc…
- 단서 Top-1: are the ventricles larger than normal? yes. is there enlargement of the ventricles? yes. what is the location of the brain mass? posterior fossa. where is the mass located? posterior fossa.

**[vqarad 16] what type of image is this?** — 정답: plain film x-ray / 동일(둘 다 없음) / 베이스라인 예측: chest xray (엔트로피 0.281)
![](images/vqarad_16.png)
- 관찰문: Posteroanterior chest x-ray with clear lungs, normal heart size, and no focal consolidation or pleural effusion.
- 원문 Top-1: what type of imaging modality is this? xray - plain film.
- 단서 Top-1: what indicates there is no pleural effusion present? sharp costophrenic angles. what sign determines the absence of a pleural effusion? sharp costophrenic angles.

**[slake 992] How was this image taken?** — 정답: CT / 동일(둘 다 포함)
![](images/slake_992.png)
- 관찰문: Axial contrast-enhanced CT of the pelvis showing bowel loops with gas in the rectosigmoid colon, iliac bones, and pelvic muscles; no obvious focal abnormality.
- 원문 Top-1: How was this image taken? CT. Where does the picture show? Abdomen. Does the lung exist in this picture? Yes. What color does the left lung show in the picture? Black. Which is bigger in this image, heart or liver? Hear…
- 단서 Top-1: What modality is shown in this image? CT. Which part of the body does this image belong to? Pelvic Cavity. Which is smaller in this image, colon or small bowel? Colon. How much damage will be caused to the body taking s…

**[slake 1005] Where is colon in this image?** — 정답: Upper Left / 동일(둘 다 없음)
![](images/slake_1005.png)
- 관찰문: Axial contrast-enhanced CT of the abdomen at the level of the lower kidneys showing both kidneys, the aorta, small bowel loops, and stool-filled colon on both sides.
- 원문 Top-1: Which part of the human body is the organ located in the image? Pelvic Cavity. Does the picture contain colon? Yes. Which is smaller in this image, colon or small bowel? Colon. Which organs/organ is part of the digestiv…
- 단서 Top-1: Which part of the human body is the organ located in the image? Pelvic Cavity. Does the picture contain colon? Yes. Which is smaller in this image, colon or small bowel? Colon. Which organs/organ is part of the digestiv…

**[slake 233] Where is the liver?** — 정답: Not seen / 동일(둘 다 없음)
![](images/slake_233.png)
- 관찰문: Axial MRI of the chest at the level of the heart and mediastinum; the lungs appear dark and no focal mass is seen.
- 원문 Top-1: What modality is used to take this image? CT. Which part of the body does this image belong to? Abdomen. Does this image look abnormal? Yes. What is the largest organ in the picture? Liver. Does the picture contain live…
- 단서 Top-1: Is this a X-Ray? Yes. Which part do the organs in this image locate from the aspect of the whole body? Chest. Which side of lung is abnormal in this image? Right. Where is/are the mass located? Right Lung. What organ sy…

**[slake 842] Where are the abnormalities in this image?** — 정답: Lower Left Lobe / 동일(둘 다 없음)
![](images/slake_842.png)
- 관찰문: Axial T2-weighted brain MRI at the level of the lateral ventricles; no clear focal mass, ventricles are symmetric.
- 원문 Top-1: Is this a transverse plane? Yes. Which part of the body does this image belong to? Head. Where are the abnormalities in this image? Upper Left Lobe. What organ system is pictured? Head. How many kinds of abnormalities a…
- 단서 Top-1: What type of medical image is this? MRI. Is this a T1 weighted or T2 weighted MRI image? T1. Where does the image represent in the body? Head. What is the organ system visualized? Head. Is the brain healthy? Yes.

**[slake 925] Where is the esophagus in this image?** — 정답: Center / 동일(둘 다 없음)
![](images/slake_925.png)
- 관찰문: Axial CT of the upper abdomen showing a large liver on the right, the stomach and spleen on the left, and the esophagus with air anterior to the spine next to the aorta.
- 원문 Top-1: Is this a CT? Yes. Where is the esophagus in this image? Under the trachea. What organ system is primarily present in this image? Neck. Does the picture contain spinal cord? Yes. What is the shape of trachea about this …
- 단서 Top-1: What modality is shown in this image? CT. Which part of the body does this image belong to? Abdomen. Where is the stomach in this image? Upper Right. What is the leftmost organ in this image? Liver. Does the picture con…
