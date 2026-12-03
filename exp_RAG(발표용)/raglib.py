"""exp_RAG(발표용) 공용 로직: 텍스트 KB, BM25 검색기, 의료 약어·동의어 질의 보완, Top-1 근거 판정.

- 외부 패키지 없이 동작한다 (BM25 를 직접 구현; rank_bm25 와 같은 Okapi BM25 식).
- 선택: BiomedCLIP 텍스트 검색(DenseText) — open_clip 이 있고 KB 텍스트 피처 캐시(.npy)가 있을 때.
  common/build_rag_testjson.py 가 만든 roco_train_text_feats.npy + roco_train_captions.json 을 그대로 재사용할 수 있다.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
for _s in (sys.stdout, sys.stderr):   # Windows 콘솔(cp949)에서 '—' 등 출력 오류 방지
    try:
        _s.reconfigure(errors='replace')
    except AttributeError:
        pass

STOP = set('''a an the is are was were be been of in on at to for from by with and or not this that these those
there here it its their what which where when how why who whom does do did can could would should may might will
shall any some into than as about if also then image images picture photo shown show shows seen see visible
present'''.split())


# ───────────────────────── 토큰화 · 근거 판정 ─────────────────────────
def tokens(text):
    """vqa_scoring.normalize 와 같은 규칙 (소문자, 영문/숫자만)."""
    return re.sub(r'[^a-z0-9\s]', ' ', str(text).lower().replace('<|end|>', ' ')).split()


def content_tokens(text):
    return [w for w in tokens(text) if w not in STOP and len(w) > 1]


def contains_phrase(doc, phrase):
    """phrase 의 토큰열이 doc 토큰열 안에 연속으로 있으면 True."""
    d, p = tokens(doc), tokens(phrase)
    if not p:
        return False
    n = len(p)
    return any(d[i:i + n] == p for i in range(len(d) - n + 1))


def evidence_hit(doc, evidence_terms):
    """근거 포함 = evidence_terms 중 하나라도 doc 에 (토큰 단위로) 들어 있음. 기본 evidence_terms = [정답]."""
    return any(contains_phrase(doc, t) for t in evidence_terms if str(t).strip())


# ───────────────────────── BM25 ─────────────────────────
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = list(docs)
        self.k1, self.b = k1, b
        self.tf = [Counter(content_tokens(d)) for d in self.docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avgdl = sum(self.len) / max(len(self.len), 1)
        df = Counter(w for c in self.tf for w in c)
        N = len(self.docs)
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.inv = {}
        for i, c in enumerate(self.tf):
            for w in c:
                self.inv.setdefault(w, []).append(i)

    def scores(self, query):
        q = content_tokens(query)
        s = {}
        for w in q:
            if w not in self.inv:
                continue
            idf = self.idf[w]
            for i in self.inv[w]:
                f = self.tf[i][w]
                s[i] = s.get(i, 0.0) + idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl))
        return s

    def search(self, query, k=5, exclude=None):
        """[(doc index, score)] 상위 k. exclude(i) 가 True 인 문서는 뺀다 (예: 같은 이미지의 train QA)."""
        s = self.scores(query)
        order = sorted(s.items(), key=lambda t: (-t[1], t[0]))
        if exclude is not None:
            order = [t for t in order if not exclude(t[0])]
        return order[:k]


class DenseText:
    """BiomedCLIP 질의 텍스트 x KB 텍스트 코사인 (CPU 가능: 질의만 인코딩). feats: (N, 512) 정규화된 행렬."""
    MID = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'

    def __init__(self, docs, feats=None, device=None):
        import numpy as np
        import open_clip
        import torch
        self.np, self.torch = np, torch
        self.dev = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, _, _ = open_clip.create_model_and_transforms(self.MID)
        self.model = self.model.to(self.dev).eval()
        self.tok = open_clip.get_tokenizer(self.MID)
        self.docs = list(docs)
        self.mat = np.asarray(feats, dtype=np.float32) if feats is not None else self.encode(self.docs)
        assert len(self.mat) == len(self.docs), (len(self.mat), len(self.docs))

    def encode(self, texts, bs=128):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), bs):
                f = self.model.encode_text(self.tok(texts[i:i + bs]).to(self.dev)).float()
                out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        return self.np.concatenate(out)

    def search(self, query, k=5, exclude=None):
        s = self.mat @ self.encode([query])[0]
        order = self.np.argsort(-s)
        out = []
        for i in order:
            if exclude is not None and exclude(int(i)):
                continue
            out.append((int(i), float(s[i])))
            if len(out) == k:
                break
        return out


# ───────────────────────── 지식베이스 ─────────────────────────
def trainqa_docs(rows):
    """논문·build_rag_testjson.paper_trainqa_groups 와 같은 방식: 이미지별로 '질문? 답.' 을 합치고 답이 no 인 QA 는 뺀다.
    rows: [{'image', 'question', 'answer'}]. 반환: (texts, image_keys)."""
    groups = {}
    for r in rows:
        if str(r['answer']).strip().lower() == 'no':
            continue
        groups.setdefault(r['image'], []).append(f"{str(r['question']).strip().rstrip('?').strip()}? {str(r['answer']).strip()}.")
    keys = list(groups)
    return [' '.join(groups[k]) for k in keys], keys


def load_vqarad_common(split):
    rows = json.load(open(REPO / 'data_common' / 'vqarad_img' / f'{split}set.json', encoding='utf-8'))
    return [{'image': r['image_name'], 'question': r['question'], 'answer': str(r['answer']),
             'answer_type': str(r['answer_type']).strip().lower(), 'organ': r.get('image_organ', ''),
             'qid': r.get('qid')} for r in rows]


def load_extra_captions(path):
    """추가 KB: .json (문자열 리스트, 예: roco_train_captions.json) 또는 PEIR_openai_imgid2caption.json, 또는 .jsonl({"caption"})."""
    p = Path(path)
    if p.suffix == '.jsonl':
        return [json.loads(l)['caption'] for l in p.open(encoding='utf-8') if l.strip()]
    d = json.load(p.open(encoding='utf-8'))
    if isinstance(d, list):
        return [str(x) for x in d]
    return [str(v['caption'] if isinstance(v, dict) else v) for _, v in sorted(d.items(), key=lambda t: str(t[0]))]


# ───────────────────────── 의료 약어 · 동의어 질의 보완 ─────────────────────────
# 키: 질문에 나오는 표현(소문자, 토큰 단위로 매칭). 값: 질의 뒤에 덧붙일 표현 목록.
# 원문을 지우지 않고 '덧붙인다'(약어가 KB 에 그대로 쓰인 경우 손해를 줄이기 위해).
MED_ABBREV = {
    # 영상 기법 · 촬영 방향
    'ct': ['computed tomography'], 'cta': ['ct angiography', 'computed tomography angiography'],
    'mri': ['magnetic resonance imaging', 'mr'], 'mr': ['magnetic resonance'], 'mra': ['magnetic resonance angiography'],
    'cxr': ['chest x-ray', 'chest radiograph'], 'xray': ['x-ray', 'radiograph'], 'x-ray': ['radiograph'],
    'us': ['ultrasound'], 'pet': ['positron emission tomography'], 'dwi': ['diffusion weighted'],
    'flair': ['fluid attenuated inversion recovery'], 't1': ['t1 weighted'], 't2': ['t2 weighted'],
    'pa': ['posteroanterior', 'posterior anterior'], 'ap': ['anteroposterior', 'anterior posterior'],
    'iv': ['intravenous'], 'gi': ['gastrointestinal'], 'ivc': ['inferior vena cava'], 'svc': ['superior vena cava'],
    # 해부 약어
    'rll': ['right lower lobe'], 'rml': ['right middle lobe'], 'rul': ['right upper lobe'],
    'lll': ['left lower lobe'], 'lul': ['left upper lobe'], 'ruq': ['right upper quadrant'],
    'rlq': ['right lower quadrant'], 'luq': ['left upper quadrant'], 'llq': ['left lower quadrant'],
    'csf': ['cerebrospinal fluid'], 'cbd': ['common bile duct'], 'tia': ['transient ischemic attack'],
    # 질환 약어
    'sbo': ['small bowel obstruction'], 'ptx': ['pneumothorax'], 'chf': ['congestive heart failure'],
    'mi': ['myocardial infarction'], 'pe': ['pulmonary embolism'], 'dvt': ['deep vein thrombosis'],
    'aaa': ['abdominal aortic aneurysm'], 'sah': ['subarachnoid hemorrhage'], 'sdh': ['subdural hematoma'],
    'edh': ['epidural hematoma'], 'ich': ['intracranial hemorrhage'], 'copd': ['chronic obstructive pulmonary disease'],
    'ards': ['acute respiratory distress syndrome'], 'ms': ['multiple sclerosis'], 'hcc': ['hepatocellular carcinoma'],
    'ett': ['endotracheal tube'], 'ng': ['nasogastric'],
}
MED_SYNONYM = {
    # 일상어 ↔ 의학 용어 (양방향)
    'kidney': ['renal'], 'kidneys': ['renal'], 'renal': ['kidney'], 'liver': ['hepatic'], 'hepatic': ['liver'],
    'lung': ['pulmonary'], 'lungs': ['pulmonary'], 'pulmonary': ['lung'], 'heart': ['cardiac'], 'cardiac': ['heart'],
    'brain': ['cerebral', 'intracranial'], 'cerebral': ['brain'], 'bleed': ['hemorrhage'], 'bleeding': ['hemorrhage'],
    'hemorrhage': ['bleed', 'blood'], 'blood': ['hemorrhage'], 'clot': ['thrombus', 'embolus'], 'stroke': ['infarct', 'ischemia'],
    'infarct': ['stroke'], 'mass': ['lesion', 'tumor'], 'lesion': ['mass'], 'tumor': ['mass', 'neoplasm'],
    'enlarged': ['enlargement', 'megaly'], 'cardiomegaly': ['enlarged heart'], 'fluid': ['effusion'],
    'effusion': ['fluid'], 'air': ['pneumo'], 'collapsed': ['atelectasis'], 'collapse': ['atelectasis'],
    'atelectasis': ['collapse'], 'fracture': ['break'], 'broken': ['fracture'], 'bowel': ['intestine', 'intestinal'],
    'intestine': ['bowel'], 'stomach': ['gastric'], 'gallbladder': ['biliary'], 'spine': ['spinal', 'vertebral'],
    'vertebra': ['spine'], 'opacity': ['opacification', 'consolidation'], 'consolidation': ['opacity'],
    'calcification': ['calcified'], 'dilated': ['dilation', 'dilatation'], 'contrast': ['enhancement'],
    'hypodense': ['low attenuation'], 'hyperdense': ['high attenuation'], 'radiolucent': ['lucency'],
    'radiopaque': ['opacity'],
}
MED_LEXICON = {**MED_ABBREV, **MED_SYNONYM}

# 짧은 약어 중 일반 영어 단어와 겹치는 것: 질문 원문에서 대문자로 쓰였을 때만 확장 ("US" o, "us" x)
CASE_SENSITIVE = {'us', 'pa', 'ap', 'ms', 'pe', 'mi', 'ng', 'iv'}


def expansion_terms(question, lexicon=MED_LEXICON):
    """질문에서 사전에 걸리는 (원표현, 덧붙일 표현들) 목록."""
    raw = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", str(question))
    hits, seen = [], set()
    for w in raw:
        k = w.lower()
        if k in CASE_SENSITIVE and not w.isupper():
            continue
        if k in lexicon and k not in seen:
            seen.add(k)
            hits.append((w, lexicon[k]))
    return hits


def expand_query(question, lexicon=MED_LEXICON):
    """원문 질문 + 사전 확장어 (원문 표현은 그대로 둔다)."""
    extra = [t for _, ts in expansion_terms(question, lexicon) for t in ts]
    return question if not extra else f"{question} {' '.join(extra)}"


def load_lexicon(path=None):
    """사용자 사전(JSON {표현: [확장어]})이 있으면 기본 사전에 덮어써서 합친다."""
    lex = dict(MED_LEXICON)
    if path:
        lex.update({k.lower(): list(v) for k, v in json.load(open(path, encoding='utf-8')).items()})
    return lex


# ───────────────────────── 출력 ─────────────────────────
def md_table(header, rows):
    out = ['| ' + ' | '.join(map(str, header)) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c).replace('|', '/').replace('\n', ' ') for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def short(text, n=110):
    text = ' '.join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + '…'
