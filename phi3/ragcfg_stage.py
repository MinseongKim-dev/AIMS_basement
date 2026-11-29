"""Phi3V-Med 에 Phi-3.5V 02 노트북(`phi35/02_Expert_CFG_RAG_comparison.ipynb`, 통일 정의 v2)의
RAG · Expert-RAG · Expert-CFG 실험을 적용하기 위한 순수 로직 (GPU · 모델 불필요).

- 검색 파일: `common/build_rag_testjson.py` 출력 (`rag_{vqarad,slake}_peir_roco_trainqa_v2.json`, union 검색).
  Phi-3.5V 실험과 **같은 파일**을 쓰면 검색 결과가 같다 (검색은 모델과 무관).
- 하이라이트 · 정답 주입: 02 노트북과 같은 규칙
    규칙 준수 (compliant): 참조 = top-1 캡션. 하이라이트 open = 검색 파일 `highlights`, closed = 질문과 내용어가
                          가장 많이 겹치는 캡션 문장(최대 2개, `common.highlights.closed_sentence_highlights`)
    정답 주입 (inject, 규칙 완화): 참조 = top-1 캡션 (open 은 정답이 캡션에 없으면 뒤에 `정답.` 덧붙임).
                          하이라이트 open = 정답 문자열, closed = 검색 파일 `highlights` (n-gram, 02 노트북과 같음.
                          `common.highlights.inject_highlights` 의 closed 규칙과 다르다: common/README.md 참고)
- 게이팅: 베이스라인 예측의 식 4 엔트로피 상위 5% (`common.gating.select_top_percent`, 동점이면 앞 문항)
- 채점: `common.vqa_scoring.score_phi` (공식), `score_s1s2` (참고, 규칙 완화)

phi3cfg 의 행(row) 형식: {'id', 'question', 'answer', 'answer_type': 'open'|'closed', ...}
phi3cfg.infer 의 annotation 형식: {'id', 'rag_reference', 'expert_reference', 'highlights'}
"""
import json
from pathlib import Path

from common import gating
from common import highlights as H
from common import vqa_scoring as vs

RAG_NAME = {'vqa_rad': 'vqarad', 'slake': 'slake'}   # phi3cfg 데이터셋 이름 -> 검색 파일 이름


def nk(s):
    return ' '.join(str(s).strip().lower().split())


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


# ───────────────────────── 검색 파일과 phi3cfg 문항 짝짓기 ─────────────────────────
def pair_rag(rows, rag):
    """phi3cfg test 행마다 검색 파일 항목을 붙인다. 반환 (rows 와 같은 길이의 항목 목록, 방법 설명).
    1) 같은 순서(rows 가 검색 파일의 앞부분과 질문 · 정답이 같으면) 2) (질문, 정답) 키 (같은 키가 여럿이면 순서대로)."""
    same = lambda r, g: nk(r['question']) == nk(g['question']) and nk(r['answer']) == nk(g['answer'])
    if len(rows) <= len(rag) and all(same(r, g) for r, g in zip(rows, rag)):
        return list(rag[:len(rows)]), 'same order'
    pool = {}
    for g in rag:
        pool.setdefault((nk(g['question']), nk(g['answer'])), []).append(g)
    out, ambiguous = [], 0
    for r in rows:
        k = (nk(r['question']), nk(r['answer']))
        if not pool.get(k):
            raise ValueError(f'검색 파일에 없는 문항: {r["id"]} {r["question"]!r} / {r["answer"]!r}')
        ambiguous += len(pool[k]) > 1
        out.append(pool[k].pop(0))
    return out, f'(question, answer) key (ambiguous keys: {ambiguous})'


def pairing_report(rows, items):
    """짝짓기 점검: answer_type 불일치 수, (이름이 같은 체계일 때) 이미지 이름 일치 수."""
    type_mismatch = [r['id'] for r, g in zip(rows, items)
                     if str(g.get('answer_type', '')).strip().lower() not in ('', r['answer_type'])]
    image_match = sum(str(r.get('image')) == str(g.get('img_id')) for r, g in zip(rows, items))
    return {'n': len(rows), 'answer_type_mismatch': type_mismatch, 'image_name_match': image_match}


# ───────────────────────── 참조 텍스트 · 하이라이트 ─────────────────────────
def top1(item):
    caps = item.get('top_k_captions') or ['']
    return caps[0] or ''


def compliant_annotation(row, item):
    """규칙 준수: 정답을 쓰지 않는다."""
    cap = top1(item)
    if row['answer_type'] == 'closed':
        hl = H.closed_sentence_highlights(row['question'], cap)
    else:
        hl = list(item.get('highlights') or [])
    return cap, hl


def inject_annotation(row, item):
    """정답 주입 (규칙 완화, 논문 5.2절 방식 모사): open 은 정답을 참조에 덧붙이고 하이라이트한다."""
    cap = top1(item)
    ref = H.inject_caption(cap, row['answer'], row['answer_type'])
    if row['answer_type'] == 'open':
        hl = [str(row['answer']).strip()]
    else:
        hl = list(item.get('highlights') or [])   # 02 노트북과 같은 closed 규칙 (n-gram)
    return ref, hl


ANNOTATORS = {'compliant': compliant_annotation, 'inject': inject_annotation}


def annotations(rows, items, kind):
    """phi3cfg.infer --annotations 로 넘길 행 목록."""
    f = ANNOTATORS[kind]
    out = []
    for r, g in zip(rows, items):
        ref, hl = f(r, g)
        out.append({'id': r['id'], 'kind': kind, 'rag_reference': top1(g), 'expert_reference': ref, 'highlights': hl,
                    'top1_source': (g.get('top_k_sources') or [None])[0], 'top1_same_image': g.get('top1_same_image')})
    return out


# ───────────────────────── 게이팅 ─────────────────────────
def gate_ids(rows, base, percent=5.0):
    """베이스라인 예측의 entropy(phi3cfg: 식 4, 특수 토큰 제외 평균) 상위 percent% 문항 id. 동점이면 앞 문항."""
    ents = [base[r['id']].get('entropy') for r in rows]
    return [rows[i]['id'] for i in gating.select_top_percent(ents, percent)]


# ───────────────────────── 채점 ─────────────────────────
def records(rows, preds):
    return [{'id': r['id'], 'question': r['question'], 'answer': str(r['answer']),
             'answer_type': r['answer_type'].upper(), 'prediction': str(preds[r['id']])} for r in rows]


def merge(base_preds, run_preds, ids):
    """게이팅 행: ids 문항만 run 예측, 나머지는 베이스라인 예측."""
    out = dict(base_preds)
    missing = [i for i in ids if i not in run_preds]
    if missing:
        raise ValueError(f'실행 결과에 없는 선택 문항 {len(missing)}개: {missing[:3]}')
    out.update({i: run_preds[i] for i in ids})
    return out


def scores(rows, preds, scorer=vs.score_phi):
    return [scorer(r) for r in records(rows, preds)]


def summarize(rows, preds, scorer=vs.score_phi):
    return vs.summarize(records(rows, preds), scorer)


def paired_delta_ci(new, ref, n_boot=10000, seed=0):
    """문항 쌍 부트스트랩: overall 차이(%p)의 (평균, 2.5%, 97.5%)."""
    import numpy as np
    d = np.asarray(new, float) - np.asarray(ref, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1) * 100
    return float(d.mean() * 100), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ───────────────────────── 진단 ─────────────────────────
def change_stats(rows, ref_preds, new_preds, ids=None):
    """ref -> new 에서 답이 바뀐 문항 수와 점수 변화 (공식 채점). ids 가 있으면 그 문항만."""
    keep = set(ids) if ids is not None else None
    sel = [r for r in rows if keep is None or r['id'] in keep]
    a, b = records(sel, ref_preds), records(sel, new_preds)
    out = {'n': len(sel), 'changed': 0, 'better': 0, 'worse': 0, 'changed_same_score': 0}
    for x, y in zip(a, b):
        if nk(x['prediction']) == nk(y['prediction']):
            continue
        out['changed'] += 1
        sx, sy = vs.score_phi(x), vs.score_phi(y)
        out['better' if sy > sx else 'worse' if sy < sx else 'changed_same_score'] += 1
    return out


def cfg_coverage(run_rows):
    """phi3cfg.infer 의 expert_cfg 출력에서 CFG 가 실제로 걸린 문항 수와 하이라이트 토큰 수."""
    applied = [r for r in run_rows if r.get('cfg_applied')]
    toks = [r.get('highlight_tokens', 0) for r in applied]
    return {'n': len(run_rows), 'cfg_applied': len(applied),
            'by_type': {t: f"{sum(r.get('cfg_applied', False) for r in run_rows if r['answer_type'] == t)}"
                           f"/{sum(r['answer_type'] == t for r in run_rows)}" for t in ('closed', 'open')},
            'highlight_tokens_mean': sum(toks) / len(toks) if toks else 0.0, 'highlight_tokens_max': max(toks, default=0)}


def leak_report(rows, items):
    """검색 결과 누수 진단: open 정답이 top-1 캡션에 그대로 있는 비율, top-1 출처, 같은 이미지의 train QA 비율."""
    op = [(r, g) for r, g in zip(rows, items) if r['answer_type'] == 'open']
    src = {}
    for g in items:
        s = (g.get('top_k_sources') or [None])[0]
        src[s] = src.get(s, 0) + 1
    return {'open_answer_in_top1': sum(nk(r['answer']) in nk(top1(g)) for r, g in op) / max(1, len(op)),
            'question_in_top1': sum(nk(r['question']).rstrip('?').strip() in nk(top1(g)) for r, g in zip(rows, items)) / max(1, len(rows)),
            'top1_source': src, 'top1_same_image': sum(bool(g.get('top1_same_image')) for g in items)}


def rag_split(rows, items, base_preds, rag_preds):
    """w/ RAG(전 문항) 대 베이스라인을 open 정답의 캡션 포함 여부, top-1 같은 이미지 여부로 나눠 본다 (공식 채점, 0~100)."""
    groups = {}
    for r, g in zip(rows, items):
        keys = []
        if r['answer_type'] == 'open':
            keys.append('open, answer in top-1' if nk(r['answer']) in nk(top1(g)) else 'open, answer not in top-1')
        keys.append('top-1 same image' if g.get('top1_same_image') else 'top-1 other image')
        for k in keys:
            groups.setdefault(k, []).append(r)
    out = {}
    for k, rs in groups.items():
        b, n = scores(rs, base_preds), scores(rs, rag_preds)
        out[k] = {'n': len(rs), 'baseline': 100 * sum(b) / len(b), 'rag': 100 * sum(n) / len(n),
                  'better': sum(y > x for x, y in zip(b, n)), 'worse': sum(y < x for x, y in zip(b, n))}
    return out
