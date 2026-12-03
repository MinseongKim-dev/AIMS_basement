"""실험 2 (CPU, 기존 KB 재사용): 의료 약어·동의어가 들어간 질문에서 원문 질의 vs 용어를 보완한 질의의 검색 비교.

검색기
  bm25   (기본) 직접 구현한 Okapi BM25. 추가 패키지 없음.
  dense  BiomedCLIP 질의 텍스트 x KB 텍스트 코사인 (open_clip 필요. KB 피처는 --extra-feats 캐시를 쓰거나 CPU 에서 인코딩)
KB
  trainqa (기본, 레포에 있음) VQA-RAD 공통 분할 train QA 를 이미지별로 합친 문장 ('no' 답 제외) — build_rag_testjson.py 와 같은 구성
  --extra  기존 KB 캡션 파일 추가 (예: roco_train_captions.json, PEIR_openai_imgid2caption.json). dense 면 --extra-feats 로
           build_rag_testjson.py 가 저장한 roco_train_text_feats.npy 등을 같은 순서로 준다 (재인코딩 방지)
질문
  기본: VQA-RAD test 451 중 약어·동의어 사전(raglib.MED_LEXICON)에 걸리는 open 질문을 자동으로 --n 개(기본 10) 고른다.
  --cases CSV 로 직접 고를 수 있다 (열: id, question, answer, evidence). evidence 는 ';' 로 구분한 근거 표현,
  비우면 정답 문자열. 후보 전체는 out/exp2/candidates.csv 로 저장되니, 거기서 5~10개를 골라 cases.csv 를 만들면 된다.
근거 포함 = Top-1 문서에 evidence 표현이 토큰 단위로 들어 있음.
누수 방지: VQA-RAD 는 train/test 이미지가 겹친다. 기본으로 질문과 같은 이미지의 trainqa 문서는 검색에서 뺀다
          (--allow-same-image 로 끌 수 있음; 끄면 같은 이미지의 train QA 가 정답을 그대로 담고 있을 수 있다).

실행
  python "exp_RAG(발표용)/exp2_query_expansion.py"
  python "exp_RAG(발표용)/exp2_query_expansion.py" --cases "exp_RAG(발표용)/cases_exp2.csv" --extra /path/roco_train_captions.json
"""
import argparse
import csv
import json
from pathlib import Path

from raglib import (BM25, HERE, MED_ABBREV, DenseText, evidence_hit, expand_query, expansion_terms, load_extra_captions,
                    load_lexicon, load_vqarad_common, md_table, short, trainqa_docs)


def build_kb(a):
    texts, keys = trainqa_docs(load_vqarad_common('train'))
    src = ['trainqa'] * len(texts)
    feats_parts = [None]
    for i, path in enumerate(a.extra or []):
        caps = load_extra_captions(path)
        texts += caps
        keys += [None] * len(caps)
        src += [Path(path).stem] * len(caps)
        feats_parts.append(a.extra_feats[i] if a.extra_feats and i < len(a.extra_feats) else None)
    return texts, keys, src, feats_parts


def make_retriever(a, texts, feats_parts, n_trainqa):
    if a.retriever == 'bm25':
        return BM25(texts)
    import numpy as np
    probe = DenseText(['x'])                      # 모델 한 번만 로드
    parts = [probe.encode(texts[:n_trainqa])]
    off = n_trainqa
    for path in (a.extra or []):
        n = len(load_extra_captions(path))
        fp = feats_parts[len(parts)]
        parts.append(np.load(fp) if fp else probe.encode(texts[off:off + n]))
        assert len(parts[-1]) == n, f'{fp}: 피처 {len(parts[-1])} != 캡션 {n}'
        off += n
    probe.docs, probe.mat = texts, np.concatenate(parts)
    return probe


def load_cases(a, lex):
    test = load_vqarad_common('test')
    for i, r in enumerate(test):
        r['id'] = f'test:{i}'
    cands = [r for r in test if expansion_terms(r['question'], lex)]
    if a.cases:
        by_id = {r['id']: r for r in test}
        cases = []
        for c in csv.DictReader(open(a.cases, encoding='utf-8-sig')):
            base = by_id.get(c.get('id', ''), {})
            q = c.get('question') or base.get('question')
            ans = c.get('answer') or base.get('answer', '')
            ev = [t.strip() for t in (c.get('evidence') or '').split(';') if t.strip()] or [ans]
            cases.append({'id': c.get('id') or q, 'question': q, 'answer': ans, 'evidence': ev,
                          'image': base.get('image'), 'answer_type': base.get('answer_type', '')})
        return cases, cands
    pool = [r for r in cands if r['answer_type'] == 'open' or a.include_closed]
    # 약어가 든 질문 먼저, 그다음 동의어 질문. 같은 사전 표현이 이미 뽑혔으면 뒤로 미뤄 다양하게 고른다. 같은 질문 문장은 한 번만.
    terms = lambda r: [t.lower() for t, _ in expansion_terms(r['question'], lex)]
    has_abbr = lambda r: any(t in MED_ABBREV for t in terms(r))
    pool.sort(key=lambda r: (not has_abbr(r), -len(terms(r))))
    seen_q, used, cases, later = set(), set(), [], []
    for r in pool:
        k = r['question'].strip().lower()
        if k in seen_q:
            continue
        seen_q.add(k)
        (later if set(terms(r)) <= used else cases).append({**r, 'evidence': [r['answer']]})
        used |= set(terms(r))
    return (cases + later)[:a.n], cands


def first_hit_rank(hits, texts, evidence):
    for n, (i, _) in enumerate(hits, 1):
        if evidence_hit(texts[i], evidence):
            return n
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--retriever', choices=('bm25', 'dense'), default='bm25')
    ap.add_argument('--extra', nargs='*', help='추가 KB 캡션 파일')
    ap.add_argument('--extra-feats', nargs='*', help='--extra 와 같은 순서의 BiomedCLIP 텍스트 피처 .npy (dense 전용, 선택)')
    ap.add_argument('--cases', help='직접 고른 질문 CSV (id, question, answer, evidence)')
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--include-closed', action='store_true', help='자동 선택에 closed 질문도 넣기 (정답 yes/no 는 근거 판정이 무의미하니 --cases 권장)')
    ap.add_argument('--lexicon', help='추가/수정 사전 JSON {표현: [확장어]}')
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--allow-same-image', action='store_true')
    ap.add_argument('--out-dir', default=str(HERE / 'out' / 'exp2'))
    a = ap.parse_args()

    lex = load_lexicon(a.lexicon)
    texts, keys, src, feats_parts = build_kb(a)
    n_trainqa = src.count('trainqa')
    print(f'KB {len(texts)}개 (trainqa {n_trainqa}' + ''.join(f', {s} {src.count(s)}' for s in dict.fromkeys(src) if s != 'trainqa') + f') | 검색기 {a.retriever}')
    ret = make_retriever(a, texts, feats_parts, n_trainqa)
    cases, cands = load_cases(a, lex)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'candidates.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'answer_type', 'question', 'answer', 'matched_terms', 'expanded_query', 'evidence'])
        for r in cands:
            w.writerow([r['id'], r['answer_type'], r['question'], r['answer'],
                        '; '.join(f'{t}->{"/".join(x)}' for t, x in expansion_terms(r['question'], lex)),
                        expand_query(r['question'], lex), r['answer']])
    print(f'사전에 걸리는 test 질문 후보 {len(cands)}개 -> {out / "candidates.csv"} | 실험 질문 {len(cases)}개')

    results = []
    for c in cases:
        excl = None if a.allow_same_image or not c.get('image') else (lambda i, img=c['image']: keys[i] == img)
        q0, q1 = c['question'], expand_query(c['question'], lex)
        h0, h1 = ret.search(q0, a.top_k, excl), ret.search(q1, a.top_k, excl)
        t0 = bool(h0) and evidence_hit(texts[h0[0][0]], c['evidence'])
        t1 = bool(h1) and evidence_hit(texts[h1[0][0]], c['evidence'])
        status = {(False, True): '개선', (True, False): '악화', (True, True): '동일(둘 다 포함)', (False, False): '동일(둘 다 없음)'}[(t0, t1)]
        results.append({'id': c['id'], 'question': q0, 'expanded_query': q1, 'answer': c['answer'], 'evidence': c['evidence'],
                        'top1_hit_original': t0, 'top1_hit_expanded': t1, 'status': status,
                        'first_hit_rank_original': first_hit_rank(h0, texts, c['evidence']),
                        'first_hit_rank_expanded': first_hit_rank(h1, texts, c['evidence']),
                        'top1_original': texts[h0[0][0]] if h0 else '', 'top1_source_original': src[h0[0][0]] if h0 else '',
                        'top1_expanded': texts[h1[0][0]] if h1 else '', 'top1_source_expanded': src[h1[0][0]] if h1 else '',
                        'top1_same_doc': bool(h0 and h1 and h0[0][0] == h1[0][0])})

    n = len(results)
    s0 = sum(r['top1_hit_original'] for r in results)
    s1 = sum(r['top1_hit_expanded'] for r in results)
    k0 = sum(r['first_hit_rank_original'] is not None for r in results)
    k1 = sum(r['first_hit_rank_expanded'] is not None for r in results)
    imp = [r for r in results if r['status'] == '개선']
    wor = [r for r in results if r['status'] == '악화']
    summary = {'n': n, 'retriever': a.retriever, 'kb_size': len(texts), 'exclude_same_image': not a.allow_same_image,
               'top1_hit_original': s0, 'top1_hit_expanded': s1, f'top{a.top_k}_hit_original': k0, f'top{a.top_k}_hit_expanded': k1,
               'improved': len(imp), 'worsened': len(wor), 'top1_changed': sum(not r['top1_same_doc'] for r in results)}

    md = ['# 실험 2: 원문 질의 vs 용어 보완 질의\n',
          f'- 검색기 {a.retriever}, KB {len(texts)}개, 같은 이미지 train QA 제외: {not a.allow_same_image}. 근거 포함 = Top-1 문서에 근거 표현(기본 정답)이 있음\n',
          md_table(['', '원문', '보완'], [['Top-1 근거 포함', f'{s0}/{n}', f'{s1}/{n}'], [f'Top-{a.top_k} 안에 근거', f'{k0}/{n}', f'{k1}/{n}']]),
          f'\n개선 {len(imp)} · 악화 {len(wor)} · Top-1 문서가 바뀐 질문 {summary["top1_changed"]}\n',
          '## 질문별\n',
          md_table(['id', '질문', '보완 질의에 추가된 말', '근거', '원문 Top-1', '보완 Top-1', '결과', '근거 첫 순위 (원문→보완)'],
                   [[r['id'], short(r['question'], 60), short(r['expanded_query'][len(r['question']):], 50), short('; '.join(r['evidence']), 25),
                     'O' if r['top1_hit_original'] else 'X', 'O' if r['top1_hit_expanded'] else 'X', r['status'],
                     f"{r['first_hit_rank_original'] or '-'} → {r['first_hit_rank_expanded'] or '-'}"] for r in results])]
    for title, group in (('개선 사례', imp), ('악화 사례', wor)):
        md.append(f'\n## {title} ({len(group)})\n')
        for r in group:
            md += [f"**{r['id']}** {r['question']}  (근거: {'; '.join(r['evidence'])})",
                   f"- 보완 질의: {r['expanded_query']}",
                   f"- 원문 Top-1 [{r['top1_source_original']}]: {short(r['top1_original'], 220)}",
                   f"- 보완 Top-1 [{r['top1_source_expanded']}]: {short(r['top1_expanded'], 220)}\n"]
    (out / 'results.md').write_text('\n'.join(md), encoding='utf-8')
    (out / 'results.json').write_text(json.dumps({'summary': summary, 'cases': results}, ensure_ascii=False, indent=1), encoding='utf-8')
    print('\n'.join(md[:4]))
    print(f'\n저장: {out / "results.md"}, results.json, candidates.csv')


if __name__ == '__main__':
    main()
