"""실험 4 (CPU): 원문 검색과 의료 용어 확장 검색을 순위 결합(RRF)하면 근거를 더 잘 찾는가?

설정
  A. 원문      원문 질문으로 BM25 검색                               — 기존 검색으로도 근거를 찾는가?
  B. 용어 확장  약어 풀네임·의료 동의어를 덧붙인 질의로 BM25 검색 (실험 2) — 용어를 추가하면 놓친 근거를 찾는가?
  C. 순위 결합  A 와 B 의 순위를 RRF 로 합침: score(d) = Σ 1/(k + rank_list(d))  — 한쪽에서만 찾은 근거도 살리는가?

KB · 문항 고르기 · 사전 · 누수 방지(같은 이미지 train QA 제외) · 근거 판정은 실험 2 와 같다 (exp2_query_expansion 의 함수를 그대로 쓴다).
문항 수가 작으면 건수가 흔들리므로 --n 1000 으로 사전에 걸리는 open 질문 전체(중복 질문 제외)도 함께 보는 것을 권한다.

출력 (out/exp4): results.md / results.json / per_question.csv
  - 설정별 Top-1 근거 포함, Top-k 근거 포함, MRR(근거 첫 순위의 역수 평균, --depth 안)
  - A 가 찾았는데 B 가 놓친 질문(질의 변경의 손해)과 그중 C 가 살린 수, B 만 찾은 질문과 그중 C 가 지킨 수
실행
  python "exp_RAG(발표용)/exp4_rrf_fusion.py"
  python "exp_RAG(발표용)/exp4_rrf_fusion.py" --n 1000 --extra roco_train_captions.json
"""
import argparse
import csv
import json
from pathlib import Path

from exp2_query_expansion import build_kb, load_cases, make_retriever
from raglib import HERE, evidence_hit, expand_query, load_lexicon, md_table, short


def rrf(lists, k=60, depth=100):
    """lists: [[(doc, score), ...], ...] 순위 목록들. 반환 [(doc, rrf 점수)] 높은 순.
    동점이면 목록들 중 가장 좋은 순위가 높은 문서, 그다음 문서 번호가 작은 것."""
    score, best = {}, {}
    for hits in lists:
        for r, (d, _) in enumerate(hits[:depth], 1):
            score[d] = score.get(d, 0.0) + 1.0 / (k + r)
            best[d] = min(best.get(d, r), r)
    return sorted(score.items(), key=lambda t: (-t[1], best[t[0]], t[0]))


def first_rank(hits, texts, ev):
    return next((n for n, (i, _) in enumerate(hits, 1) if evidence_hit(texts[i], ev)), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--retriever', choices=('bm25', 'dense'), default='bm25')
    ap.add_argument('--extra', nargs='*', help='추가 KB 캡션 파일 (실험 2 와 같음)')
    ap.add_argument('--extra-feats', nargs='*')
    ap.add_argument('--cases', help='직접 고른 질문 CSV (id, question, answer, evidence)')
    ap.add_argument('--n', type=int, default=10, help='자동 선택 문항 수. 1000 이면 사전에 걸리는 open 질문 전체')
    ap.add_argument('--include-closed', action='store_true')
    ap.add_argument('--lexicon')
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--depth', type=int, default=100, help='RRF 에 넣는 각 목록의 길이, MRR 계산 깊이')
    ap.add_argument('--rrf-k', type=float, default=60)
    ap.add_argument('--allow-same-image', action='store_true')
    ap.add_argument('--out-dir', default=str(HERE / 'out' / 'exp4'))
    a = ap.parse_args()

    lex = load_lexicon(a.lexicon)
    texts, keys, src, feats_parts = build_kb(a)
    ret = make_retriever(a, texts, feats_parts, src.count('trainqa'))
    cases, _ = load_cases(a, lex)
    print(f'KB {len(texts)}개 | 검색기 {a.retriever} | 문항 {len(cases)} | RRF k={a.rrf_k:g}, depth={a.depth}')

    S = ('A', 'B', 'C')
    rows = []
    for c in cases:
        excl = None if a.allow_same_image or not c.get('image') else (lambda i, img=c['image']: keys[i] == img)
        qa, qb = c['question'], expand_query(c['question'], lex)
        ha = ret.search(qa, a.depth, excl)
        hb = ret.search(qb, a.depth, excl)
        hc = rrf([ha, hb], a.rrf_k, a.depth)
        rec = {'id': c['id'], 'question': qa, 'expanded_query': qb, 'evidence': c['evidence'], 'query_changed': qa != qb}
        for s, h in zip(S, (ha, hb, hc)):
            r = first_rank(h, texts, c['evidence'])
            rec[f'rank_{s}'] = r
            rec[f'top1_{s}'] = r == 1
            rec[f'topk_{s}'] = r is not None and r <= a.top_k
            rec[f'top1doc_{s}'] = texts[h[0][0]] if h else ''
            rec[f'top1src_{s}'] = src[h[0][0]] if h else ''
        rows.append(rec)

    n = len(rows)
    cnt = lambda key: sum(r[key] for r in rows)
    mrr = lambda s: sum(1 / r[f'rank_{s}'] for r in rows if r[f'rank_{s}']) / n if n else 0
    summary = {s: {'top1': cnt(f'top1_{s}'), f'top{a.top_k}': cnt(f'topk_{s}'), 'mrr': round(mrr(s), 4)} for s in S}

    # 질의 변경의 손익과 결합의 회복 (Top-k 기준과 Top-1 기준 둘 다)
    def flows(level):
        f = lambda r, s: r[f'{level}_{s}']
        a_only = [r for r in rows if f(r, 'A') and not f(r, 'B')]
        b_only = [r for r in rows if f(r, 'B') and not f(r, 'A')]
        both = [r for r in rows if f(r, 'A') and f(r, 'B')]
        return {'A만 찾음 (확장이 놓침)': (len(a_only), sum(f(r, 'C') for r in a_only)),
                'B만 찾음 (확장으로 새로 찾음)': (len(b_only), sum(f(r, 'C') for r in b_only)),
                '둘 다 찾음': (len(both), sum(f(r, 'C') for r in both)),
                '둘 다 못 찾음': (n - len(a_only) - len(b_only) - len(both),
                             sum(f(r, 'C') for r in rows if not f(r, 'A') and not f(r, 'B')))}
    fl = {lv: flows(lv) for lv in ('top1', 'topk')}

    def status(r):
        a1, b1, c1 = r['top1_A'], r['top1_B'], r['top1_C']
        if a1 and not b1:
            return 'B 손해 · C 회복' if c1 else 'B 손해 · C 미회복'
        if b1 and not a1:
            return 'B 이득 · C 유지' if c1 else 'B 이득 · C 놓침'
        if a1 and b1:
            return '셋 다' if c1 else 'A·B만 (C 놓침)'
        return 'C만' if c1 else '셋 다 못 찾음'
    for r in rows:
        r['status_top1'] = status(r)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = ['# 실험 4: 원문(A) · 용어 확장(B) · RRF 순위 결합(C)\n',
          f'- 검색기 {a.retriever}, KB {len(texts)}개, 문항 {n} (질의가 실제로 바뀐 문항 {cnt("query_changed")}), '
          f'같은 이미지 train QA 제외: {not a.allow_same_image}',
          f'- RRF: score = Σ 1/({a.rrf_k:g} + 순위), 각 목록 상위 {a.depth}. 근거 포함 = 문서에 근거 표현(기본 정답)이 있음\n',
          md_table(['설정', 'Top-1 근거 포함', f'Top-{a.top_k} 근거 포함', f'MRR@{a.depth}'],
                   [[name, f"{summary[s]['top1']}/{n}", f"{summary[s][f'top{a.top_k}']}/{n}", f"{summary[s]['mrr']:.3f}"]
                    for s, name in zip(S, ('A. 원문', 'B. 용어 확장', 'C. RRF 결합'))]),
          '\n## 한쪽에서만 찾은 근거를 C 가 살리는가\n',
          md_table(['A·B 결과', 'Top-1: 문항 수', 'Top-1: C 도 찾음', f'Top-{a.top_k}: 문항 수', f'Top-{a.top_k}: C 도 찾음'],
                   [[k, fl['top1'][k][0], fl['top1'][k][1], fl['topk'][k][0], fl['topk'][k][1]] for k in fl['top1']]),
          '\n## 질문별 (근거 첫 순위, - = 상위 %d 안에 없음)\n' % a.depth,
          md_table(['id', '질문', '덧붙인 말', '근거', 'A', 'B', 'C', 'Top-1 판정'],
                   [[r['id'], short(r['question'], 55), short(r['expanded_query'][len(r['question']):], 40) or '(변화 없음)',
                     short('; '.join(r['evidence']), 22), r['rank_A'] or '-', r['rank_B'] or '-', r['rank_C'] or '-', r['status_top1']]
                    for r in rows])]
    for title, keys_ in (('확장이 놓친 근거 (A만 Top-1)', ('B 손해 · C 회복', 'B 손해 · C 미회복')),
                         ('확장으로 새로 찾은 근거 (B만 Top-1)', ('B 이득 · C 유지', 'B 이득 · C 놓침'))):
        sub = [r for r in rows if r['status_top1'] in keys_]
        md.append(f'\n## {title} ({len(sub)})\n')
        for r in sub:
            md += [f"**{r['id']}** {r['question']} (근거: {'; '.join(r['evidence'])}) — {r['status_top1']}",
                   f"- 확장 질의: {r['expanded_query']}",
                   *[f"- {s} Top-1 [{r[f'top1src_{s}']}] (근거 순위 {r[f'rank_{s}'] or '-'}): {short(r[f'top1doc_{s}'], 200)}" for s in S], '']
    (out / 'results.md').write_text('\n'.join(md), encoding='utf-8')
    (out / 'results.json').write_text(json.dumps({'summary': summary, 'flows': fl, 'n': n, 'args': vars(a), 'cases': rows},
                                                 ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    with open(out / 'per_question.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        cols = ['id', 'question', 'expanded_query', 'evidence', 'rank_A', 'rank_B', 'rank_C', 'top1_A', 'top1_B', 'top1_C', 'status_top1']
        w.writerow(cols)
        for r in rows:
            w.writerow([('; '.join(r[c]) if c == 'evidence' else r[c]) for c in cols])
    print('\n'.join(md[3:7]))
    print(f'\n저장: {out / "results.md"}, results.json, per_question.csv')


if __name__ == '__main__':
    main()
