"""실험 1 (CPU, 기존 로그만): 엔트로피 임계값을 바꿔 가며 어떤 질문이 '검색 대상'으로 선택되는지 비교.

입력
  --baseline   phi3cfg.infer baseline 출력 JSONL (문항별 id, question, answer, answer_type, prediction, entropy)
               기본값: 레포의 vqa_rad-*/vqa_rad/baseline.jsonl (Phi3V-Med, VQA-RAD test 451)
  --rag-run    (선택) 같은 문항 id 의 검색 적용 실행 결과 JSONL (mode=rag / expert_rag / expert_cfg 등, 전 문항 또는 일부).
               있으면 임계값별로 '선택 문항만 검색 결과로 바꿨을 때' 고쳐진/망가진 문항 수와 점수 변화도 낸다.
  --applied-field  (선택) baseline 로그 안에 이미 검색 적용 여부(bool) 필드가 있으면 그 이름. 기존 적용 집합과 겹침을 낸다.

정오답: phi3cfg.evaluate.score 와 같은 규칙 (closed = 정답이 예측 토큰 중 하나, open = 정답 토큰 recall), score < 1 이면 오답.

출력 (--out-dir, 기본 exp_RAG(발표용)/out/exp1)
  sweep.csv / sweep.md   임계값별: 검색 대상 수·비율, 대상 중 오답 비율(precision), 기존 오답 중 대상 비율(recall), open/closed 구성,
                         (rag-run 있으면) 고침/망가짐/점수 변화
  samples.csv            문항별 엔트로피 순위, 정오답, 각 임계값에서 선택 여부
실행
  python "exp_RAG(발표용)/exp1_entropy_threshold.py"
  python "exp_RAG(발표용)/exp1_entropy_threshold.py" --baseline A.jsonl --rag-run rag_all.jsonl --percents 1 2 5 10 20
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from raglib import REPO, HERE, md_table, tokens, short

DEFAULT_BASELINE = next(iter(sorted(REPO.glob('vqa_rad-*/vqa_rad/baseline.jsonl'))), None)


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def score(answer, prediction, answer_type):
    """phi3cfg.evaluate.score 와 같다 (그 모듈은 torch 등을 끌어오지 않도록 여기 복사)."""
    pred = tokens(prediction)
    if str(answer_type).lower() == 'closed':
        return float(str(answer).strip().lower() in pred)
    gt = Counter(tokens(answer))
    return sum((gt & Counter(pred)).values()) / sum(gt.values()) if gt else 0.0


def select_top_percent(ents, percent):
    """common/gating.select_top_percent 와 같은 규칙: max(1, round(N*p/100)) 개, 높은 순, 동점이면 앞 문항, None 제외."""
    valid = [(i, e) for i, e in enumerate(ents) if e is not None]
    k = max(1, round(len(ents) * percent / 100))
    return {i for i, _ in sorted(valid, key=lambda t: (-t[1], t[0]))[:k]}


def select_threshold(ents, thr):
    return {i for i, e in enumerate(ents) if e is not None and e >= thr}


def auc(wrong, ents):
    pairs = [(w, e) for w, e in zip(wrong, ents) if e is not None]
    pos = [e for w, e in pairs if w]
    neg = [e for w, e in pairs if not w]
    if not pos or not neg:
        return None
    gt = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return gt / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', default=str(DEFAULT_BASELINE) if DEFAULT_BASELINE else None)
    ap.add_argument('--rag-run', default=None, help='검색 적용 실행 JSONL (id, prediction)')
    ap.add_argument('--applied-field', default=None, help='baseline 로그 안의 검색 적용 여부 필드 이름')
    ap.add_argument('--percents', type=float, nargs='+', default=[1, 2, 5, 10, 15, 20, 30, 50])
    ap.add_argument('--thresholds', type=float, nargs='*', default=None,
                    help='절대 엔트로피 임계값 목록 (entropy >= 값). 생략하면 분위수(50/70/80/90/95/99%)에서 자동으로 고른다')
    ap.add_argument('--answer-type', choices=('all', 'open', 'closed'), default='all')
    ap.add_argument('--out-dir', default=str(HERE / 'out' / 'exp1'))
    a = ap.parse_args()
    assert a.baseline, '--baseline 을 지정하세요'

    rows = read_jsonl(a.baseline)
    if a.answer_type != 'all':
        rows = [r for r in rows if r['answer_type'].lower() == a.answer_type]
    N = len(rows)
    ents = [r.get('entropy') for r in rows]
    sc = [score(r['answer'], r['prediction'], r['answer_type']) for r in rows]
    wrong = [s < 1.0 for s in sc]
    n_wrong = sum(wrong)
    types = [r['answer_type'].lower() for r in rows]
    print(f'{a.baseline}\n문항 {N} (open {types.count("open")}, closed {types.count("closed")}) | '
          f'오답 {n_wrong} ({n_wrong / N:.1%}) | entropy None {ents.count(None)} | AUC(오답 vs 엔트로피) {auc(wrong, ents)}')

    rag = None
    if a.rag_run:
        rp = {r['id']: r['prediction'] for r in read_jsonl(a.rag_run)}
        rag = [rp.get(r['id']) for r in rows]
        print(f'검색 실행 결과: {sum(p is not None for p in rag)}/{N} 문항에 예측 있음 ({a.rag_run})')
        rag_sc = [None if p is None else score(r['answer'], p, r['answer_type']) for r, p in zip(rows, rag)]
    applied = None
    if a.applied_field:
        applied = {i for i, r in enumerate(rows) if r.get(a.applied_field)}
        print(f'로그의 기존 검색 적용 문항: {len(applied)}')

    # 임계값 목록: 상위 p% + 절대값
    valid_sorted = sorted(e for e in ents if e is not None)
    if a.thresholds is None:
        qs = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
        a.thresholds = sorted({round(valid_sorted[min(int(q * len(valid_sorted)), len(valid_sorted) - 1)], 6) for q in qs})
    settings = [(f'top {p:g}%', select_top_percent(ents, p)) for p in a.percents]
    settings += [(f'H >= {t:.4g}', select_threshold(ents, t)) for t in a.thresholds]

    header = ['기준', '검색 대상 수', '대상 비율', '대상 중 오답(precision)', '기존 오답 중 대상(recall)',
              '무작위 선택 시 recall', 'open/closed']
    if rag is not None:
        header += ['고침', '망가짐', '검색 결과 없음', 'overall 변화(%p)']
    if applied is not None:
        header += ['기존 적용 집합과 겹침']
    table = []
    for name, sel in settings:
        k = len(sel)
        w = sum(wrong[i] for i in sel)
        t = Counter(types[i] for i in sel)
        row = [name, k, f'{k / N:.1%}', f'{w / k:.1%}' if k else '-', f'{w / n_wrong:.1%} ({w}/{n_wrong})' if n_wrong else '-',
               f'{k / N:.1%}', f'{t["open"]}/{t["closed"]}']
        if rag is not None:
            have = [i for i in sel if rag_sc[i] is not None]
            fixed = sum(sc[i] < 1 and rag_sc[i] >= 1 for i in have)
            broken = sum(sc[i] >= 1 and rag_sc[i] < 1 for i in have)
            delta = sum(rag_sc[i] - sc[i] for i in have) / N * 100
            row += [fixed, broken, k - len(have), f'{delta:+.2f}']
        if applied is not None:
            row += [f'{len(sel & applied)}/{len(applied)}']
        table.append(row)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'sweep.csv', 'w', encoding='utf-8-sig', newline='') as f:
        csv.writer(f).writerows([header] + table)
    md = [f'# 실험 1: 엔트로피 임계값별 검색 대상\n', f'- 입력: `{Path(a.baseline).name}` ({N}문항, 오답 {n_wrong}, AUC {auc(wrong, ents):.3f})',
          f'- 오답 = 공식 채점(score_phi) < 1. "무작위 선택 시 recall" = 같은 수를 무작위로 골랐을 때의 기대값 (= 대상 비율)\n',
          md_table(header, table)]

    # 상위 5% 문항 목록 (발표 예시용)
    top5 = sorted(select_top_percent(ents, 5), key=lambda i: -ents[i])
    md += ['\n## 상위 5% 문항\n', md_table(['순위', 'id', '유형', '엔트로피', '정답', '예측', '정오', '질문'],
           [[n + 1, rows[i]['id'], types[i], f'{ents[i]:.3f}', short(rows[i]['answer'], 30), short(rows[i]['prediction'], 30),
             'X' if wrong[i] else 'O', short(rows[i]['question'], 70)] for n, i in enumerate(top5)])]
    (out / 'sweep.md').write_text('\n'.join(md), encoding='utf-8')

    rank = {i: n + 1 for n, (i, _) in enumerate(sorted([(i, e) for i, e in enumerate(ents) if e is not None], key=lambda t: (-t[1], t[0])))}
    with open(out / 'samples.csv', 'w', encoding='utf-8-sig', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['id', 'answer_type', 'question', 'answer', 'prediction', 'score', 'wrong', 'entropy', 'rank']
                    + ([] if rag is None else ['rag_prediction', 'rag_score']) + [n for n, _ in settings])
        for i, r in enumerate(rows):
            wr.writerow([r['id'], types[i], r['question'], r['answer'], r['prediction'], sc[i], int(wrong[i]), ents[i], rank.get(i)]
                        + ([] if rag is None else [rag[i], rag_sc[i]]) + [int(i in sel) for _, sel in settings])

    print(md_table(header, table))
    print(f'\n저장: {out / "sweep.md"}, sweep.csv, samples.csv')


if __name__ == '__main__':
    main()
