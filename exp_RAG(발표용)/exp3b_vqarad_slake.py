"""실험 3b (CPU): VQA-RAD · SLAKE 의 모호한 질문에서 원문 질의 vs 이미지 관찰문(영상 단서)을 덧붙인 질의로 검색 비교.

실험 3(PathVQA)과 같은 설계를 방사선 영상 두 데이터셋에 적용한다. 관찰문은 질문과 무관한 일반 서술
(영상 기법 · 단면 · 장기 · 주요 이상 소견)이고, observations.jsonl 의 observer 필드에 누가 썼는지 기록한다.

단계 (--stage)
  pick      질문 고르기 + 이미지 저장. 관찰문을 쓰는 사람이 정답을 보지 않도록 questions.jsonl 에는 정답을 넣지 않고
            정답은 answers_hidden.jsonl 에 따로 둔다. 출력도 질문만.
  retrieve  observations.jsonl ({dataset, idx, observation, observer}) 을 읽어 검색 비교 → results.md / results.json / review.csv

데이터 (Hugging Face, datasets 패키지 불필요)
  VQA-RAD  flaviagiammarino/vqa-rad (parquet, 35MB). test 순서 = Phi3V 베이스라인 로그(baseline.jsonl)의 test:N 순서.
           질문 고르기: 모호한 open 질문 중 베이스라인 엔트로피가 높은 순 (실험 1 의 게이팅 대상과 연결).
           KB: HF train QA 를 이미지별로 합친 문서 ('no' 제외). 같은 이미지(바이트 해시 일치) 문서는 검색에서 뺀다.
  SLAKE    BoKelvin/SLAKE (영어 문항, imgs.zip 212MB 에서 필요한 이미지만 꺼냄). 질문 고르기: seed 무작위.
           KB: train QA 를 이미지별로 합친 문서 ('no' 제외). 같은 이미지 문서는 뺀다.
검색기 · 근거 판정: 실험 2 와 같은 BM25, Top-1 문서에 정답이 토큰 단위로 들어 있으면 근거 포함.

실행
  python "exp_RAG(발표용)/exp3b_vqarad_slake.py" --stage pick
  (out/exp3b/observations.jsonl 작성)
  python "exp_RAG(발표용)/exp3b_vqarad_slake.py" --stage retrieve
"""
import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from pathlib import Path

from exp3_visual_cue import GENERIC
from raglib import BM25, HERE, REPO, content_tokens, evidence_hit, md_table, short, tokens

VQARAD = 'flaviagiammarino/vqa-rad'
SLAKE = 'BoKelvin/SLAKE'


# ───────────────────────── 데이터 ─────────────────────────
def vqarad_split(split):
    """[{idx, question, answer, image_bytes}] (HF 순서)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    f = next(x for x in HfApi().list_repo_files(VQARAD, repo_type='dataset') if x.startswith(f'data/{split}-'))
    t = pq.read_table(hf_hub_download(VQARAD, f, repo_type='dataset')).to_pylist()
    return [{'idx': i, 'question': r['question'], 'answer': str(r['answer']),
             'image_bytes': r['image']['bytes'] if isinstance(r['image'], dict) else r['image']} for i, r in enumerate(t)]


def slake_split(split):
    from huggingface_hub import hf_hub_download
    rows = json.load(open(hf_hub_download(SLAKE, f'{split}.json', repo_type='dataset'), encoding='utf-8'))
    rows = [r for r in rows if r.get('q_lang') == 'en']
    return [{'idx': i, 'question': r['question'], 'answer': str(r['answer']), 'img_name': r['img_name'],
             'answer_type': str(r.get('answer_type', '')).lower(), 'modality': r.get('modality'), 'location': r.get('location')}
            for i, r in enumerate(rows)]


def slake_image(img_name, zf=[]):
    from huggingface_hub import hf_hub_download
    if not zf:
        zf.append(zipfile.ZipFile(hf_hub_download(SLAKE, 'imgs.zip', repo_type='dataset')))
    z = zf[0]
    name = next(n for n in z.namelist() if n.endswith(img_name) and n.split('/')[-2] == img_name.split('/')[0])
    return z.read(name)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def ambiguity(q):
    return len([w for w in content_tokens(q) if w not in GENERIC])


def is_open(r):
    return str(r['answer']).strip().lower() not in ('yes', 'no') and r.get('answer_type', 'open') != 'closed'


# ───────────────────────── pick ─────────────────────────
def pick(a, out):
    from PIL import Image
    qrecs, hidden = [], []

    # VQA-RAD: 모호한 open 질문 중 베이스라인 엔트로피 높은 순, 이미지 중복 없이
    test = vqarad_split('test')
    base = {}
    bpath = next(iter(sorted(REPO.glob('vqa_rad-*/vqa_rad/baseline.jsonl'))), None)
    if bpath:
        for l in open(bpath, encoding='utf-8'):
            r = json.loads(l)
            base[int(r['id'].split(':')[1])] = r
    pool = [r for r in test if is_open(r) and ambiguity(r['question']) <= a.max_content]
    if base:
        for r in pool:   # 순서 확인: 베이스라인 로그와 같은 문항인지
            assert ' '.join(tokens(base[r['idx']]['question'])) == ' '.join(tokens(r['question'])), r['idx']
        pool.sort(key=lambda r: -(base[r['idx']].get('entropy') or 0))
    else:
        random.Random(a.seed).shuffle(pool)
    print(f'VQA-RAD 모호한 open 질문 후보 {len(pool)}개 (내용어 <= {a.max_content})')
    seen = set()
    for r in pool:
        h = sha(r['image_bytes'])
        if h in seen or ' '.join(tokens(r['question'])) in {' '.join(tokens(q['question'])) for q in qrecs}:
            continue
        seen.add(h)
        img = f'vqarad_{r["idx"]}.png'
        (out / 'images').mkdir(parents=True, exist_ok=True)
        Image.open(io.BytesIO(r['image_bytes'])).convert('RGB').save(out / 'images' / img)
        b = base.get(r['idx'], {})
        qrecs.append({'dataset': 'vqarad', 'idx': r['idx'], 'question': r['question'], 'image': img, 'image_sha': h,
                      'baseline_id': f'test:{r["idx"]}', 'baseline_entropy': b.get('entropy')})
        hidden.append({'dataset': 'vqarad', 'idx': r['idx'], 'answer': r['answer'], 'baseline_prediction': b.get('prediction')})
        if sum(q['dataset'] == 'vqarad' for q in qrecs) == a.n:
            break

    # SLAKE: 모호한 open 질문, seed 무작위, 이미지 중복 없이
    test = slake_split('test')
    pool = [r for r in test if is_open(r) and ambiguity(r['question']) <= a.max_content]
    print(f'SLAKE 모호한 open 질문 후보 {len(pool)}개 (내용어 <= {a.max_content})')
    random.Random(a.seed).shuffle(pool)
    seen, seen_q, nq = set(), set(), 0
    for r in pool:
        qk = ' '.join(tokens(r['question']))
        if r['img_name'] in seen or qk in seen_q:
            continue
        seen.add(r['img_name'])
        seen_q.add(qk)
        img = f'slake_{r["idx"]}.png'
        Image.open(io.BytesIO(slake_image(r['img_name']))).convert('RGB').save(out / 'images' / img)
        qrecs.append({'dataset': 'slake', 'idx': r['idx'], 'question': r['question'], 'image': img, 'img_name': r['img_name']})
        hidden.append({'dataset': 'slake', 'idx': r['idx'], 'answer': r['answer'], 'modality': r['modality'], 'location': r['location']})
        nq += 1
        if nq == a.n:
            break

    for name, recs in (('questions.jsonl', qrecs), ('answers_hidden.jsonl', hidden)):
        with open(out / name, 'w', encoding='utf-8') as f:
            for x in recs:
                f.write(json.dumps(x, ensure_ascii=False) + '\n')
    for q in qrecs:   # 정답은 출력하지 않는다
        print(f"[{q['dataset']} {q['idx']}] {q['question']}  -> images/{q['image']}")
    print('저장:', out / 'questions.jsonl', '| 관찰문은 observations.jsonl 에 {dataset, idx, observation, observer} 로')


# ───────────────────────── retrieve ─────────────────────────
def kb_vqarad():
    groups = {}
    for r in vqarad_split('train'):
        if r['answer'].strip().lower() == 'no':
            continue
        groups.setdefault(sha(r['image_bytes']), []).append(f"{r['question'].strip().rstrip('?').strip()}? {r['answer'].strip()}.")
    keys = list(groups)
    return [' '.join(groups[k]) for k in keys], keys


def kb_slake():
    groups = {}
    for r in slake_split('train'):
        if r['answer'].strip().lower() == 'no':
            continue
        groups.setdefault(r['img_name'], []).append(f"{r['question'].strip().rstrip('?').strip()}? {r['answer'].strip()}.")
    keys = list(groups)
    return [' '.join(groups[k]) for k in keys], keys


def retrieve(a, out):
    qs = {(q['dataset'], q['idx']): q for q in map(json.loads, open(out / 'questions.jsonl', encoding='utf-8'))}
    ans = {(h['dataset'], h['idx']): h for h in map(json.loads, open(out / 'answers_hidden.jsonl', encoding='utf-8'))}
    obs_path = out / 'observations.jsonl'
    if not obs_path.exists():
        raise SystemExit(f'{obs_path} 가 없습니다. 관찰문을 먼저 작성하세요.')
    obs = {(o['dataset'], o['idx']): o for o in map(json.loads, open(obs_path, encoding='utf-8')) if o.get('observation')}
    results = []
    for ds, (texts, keys) in (('vqarad', kb_vqarad()), ('slake', kb_slake())):
        ret = BM25(texts)
        print(f'{ds}: KB {len(texts)}개 문서')
        for (d, idx), q in qs.items():
            if d != ds:
                continue
            o = obs.get((d, idx))
            if not o:
                print(f'관찰문 없음: {d} {idx}')
                continue
            same = q.get('image_sha') if ds == 'vqarad' else q.get('img_name')
            excl = lambda i: keys[i] == same
            ev = [ans[(d, idx)]['answer']]
            q0, q1 = q['question'], f"{q['question']} {o['observation']}"
            h0, h1 = ret.search(q0, a.top_k, excl), ret.search(q1, a.top_k, excl)
            rank = lambda h: next((n for n, (i, _) in enumerate(h, 1) if evidence_hit(texts[i], ev)), None)
            r0, r1 = rank(h0), rank(h1)
            results.append({'dataset': ds, 'idx': idx, 'question': q0, 'answer': ev[0], 'observation': o['observation'],
                            'observer': o.get('observer', ''), 'baseline_entropy': q.get('baseline_entropy'),
                            'baseline_prediction': ans[(d, idx)].get('baseline_prediction'),
                            'rank_original': r0, 'rank_with_cue': r1, 'top1_original': r0 == 1, 'top1_with_cue': r1 == 1,
                            'status': {(False, True): '개선', (True, False): '악화', (True, True): '동일(둘 다 포함)',
                                       (False, False): '동일(둘 다 없음)'}[(r0 == 1, r1 == 1)],
                            'observation_mentions_answer': evidence_hit(o['observation'], ev),
                            'top1_doc_original': texts[h0[0][0]] if h0 else '', 'top1_doc_with_cue': texts[h1[0][0]] if h1 else '',
                            'image': q['image']})

    seen_before = [f"{o['dataset']} {o['idx']}" for o in obs.values() if o.get('observer_saw_answer_before')]
    md = ['# 실험 3b: VQA-RAD · SLAKE 모호한 질문 — 원문 vs 영상 단서(관찰문) 추가 질의\n',
          f"- 관찰문 작성: {', '.join(sorted({r['observer'] for r in results}))}. 질문과 무관한 일반 서술(기법·단면·장기·주요 소견), 정답을 보지 않고 작성"
          + (f" (예외: {', '.join(seen_before)} 는 작성자가 이전에 정답을 본 문항)" if seen_before else ''),
          f'- 검색기 BM25, 같은 이미지 train QA 제외. 근거 포함 = 문서에 정답이 있음 (Top-{a.top_k} 까지 순위 확인)\n']
    rows = []
    for ds in ('vqarad', 'slake', None):
        sub = [r for r in results if ds is None or r['dataset'] == ds]
        n = len(sub)
        f = lambda k: sum(r[k] for r in sub)
        g = lambda k: sum(r[k] is not None for r in sub)
        rows.append([ds or '합계', n, f'{f("top1_original")}/{n}', f'{f("top1_with_cue")}/{n}', f'{g("rank_original")}/{n}',
                     f'{g("rank_with_cue")}/{n}', sum(r['status'] == '개선' for r in sub), sum(r['status'] == '악화' for r in sub),
                     f'{f("observation_mentions_answer")}/{n}'])
    md.append(md_table(['데이터셋', '문항', 'Top-1 원문', 'Top-1 단서', f'Top-{a.top_k} 원문', f'Top-{a.top_k} 단서', '개선', '악화', '관찰문에 정답 포함'], rows))
    md += ['\n## 질문별\n', md_table(['데이터셋', 'idx', '질문', '정답', '관찰문', '근거 순위 (원문→단서)', '결과'],
           [[r['dataset'], r['idx'], short(r['question'], 45), short(r['answer'], 25), short(r['observation'], 90),
             f"{r['rank_original'] or '-'} → {r['rank_with_cue'] or '-'}", r['status']] for r in results])]
    md.append('\n## 사례 상세\n')
    for r in results:
        md += [f"**[{r['dataset']} {r['idx']}] {r['question']}** — 정답: {r['answer']} / {r['status']}"
               + (f" / 베이스라인 예측: {r['baseline_prediction']} (엔트로피 {r['baseline_entropy']:.3f})" if r['baseline_entropy'] is not None else ''),
               f"![](images/{r['image']})", f"- 관찰문: {r['observation']}",
               f"- 원문 Top-1: {short(r['top1_doc_original'], 220)}", f"- 단서 Top-1: {short(r['top1_doc_with_cue'], 220)}\n"]
    (out / 'results.md').write_text('\n'.join(md), encoding='utf-8')
    (out / 'results.json').write_text(json.dumps({'summary': rows, 'cases': results}, ensure_ascii=False, indent=1), encoding='utf-8')
    with open(out / 'review.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'idx', 'question', 'answer', 'observation', 'observation_mentions_answer', 'status',
                    'observation_error(없음/장기 오인/기법·단면 오인/소견 오인/환각/너무 일반적)', 'note'])
        for r in results:
            w.writerow([r['dataset'], r['idx'], r['question'], r['answer'], r['observation'], int(r['observation_mentions_answer']), r['status'], '', ''])
    print('\n'.join(md[:4]))
    print('저장:', out / 'results.md')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('pick', 'retrieve'), required=True)
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--max-content', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--out-dir', default=str(HERE / 'out' / 'exp3b'))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pick(a, out) if a.stage == 'pick' else retrieve(a, out)


if __name__ == '__main__':
    main()
