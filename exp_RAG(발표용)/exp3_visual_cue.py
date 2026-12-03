"""실험 3 (T4 Colab): 모호한 PathVQA 질문에서 MedVLM 이 이미지 관찰문을 만들고, 원문 질의 vs 관찰문(영상 단서)을 덧붙인 질의로
같은 검색기를 돌려 Top-1 근거 포함 건수를 비교한다.

단계 (--stage)
  pick      (CPU) 질문 고르기 + 이미지 저장만. observation 은 비워 둔다 (손으로 채우거나 Colab 에서 observe)
  observe   (GPU) 질문 고르기 → Phi3V-Med 로 관찰문 생성 → out/exp3/observations.jsonl, images/*.png
  retrieve  (CPU 가능) observations.jsonl 을 읽어 원문 vs 단서 추가 질의 검색 → results.md / results.json / review.csv
  all       (기본) 둘 다
  관찰문 생성이 안 되면 observations.jsonl 의 observation 을 손으로 채워 retrieve 만 돌려도 된다.

MedVLM: phi3cfg.model.load (Phi-3-vision + Phi3V-Med LoRA, T4 는 fp16). --adapter none 이면 기반 모델만.
  Phi3V-Med 는 VQA 형식의 짧은 답에 맞춰져 있어 관찰문이 짧을 수 있다 → 결과에 그대로 기록하고 오류 사례로 본다.
검색기: 실험 2 와 같은 raglib.BM25 (기본) 또는 BiomedCLIP 텍스트(dense).
KB: PathVQA train QA 를 '질문? 답.' 문장으로 ('no' 답 제외; HF 미러에는 이미지 id 가 없어 이미지별로 합치지 않는다).
    --extra 로 PEIR 캡션(PEIR_openai_imgid2caption.json, 병리 이미지 캡션) 등을 더할 수 있다.
질문 고르기: test 에서 정답이 yes/no 가 아니고, 질문의 내용어가 --max-content 개 이하인 '모호한' 질문
             (예: "what is present?", "what does this image show?") 중 seed 로 --n 개 (기본 5). --ids 로 직접 지정 가능.
근거 포함 = Top-1 문서에 정답이 토큰 단위로 들어 있음 (실험 2 와 같은 판정).

Colab 예:
  !python "exp_RAG(발표용)/exp3_visual_cue.py" --precision fp16
  !python "exp_RAG(발표용)/exp3_visual_cue.py" --stage retrieve --extra /content/drive/MyDrive/.../PEIR_openai_imgid2caption.json
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

from raglib import (BM25, HERE, REPO, DenseText, content_tokens, evidence_hit, load_extra_captions, md_table, short,
                    tokens)

HF_ID = 'flaviagiammarino/path-vqa'
OBS_PROMPT = ('Describe this pathology image in one sentence: the organ or tissue, the staining or appearance, '
              'and the main abnormal finding.')
GENERIC = {'present', 'shown', 'show', 'shows', 'seen', 'see', 'image', 'images', 'picture', 'photo', 'visible',
           'does', 'did', 'this', 'these', 'here', 'demonstrate', 'demonstrated', 'demonstrates', 'illustrate',
           'illustrated', 'illustrates', 'reveal', 'reveals', 'revealed', 'indicate', 'indicates', 'indicated', 'depicted'}


# ───────────────────────── 데이터 ─────────────────────────
def hf_parquet_columns(split, columns):
    """HF 미러 parquet 에서 필요한 열만 읽는다 (이미지 열은 받지 않는다). datasets 패키지 불필요."""
    import pyarrow.parquet as pq
    fs, files = _hf_files(split)
    out = []
    for f in files:
        with fs.open(f, 'rb') as fh:
            out += pq.read_table(fh, columns=columns).to_pylist()
    return out


def _hf_files(split):
    """(HfFileSystem, data/{split}-*.parquet 경로 목록). 순서 = datasets.load_dataset 의 행 순서."""
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f'datasets/{HF_ID}/data/{split}-*.parquet'))
    assert files, f'{HF_ID} 에서 {split} parquet 을 찾지 못함'
    return fs, files


def _hf_image_loader(split):
    """전역 행 번호 -> PIL 이미지. 그 행이 든 row group 의 image 열만 읽는다 (분할 전체를 받지 않음)."""
    import io
    import pyarrow.parquet as pq
    from PIL import Image
    fs, files = _hf_files(split)
    index, base = [], 0   # (파일, row group 번호, 시작 행, 행 수)
    for f in files:
        with fs.open(f, 'rb') as fh:
            md = pq.ParquetFile(fh).metadata
        for g in range(md.num_row_groups):
            n = md.row_group(g).num_rows
            index.append((f, g, base, n))
            base += n

    def load(i):
        f, g, start, _ = next(t for t in index if t[2] <= i < t[2] + t[3])
        with fs.open(f, 'rb') as fh:
            cell = pq.ParquetFile(fh).read_row_group(g, columns=['image']).column('image')[i - start].as_py()
        data = cell['bytes'] if isinstance(cell, dict) else cell
        return Image.open(io.BytesIO(data)).convert('RGB')
    return load


def load_train_qa(data_dir=None):
    if data_dir:   # phi3cfg.download_data 가 내보낸 DATA/pathvqa/train.jsonl
        return [json.loads(l) for l in open(Path(data_dir) / 'train.jsonl', encoding='utf-8') if l.strip()]
    return hf_parquet_columns('train', ['question', 'answer'])


def load_test(data_dir=None):
    """[(row, PIL 이미지를 돌려주는 함수)]."""
    from PIL import Image
    if data_dir:
        d = Path(data_dir)
        rows = [json.loads(l) for l in open(d / 'test.jsonl', encoding='utf-8') if l.strip()]
        return [({**r, 'idx': i}, (lambda p=d / 'images' / r['image']: Image.open(p).convert('RGB'))) for i, r in enumerate(rows)]
    meta = hf_parquet_columns('test', ['question', 'answer'])
    image = _hf_image_loader('test')
    return [({'idx': i, 'question': m['question'], 'answer': str(m['answer'])}, (lambda i=i: image(i)))
            for i, m in enumerate(meta)]


def qa_docs(rows):
    docs = []
    for r in rows:
        a = str(r['answer']).strip()
        if a.lower() == 'no':
            continue
        docs.append(f"{str(r['question']).strip().rstrip('?').strip()}? {a}.")
    return list(dict.fromkeys(docs))   # 같은 문장 중복 제거


def ambiguity(question):
    return len([w for w in content_tokens(question) if w not in GENERIC])


def pick_questions(test, n, max_content, seed, ids=None):
    if ids:
        by = {r['idx']: (r, img) for r, img in test}
        return [by[i] for i in ids]
    pool, seen = [], set()
    for r, img in test:
        q = ' '.join(tokens(r['question']))
        if str(r['answer']).strip().lower() in ('yes', 'no') or q in seen:
            continue
        if ambiguity(r['question']) <= max_content:
            seen.add(q)
            pool.append((r, img))
    print(f'모호한 open 질문 후보 {len(pool)}개 (내용어 <= {max_content})')
    return random.Random(seed).sample(pool, min(n, len(pool)))


# ───────────────────────── 관찰문 생성 (GPU) ─────────────────────────
def write_jsonl(path, recs):
    with open(path, 'w', encoding='utf-8') as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def pick(a, out):
    """(CPU) 질문만 고르고 이미지 저장 + observation 이 빈 observations.jsonl 을 만든다.
    GPU 가 없을 때: 저장된 이미지를 보고 observation 을 손으로 채운 뒤 --stage retrieve."""
    test = load_test(a.data_dir)
    chosen = pick_questions(test, a.n, a.max_content, a.seed, a.ids)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    recs = []
    for r, get_img in chosen:
        get_img().save(out / 'images' / f'pathvqa_test_{r["idx"]}.png')
        recs.append({'idx': r['idx'], 'question': r['question'], 'answer': str(r['answer']), 'observation': '',
                     'model_answer': '', 'prompt': 'manual'})
        print(f"[{r['idx']}] Q: {r['question']} | GT: {r['answer']}")
    write_jsonl(out / 'observations.jsonl', recs)
    print('저장:', out / 'observations.jsonl', '(observation 을 채운 뒤 --stage retrieve)')


def observe(a, out):
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA GPU 가 없습니다. Colab(T4)에서 돌리거나, --stage pick 으로 질문·이미지만 저장한 뒤 '
                         'observations.jsonl 의 observation 을 손으로 채우고 --stage retrieve 를 돌리세요.')
    sys.path.insert(0, str(REPO / 'phi3'))
    from phi3cfg.generation import generate
    from phi3cfg.model import MED_ADAPTER, load

    test = load_test(a.data_dir)
    chosen = pick_questions(test, a.n, a.max_content, a.seed, a.ids)
    adapter = None if (a.adapter or '').lower() == 'none' else (a.adapter or MED_ADAPTER)
    model, processor, meta = load(adapter, a.precision, a.crops)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    recs = []
    for r, get_img in chosen:
        img = get_img()
        img.save(out / 'images' / f'pathvqa_test_{r["idx"]}.png')
        obs = generate(model, processor, img, a.prompt, max_new_tokens=a.max_new_tokens)['prediction']
        ans = generate(model, processor, img, r['question'], max_new_tokens=64)['prediction']   # 참고: 질문 원문에 대한 모델 답
        recs.append({'idx': r['idx'], 'question': r['question'], 'answer': str(r['answer']), 'observation': obs,
                     'model_answer': ans, 'prompt': a.prompt})
        print(f"[{r['idx']}] Q: {r['question']} | GT: {r['answer']}\n   관찰문: {obs}\n   모델 답: {ans}", flush=True)
    write_jsonl(out / 'observations.jsonl', recs)
    (out / 'observe_meta.json').write_text(json.dumps({'runtime': meta, 'args': vars(a)}, ensure_ascii=False, indent=1, default=str))
    print('저장:', out / 'observations.jsonl')


# ───────────────────────── 검색 비교 (CPU 가능) ─────────────────────────
def retrieve(a, out):
    obs_path = out / 'observations.jsonl'
    if not obs_path.exists():
        raise SystemExit(f'{obs_path} 가 없습니다. 먼저 --stage observe (GPU) 또는 --stage pick (CPU) 를 실행하세요.')
    recs = [json.loads(l) for l in open(obs_path, encoding='utf-8') if l.strip()]
    empty = [r['idx'] for r in recs if not str(r.get('observation', '')).strip()]
    if empty:
        print(f'경고: observation 이 빈 문항 {empty} — 단서 추가 질의가 원문과 같아진다')
    texts = qa_docs(load_train_qa(a.data_dir))
    src = ['pathvqa_trainqa'] * len(texts)
    for p in a.extra or []:
        caps = load_extra_captions(p)
        texts += caps
        src += [Path(p).stem] * len(caps)
    print(f'KB {len(texts)}개 | 검색기 {a.retriever}')
    ret = BM25(texts) if a.retriever == 'bm25' else DenseText(texts)

    results = []
    for r in recs:
        q0 = r['question']
        q1 = f"{r['question']} {r['observation']}".strip()
        h0, h1 = ret.search(q0, a.top_k), ret.search(q1, a.top_k)
        ev = [r['answer']]
        t0 = bool(h0) and evidence_hit(texts[h0[0][0]], ev)
        t1 = bool(h1) and evidence_hit(texts[h1[0][0]], ev)
        rank = lambda h: next((n for n, (i, _) in enumerate(h, 1) if evidence_hit(texts[i], ev)), None)
        results.append({**r, 'query_original': q0, 'query_with_cue': q1,
                        'top1_hit_original': t0, 'top1_hit_with_cue': t1,
                        'status': {(False, True): '개선', (True, False): '악화', (True, True): '동일(둘 다 포함)',
                                   (False, False): '동일(둘 다 없음)'}[(t0, t1)],
                        'first_hit_rank_original': rank(h0), 'first_hit_rank_with_cue': rank(h1),
                        'top1_original': texts[h0[0][0]] if h0 else '', 'top1_with_cue': texts[h1[0][0]] if h1 else '',
                        'top1_source_with_cue': src[h1[0][0]] if h1 else '',
                        'observation_mentions_answer': evidence_hit(r['observation'], ev)})

    n = len(results)
    s0 = sum(r['top1_hit_original'] for r in results)
    s1 = sum(r['top1_hit_with_cue'] for r in results)
    k0 = sum(r['first_hit_rank_original'] is not None for r in results)
    k1 = sum(r['first_hit_rank_with_cue'] is not None for r in results)
    md = ['# 실험 3: PathVQA 모호한 질문 — 원문 vs 영상 단서(관찰문) 추가 질의\n',
          f'- 검색기 {a.retriever}, KB {len(texts)}개. 근거 포함 = Top-1 문서에 정답이 있음',
          f'- 관찰문 프롬프트: "{recs[0]["prompt"] if recs else OBS_PROMPT}"\n',
          md_table(['', '원문', '영상 단서 추가'], [['Top-1 근거 포함', f'{s0}/{n}', f'{s1}/{n}'],
                                              [f'Top-{a.top_k} 안에 근거', f'{k0}/{n}', f'{k1}/{n}']]),
          f"\n개선 {sum(r['status'] == '개선' for r in results)} · 악화 {sum(r['status'] == '악화' for r in results)} · "
          f"관찰문에 정답이 들어 있음 {sum(r['observation_mentions_answer'] for r in results)}/{n}\n",
          '## 질문별\n',
          md_table(['idx', '질문', '정답', '관찰문', '원문', '단서', '결과', '근거 첫 순위'],
                   [[r['idx'], short(r['question'], 45), short(r['answer'], 25), short(r['observation'], 80),
                     'O' if r['top1_hit_original'] else 'X', 'O' if r['top1_hit_with_cue'] else 'X', r['status'],
                     f"{r['first_hit_rank_original'] or '-'} → {r['first_hit_rank_with_cue'] or '-'}"] for r in results]),
          '\n## 사례 상세 (관찰문 오류는 review.csv 에 표시)\n']
    for r in results:
        md += [f"**[{r['idx']}] {r['question']}** — 정답: {r['answer']} / 결과: {r['status']}  ",
               f"![](images/pathvqa_test_{r['idx']}.png)  " if (out / 'images' / f"pathvqa_test_{r['idx']}.png").exists() else '',
               f"- 관찰문: {r['observation']}", f"- 모델 답(질문 원문): {r.get('model_answer', '')}",
               f"- 원문 Top-1: {short(r['top1_original'], 200)}", f"- 단서 Top-1 [{r['top1_source_with_cue']}]: {short(r['top1_with_cue'], 200)}\n"]
    (out / 'results.md').write_text('\n'.join(md), encoding='utf-8')
    (out / 'results.json').write_text(json.dumps({'summary': {'n': n, 'top1_hit_original': s0, 'top1_hit_with_cue': s1,
                                                              f'top{a.top_k}_original': k0, f'top{a.top_k}_with_cue': k1,
                                                              'retriever': a.retriever, 'kb_size': len(texts)},
                                                  'cases': results}, ensure_ascii=False, indent=1), encoding='utf-8')
    with open(out / 'review.csv', 'w', encoding='utf-8-sig', newline='') as f:   # 관찰문 오류를 사람이 표시하는 표
        w = csv.writer(f)
        w.writerow(['idx', 'question', 'answer', 'observation', 'observation_mentions_answer', 'status',
                    'observation_error(수동: 없음/장기 오인/염색·형태 오인/환각/너무 일반적)', 'note'])
        for r in results:
            w.writerow([r['idx'], r['question'], r['answer'], r['observation'], int(r['observation_mentions_answer']), r['status'], '', ''])
    print('\n'.join(md[:6]))
    print('저장:', out / 'results.md', '| 관찰문 오류 표시용:', out / 'review.csv')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=('pick', 'observe', 'retrieve', 'all'), default='all')
    ap.add_argument('--data-dir', help='phi3cfg.download_data 가 만든 DATA/pathvqa (없으면 HF 에서 직접 읽음)')
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--max-content', type=int, default=1, help='모호한 질문 = 일반어 뺀 내용어가 이 개수 이하')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--ids', type=int, nargs='*', help='직접 고른 test idx')
    ap.add_argument('--adapter', default=None, help='기본 Phi3V-Med (HF ecoxial2007/Phi-3V-Med). none = 기반 모델')
    ap.add_argument('--precision', default='fp16', choices=('fp16', 'bf16', '4bit'), help='T4 는 fp16 (메모리 부족하면 4bit)')
    ap.add_argument('--crops', type=int, default=16, help='T4 메모리 부족하면 4')
    ap.add_argument('--prompt', default=OBS_PROMPT)
    ap.add_argument('--max-new-tokens', type=int, default=80)
    ap.add_argument('--retriever', choices=('bm25', 'dense'), default='bm25')
    ap.add_argument('--extra', nargs='*', help='추가 KB 캡션 파일 (예: PEIR_openai_imgid2caption.json)')
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--out-dir', default=str(HERE / 'out' / 'exp3'))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == 'pick':
        pick(a, out)
    if a.stage in ('observe', 'all'):
        observe(a, out)
    if a.stage in ('retrieve', 'all'):
        retrieve(a, out)


if __name__ == '__main__':
    main()
