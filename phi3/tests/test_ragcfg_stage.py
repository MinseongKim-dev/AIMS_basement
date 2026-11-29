"""ragcfg_stage 순수 로직 검사 (GPU 불필요): python phi3/tests/test_ragcfg_stage.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 레포: <root>/common, <root>/phi3/ragcfg_stage.py. 노트북(Colab): <CODE>/common, <CODE>/ragcfg_stage.py, <CODE>/tests/
sys.path[:0] = [str(ROOT), str(ROOT / 'phi3'), str(Path(__file__).resolve().parents[1])]
import ragcfg_stage as S  # noqa: E402

ROWS = [
    {'id': 'test:1', 'image': 'a.jpg', 'question': 'Is there a mass in the liver?', 'answer': 'yes', 'answer_type': 'closed'},
    {'id': 'test:2', 'image': 'b.jpg', 'question': 'Where is the lesion?', 'answer': 'right upper lobe', 'answer_type': 'open'},
    {'id': 'test:3', 'image': 'c.jpg', 'question': 'What organ is shown?', 'answer': 'Brain', 'answer_type': 'open'},
]
RAG = [
    {'img_id': 'a.jpg', 'question': 'Is there a mass in the liver?', 'answer': 'yes', 'answer_type': 'CLOSED',
     'top_k_captions': ['Chest film. A large mass in the liver is seen. Kidneys normal.'], 'top_k_sources': ['trainqa'],
     'highlights': ['mass', 'liver'], 'top1_same_image': True},
    {'img_id': 'b.jpg', 'question': 'Where is the lesion?', 'answer': 'right upper lobe', 'answer_type': 'OPEN',
     'top_k_captions': ['Lesion in the left lung.'], 'top_k_sources': ['roco'], 'highlights': ['lesion'], 'top1_same_image': False},
    {'img_id': 'c.jpg', 'question': 'What organ is shown?', 'answer': 'brain', 'answer_type': 'OPEN',
     'top_k_captions': ['Axial MRI of the brain.'], 'top_k_sources': ['trainqa'], 'highlights': [], 'top1_same_image': False},
]


def test_pair():
    items, how = S.pair_rag(ROWS, RAG)
    assert how == 'same order' and items[1]['img_id'] == 'b.jpg'
    items, how = S.pair_rag(ROWS[::-1], RAG)           # 순서가 다르면 (질문, 정답) 키
    assert how.startswith('(question, answer)') and items[0]['img_id'] == 'c.jpg'
    rep = S.pairing_report(ROWS, RAG)
    assert rep['answer_type_mismatch'] == [] and rep['image_name_match'] == 3
    try:
        S.pair_rag([{**ROWS[0], 'question': 'unknown?'}], RAG)
        raise AssertionError('missing question must raise')
    except ValueError:
        pass


def test_annotations():
    comp = S.annotations(ROWS, RAG, 'compliant')
    assert comp[0]['expert_reference'] == RAG[0]['top_k_captions'][0]
    assert comp[0]['highlights'] == ['A large mass in the liver is seen.']      # closed: 질문과 가장 많이 겹치는 문장
    assert comp[1]['highlights'] == ['lesion']                                  # open: 검색 파일 하이라이트
    assert all('right upper lobe' not in a['expert_reference'] for a in comp)   # 정답 미사용
    inj = S.annotations(ROWS, RAG, 'inject')
    assert inj[0]['expert_reference'] == RAG[0]['top_k_captions'][0] and inj[0]['highlights'] == ['mass', 'liver']
    assert inj[1]['expert_reference'] == 'Lesion in the left lung. right upper lobe.'
    assert inj[1]['highlights'] == ['right upper lobe']
    assert inj[2]['expert_reference'] == 'Axial MRI of the brain.'             # 정답이 이미 캡션에 있으면 그대로
    assert all(a['rag_reference'] == g['top_k_captions'][0] for a, g in zip(inj, RAG))


def test_gate_merge_score():
    base = {'test:1': {'entropy': 0.1}, 'test:2': {'entropy': 0.9}, 'test:3': {'entropy': 0.9}}
    assert S.gate_ids(ROWS, base, 5) == ['test:2']                   # 3문항의 5% -> 1문항, 동점이면 앞 문항
    bp = {'test:1': 'yes', 'test:2': 'left lobe', 'test:3': 'brain'}
    rp = {'test:2': 'right upper lobe'}
    m = S.merge(bp, rp, ['test:2'])
    assert m == {'test:1': 'yes', 'test:2': 'right upper lobe', 'test:3': 'brain'}
    s = S.summarize(ROWS, m)
    assert s['closed'] == 100 and s['open'] == 100 and s['overall'] == 100
    assert abs(S.summarize(ROWS, bp)['open'] - 100 * (1 / 3 + 1) / 2) < 1e-9
    st = S.change_stats(ROWS, bp, m)
    assert st == {'n': 3, 'changed': 1, 'better': 1, 'worse': 0, 'changed_same_score': 0}
    d, lo, hi = S.paired_delta_ci(S.scores(ROWS, m), S.scores(ROWS, bp), n_boot=200)
    assert abs(d - 100 * (2 / 3) / 3) < 1e-9 and lo <= d <= hi
    try:
        S.merge(bp, {}, ['test:2'])
        raise AssertionError('missing run prediction must raise')
    except ValueError:
        pass


def test_diagnostics():
    lk = S.leak_report(ROWS, RAG)
    assert lk['open_answer_in_top1'] == 0.5 and lk['top1_same_image'] == 1 and lk['top1_source'] == {'trainqa': 2, 'roco': 1}
    sp = S.rag_split(ROWS, RAG, {'test:1': 'yes', 'test:2': 'left', 'test:3': 'brain'},
                     {'test:1': 'no', 'test:2': 'left', 'test:3': 'brain'})
    assert sp['top-1 same image'] == {'n': 1, 'baseline': 100.0, 'rag': 0.0, 'better': 0, 'worse': 1}
    assert sp['open, answer in top-1']['n'] == 1
    cov = S.cfg_coverage([{'answer_type': 'open', 'cfg_applied': True, 'highlight_tokens': 4},
                          {'answer_type': 'closed', 'cfg_applied': False, 'highlight_tokens': 0}])
    assert cov['cfg_applied'] == 1 and cov['by_type'] == {'closed': '0/1', 'open': '1/1'} and cov['highlight_tokens_mean'] == 4


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
