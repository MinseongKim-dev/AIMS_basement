"""Candidate choice, word marking and the token figure (CPU). Run: python phi35/tests/test_figure_tokens.py"""
import tempfile
from pathlib import Path

from PIL import Image

from _util import raises, run

from phi35cfg.figure_tokens import (build_parser, find_candidates, mark_words, plot_figure, reference_segments, spans,  # noqa: E402
                                    words)


def _rec(i, pred, answer='the pancreatic head', typ='OPEN'):
    return {'idx': i, 'question': f'q{i}', 'answer': answer, 'answer_type': typ, 'prediction': pred}


ROWS = [_rec(i, '') for i in range(5)]


def test_fixed_candidates_need_both_baselines_wrong_and_cfg_right():
    base = {i: _rec(i, 'liver') for i in range(5)}
    rag = {0: _rec(0, 'liver'), 1: _rec(1, 'the pancreatic head'), 2: _rec(2, 'liver'), 3: _rec(3, 'liver'),
           4: _rec(4, 'liver')}
    cfg = {0: _rec(0, 'the pancreatic head'), 1: _rec(1, 'the pancreatic head'), 2: _rec(2, 'liver'),
           4: _rec(4, 'pancreatic head the')}
    found = find_candidates(ROWS, base, rag, cfg)
    assert [c['idx'] for c in found['fixed']] == [0, 4]          # 1: rag already right; 2: cfg wrong; 3: not selected
    assert found['fixed'][0]['baseline'] == 'liver' and found['fixed'][0]['expert_cfg'] == 'the pancreatic head'
    assert found['regressed'] == []


def test_regressed_candidates_are_rag_right_cfg_wrong():
    base = {i: _rec(i, 'liver') for i in range(5)}
    rag = {i: _rec(i, 'the pancreatic head') for i in range(5)}
    found = find_candidates(ROWS, base, rag, {3: _rec(3, 'liver')})
    assert [c['idx'] for c in found['regressed']] == [3] and found['fixed'] == []


def test_closed_questions_are_left_out_by_default():
    rows = [_rec(0, '', 'yes', 'CLOSED')]
    base, rag, cfg = ({0: _rec(0, p, 'yes', 'CLOSED')} for p in ('no', 'no', 'yes'))
    assert find_candidates(rows, base, rag, cfg)['fixed'] == []
    assert len(find_candidates(rows, base, rag, cfg, answer_type='CLOSED')['fixed']) == 1


T = lambda token, p, start: {'token': token, 'p': p, 'start': start}          # noqa: E731
TRACE = [T('the', .9, True), T('pan', .5, True), T('cre', .4, False), T('as', .3, False), T('liver', .6, True)]


def test_words_join_pieces_by_start_mark():
    assert [w['text'] for w in words(TRACE)] == ['the', 'pancreas', 'liver']
    assert words(TRACE)[1]['index'] == [1, 2, 3]


def test_mark_words_green_for_answer_words_red_for_other_content_words():
    marks = mark_words(TRACE, answer='The pancreas', question='Where is the mass?')
    assert marks == {1: 'hit', 2: 'miss'}                         # word indexes; 'the' is a stop word, not boxed


def test_mark_words_ignores_question_words_and_template_words():
    trace = [T('according', .9, True), T('to', .9, True), T('mass', .9, True), T('liver', .9, True)]
    assert mark_words(trace, answer='kidney', question='Where is the mass?') == {3: 'miss'}


def test_reference_segments_mark_a_found_highlight_and_an_added_answer():
    plain = 'The mass is found in the pancreas head.'
    assert reference_segments(plain, plain, ['the pancreas head']) == [
        ('The mass is found in ', None), ('the pancreas head', 'highlight'), ('.', None)]
    added = plain + ' Frontal and occipital.'
    assert reference_segments(plain, added, ['Frontal and occipital']) == [(plain, None), (' Frontal and occipital.', 'added')]
    assert reference_segments('No match here.', 'No match here.', ['absent']) == [('No match here.', None)]


def test_spans_join_neighbouring_pieces_of_one_kind_and_keep_stop_words_between():
    trace = [T('the', .9, True), T('pan', .5, True), T('cre', .4, False), T('as', .3, False), T('of', .3, True),
             T('the', .3, True), T('head', .3, True), T('liver', .3, True)]
    marks = mark_words(trace, answer='pancreas head', question='Where?')
    assert spans(trace, marks) == [('hit', 1, 6), ('miss', 7, 7)]          # piece ranges, inclusive; 'of the' is absorbed
    assert spans(trace, {}) == []


def test_plot_writes_a_png():
    examples = [{'idx': 0, 'question': 'Where is the mass?', 'answer': 'the pancreatic head',
                 'reference_plain': 'The mass is found in the pancreas head.', 'reference': 'The mass is found in the pancreas head.',
                 'highlights': ['the pancreas head'],
                 'dataset': 'vqarad', 'image': Image.new('RGB', (40, 40)),
                 'columns': {'baseline': TRACE, 'rag': TRACE, 'expert_cfg_gt': TRACE}}]
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / 'fig.png'
        plot_figure(examples, out)
        assert out.stat().st_size > 1000


def test_plot_takes_several_trace_files_in_order():
    a = build_parser().parse_args(['plot', '--trace', 'a.json', 'b.json', '--output', 'f.png'])
    assert a.trace == ['a.json', 'b.json']


def test_plot_needs_examples():
    with raises(ValueError):
        plot_figure([], 'x.png')


if __name__ == '__main__':
    run(globals())
