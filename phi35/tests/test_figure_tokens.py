"""Candidate choice, word marking and the token figure (CPU). Run: python phi35/tests/test_figure_tokens.py"""
import contextlib
import io
import json
import tempfile
from pathlib import Path

from PIL import Image

import _fakes as F
from _util import raises, run

from phi35cfg import figure_tokens as ft  # noqa: E402
from phi35cfg.figure_tokens import (build_parser, find_candidates, mark_words, plot_figure, footnote, reference_segments, sentence_question, shorten_segments, spans,  # noqa: E402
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


def test_fixed_candidates_are_listed_longest_output_first():
    rows = [_rec(i, '', 'a b c') for i in range(3)]
    base = {i: _rec(i, 'x', 'a b c') for i in range(3)}
    rag = {i: _rec(i, 'y', 'a b c') for i in range(3)}
    cfg = {0: _rec(0, 'a b c', 'a b c'), 1: _rec(1, 'c b a b', 'a b c'), 2: _rec(2, 'b c a', 'a b c')}
    found = find_candidates(rows, base, rag, cfg)['fixed']
    assert [c['idx'] for c in found] == [1, 0, 2] and found[0]['words'] == 4     # ties keep the question order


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


def test_mark_words_matches_word_forms_of_the_answer():
    trace = [T('pan', .9, True), T('cre', .9, False), T('atic', .9, False), T('lungs', .9, True), T('cat', .9, True)]
    marks = mark_words(trace, answer='pancreas lung', question='Where?')
    assert marks == {0: 'hit', 1: 'hit', 2: 'miss'}              # pancreatic ~ pancreas, lungs ~ lung, cat is not a hit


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


def test_shorten_keeps_short_references_and_the_marked_text_of_long_ones():
    short = [('a b c', None), ('d', 'highlight')]
    assert shorten_segments(short, max_words=10) == short
    long = [(' '.join(f'w{i}' for i in range(60)), None), ('cavum vergae', 'highlight'), ('.', None)]
    out = shorten_segments(long, max_words=20)
    text = ' '.join(t for t, _ in out)
    assert text.startswith('…') and ('cavum vergae', 'highlight') in out
    assert len(text.split()) <= 22 and 'w0' not in text.split()


def test_shorten_without_marked_text_keeps_the_start():
    out = shorten_segments([(' '.join(f'w{i}' for i in range(60)), None)], max_words=10)
    assert [t for t, _ in out] == ['w0 w1 w2 w3 w4 w5 w6 w7 w8 w9', '…']


def test_sentence_question_asks_for_one_sentence_and_keeps_the_question():
    q = sentence_question('Where is the mass?')
    assert q.startswith('Where is the mass?') and 'sentence' in q and q != 'Where is the mass?'


def test_footnote_names_the_relaxed_row_and_the_sentence_prompt():
    plain = footnote([{'sentence': False}])
    assert 'relaxed' in plain and 'sentence' not in plain
    marked = footnote([{'sentence': False}, {'sentence': True}])
    assert 'relaxed' in marked and 'sentence' in marked and 'not the evaluated' in marked


def _trace_run(sentence, script=(2, 3, F.END), released=None, teacher=False, base_only=False, loaded=None):
    """released: {column: prediction written to a file the way the evaluation does}."""
    proc, model = F.Processor(), F.Model(script=script)
    with tempfile.TemporaryDirectory() as d:
        Image.new('RGB', (4, 4)).save(Path(d) / 'a.jpg')
        rows = [{'idx': 0, 'image': 'a.jpg', 'question': 'Where is the mass?', 'answer': 'a b', 'answer_type': 'OPEN'}]
        saved = (ft.load_split, ft.load_retrieval, ft.model_lib.load)
        ft.load_split = lambda *args, **kw: (rows, d)
        ft.load_retrieval = lambda *args: [{'reference': 'ref text', 'file_highlights': ['finding']}]
        ft.model_lib.load = lambda *args: (loaded.append(args) if loaded is not None else None, (model, proc, {}))[1]
        try:
            out = Path(d) / 'trace.json'
            compare = []
            for column, prediction in (released or {}).items():
                path = Path(d) / f'{column}.jsonl'
                path.write_text(json.dumps({**rows[0], 'prediction': prediction}) + chr(10), encoding='utf-8')
                compare.append(f'{column}={path}')
            argv = ['trace', '--dataset', 'vqarad', '--image-root', d, '--base-dir', 'b'] + (['--base-only'] if base_only else ['--adapter', 'a']) + [
                    '--retrieval', 'r', '--idx', '0', '--output', str(out)] + (['--sentence'] if sentence else []) + (['--teacher-force'] if teacher else []) \
                + (['--compare'] + compare if compare else [])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ft.main(argv)
            return json.loads(out.read_text(encoding='utf-8')), proc, buf.getvalue()
        finally:
            ft.load_split, ft.load_retrieval, ft.model_lib.load = saved


def test_footnote_names_the_base_model_without_adapter():
    assert 'base model' in footnote([{'sentence': True, 'base_only': True}])
    assert 'base model' not in footnote([{'sentence': True}])


def test_trace_base_only_loads_no_adapter_and_marks_the_example():
    loaded = []
    (e,), _, _ = _trace_run(sentence=True, base_only=True, loaded=loaded)
    assert loaded == [('b', None)] and e['base_only'] is True
    loaded.clear()
    (e,), _, _ = _trace_run(sentence=False, loaded=loaded)
    assert loaded == [('b', 'a')] and e['base_only'] is False


def test_trace_base_only_cannot_reproduce_or_force_the_evaluated_outputs():
    for kw in ({'teacher': True, 'released': {'baseline': 'a b', 'rag': 'a b', 'expert_cfg_gt': 'a b'}},
               {'released': {'baseline': 'a b'}}):
        try:
            _trace_run(sentence=False, base_only=True, **kw)
        except SystemExit as err:
            assert 'adapter' in str(err)
        else:
            raise AssertionError('expected SystemExit')


def test_trace_saves_three_columns_with_scores_and_the_asked_question():
    (e,), proc, log = _trace_run(sentence=False)
    assert set(e['columns']) == {'baseline', 'rag', 'expert_cfg_gt'} and e['sentence'] is False
    assert e['predictions']['baseline'] == 'a b' and e['scores'] == {'baseline': 1.0, 'rag': 1.0, 'expert_cfg_gt': 1.0}
    assert e['columns']['baseline'][-1]['token'] == '<|end|>' and e['reference'].startswith('ref text')
    assert all('sentence' not in call[0] for call in proc.calls)


def test_trace_sentence_flag_changes_only_the_model_input():
    (e,), proc, log = _trace_run(sentence=True)
    assert e['sentence'] is True and e['question'] == 'Where is the mass?'        # the figure shows the original question
    assert all('complete sentence' in call[0] for call in proc.calls) and len(proc.calls) == 3


def test_trace_flags_an_output_that_never_ends():
    (e,), _, log = _trace_run(sentence=True, script=(2, 3))            # keeps repeating the last token: no stop token
    assert e['ended'] == {'baseline': False, 'rag': False, 'expert_cfg_gt': False}
    assert 'WARNING' in log and 'did not end' in log
    (e,), _, log = _trace_run(sentence=False)
    assert all(e['ended'].values()) and 'WARNING' not in log


def test_trace_compares_each_column_with_its_evaluated_prediction():
    (e,), _, log = _trace_run(sentence=False, released={'baseline': 'a b', 'rag': 'a b', 'expert_cfg_gt': 'a b'})
    assert e['matches_evaluated'] == {'baseline': True, 'rag': True, 'expert_cfg_gt': True} and 'WARNING' not in log
    (e,), _, log = _trace_run(sentence=False, released={'baseline': 'a b', 'rag': 'something else'})
    assert e['matches_evaluated'] == {'baseline': True, 'rag': False, 'expert_cfg_gt': None}   # no file: nothing to compare
    assert 'WARNING idx 0 rag' in log and "'a b'" in log and 'something else' in log and 'environment' in log
    (e,), _, log = _trace_run(sentence=False)
    assert e['matches_evaluated'] == {'baseline': None, 'rag': None, 'expert_cfg_gt': None}


ALL = {'baseline': 'a b', 'rag': 'a b', 'expert_cfg_gt': 'a b'}


def test_teacher_force_draws_the_evaluated_outputs_even_when_decoding_would_differ():
    (e,), _, log = _trace_run(sentence=False, script=(3, 2, F.END), released=ALL, teacher=True)   # free decoding: 'b a'
    assert e['teacher_forced'] is True and e['predictions'] == ALL
    assert [t['token'] for t in e['columns']['baseline']] == ['a', 'b', '<|end|>']
    assert all(abs(v - 1 / 3) < 1e-9 for v in e['top_choice'].values())        # only the stop token is what it would choose
    assert 'WARNING idx 0 baseline' in log and 'top choice' in log and 'evaluated prediction is' not in log


def test_teacher_force_needs_every_column_and_excludes_sentence():
    for kwargs in (dict(released=None), dict(released={'baseline': 'a b'})):
        with raises(SystemExit):
            _trace_run(sentence=False, teacher=True, **kwargs)
    with raises(SystemExit):
        _trace_run(sentence=True, released=ALL, teacher=True)


def test_footnote_mentions_teacher_forcing():
    assert 'teacher-forced' in footnote([{'teacher_forced': True}]) and 'teacher-forced' not in footnote([{}])


def test_trace_log_shows_the_predictions():
    _, _, log = _trace_run(sentence=False)
    assert "baseline: 'a b'" in log and "expert_cfg_gt: 'a b'" in log


def test_empty_token_is_drawn_as_a_visible_mark():
    assert ft.token_label('') == '␣' and ft.token_label('the') == 'the'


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
