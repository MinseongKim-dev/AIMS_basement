"""Token-probability figure of the paper (Figure: Med-Phi3.5V output / w/ RAG / w/ Expert-CFG), from our runs.

  python -m phi35cfg.figure_tokens candidates --dataset vqarad --baseline test_predictions.json \\
      --rag rag100.jsonl --cfg-gt expert_cfg5_gt.jsonl           # lists the questions worth showing
  python -m phi35cfg.figure_tokens trace --dataset vqarad --image-root IMAGES --base-dir BASE --adapter ADAPTER \\
      --retrieval rag.json --idx 12 40 77 --output trace_vqarad.json          # GPU: three decodings per question
  python -m phi35cfg.figure_tokens plot --trace trace_vqarad.json trace_slake.json --image-root IMAGES \
      --data-root SLAKE --output figure.png          # several runs (datasets) in one figure

Layout and colours follow the paper figure (YlGnBu, dark = high probability, 0.2 - 0.9).
Cell colour = probability of the generated token under the distribution that chose it (guided for Expert-CFG).
Boxes are automatic: green = a word of the ground-truth answer, red = another content word of the output
(words of the question and of the usual answer template are not boxed).
The Expert-CFG column is the relaxed row (the ground-truth answer is the annotation): a qualitative example only.
"""
import argparse
import json
import re
from pathlib import Path

from . import generation
from . import model as model_lib
from .data import DATASETS, check_records, load_split, read_predictions
from .retrieval import gt_annotation, load_retrieval
from common import vqa_scoring as vs

COLUMNS = (('baseline', 'Med-Phi3.5V Original Output'), ('rag', 'w/ RAG'), ('expert_cfg_gt', 'w/ Expert-CFG'))
STOP = frozenset('a an the of in on at to is are was were be been it its this that these those and or by for with as from '
                 'there which what where who how does do did has have according information provided reference text '
                 'image picture shows shown mentioned located found can seen appears'.split())
FIG_WIDTH = 22          # inches: wide cells keep a fixed font size readable
TOKEN_FONT, TEXT_FONT = 11, 10
CELL_ASPECT = .45       # cell height / width: the grid keeps this shape however tall the example row is
HIGHLIGHT, ADDED = '#c08ab0', '#e3a52a'      # expert highlights the reference / manually adds text
HIT, MISS = '#1fbf3f', '#e02020'



def find_candidates(rows, base, rag, cfg_gt, answer_type='OPEN'):
    """Selected questions (those in cfg_gt) of one answer type, by outcome of the three rows (original scoring).
    fixed (longest output first): baseline and RAG fully wrong, Expert-CFG fully right. regressed: RAG fully right, Expert-CFG fully wrong."""
    out = {'fixed': [], 'regressed': []}
    for r in rows:
        i = r['idx']
        if r['answer_type'] != answer_type or i not in cfg_gt or i not in base or i not in rag:
            continue
        s = [vs.score_phi({**r, 'prediction': x[i]['prediction']}) for x in (base, rag, cfg_gt)]
        item = {'idx': i, 'question': r['question'], 'answer': r['answer'], 'baseline': base[i]['prediction'],
                'rag': rag[i]['prediction'], 'expert_cfg': cfg_gt[i]['prediction']}
        item['words'] = max(len(item[k].split()) for k in ('baseline', 'rag', 'expert_cfg'))
        if s[0] == 0 and s[1] == 0 and s[2] == 1:
            out['fixed'].append(item)
        elif s[1] == 1 and s[2] == 0:
            out['regressed'].append(item)
    out['fixed'].sort(key=lambda c: -c['words'])          # longer outputs show more tokens; ties keep the question order
    return out


def words(trace):
    """Group the word pieces of a trace: [{'text', 'index': [piece positions]}]."""
    out = []
    for i, t in enumerate(trace):
        if t.get('start', True) or not out:
            out.append({'text': '', 'index': []})
        out[-1]['text'] += t['token']
        out[-1]['index'].append(i)
    return out


def same_word(a, b):
    """Equal words, or word forms sharing a long prefix (pancreas ~ pancreatic, lung ~ lungs)."""
    if a == b:
        return True
    short = min(len(a), len(b))
    if short < 4:
        return False
    common = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), short)
    return common >= max(4, -(-3 * short // 4))


def mark_words(trace, answer, question):
    """{word position: 'hit' | 'miss'} for the content words of a decoding (see the module docstring)."""
    answer_words, question_words = set(vs.normalize(answer)), set(vs.normalize(question))
    marks = {}
    for k, w in enumerate(words(trace)):
        tokens = vs.normalize(w['text'])
        if not tokens or tokens[0] in STOP:
            continue
        if any(same_word(tokens[0], a) for a in answer_words):
            marks[k] = 'hit'
        elif tokens[0] not in question_words:
            marks[k] = 'miss'
    return marks


def spans(trace, marks):
    """[(kind, first piece, last piece)] boxes: neighbouring marked words of one kind form one box, and unmarked
    words between two words of the same kind (the, of ...) are absorbed, as in the paper's figure."""
    ws, out, current = words(trace), [], None
    for k, w in enumerate(ws):
        kind = marks.get(k)
        if kind is None:
            continue
        first, last = w['index'][0], w['index'][-1]
        if current and current['kind'] == kind and all(j not in marks for j in range(current['word'] + 1, k)):
            current['last'], current['word'] = last, k
        else:
            current = {'kind': kind, 'first': first, 'last': last, 'word': k}
            out.append(current)
    return [(c['kind'], c['first'], c['last']) for c in out]


def reference_segments(plain, annotated, highlights):
    """[(text, None | 'highlight' | 'added')]: highlight = the expert marks existing reference text,
    added = the expert appended text (the annotated reference is longer than the retrieved one)."""
    if annotated != plain and annotated.startswith(plain):
        return [(plain, None), (annotated[len(plain):], 'added')]
    marks = []
    for h in highlights:
        found = re.search(re.escape(h.strip()), plain, flags=re.I) if h and h.strip() else None
        if found:
            marks.append((found.start(), found.end()))
    segments, pos = [], 0
    for start, end in sorted(marks):
        if start < pos:
            continue
        if start > pos:
            segments.append((plain[pos:start], None))
        segments.append((plain[start:end], 'highlight'))
        pos = end
    if pos < len(plain):
        segments.append((plain[pos:], None))
    return segments


def shorten_segments(segments, max_words=36):
    """A long reference (a concatenated train QA document) cut to about max_words words around the expert text,
    with an ellipsis where text was dropped."""
    flat = [(w, style) for text, style in segments for w in text.split()]
    n = len(flat)
    if n <= max_words:
        return segments
    marked = [i for i, (_, style) in enumerate(flat) if style]
    if marked:
        lo, hi = marked[0], marked[-1]
        spare = max(max_words - (hi - lo + 1), 0)
        start = max(0, lo - spare * 2 // 3)
        end = min(n, hi + 1 + (spare - (lo - start)))
        start = max(0, end - max_words)
    else:
        start, end = 0, max_words
    out = [('…', None)] if start > 0 else []
    for w, style in flat[start:end]:
        if out and out[-1][1] == style and out[-1][0] != '…':
            out[-1] = (out[-1][0] + ' ' + w, style)
        else:
            out.append((w, style))
    if end < n:
        out.append(('…', None))
    return out


def _box_polygon(first, last, per_row):
    """Outline of the cells first..last of a grid that wraps every per_row cells."""
    r0, c0 = divmod(first, per_row)
    r1, c1 = divmod(last, per_row)
    if r0 == r1:
        return [(c0, r0), (c1 + 1, r0), (c1 + 1, r0 + 1), (c0, r0 + 1)]
    return [(c0, r0), (per_row, r0), (per_row, r1), (c1 + 1, r1), (c1 + 1, r1 + 1), (0, r1 + 1), (0, r0 + 1), (c0, r0 + 1)]


def token_label(token):
    """The text of a token cell; a token of only spaces is shown as a visible mark."""
    return token if token.strip() else '␣'


def sentence_question(question):
    """The question with a request for one complete sentence (the illustrative --sentence decoding)."""
    return f'{question} Answer in one complete sentence.'


def footnote(examples):
    note = 'Expert-CFG column: relaxed row (the test answer is the annotation). Qualitative example.'
    if any(e.get('teacher_forced') for e in examples):
        note += ' Token probabilities are teacher-forced on the evaluated outputs.'
    if any(e.get('base_only') for e in examples):
        note += ' Outputs of the base model without the fine-tuned adapter.'
    if any(e.get('sentence') for e in examples):
        note += ' Sentence-prompt decoding ("Answer in one complete sentence."): illustrative, not the evaluated outputs.'
    return note


def _draw_tokens(ax, trace, marks, cmap, per_row):
    from matplotlib.patches import Polygon, Rectangle
    n_rows = max(1, -(-len(trace) // per_row))
    ax.set_xlim(0, per_row)
    ax.set_ylim(n_rows, 0)
    ax.axis('off')
    ax.set_aspect(CELL_ASPECT, adjustable='box', anchor='N')
    for i, t in enumerate(trace):
        r, c = divmod(i, per_row)
        ax.add_patch(Rectangle((c, r), 1, 1, facecolor=cmap((t['p'] - .2) / .7), edgecolor='white', linewidth=.8))
        ax.text(c + .5, r + .5, token_label(t['token']), ha='center', va='center', fontsize=TOKEN_FONT,
                color='white' if t['p'] > .62 else 'black')
    for kind, first, last in spans(trace, marks):
        ax.add_patch(Polygon(_box_polygon(first, last, per_row), closed=True, fill=False, linewidth=2.6,
                             edgecolor=HIT if kind == 'hit' else MISS, joinstyle='round', zorder=5))


def _flow(ax, paragraphs, fontsize=TEXT_FONT):
    """Wrapped text with bold labels and coloured backgrounds, drawn in pixel units of the axes.
    paragraphs: [[(text, style)]], style in None / 'label' / 'highlight' / 'added'."""
    from matplotlib.patches import Rectangle
    fig = ax.figure
    box = ax.get_window_extent()
    ax.set_xlim(0, box.width)
    ax.set_ylim(box.height, 0)
    ax.axis('off')
    renderer = fig.canvas.get_renderer()
    line = fontsize * fig.dpi / 72 * 1.45
    space = fontsize * fig.dpi / 72 * 0.3
    colour = {'highlight': HIGHLIGHT, 'added': ADDED}
    x = y = 0.0
    for paragraph in paragraphs:
        for text, style in paragraph:
            for word in text.split():
                t = ax.text(0, 0, word, fontsize=fontsize, va='top', fontweight='bold' if style == 'label' else 'normal')
                w = t.get_window_extent(renderer).width
                if x > 0 and x + w > box.width:
                    x, y = 0.0, y + line
                t.set_position((x, y))
                if style in colour:
                    ax.add_patch(Rectangle((x - space / 2, y - 1), w + space, line * .92, facecolor=colour[style],
                                           edgecolor='none', zorder=0))
                x += w + space
        x, y = 0.0, y + line * 1.25


def _text_paragraphs(e):
    return [[('Question:', 'label'), (e['question'], None)], [('GT:', 'label'), (str(e['answer']), None)],
            [('Reference:', 'label'),
             *shorten_segments(reference_segments(e.get('reference_plain', e['reference']), e['reference'],
                                                 e.get('highlights', [])))]]


def _per_row(e):
    """Cells per grid row: few cells (short answers) are drawn larger."""
    longest = max(len(e['columns'][k]) for k, _ in COLUMNS)
    return 5 if longest > 40 else 4 if longest > 12 else 3


def plot_figure(examples, output, dpi=160):
    """Paper layout: Input Image | question, GT, reference | three token grids | colour bar, legend below."""
    if not examples:
        raise ValueError('no examples to draw')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import cm
    cmap = matplotlib.colormaps['YlGnBu']
    n = len(examples)
    heights = []
    for e in examples:
        rows = max(-(-len(e['columns'][k]) // _per_row(e)) for k, _ in COLUMNS)
        chars = sum(len(str(e[k])) for k in ('question', 'answer')) + min(len(str(e['reference'])), 260)
        cell_h = CELL_ASPECT * FIG_WIDTH * .925 * 320 / 1565 / _per_row(e)         # inches of one token row
        heights.append(max(2.0, rows * cell_h + .5, chars / 50 * .19 + 1.0))
    fig = plt.figure(figsize=(FIG_WIDTH, sum(heights) + 1.3), dpi=dpi)
    grid = fig.add_gridspec(n, 5, width_ratios=[245, 222, 320, 320, 320], height_ratios=heights,
                            left=.01, right=.935, top=1 - .5 / (sum(heights) + 1.3), bottom=.8 / (sum(heights) + 1.3),
                            wspace=.03, hspace=.1)
    flows = []
    for r, e in enumerate(examples):
        ax = fig.add_subplot(grid[r, 0])
        ax.imshow(e['image'].convert('RGB'))
        ax.axis('off')
        if r == 0:
            ax.set_title('Input Image', fontsize=10, fontweight='bold')
        flows.append((fig.add_subplot(grid[r, 1]), e))
        for c, (key, title) in enumerate(COLUMNS):
            ax = fig.add_subplot(grid[r, 2 + c])
            if r == 0:
                ax.set_title(title, fontsize=10, fontweight='bold')
            _draw_tokens(ax, e['columns'][key], mark_words(e['columns'][key], e['answer'], e['question']), cmap,
                         _per_row(e))
    for ax, e in flows:                       # after the layout is fixed, so the pixel size of each axes is known
        _flow(ax, _text_paragraphs(e))
    cax = fig.add_axes([.955, .3, .008, .4])
    bar = fig.colorbar(cm.ScalarMappable(norm=matplotlib.colors.Normalize(.2, .9), cmap=cmap), cax=cax,
                       ticks=[.2, .4, .6, .8])
    bar.ax.tick_params(labelsize=9)
    legend = fig.add_axes([.01, .005, .6, .5 / (sum(heights) + 1.3) * 1.3])
    legend.set_xlim(0, 1)
    legend.set_ylim(0, 1)
    legend.axis('off')
    for y, colour, label in ((.72, HIGHLIGHT, 'Expert highlights the reference text'),
                             (.2, ADDED, 'Expert manually adds additional text')):
        legend.text(0, y, label, fontsize=TEXT_FONT + 1, va='center', fontweight='bold', color='black',
                    bbox={'facecolor': colour, 'edgecolor': 'none', 'pad': 3})
    fig.text(.99, .004, footnote(examples), fontsize=7, ha='right', va='bottom', color='#666666')
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('candidates', 'trace', 'plot'):
        s = sub.add_parser(name)
        s.add_argument('--dataset', choices=DATASETS)
        s.add_argument('--image-root')
        s.add_argument('--data-root')
        if name == 'candidates':
            s.add_argument('--baseline', required=True)
            s.add_argument('--rag', required=True, help='rag100 run (jsonl)')
            s.add_argument('--cfg-gt', required=True, help='expert_cfg_gt run (jsonl)')
            s.add_argument('--answer-type', default='OPEN', choices=('OPEN', 'CLOSED'))
            s.add_argument('--limit', type=int, default=30)
        if name == 'trace':
            s.add_argument('--base-dir', required=True)
            s.add_argument('--adapter')
            s.add_argument('--base-only', action='store_true',
                           help='the base model without the adapter (illustrative; not the evaluated outputs)')
            s.add_argument('--retrieval', required=True)
            s.add_argument('--idx', type=int, nargs='+', required=True)
            s.add_argument('--output', required=True)
            s.add_argument('--compare', nargs='+', metavar='COLUMN=FILE',
                           help='evaluated predictions to reproduce, e.g. baseline=test_predictions.json '
                                'rag=rag100.jsonl expert_cfg_gt=expert_cfg5_gt.jsonl; a column that differs means '
                                'this run does not behave like the evaluation')
            s.add_argument('--teacher-force', action='store_true',
                           help='draw the evaluated outputs (needs --compare for all three columns): the token '
                                'probabilities are computed on them instead of decoding again')
            s.add_argument('--sentence', action='store_true',
                           help='ask for one complete sentence (illustrative; not the evaluated decoding)')
        if name == 'plot':
            s.add_argument('--trace', nargs='+', required=True, help='one or more trace files, drawn in this order')
            s.add_argument('--output', required=True)
    return p


def _candidates(a):
    rows, _ = load_split(a.dataset, 'test', a.image_root, a.data_root, check_images=False)
    found = find_candidates(rows, read_predictions(a.baseline), read_predictions(a.rag), read_predictions(a.cfg_gt),
                            a.answer_type)
    for kind, label in (('fixed', 'baseline and RAG wrong -> Expert-CFG right, longest output first'), ('regressed', 'RAG right -> Expert-CFG wrong')):
        print(f'\n[{kind}] {label}: {len(found[kind])}')
        for c in found[kind][:a.limit]:
            print(f'  idx {c["idx"]:4d} | {c["words"]:2d}w | Q: {c["question"][:60]} | GT: {c["answer"][:30]} | base: {c["baseline"][:30]}'
                  f' | rag: {c["rag"][:30]} | cfg: {c["expert_cfg"][:30]}')


def _trace(a):
    rows, images = load_split(a.dataset, 'test', a.image_root, a.data_root)
    retrieval = load_retrieval(a.retrieval, rows)
    released = {}
    for item in a.compare or []:
        column, _, path = item.partition('=')
        if column not in dict(COLUMNS) or not path:
            raise SystemExit(f'--compare takes COLUMN=FILE with COLUMN in {[c for c, _ in COLUMNS]}, got {item!r}')
        released[column] = read_predictions(path)
        check_records(rows, released[column], Path(path).name)
    if a.teacher_force and (a.sentence or set(released) != {k for k, _ in COLUMNS}):
        raise SystemExit('--teacher-force needs --compare for baseline, rag and expert_cfg_gt, and excludes --sentence')
    if a.base_only == bool(a.adapter):
        raise SystemExit('give --adapter, or --base-only for the base model without an adapter')
    if a.base_only and (a.teacher_force or released):
        raise SystemExit('--base-only cannot reproduce or force the evaluated outputs: they come from the adapter')
    model, processor, meta = model_lib.load(a.base_dir, None if a.base_only else a.adapter)
    print('Runtime:', json.dumps({k: meta.get(k) for k in ('gpu', 'precision', 'attn', 'num_crops', 'versions')}), flush=True)
    cfg, out = generation.CFGConfig(), []
    for i in a.idx:
        r, ref = rows[i], retrieval[i]['reference']
        gt_ref, highlights = gt_annotation(r['answer'], r['answer_type'], ref, retrieval[i]['file_highlights'])
        from PIL import Image
        with Image.open(Path(images) / r['image']) as im:
            image = im.convert('RGB')
        asked = sentence_question(r['question']) if a.sentence else r['question']
        run = lambda *args: generation.generate(model, processor, image, asked, *args, return_trace=True)  # noqa: E731
        if a.teacher_force:
            force = lambda pred, *args: {'prediction': pred, 'trace': generation.teacher_forced_trace(  # noqa: E731
                model, processor, image, asked, pred, *args)}
            given = {k: released[k][i]['prediction'] for k, _ in COLUMNS}
            results = {'baseline': force(given['baseline']), 'rag': force(given['rag'], ref),
                       'expert_cfg_gt': force(given['expert_cfg_gt'], gt_ref, highlights, cfg)}
        else:
            results = {'baseline': run(), 'rag': run(ref), 'expert_cfg_gt': run(gt_ref, highlights, cfg)}
        scores = {k: vs.score_phi({**r, 'prediction': v['prediction']}) for k, v in results.items()}
        matches = {k: None for k, _ in COLUMNS}
        for k, records in released.items():
            if a.sentence or a.teacher_force or i not in records:                     # sentence decoding is not the evaluated one
                continue
            matches[k] = results[k]['prediction'] == records[i]['prediction']
            if not matches[k]:
                print(f'WARNING idx {i} {k}: gave {results[k]["prediction"]!r} but the evaluated prediction is '
                      f'{records[i]["prediction"]!r}: this run does not behave like the evaluation '
                      f'(environment: GPU, library versions, adapter); do not draw it', flush=True)
        top_choice = {k: sum(t.get('greedy', True) for t in v['trace']) / len(v['trace']) for k, v in results.items()}
        if a.teacher_force:
            for k, share in top_choice.items():
                if share < 1:
                    diff = ', '.join(f'{t["token"]!r}->{t["top"]!r}' for t in results[k]['trace'] if not t.get('greedy', True))
                    print(f'WARNING idx {i} {k}: only {share:.0%} of the evaluated tokens are the top choice of this runtime '
                          f'(numerical drift between the evaluation and this run); the probabilities are still those of '
                          f'the evaluated output. given->top: {diff}', flush=True)
        ended = {k: v['trace'][-1]['token'] == generation.END_TOKEN for k, v in results.items()}
        for k in [k for k, done in ended.items() if not done]:
            print(f'WARNING idx {i} {k}: the output did not end (hit the length limit): often a degenerate decoding, '
                  f'check the prediction before drawing it', flush=True)
        out.append({'idx': i, 'dataset': a.dataset, 'image': r['image'], 'question': r['question'],
                    'answer': r['answer'], 'reference_plain': ref, 'reference': gt_ref, 'highlights': highlights,
                    'sentence': a.sentence, 'base_only': a.base_only, 'predictions': {k: v['prediction'] for k, v in results.items()},
                    'scores': scores, 'ended': ended, 'matches_evaluated': matches, 'teacher_forced': a.teacher_force, 'top_choice': top_choice, 'columns': {k: v['trace'] for k, v in results.items()}})
        print(f'idx {i}: {r["question"][:60]} | scores {scores}', flush=True)
        print('  predictions: ' + ' | '.join(f'{k}: {v["prediction"][:70]!r}' for k, v in results.items()), flush=True)
    Path(a.output).write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    print('Trace:', a.output)


def _plot(a):
    from PIL import Image
    examples = [e for path in a.trace for e in json.loads(Path(path).read_text(encoding='utf-8'))]
    for e in examples:
        _, images = load_split(e['dataset'], 'test', a.image_root, a.data_root, check_images=False)
        e['image'] = Image.open(Path(images) / e['image'])
    plot_figure(examples, a.output)
    print('Figure:', a.output)


def main(argv=None):
    a = build_parser().parse_args(argv)
    {'candidates': _candidates, 'trace': _trace, 'plot': _plot}[a.cmd](a)


if __name__ == '__main__':
    main()
