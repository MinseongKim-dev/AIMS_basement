"""phi3/Phi3V_combined_RAG_CFG.ipynb 를 만든다:  python phi3/make_combined_notebook.py

- VQA-RAD 베이스라인 = Phi3V_teamproto_colab.ipynb 의 설정 (팀 공통 분할, 10 epoch, epoch 2·4·6·8·10 저장,
  val overall 최고 · 동점이면 이른 epoch, warmup 0.03 / weight decay 0 / grad clip 1.0)
  VQARAD_REGULARIZE=True (기본) 면 과적합 완화: lr 5e-5, 5 epoch 매 epoch 저장, wd 0.05, LoRA dropout 0.05, warmup 0.1
- SLAKE 베이스라인 = Phi3V_baseline_A100.ipynb 의 설정 (영어 공식 분할, 10 epoch, 매 epoch 저장 · 최근 2개 보존,
  남은 체크포인트 중 val overall 최고 · 동점이면 뒤 epoch, warmup / weight decay / grad clip = 저자 training_args.bin)
- RAG · Expert-RAG · Expert-CFG = phi35/02_Expert_CFG_RAG_comparison.ipynb 의 통일 정의(v2) 행 구성
  (검색 파일 peir,roco,trainqa + union, 식 4 게이팅 5%, 하이라이트 · 정답 주입 규칙, 원본 채점, 쌍 부트스트랩)

코드는 레포의 현재 파일(phi3/phi3cfg/*.py, common/*.py, phi3/ragcfg_stage.py)을 %%writefile 셀로 넣는다
(레포가 비공개라 Colab 에서 clone 하지 않는다). 코드를 고친 뒤에는 이 스크립트를 다시 실행해 노트북을 갱신한다.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = '/content/phi3_combined_code'
CELLS = []


def md(s):
    CELLS.append({'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(keepends=True)})


def code(s):
    CELLS.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
                  'source': s.strip('\n').splitlines(keepends=True)})


def embed(src, dest):
    text = Path(src).read_text(encoding='utf-8').replace('\r\n', '\n')
    code(f'%%writefile {CODE}/{dest}\n' + text.rstrip('\n') + '\n')


# ═══════════════════════════════ 0. 소개 ═══════════════════════════════
md(r'''
# Phi3V-Med: 베이스라인(VQA-RAD = teamproto, SLAKE = A100) + RAG · Expert-CFG (Phi-3.5V 방식)

이 노트북은 세 노트북의 방식을 하나로 합쳤다. **설정은 출처 노트북에서 그대로 옮겼고 test 결과를 보고 바꾸지 않는다.**

| 단계 | 출처 | 내용 |
|---|---|---|
| VQA-RAD 베이스라인 | `phi3/Phi3V_teamproto_colab.ipynb` | 팀 공통 분할 train 2,749 / val 315 / test 451. 10 epoch, epoch 2·4·6·8·10 저장 → **val overall 최고(동점이면 이른 epoch)** → test 1회. warmup 0.03, weight decay 0, grad clip 1.0. **기본은 과적합 완화 설정(`VQARAD_REGULARIZE=True`, 논문 설정 아님)**: lr 5e-5, 5 epoch(매 epoch 저장), weight decay 0.05, LoRA dropout 0.05, warmup 0.1, 결과는 `work_vqarad_reg` |
| SLAKE 베이스라인 | `phi3/Phi3V_baseline_A100.ipynb` | `BoKelvin/SLAKE` 영어 공식 분할(train 4,918 / val 1,053 / test 1,061). 10 epoch, 매 epoch 저장 · 최근 2개 보존 → 남은 체크포인트 중 **val overall 최고(동점이면 뒤 epoch)** → test 1회. warmup · weight decay · grad clip = 저자 어댑터 `training_args.bin` |
| RAG · Expert-RAG · Expert-CFG | `phi35/02_Expert_CFG_RAG_comparison.ipynb` (통일 정의 v2, `phi35/reports/RAG_CFG_results.md` 12절) | 검색 파일 `peir,roco,trainqa` + union 검색, 식 4 엔트로피 상위 5% 게이팅, 규칙 준수 / 정답 주입(규칙 완화) 하이라이트, γ = 1.3 · 1.5, 원본 채점 + 문항 쌍 부트스트랩 95% CI |

공통 (두 베이스라인 노트북과 같음): `microsoft/Phi-3-vision-128k-instruct` + `ecoxial2007/Phi-3V-Med` LoRA를 이어서 학습, r64, lr 1e-4, batch 64(1×64), cosine, bf16, 16 crops, vision 고정, greedy 64 tokens, eager attention, transformers 4.44.2.

## 실험 행 (02 노트북과 같은 구성)

| 행 | 대상 | 참조 텍스트 | 하이라이트 · 가이던스 | 규칙 |
|---|---|---|---|---|
| `baseline` | 전 문항 | 없음 | 없음 | 규칙 준수 |
| `rag100` | 전 문항 | top-1 캡션 | 없음 | 자체 검색 |
| `rag5` | 상위 5% | top-1 캡션 | 없음 | 자체 검색 |
| `expert_cfg5_g1.3`, `_g1.5` | 상위 5% | top-1 캡션 | open = 검색 파일 하이라이트, closed = 질문과 가장 많이 겹치는 캡션 문장(최대 2개). 논문 식 7·9·10 (α 0.01, β 3, δ = log β + 2) | 규칙 준수 (정답 미사용) |
| `expert_rag5_inject` | 상위 5% | top-1 캡션 + open은 정답(캡션에 없으면 덧붙임) | 없음 | **규칙 완화 (논문 5.2절 방식 모사)** |
| `expert_cfg5_inject_g1.3`, `_g1.5` | 상위 5% | 위와 같음 | open = 정답 문자열, closed = 검색 파일 n-gram 하이라이트 + 식 7·9·10 | **규칙 완화** |

상위 5% 행에서 나머지 95% 문항은 베이스라인 예측을 그대로 쓴다. 규칙 준수 행에서 Expert-RAG는 5% RAG와 입력이 같아서 따로 두지 않는다(02와 같음). 하이라이트가 없거나 프롬프트에서 찾지 못한 문항은 가이던스 없이 생성한다(= 같은 참조의 RAG).

## Phi-3.5V 02 노트북과 다른 점 (해석 시 주의)

- **생성 · CFG 구현은 팀원 `phi3cfg.generation`**(Phi-3V, transformers 4.44.2, eager)이다. 02는 저자 processor(`processing_phi3_v_cfg.py`) + transformers 5.x 패치 환경이었다. 식 7·9·10의 정의(α · β · δ 위치)는 같게 맞춰져 있다.
- **하이라이트 위치**: `phi3cfg`는 하이라이트 문자열이 프롬프트에 **나오는 모든 위치**(대소문자 무시)에 마스크를 건다. 02(저자 processor)는 처음 나오는 위치만이다. 질문에도 같은 단어가 있으면 질문 쪽 토큰에도 마스크가 걸린다.
- **게이팅 엔트로피**: `phi3cfg` 베이스라인이 생성하면서 기록한 식 4 엔트로피(특수 토큰 제외 평균)를 쓴다. 02의 `eq4`는 저장된 예측을 teacher forcing으로 다시 계산한 값이라 같은 정의지만 수치가 아주 약간 다를 수 있다.
- 채점(`common.vqa_scoring.score_phi`)과 하이라이트 · 정답 주입 규칙(`common.highlights`, `ragcfg_stage.py`)은 02와 같다. 부트스트랩은 행마다 seed 0으로 다시 시작한다(02는 한 rng를 이어 씀).

## 논문 Table 1 (Phi3V-Med 4.2B, open / closed / overall)

| 행 | VQA-RAD | SLAKE |
|---|---|---|
| 베이스라인 | 70.39 / 85.29 / **79.38** | 82.02 / 87.02 / **83.98** |
| w/ RAG | 66.48 / 90.07 / **80.71** | 83.41 / 87.74 / **85.11** |
| w/ 5% RAG | 68.72 / 85.29 / **78.71** | 82.33 / 87.50 / **84.35** |
| w/ 5% Expert-RAG | 71.50 / 86.03 / **80.27** | 83.25 / 88.46 / **85.29** |
| w/ 5% Expert-CFG | 75.42 / 86.03 / **81.82** | 84.96 / 88.46 / **86.33** |

## 사용법

런타임 → **A100 GPU**(bf16 필요, L4도 가능) → 위에서부터 실행. 끊기면 처음부터 다시 실행하면 Drive의 데이터 · 체크포인트 · 예측에서 이어진다.
- 1절 `DATA_ROOT` · `WORK_ROOT`를 기존 폴더로 바꾸면 이미 학습한 어댑터를 다시 쓴다. 학습 설정이 다르면 오류로 멈춘다(`run_config.json` 비교).
- RAG 단계에는 검색 파일이 필요하다. Phi-3.5V 실험이 만든 파일(`rag_vqarad_peir_roco_trainqa_v2.json`, `rag_slake_peir_roco_trainqa_v2.json`)을 `RAG_DIR`에 두면 **같은 검색 결과**로 비교된다. 없으면 `PEIR_DIR`(저자 PEIR 캡션 · 키워드 파일)을 지정해 빌더로 만든다.
''')

# ═══════════════════════════════ 1. 설정 ═══════════════════════════════
md('## 1. 설정')
code(r'''
DATASETS = ['vqa_rad', 'slake']
LR, BATCH, SEED, CROPS = 1e-4, 64, 42, 16      # 두 노트북 공통 (논문)
USE_AUTHOR_HPARAMS = True                       # SLAKE(A100 노트북 방식): warmup / weight decay / grad clip 을 저자 training_args.bin 에서

# 데이터셋별 프로토콜 — 출처 노트북 설정 그대로 (실행 전에 고정, test 결과를 보고 바꾸지 않는다)
PROTO = {
    'vqa_rad': dict(source='Phi3V_teamproto_colab', epochs=10, save_epochs='2,4,6,8,10', tie='earlier', hparams='default'),
    'slake':   dict(source='Phi3V_baseline_A100',   epochs=10, save_epochs=None,         tie='later',   hparams='author'),
}
# save_epochs None = 매 epoch 저장, 최근 2개만 보존 (phi3cfg.train 기본값) -> 남은 체크포인트(epoch 9, 10) 중 val 로 선택

# VQA-RAD 과적합 완화 (논문 설정에서 벗어남 -> 결과는 별도 폴더, 표에 'regularized'로 기록)
# 근거: 논문 설정(lr 1e-4, 10 epoch, dropout 0, wd 0)에서 train loss 가 epoch 3 에 0.03, epoch 7 이후 0.0005 (암기).
# 바꾸는 것: lr 1e-4 -> 5e-5, epoch 10 -> 5 (매 epoch 저장 -> val 로 선택), weight decay 0 -> 0.05,
#           LoRA dropout 0 -> 0.05, warmup 0.03 -> 0.1. 그대로: LoRA r64 · alpha 128, batch 64, cosine, bf16, 16 crops.
VQARAD_REGULARIZE = True   # False 면 teamproto 원래 설정 (논문 재현)
if VQARAD_REGULARIZE:
    PROTO['vqa_rad'] = dict(source='Phi3V_teamproto_colab+regularized', epochs=5, save_epochs='1,2,3,4,5',
                            tie='earlier', hparams='regularized', lr=5e-5)
REG_HP = dict(warmup=0.1, wd=0.05, clip=1.0, dropout=0.05)

LIMIT = None               # 스모크 테스트용 val/test 질문 수 (예: 5). 전체는 None
VQARAD_IMAGE_DIR = None    # Drive 에 원본 "VQA_RAD Image Folder" 가 있으면 경로. None 이면 HF mirror 에서 원본 JPEG 복원

BASE = '/content/drive/MyDrive/phi3_combined'
DATA_ROOT = {'vqa_rad': f'{BASE}/data', 'slake': f'{BASE}/data'}   # 데이터: <DATA_ROOT>/<ds>/{train,validation,test}.jsonl, images/
WORK_ROOT = {'vqa_rad': f'{BASE}/work', 'slake': f'{BASE}/work'}   # 결과: <WORK_ROOT>/lora_<ds>/ (어댑터), <WORK_ROOT>/<ds>/ (예측)
if VQARAD_REGULARIZE:
    WORK_ROOT['vqa_rad'] = f'{BASE}/work_vqarad_reg'                # 논문 설정 결과와 섞이지 않게
# 기존 결과 재사용 예: VQA-RAD = teamproto 결과 -> DATA_ROOT['vqa_rad'] = '/content/drive/MyDrive/phi3_teamproto/data', WORK_ROOT['vqa_rad'] = '/content/drive/MyDrive/phi3_teamproto/work'
#                     SLAKE = A100 결과    -> DATA_ROOT['slake'] = '/content/drive/MyDrive/phi3_baseline/data', WORK_ROOT['slake'] = '/content/drive/MyDrive/phi3_a100/work'
CODE = '/content/phi3_combined_code'

# RAG · Expert-CFG (Phi-3.5V 02 노트북 통일 정의 v2)
RAG_DATASETS = ['vqa_rad', 'slake']
RAG_DIR    = '/content/drive/MyDrive/ExpertCFG_replication'   # rag_{vqarad,slake}<RAG_SUFFIX>.json 이 있는 폴더 (Phi-3.5V 실험과 같은 파일이면 검색 결과가 같다)
RAG_SUFFIX = '_peir_roco_trainqa_v2'                           # build_rag_testjson.py --kb peir,roco,trainqa --out_suffix _v2 의 출력 이름
PEIR_DIR   = None          # 검색 파일이 없을 때만: PEIR_openai_imgid2caption.json, PEIR_openai_match_keyword.json 이 있는 폴더 (저자 배포본)
GATE_PERCENT = 5.0         # 엔트로피 상위 5% (VQA-RAD 451 -> 23, SLAKE 1,061 -> 53)
GAMMAS = (1.3, 1.5)        # 논문 Table 7 최고 1.3 / 본문 1.5 -> 둘 다 보고 (02 와 같음)
ALPHA, BETA = 0.01, 3.0    # 논문 α, β. δ = log β + 2 (phi3cfg 기본값)
RUN_RAG_ALL = True         # 전 문항 w/ RAG (가장 오래 걸림). False 면 5% 행만
''')

# ═══════════════════════════════ 2. 환경 ═══════════════════════════════
md('## 2. Drive, GPU, 패키지\nA100 노트북과 같은 설치 셀이다 (Python 3.13 Colab 의 tokenizers 처리 포함).')
code(r'''
import os, sys, shutil, torch
from google.colab import drive
drive.mount('/content/drive')
for d in ({CODE + '/phi3cfg', CODE + '/common', CODE + '/tests'} | set(DATA_ROOT.values()) | set(WORK_ROOT.values())):
    os.makedirs(d, exist_ok=True)
!nvidia-smi --query-gpu=name,memory.total --format=csv
name = torch.cuda.get_device_name(0)
assert torch.cuda.is_bf16_supported(), f'bf16 을 지원하지 않는 GPU: {name} (A100 / L4 런타임 필요)'
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
PREC = 'bf16'                  # 두 노트북 모두 A100 에서 bf16
GRAD_CKPT = GPU_GB < 70        # 80GB면 끔(빠름), 40GB A100/L4면 켬. 결과는 같고 속도만 다름
print(f'python {sys.version.split()[0]} | {name} {GPU_GB:.0f}GB | {PREC} | grad ckpt {GRAD_CKPT}')

import importlib.metadata as md, re
COMMON = ('peft==0.12.0 accelerate==0.34.2 "bitsandbytes>=0.44.1" huggingface-hub==0.25.2 '
          'datasets==2.21.0 scikit-learn pandas pyarrow')
if sys.version_info >= (3, 13):
    # transformers 4.44.2 가 요구하는 tokenizers 0.19 는 3.13 wheel 이 없다 -> 0.20 wheel + import 시 버전 검사만 완화 (A100 노트북과 같음)
    NO_PEFT = COMMON.replace('peft==0.12.0 ', '')
    !pip install -q {NO_PEFT}
    !pip install -q --no-deps peft==0.12.0 transformers==4.44.2
    !pip install -q --no-deps --only-binary=:all: "tokenizers>=0.20,<0.21"
    !pip install -q --only-binary=:all: "tokenizers>=0.20,<0.21"
    !pip install -q {COMMON}
    !pip install -q --no-deps transformers==4.44.2
    table = md.distribution('transformers').locate_file('transformers/dependency_versions_table.py')
    s = open(table).read()
    s2 = re.sub(r'"tokenizers": "tokenizers[^"]*"', '"tokenizers": "tokenizers>=0.19,<0.21"', s)
    if s2 != s:
        open(table, 'w').write(s2); print('transformers tokenizers 버전 검사 완화:', table)
    TOK_OK = lambda v: v.startswith('0.20.')
else:
    !pip install -q transformers==4.44.2 {COMMON}
    TOK_OK = lambda v: v.startswith('0.19.')

VERS = {p: md.version(p) for p in ('transformers', 'tokenizers', 'peft', 'accelerate', 'huggingface-hub')}
print(VERS)
want = {'transformers': '4.44.2', 'peft': '0.12.0', 'accelerate': '0.34.2', 'huggingface-hub': '0.25.2'}
bad = {k: (VERS[k], v) for k, v in want.items() if VERS[k] != v}
if not TOK_OK(VERS['tokenizers']): bad['tokenizers'] = VERS['tokenizers']
assert not bad, f'패키지 버전 불일치 (설치 로그 확인, 그대로 진행하면 Phi-3-V가 깨짐): {bad}'
!python -c "import transformers, tokenizers; from transformers import AutoProcessor; print('import OK', transformers.__version__, tokenizers.__version__)"
''')

# ═══════════════════════════════ 3. 코드 ═══════════════════════════════
md('## 3. 코드 파일 생성\n레포의 `phi3/phi3cfg/`, `common/`, `phi3/ragcfg_stage.py` 와 같은 내용이다 (`phi3/make_combined_notebook.py` 가 넣었다).')
for p in sorted((HERE / 'phi3cfg').glob('*.py')):
    embed(p, f'phi3cfg/{p.name}')
for name in ('__init__.py', 'vqa_scoring.py', 'gating.py', 'highlights.py', 'build_rag_testjson.py'):
    embed(ROOT / 'common' / name, f'common/{name}')
embed(HERE / 'ragcfg_stage.py', 'ragcfg_stage.py')
embed(HERE / 'tests' / 'test_ragcfg_stage.py', 'tests/test_ragcfg_stage.py')
code(r'''
os.chdir(CODE)
sys.path.insert(0, CODE)
import glob, json, re, hashlib, shlex, subprocess, numpy as np
LIM = f'--limit {LIMIT}' if LIMIT else ''
PARTIAL = '--partial' if LIMIT else ''
TAG = f'_lim{LIMIT}' if LIMIT else ''

def sh(cmd):
    """셸 명령을 실행하고 출력을 셀에 그대로 보여 준다. 실패하면 멈춘다."""
    print('$', cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, cwd=CODE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='', flush=True)
    if p.wait() != 0:
        raise RuntimeError(f'명령 실패 (exit {p.returncode}): {cmd}')

sh(f'python {CODE}/tests/test_ragcfg_stage.py')   # RAG · CFG 단계 순수 로직 검사 (CPU)
''')

# ═══════════════════════════════ 4. 저자 training_args ═══════════════════════════════
md(r'''
## 4. 저자 어댑터의 학습 설정 읽기 (SLAKE 용, A100 노트북과 같음)
pickle을 **실행하지 않고** 읽는다(모든 클래스를 빈 stub으로 바꿔 값만 꺼냄). 논문에 없는 warmup · weight decay · grad clip만 가져온다. VQA-RAD(teamproto 방식)는 쓰지 않는다.
''')
code(r'''
import io, pickle, zipfile
from huggingface_hub import hf_hub_download

class _Stub:
    def __init__(self, *a, **k): self.__dict__['_args'] = a
    def __setstate__(self, state): self.__dict__['_state'] = state
    def __repr__(self): return f'{type(self).__name__}{self._args}' if self._args else type(self).__name__

class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name): return type(name, (_Stub,), {})
    def persistent_load(self, pid): return None

def read_training_args(path):
    with open(path, 'rb') as f: raw = f.read()
    if zipfile.is_zipfile(io.BytesIO(raw)):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            raw = z.read(next(n for n in z.namelist() if n.endswith('data.pkl')))
    obj = _SafeUnpickler(io.BytesIO(raw)).load()
    state = obj.__dict__.get('_state') or {k: v for k, v in obj.__dict__.items() if not k.startswith('_')}
    return state if isinstance(state, dict) else {}

def plain(v):
    if isinstance(v, _Stub) and v._args: return plain(v._args[0])
    return v

AUTHOR = {}
try:
    st = read_training_args(hf_hub_download('ecoxial2007/Phi-3V-Med', 'training_args.bin'))
    keys = ('learning_rate', 'num_train_epochs', 'per_device_train_batch_size', 'gradient_accumulation_steps',
            'lr_scheduler_type', 'warmup_ratio', 'warmup_steps', 'weight_decay', 'max_grad_norm', 'seed')
    AUTHOR = {k: plain(st.get(k)) for k in keys if k in st}
    for k, v in AUTHOR.items(): print(f'  {k:<30} {v}')
except Exception as e:
    print('training_args.bin 읽기 실패 -> 기본값 사용:', repr(e))

def num(k, default):
    try: return float(AUTHOR[k])
    except Exception: return default
AUTHOR_HP = dict(warmup=num('warmup_ratio', 0.03) if USE_AUTHOR_HPARAMS else 0.03,
                 wd=num('weight_decay', 0.0) if USE_AUTHOR_HPARAMS else 0.0,
                 clip=num('max_grad_norm', 1.0) if USE_AUTHOR_HPARAMS else 1.0)
if USE_AUTHOR_HPARAMS and num('warmup_steps', 0) > 0 and num('warmup_ratio', 0) == 0:
    print('주의: 저자 설정은 warmup_steps 기반. downstream 스텝 수가 달라 ratio 0.03을 대신 사용')
    AUTHOR_HP['warmup'] = 0.03
DEFAULT_HP = dict(warmup=0.03, wd=0.0, clip=1.0)          # teamproto (phi3cfg.train 기본값)
HP = {ds: {'author': AUTHOR_HP, 'regularized': REG_HP}.get(PROTO[ds]['hparams'], DEFAULT_HP) for ds in DATASETS}
def lr_of(ds): return PROTO[ds].get('lr', LR)
for ds in DATASETS:
    print(f"{ds:<8} ({PROTO[ds]['source']}): lr {lr_of(ds)}, batch {BATCH}, epochs {PROTO[ds]['epochs']}, cosine, "
          f"warmup_ratio {HP[ds]['warmup']}, weight_decay {HP[ds]['wd']}, max_grad_norm {HP[ds]['clip']}, "
          f"lora_dropout {HP[ds].get('dropout', 'adapter (0.0)')}")
''')

# ═══════════════════════════════ 5. 데이터 ═══════════════════════════════
md(r'''
## 5. 데이터 (최초 1회, 이후 재사용)
- VQA-RAD: 팀 공통 분할 (`phi3cfg.vqarad_common`). 질문 · 정답 · 라벨은 팀 레포 JSON(커밋 고정, sha256 확인), 이미지는 원본 폴더 또는 HF mirror에서 원본 JPEG 복원. 라벨 JSON은 `<DATA_ROOT>/vqarad_original_labels/`에 남아 검색 파일 빌더가 쓴다.
- SLAKE: `BoKelvin/SLAKE` 영어 공식 분할 (`phi3cfg.download_data`).
''')
code(r'''
def DATA_DIR(ds): return f'{DATA_ROOT[ds]}/{ds}'
IMG = f'--image-dir "{VQARAD_IMAGE_DIR}"' if VQARAD_IMAGE_DIR else ''
if 'vqa_rad' in DATASETS:
    sh(f"python -m phi3cfg.vqarad_common --output {DATA_ROOT['vqa_rad']} {IMG} --cache-dir /content/hf_cache")
if 'slake' in DATASETS:
    sh(f"python -m phi3cfg.download_data --datasets slake --output {DATA_ROOT['slake']} --cache-dir /content/hf_cache")
EXPECT = {'vqa_rad': 'train 2749 / validation 315 / test 451 (open 179 / closed 272)',
          'slake': 'train 4918 / validation 1053 / test 1061 (open 645 / closed 416)'}
for ds in DATASETS:
    m = json.load(open(f'{DATA_DIR(ds)}/provenance.json'))
    for split, v in m['splits'].items():
        print(f"{ds:<8} {split:<10} n={v['kept']:>6}  open={v['open']:>6}  closed={v['closed']:>6}")
    print(f'         기대값: {EXPECT[ds]}')
''')

# ═══════════════════════════════ 6. 함수 ═══════════════════════════════
md(r'''
## 6. 베이스라인 함수 (학습 → val 선택 → test)
- 학습은 train만 쓴다. 끊기면 다시 호출하면 마지막 정상 체크포인트에서 이어진다. 기존 체크포인트의 `run_config.json`이 지금 설정과 다르면 멈춘다(옛 teamproto 코드의 `run_config`에는 warmup · weight decay · grad clip 항목이 없어서, 그 코드의 고정값 0.03 / 0 / 1.0으로 보고 비교한다).
- 선택: 남은 체크포인트마다 validation 전체를 추론 · 채점(`phi3cfg.evaluate`와 같은 채점)해 overall 최고를 고른다. 동점 규칙은 `PROTO[ds]['tie']`. 결과는 `<WORK_ROOT>/<ds>/selected.json` (teamproto · `run_teammate_stage.ipynb`와 같은 형식).
- VQA-RAD val은 이미지가 train과 겹치지 않고 test는 대부분 겹친다. val 점수는 체크포인트끼리 상대 비교에만 쓴다.
''')
code(r'''
from phi3cfg.data import load_data, read_jsonl
from phi3cfg.evaluate import PAPER, summarize as p3_summarize

def res_dir(ds): return f'{WORK_ROOT[ds]}/{ds}'
def lora_dir(ds): return f'{WORK_ROOT[ds]}/lora_{ds}'

def checkpoints(out):
    cs = [c for c in glob.glob(f'{out}/checkpoint-*') if re.fullmatch(r'checkpoint-\d+', os.path.basename(c))]
    return sorted(cs, key=lambda c: int(c.rsplit('-', 1)[1]))

def ckpt_missing(path):
    need = ('trainer_state.json', 'adapter_model.safetensors', 'optimizer.pt', 'scheduler.pt')
    return [f for f in need if not os.path.exists(f'{path}/{f}')]

def ckpt_epoch(c): return int(round(json.load(open(f'{c}/trainer_state.json'))['epoch']))
def step_of(c): return int(c.rstrip('/').rsplit('-', 1)[1])

def train(ds):
    P, hp, out = PROTO[ds], HP[ds], lora_dir(ds)
    if os.path.exists(f'{out}/adapter_model.safetensors'):
        print(f'{ds}: 학습 완료, 건너뜀 ({out})'); return out
    want = {'precision': PREC, 'crops': CROPS, 'epochs': P['epochs'], 'lr': lr_of(ds), 'batch': BATCH, 'seed': SEED,
            'warmup_ratio': hp['warmup'], 'weight_decay': hp['wd'], 'max_grad_norm': hp['clip'],
            'save_epochs': P['save_epochs'], 'train_splits': 'train', 'lora_dropout': hp.get('dropout')}
    args = (f"--precision {PREC} --crops {CROPS} --epochs {P['epochs']} --lr {lr_of(ds)} --batch {BATCH} --seed {SEED} "
            f"--warmup-ratio {hp['warmup']} --weight-decay {hp['wd']} --max-grad-norm {hp['clip']} --train-splits train"
            + (f" --lora-dropout {hp['dropout']}" if hp.get('dropout') is not None else '')
            + (f" --save-epochs {P['save_epochs']}" if P['save_epochs'] else '') + ('' if GRAD_CKPT else ' --no-grad-ckpt'))
    cs = checkpoints(out)
    while cs and (miss := ckpt_missing(cs[-1])):          # 저장 도중 끊긴 체크포인트
        bad = cs.pop(); os.rename(bad, f'{out}/broken-{os.path.basename(bad)}')
        print(f'{ds}: {os.path.basename(bad)} 불완전 {miss} -> broken-')
    if cs:
        rc = json.load(open(f'{out}/run_config.json'))
        for k, v in (('train_splits', 'train'), ('warmup_ratio', 0.03), ('weight_decay', 0.0), ('max_grad_norm', 1.0),
                     ('lora_dropout', None)):
            rc.setdefault(k, v)                              # 옛 phi3cfg.train 의 고정값
        diff = {k: (rc.get(k), v) for k, v in want.items() if str(rc.get(k)) != str(v)}
        if diff:
            raise RuntimeError(f'{ds}: 기존 체크포인트와 설정이 다름 (기존, 지금) {diff}. {out} 를 옮기고 새로 학습하세요.')
        args += ' --resume'
        print(f'{ds}: {os.path.basename(cs[-1])} 에서 재개')
    sh(f'python -m phi3cfg.train --dataset-dir {DATA_DIR(ds)} --output {out} {args}')
    if not os.path.exists(f'{out}/adapter_model.safetensors'):
        raise RuntimeError(f'{ds}: 학습 미완료 (로그 확인). 다시 실행하면 이어서 진행')
    return out

def select(ds):
    """val overall 최고 체크포인트. 동점 규칙 PROTO[ds]['tie']. test 는 보지 않는다."""
    os.makedirs(res_dir(ds), exist_ok=True)
    sj = f'{res_dir(ds)}/selected{TAG}.json'
    cands = {ckpt_epoch(c): c for c in checkpoints(lora_dir(ds))
             if os.path.exists(f'{c}/adapter_model.safetensors') and os.path.exists(f'{c}/trainer_state.json')}
    assert cands, f'{ds}: checkpoint-* 없음 (학습 먼저)'
    val = load_data(f'{DATA_DIR(ds)}/validation.jsonl', 'validation')
    res = {}
    for ep, c in sorted(cands.items()):
        pred = f'{res_dir(ds)}/val_ckpt{step_of(c)}{TAG}.jsonl'
        sh(f'python -m phi3cfg.infer --dataset-dir {DATA_DIR(ds)} --split validation --adapter {c} --precision {PREC} '
           f'--crops {CROPS} {LIM} --mode baseline --output {pred}')
        P = {r['id']: r for r in read_jsonl(pred)}
        res[ep] = p3_summarize([r for r in val if r['id'] in P], P)
    early = PROTO[ds]['tie'] == 'earlier'
    best = max(res, key=lambda e: (res[e]['overall'], -e if early else e))
    print(f"\n[{ds}] val 기준 체크포인트 선택 ({PROTO[ds]['source']} 규칙: overall 최고, 동점이면 {'이른' if early else '뒤'} epoch)")
    print(f"{'epoch':>6}{'step':>7}{'closed':>9}{'open':>9}{'overall':>9}")
    for ep in sorted(res):
        m = res[ep]
        print(f"{ep:>6}{step_of(cands[ep]):>7}{m['closed']:9.2f}{m['open']:9.2f}{m['overall']:9.2f}" + ('   <- 선택' if ep == best else ''))
    rule = f"val overall max, tie -> {'earlier' if early else 'later'} checkpoint"
    json.dump({'checkpoint': cands[best], 'epoch': best, 'step': step_of(cands[best]), 'val': res[best],
               'scores': {str(e): v for e, v in res.items()}, 'limit': LIMIT, 'rule': rule, 'protocol': PROTO[ds],
               'hparams': HP[ds]}, open(sj, 'w'), indent=2)
    return cands[best]

def selected(ds):
    sel = json.load(open(f'{res_dir(ds)}/selected{TAG}.json'))
    sel.setdefault('step', step_of(sel['checkpoint']))     # 옛 teamproto selected.json 에는 step 이 없다
    return sel

def baseline_pred(ds):
    return f"{res_dir(ds)}/test_ckpt{selected(ds)['step']}{TAG}.jsonl"

def test(ds):
    sel = selected(ds)
    pred, rep = baseline_pred(ds), baseline_pred(ds).replace('.jsonl', '_report.json')
    note = (f"{PROTO[ds]['source']} protocol: train only, {sel['rule']}, epoch {sel['epoch']} "
            f"(candidates {sorted(int(e) for e in sel['scores'])}), test once")
    sh(f"python -m phi3cfg.infer --dataset-dir {DATA_DIR(ds)} --split test --adapter {sel['checkpoint']} --precision {PREC} "
       f"--crops {CROPS} {LIM} --mode baseline --output {pred}")
    sh(f'python -m phi3cfg.evaluate --dataset-dir {DATA_DIR(ds)} --split test --baseline {pred} --output {rep} {PARTIAL} '
       f'--rule compliant --rule-note {shlex.quote(note)}')
    return json.load(open(rep))['results']['baseline']

def run_baseline(ds):
    print(f'========== {ds} ({PROTO[ds]["source"]}) ==========')
    train(ds)
    select(ds)
    return test(ds)
''')

md('## 7. VQA-RAD 베이스라인 (teamproto 방식)\n논문 Phi3V-Med: 70.39 / 85.29 / **79.38**. 2,749 ÷ 64 ≈ 43 step/epoch → '
   '논문 설정 10 epoch ≈ 430 step, `VQARAD_REGULARIZE=True`(과적합 완화: lr 5e-5 · 5 epoch · wd 0.05 · LoRA dropout 0.05 · warmup 0.1) ≈ 215 step. '
   '완화 설정은 논문 설정이 아니므로 결과를 논문 재현 행과 구분해 보고한다.')
code("BASELINE = {}\nBASELINE['vqa_rad'] = run_baseline('vqa_rad')")
md('## 8. SLAKE 베이스라인 (A100 방식)\n논문 Phi3V-Med: 82.02 / 87.02 / **83.98**.')
code("BASELINE['slake'] = run_baseline('slake')")

md(r'''
## 9. 베이스라인 정리
공식 = 원본 채점(`common.vqa_scoring.score_phi`, `phi3cfg.evaluate`와 같은 규칙). S1+S2는 참고(규칙 완화). 팀 Phi-3.5V 값은 `phi35/reports/RAG_CFG_results.md` 12절의 참고값(다른 모델)이다.
''')
code(r'''
import ragcfg_stage as S
from common import vqa_scoring as vs, gating
TEAM35_BASE = {'vqa_rad': 79.59, 'slake': 85.63}
for ds in DATASETS:
    if not os.path.exists(f'{res_dir(ds)}/selected{TAG}.json') or not os.path.exists(baseline_pred(ds)):
        print(f'{ds}: 베이스라인 결과 없음'); continue
    sel = selected(ds)
    rows_all = load_data(f'{DATA_DIR(ds)}/test.jsonl', 'test')
    B = {r['id']: r for r in read_jsonl(baseline_pred(ds))}
    rows = [r for r in rows_all if r['id'] in B]
    bp = {i: r['prediction'] for i, r in B.items()}
    a, b = S.summarize(rows, bp), S.summarize(rows, bp, vs.score_s1s2)
    p = PAPER[ds]['baseline']
    wrong = [int(s < 1) for s in S.scores(rows, bp)]
    ents = [B[r['id']].get('entropy') for r in rows]
    auc = {t: gating.auc_wrong_vs_entropy([w for w, r in zip(wrong, rows) if t in ('all', r['answer_type'])],
                                          [e for e, r in zip(ents, rows) if t in ('all', r['answer_type'])]) for t in ('all', 'closed', 'open')}
    top = set(S.gate_ids(rows, B, GATE_PERCENT))
    print('=' * 86)
    print(f"{ds}: test {len(rows)}문항 | checkpoint-{sel['step']} (epoch {sel['epoch']}, val overall {sel['val']['overall']:.2f}) | {PROTO[ds]['source']}")
    print(f"{'':30s}{'Open':>8s}{'Closed':>8s}{'Overall':>9s}   논문 대비")
    print(f"{'논문 Phi3V-Med':30s}{p[0]:8.2f}{p[1]:8.2f}{p[2]:9.2f}")
    print(f"{'ours 원본 채점 (공식)':28s}{a['open']:8.2f}{a['closed']:8.2f}{a['overall']:9.2f}   {a['overall'] - p[2]:+.2f}")
    print(f"{'ours S1+S2 (참고)':28s}{b['open']:8.2f}{b['closed']:8.2f}{b['overall']:9.2f}   {b['overall'] - p[2]:+.2f}")
    print(f"{'참고: 팀 Phi-3.5V (다른 모델)':28s}{'':16s}{TEAM35_BASE[ds]:9.2f}")
    print('불확실성 AUC (식 4 엔트로피로 오답 판별):', {k: (None if v is None else round(v, 3)) for k, v in auc.items()},
          f'| 상위 {GATE_PERCENT:g}% {len(top)}문항의 오답률 {np.mean([w for w, r in zip(wrong, rows) if r["id"] in top]):.3f} (전체 {np.mean(wrong):.3f})')
''')

# ═══════════════════════════════ 10. RAG 파일 ═══════════════════════════════
md(r'''
## 10. RAG 검색 파일 (Phi-3.5V 02 와 같은 파일)
`common/build_rag_testjson.py --kb peir,roco,trainqa --out_suffix _v2` 의 출력이다: PEIR 33,572 + ROCO 공개본 65,422 + VQA-RAD · SLAKE **train** QA(이미지별로 합치고 `no` 답 제외, "질문? 답."), union 검색(max(이미지 유사도, 질문 텍스트 유사도)), BiomedCLIP. 파일이 이미 있으면 그대로 쓴다(Phi-3.5V 실험과 같은 검색 결과).
없으면 `PEIR_DIR`을 지정하고 실행하면 만든다(GPU, ROCO 텍스트 피처 계산에 시간이 걸린다. 피처는 `RAG_DIR`에 캐시). VQA-RAD train QA는 공통 분할 `trainset.json`(2,749, val 제외)이다.
**알려진 한계 (`common/README.md`)**: union에서는 train QA 항목이 거의 항상 top-1이 된다(VQA-RAD 100%, SLAKE 99.9%). VQA-RAD는 top-1의 약 90%가 같은 이미지의 train QA라, RAG의 이득이 의료 지식이 아니라 같은 이미지의 다른 질문 정보일 수 있다.
''')
code(r'''
def rag_file(ds): return f'{RAG_DIR}/rag_{S.RAG_NAME[ds]}{RAG_SUFFIX}.json'
missing = [ds for ds in RAG_DATASETS if not os.path.exists(rag_file(ds))]
if missing:
    assert PEIR_DIR, f'검색 파일 없음: {[rag_file(d) for d in missing]} -> RAG_DIR 을 고치거나 PEIR_DIR 을 지정해 만드세요'
    assert RAG_SUFFIX == '_peir_roco_trainqa_v2', '빌더는 _peir_roco_trainqa_v2 이름으로 만든다 (RAG_SUFFIX 확인)'
    os.makedirs(RAG_DIR, exist_ok=True)
    sh('pip install -q open_clip_torch==2.26.1')
    lab = f"{DATA_ROOT['vqa_rad']}/vqarad_original_labels"
    from phi3cfg.vqarad_labels import fetch_labels
    fetch_labels(lab)                                   # 공통 분할 라벨 JSON (커밋 고정, sha256 확인). 이미 있으면 확인만
    sh(f'python -u common/build_rag_testjson.py --peir_dir "{PEIR_DIR}" --vqarad_common {lab}/testset.json '
       f'--vqarad_train {lab}/trainset.json --vqarad_img {DATA_DIR("vqa_rad")}/images --out_dir "{RAG_DIR}" '
       f'--kb peir,roco,trainqa --retrieval union --out_suffix _v2')
for ds in RAG_DATASETS:
    h = hashlib.sha256(open(rag_file(ds), 'rb').read()).hexdigest()
    print(f'{ds}: {rag_file(ds)} | sha256 {h[:16]}…')
''')

# ═══════════════════════════════ 11. 준비 ═══════════════════════════════
md(r'''
## 11. 짝짓기 · 게이팅 · annotation 파일 (GPU 불필요)
- 검색 파일 항목을 phi3cfg test 문항에 붙인다(같은 순서 → 아니면 (질문, 정답) 키). answer_type은 phi3cfg 데이터(원본 라벨)를 쓴다.
- 게이팅: 베이스라인의 식 4 엔트로피 상위 5% (동점이면 앞 문항). 선택 문항만 담은 test 파일을 로컬 `/content/ragcfg_top5/<ds>/`에 만든다(Drive는 링크를 지원하지 않아 로컬에 두고, 이미지는 원래 폴더를 가리키는 링크. 매 세션 다시 만든다). 선택 문항 id는 `gate.json`에 저장된다.
- annotation 두 벌: `ann_compliant.jsonl`(규칙 준수), `ann_inject.jsonl`(정답 주입, 규칙 완화).
''')
code(r'''
STAGE = {}
def out_dir(ds): return f'{res_dir(ds)}/ragcfg{RAG_SUFFIX}'

def prepare(ds):
    od = out_dir(ds); os.makedirs(od, exist_ok=True)
    B = {r['id']: r for r in read_jsonl(baseline_pred(ds))}
    rows = [r for r in load_data(f'{DATA_DIR(ds)}/test.jsonl', 'test') if r['id'] in B]
    items, how = S.pair_rag(rows, json.load(open(rag_file(ds), encoding='utf-8')))
    rep = S.pairing_report(rows, items)
    print(f"[{ds}] 문항 {len(rows)} | 짝짓기: {how} | answer_type 불일치 {len(rep['answer_type_mismatch'])} "
          f"{rep['answer_type_mismatch'][:5]} | 이미지 이름 일치 {rep['image_name_match']}/{len(rows)}")
    lk = S.leak_report(rows, items)
    print(f"  [누수 진단] open 정답이 top-1 캡션에 있음 {lk['open_answer_in_top1']:.3f} | 질문 문장이 top-1 에 있음 {lk['question_in_top1']:.3f} "
          f"| top-1 출처 {lk['top1_source']} | top-1 이 같은 이미지의 train QA {lk['top1_same_image']}")
    ids = S.gate_ids(rows, B, GATE_PERCENT)
    keep = set(ids)
    thr = min(B[i]['entropy'] for i in ids)
    print(f"  게이팅: 상위 {GATE_PERCENT:g}% = {len(ids)}문항 (임계값 {thr:.3f}) | closed {sum(r['answer_type'] == 'closed' for r in rows if r['id'] in keep)}")
    # 선택 문항만 담은 test 파일. Google Drive 는 심볼릭 링크를 지원하지 않아 로컬(/content)에 두고 이미지 폴더만 링크한다 (매 세션 다시 만듦)
    sub = f'/content/ragcfg_top{GATE_PERCENT:g}/{ds}{TAG}'
    os.makedirs(sub, exist_ok=True)
    S.write_jsonl(f'{sub}/test.jsonl', [r for r in rows if r['id'] in keep])
    if not os.path.lexists(f'{sub}/images'):
        os.symlink(f'{DATA_DIR(ds)}/images', f'{sub}/images')
    for kind in ('compliant', 'inject'):
        ann = S.annotations(rows, items, kind)
        S.write_jsonl(f'{od}/ann_{kind}.jsonl', ann)
        sel_ann = [a for a in ann if a['id'] in keep]
        print(f"  ann_{kind}: 선택 문항 중 하이라이트가 있는 문항 {sum(bool(a['highlights']) for a in sel_ann)}/{len(sel_ann)}")
    json.dump({'gate': 'phi3cfg baseline entropy (Eq. 4, special tokens excluded)', 'percent': GATE_PERCENT, 'ids': ids,
               'rag_file': rag_file(ds), 'pairing': how}, open(f'{od}/gate{TAG}.json', 'w'), indent=1)
    STAGE[ds] = dict(rows=rows, items=items, base=B, ids=ids, sub=sub)

for ds in RAG_DATASETS:
    prepare(ds)
''')

# ═══════════════════════════════ 12. 실험 ═══════════════════════════════
md(r'''
## 12. 실험 (GPU)
`phi3cfg.infer`로 행마다 한 번씩 돌린다(선택된 베이스라인 체크포인트, bf16, 16 crops, greedy 64 tokens, α 0.01, β 3, δ = log β + 2). 결과는 문항 단위로 Drive에 쌓이고, 끊기면 다시 실행하면 이어서 계산한다. 전 문항 RAG(`rag100`)가 가장 오래 걸려 마지막에 둔다.
''')
code(r'''
EXPS = [('rag5', 'rag', 'top', None, 'compliant'),
        ('expert_rag5_inject', 'expert_rag', 'top', None, 'inject')]
EXPS += [(f'expert_cfg5_inject_g{g}', 'expert_cfg', 'top', g, 'inject') for g in GAMMAS]
EXPS += [(f'expert_cfg5_g{g}', 'expert_cfg', 'top', g, 'compliant') for g in GAMMAS]
if RUN_RAG_ALL:
    EXPS += [('rag100', 'rag', 'all', None, 'compliant')]

def run_exp(ds, name, mode, target, gamma, kind):
    st, od = STAGE[ds], out_dir(ds)
    d = st['sub'] if target == 'top' else DATA_DIR(ds)
    out = f'{od}/{name}{TAG}.jsonl'
    g = f' --gamma {gamma}' if gamma else ''
    lim = '' if target == 'top' else LIM
    sh(f"python -m phi3cfg.infer --dataset-dir {d} --split test --mode {mode} --annotations {od}/ann_{kind}.jsonl "
       f"--adapter {selected(ds)['checkpoint']} --precision {PREC} --crops {CROPS}{g} --alpha {ALPHA} --beta {BETA} {lim} --output {out}")
    return out

for ds in RAG_DATASETS:
    for e in EXPS:
        print(f'\n===== {ds}: {e[0]} =====')
        run_exp(ds, *e)
''')

# ═══════════════════════════════ 13. 결과 ═══════════════════════════════
md(r'''
## 13. 결과표
공식 = 원본 채점. Δ는 베이스라인 대비 overall 변화(문항 쌍 부트스트랩 95% CI, 10,000회). **정답 주입 행은 test 정답이 입력에 들어가는 규칙 완화(oracle)** 라서 규칙 준수 결과로 보고하지 않는다. 팀 Phi-3.5V 열은 `phi35/reports/RAG_CFG_results.md` 12-1의 overall(다른 모델, 참고)이다.
''')
code(r'''
import pandas as pd
from IPython.display import display
META = {  # 행: (표시 이름, 논문 행, 규칙)
    'baseline':            ('베이스라인', 'baseline', '규칙 준수'),
    'rag100':              ('w/ RAG (top-1, 전 문항)', 'rag', '자체 검색'),
    'rag5':                ('w/ 5% RAG', 'rag5', '자체 검색'),
    'expert_rag5_inject':  ('w/ 5% Expert-RAG (정답 주입)', 'expert_rag5', '규칙 완화'),
}
for g in GAMMAS:
    META[f'expert_cfg5_inject_g{g}'] = (f'w/ 5% Expert-CFG (정답 주입, γ={g})', 'expert_cfg5', '규칙 완화')
    META[f'expert_cfg5_g{g}'] = (f'w/ 5% Expert-CFG (규칙 준수, γ={g})', 'expert_cfg5', '규칙 준수')
TEAM35 = {'vqa_rad': {'baseline': 79.59, 'rag100': 82.03, 'rag5': 80.11, 'expert_rag5_inject': 80.97,
                      'expert_cfg5_inject_g1.3': 81.44, 'expert_cfg5_inject_g1.5': 81.44, 'expert_cfg5_g1.3': 80.03, 'expert_cfg5_g1.5': 80.03},
          'slake':   {'baseline': 85.63, 'rag100': 85.59, 'rag5': 86.22, 'expert_rag5_inject': 86.63,
                      'expert_cfg5_inject_g1.3': 86.95, 'expert_cfg5_inject_g1.5': 86.99, 'expert_cfg5_g1.3': 86.40, 'expert_cfg5_g1.5': 86.40}}
PREDS, RUNS = {}, {}

def collect(ds):
    st, od = STAGE[ds], out_dir(ds)
    rows, ids = st['rows'], st['ids']
    bp = {i: r['prediction'] for i, r in st['base'].items()}
    P, R = {'baseline': bp}, {}
    for name, mode, target, gamma, kind in EXPS:
        f = f'{od}/{name}{TAG}.jsonl'
        if not os.path.exists(f):
            print(f'{ds}: {name} 결과 없음 (12절)'); continue
        R[name] = read_jsonl(f)
        run = {r['id']: r['prediction'] for r in R[name]}
        try:
            P[name] = S.merge(bp, run, ids) if target == 'top' else S.merge(bp, run, [r['id'] for r in rows])
        except ValueError as e:
            print(f'{ds}: {name} 미완료 -> 다시 12절 실행 ({e})')
    PREDS[ds], RUNS[ds] = P, R
    return P

def table(ds):
    rows = STAGE[ds]['rows']
    P = collect(ds)
    base_sc = S.scores(rows, P['baseline'])
    pb = PAPER[ds]['baseline'][2]
    out, summary = [], {}
    for key, preds in P.items():
        label, pk, rule = META[key]
        m, m12 = S.summarize(rows, preds), S.summarize(rows, preds, vs.score_s1s2)
        pap = PAPER[ds][pk]
        row = {'행': label, '규칙': rule, 'open': m['open'], 'closed': m['closed'], 'overall': m['overall'],
               'S1+S2 overall(참고)': m12['overall'], '논문 overall': pap[2], '논문 대비': m['overall'] - pap[2],
               '우리 Δ [95% CI]': '', '논문 Δ': f'{pap[2] - pb:+.2f}', '팀 Phi-3.5V(참고)': TEAM35[ds].get(key)}
        if key != 'baseline':
            d, lo, hi = S.paired_delta_ci(S.scores(rows, preds), base_sc)
            row['우리 Δ [95% CI]'] = f'{d:+.2f} [{lo:+.2f}, {hi:+.2f}]'
        out.append(row)
        summary[key] = {'official': m, 's1s2': m12, 'paper': pap, 'rule': rule, 'delta_ci': row['우리 Δ [95% CI]']}
    df = pd.DataFrame(out)
    df['_o'] = df['규칙'].map({'규칙 준수': 0, '자체 검색': 0, '규칙 완화': 1})
    df = df.sort_values('_o', kind='stable').drop(columns='_o')
    print(f"\n[{ds}] N={len(rows)} | 검색 파일 {os.path.basename(rag_file(ds))} | 게이팅 {len(STAGE[ds]['ids'])}문항 | 논문 = Phi3V-Med")
    st_ = df.style.format({c: '{:.2f}' for c in ('open', 'closed', 'overall', 'S1+S2 overall(참고)', '논문 overall')} | {'논문 대비': '{:+.2f}', '팀 Phi-3.5V(참고)': '{:.2f}'}, na_rep='-')
    try: st_ = st_.hide(axis='index')
    except Exception: pass
    display(st_)
    json.dump({'dataset': ds, 'n': len(rows), 'rag_file': rag_file(ds), 'gate': 'phi3cfg baseline entropy (Eq. 4)',
               'n_selected': len(STAGE[ds]['ids']), 'checkpoint': selected(ds)['checkpoint'], 'gammas': list(GAMMAS),
               'alpha': ALPHA, 'beta': BETA, 'rows': summary}, open(f'{out_dir(ds)}/summary{TAG}.json', 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('저장:', f'{out_dir(ds)}/summary{TAG}.json')

for ds in RAG_DATASETS:
    table(ds)
''')

# ═══════════════════════════════ 14. 진단 ═══════════════════════════════
md(r'''
## 14. 진단 (GPU 불필요)
1. **CFG가 실제로 걸린 문항 수**와 하이라이트 토큰 수 (0이면 그 문항은 가이던스 없이 같은 참조의 RAG와 같다).
2. **CFG가 답을 바꾼 문항 수**: 정답 주입 CFG 대 정답 주입 Expert-RAG, 규칙 준수 CFG 대 5% RAG (같은 참조에서 가이던스만 다름). Phi-3.5V 리포트 12-2에서 "CFG 증분이 논문의 1/3~1/5"였고 바뀐 문항 수는 세지 않았던 항목이다.
3. **w/ RAG(전 문항) 분해**: open 정답이 top-1 캡션에 있는지, top-1이 같은 이미지의 train QA인지에 따라 베이스라인 대비 점수.
''')
code(r'''
for ds in RAG_DATASETS:
    st, P, R = STAGE[ds], PREDS.get(ds, {}), RUNS.get(ds, {})
    rows, ids = st['rows'], st['ids']
    print('=' * 90, f'\n[{ds}] 선택 {len(ids)}문항')
    for name in [n for n in R if n.startswith('expert_cfg')]:
        c = S.cfg_coverage(R[name])
        print(f"  {name:26s} CFG 적용 {c['cfg_applied']}/{c['n']} (closed {c['by_type']['closed']}, open {c['by_type']['open']}) "
              f"| 하이라이트 토큰 평균 {c['highlight_tokens_mean']:.1f} (최대 {c['highlight_tokens_max']})")
    pairs = [(f'expert_cfg5_inject_g{g}', 'expert_rag5_inject') for g in GAMMAS] + [(f'expert_cfg5_g{g}', 'rag5') for g in GAMMAS]
    pairs += [('rag5', 'baseline'), ('expert_rag5_inject', 'rag5')]
    print('  답 변화 (선택 문항, 공식 채점):')
    for new, ref in pairs:
        if new in P and ref in P:
            c = S.change_stats(rows, P[ref], P[new], ids)
            print(f"    {ref:20s} -> {new:26s} 바뀜 {c['changed']:>3}/{c['n']} | 좋아짐 {c['better']:>3} | 나빠짐 {c['worse']:>3} | 점수 같음 {c['changed_same_score']:>3}")
    if 'rag100' in P:
        print('  w/ RAG(전 문항) 분해 (공식 채점, 베이스라인 -> RAG):')
        for k, v in sorted(S.rag_split(rows, st['items'], P['baseline'], P['rag100']).items()):
            print(f"    {k:28s} n={v['n']:>4} | {v['baseline']:6.2f} -> {v['rag']:6.2f} ({v['rag'] - v['baseline']:+.2f}) | 좋아짐 {v['better']} / 나빠짐 {v['worse']}")
''')

md(r'''
## 해석 시 주의
- **규칙 구분** (`docs/RULES.md`): 베이스라인과 `expert_cfg5_g*`는 규칙 준수, `rag*`는 자체 검색(KB 구성이 논문과 다름: PathVQA 없음, ROCO 공개본, train QA 문장화가 GPT-4가 아닌 템플릿), `*_inject`는 정답이 입력에 들어가는 **규칙 완화**다. 규칙 완화 행은 "전문가 주석이 주어졌을 때의 상한"으로 읽는다.
- 논문 Table 1의 메인 결과가 정답 주입 방식인지는 원문에 명시되어 있지 않다(부록 C는 GPT-4 키워드 추출 + 전문가 검토).
- VQA-RAD test 이미지 203장 중 189장이 train에도 있어서, union 검색의 top-1은 대부분 같은 이미지의 train QA다(10절). w/ RAG의 이득을 논문과 직접 비교하지 않는다.
- γ = 1.3과 1.5의 차이가 거의 없으면 CFG가 바꾸는 문항이 적다는 뜻이다(14절의 "바뀜" 수로 확인).
- 이 노트북은 `phi3/make_combined_notebook.py`로 만든다. 노트북을 직접 고치지 말고 스크립트를 고친 뒤 다시 만든다. 커밋 전에는 출력을 비운다.
''')

nb = {'cells': CELLS, 'metadata': {'accelerator': 'GPU', 'colab': {'provenance': []},
                                   'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                   'language_info': {'name': 'python'}},
      'nbformat': 4, 'nbformat_minor': 0}
out = HERE / 'Phi3V_combined_RAG_CFG.ipynb'
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
print('wrote', out, f'({len(CELLS)} cells)')
