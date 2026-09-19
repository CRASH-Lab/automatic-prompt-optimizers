from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "metric_notebooks"
DESKTOP = Path.home() / "Desktop"


METRICS = [
    ("01", "rougeL", "ROUGE-L"),
    ("02", "ratescore", "RaTEScore"),
    ("03", "radgraph_f1", "RadGraph F1"),
    ("04", "green", "GREEN"),
    ("05", "crimson", "CRIMSON"),
    ("06", "vert", "VERT"),
    ("07", "fineradscore", "FineRadScore"),
    ("08", "headct_one", "HeadCT-ONE"),
]


def code_cell(source: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source_lines(source)}


def markdown_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source_lines(source)}


def source_lines(source: str) -> list[str]:
    return [line + "\n" for line in source.strip("\n").splitlines()]


COMMON_SETUP = r"""
from pathlib import Path
import os, shutil, subprocess, sys, time, zipfile

CONTENT_ROOT = Path('/content')
RUN_NAME = globals().get('RUN_NAME', 'a100_instruct_512')
DRIVE_ROOT = CONTENT_ROOT / 'drive' / 'MyDrive'
DRIVE_RUN_DIR = DRIVE_ROOT / 'LLM_Scoring_Outputs' / RUN_NAME
METRIC_OUTPUT_DIR = Path(os.environ.get('METRIC_OUTPUT_DIR', str(DRIVE_RUN_DIR / 'optimizer_scores')))
METRIC_SHARD_DIR = Path(os.environ.get('METRIC_SHARD_DIR', str(METRIC_OUTPUT_DIR / 'metric_shards')))
FORCE_PROJECT_REEXTRACT = True

def in_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        return False

def disk_report(path=CONTENT_ROOT):
    usage = shutil.disk_usage(path)
    free_gb = usage.free / (1024 ** 3)
    used_gb = usage.used / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)
    print(f'Disk at {path}: used={used_gb:.1f} GB free={free_gb:.1f} GB total={total_gb:.1f}')
    return free_gb

if in_colab():
    from google.colab import drive
    drive.mount(str(CONTENT_ROOT / 'drive'), force_remount=False)

def find_project_zip():
    candidates = [CONTENT_ROOT / 'prompt-optimisers-main-colab.zip', CONTENT_ROOT / 'prompt-optimisers-main.zip']
    for path in candidates:
        if path.exists():
            return path
    for path in sorted(CONTENT_ROOT.glob('*.zip')):
        if 'prompt' in path.name.lower() or 'optim' in path.name.lower():
            return path
    return None

def extract_project():
    global WORKSPACE_ROOT, PIPELINE_ROOT
    if FORCE_PROJECT_REEXTRACT:
        for stale_root in [CONTENT_ROOT / 'LLM-Scoring-Pipeline', CONTENT_ROOT / 'prompt-optimisers-main']:
            if stale_root.exists():
                shutil.rmtree(stale_root)
    zip_path = find_project_zip()
    if zip_path is None:
        raise FileNotFoundError('Upload prompt-optimisers-main-colab.zip to /content before running this notebook.')
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(CONTENT_ROOT)
    direct = CONTENT_ROOT / 'LLM-Scoring-Pipeline'
    nested = CONTENT_ROOT / 'prompt-optimisers-main' / 'LLM-Scoring-Pipeline'
    if (direct / 'score_metric_shards.py').exists():
        PIPELINE_ROOT = direct
    elif (nested / 'score_metric_shards.py').exists():
        PIPELINE_ROOT = nested
    else:
        raise RuntimeError('Could not find LLM-Scoring-Pipeline/score_metric_shards.py after unzip.')
    WORKSPACE_ROOT = PIPELINE_ROOT.parent

extract_project()
os.chdir(PIPELINE_ROOT)

if not METRIC_OUTPUT_DIR.exists():
    raise FileNotFoundError(f'Saved generated-output directory not found: {METRIC_OUTPUT_DIR}')

from metric_scope import build_score_scope, print_score_scope
scope = build_score_scope(WORKSPACE_ROOT, METRIC_OUTPUT_DIR)
print_score_scope(scope, METRIC_OUTPUT_DIR)
if scope['missing_records']:
    raise RuntimeError('Generated outputs are incomplete after alias matching. Do not score metric shards yet.')

SCORE_SCOPE_ARGS = scope['scope_args']
SCORE_MODEL_IDS = scope['score_model_ids']

print('PIPELINE_ROOT:', PIPELINE_ROOT)
print('METRIC_OUTPUT_DIR:', METRIC_OUTPUT_DIR)
print('METRIC_SHARD_DIR:', METRIC_SHARD_DIR)
disk_report()
"""


RUNNER_HELPERS = r"""
def run_checked(command):
    if command and Path(command[0]).name.startswith('python'):
        command = [sys.executable, '-u', *command[1:]]
    print(' '.join(map(str, command)), flush=True)
    process = subprocess.Popen(
        command,
        cwd=PIPELINE_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail = []
    for line in process.stdout:
        print(line, end='')
        tail.append(line.rstrip())
        tail = tail[-80:]
    return_code = process.wait()
    if return_code:
        print('\nLast subprocess lines before failure:')
        for line in tail:
            print(line)
        raise subprocess.CalledProcessError(return_code, command)

def display_csv_if_exists(path, limit=50):
    path = Path(path)
    if path.exists():
        print(path)
        try:
            import pandas as pd
            df = pd.read_csv(path)
            display(df.head(limit))
        except Exception as exc:
            print(f'Could not render CSV with pandas in this notebook kernel: {type(exc).__name__}: {exc}')
            print('CSV exists; showing first raw lines instead. Scoring can continue.')
            with path.open('r', encoding='utf-8', errors='replace') as handle:
                for index, line in enumerate(handle):
                    if index >= limit:
                        break
                    print(line.rstrip())
    else:
        print('missing:', path)
"""


DEPENDENCY_SETUP = r"""
import json, textwrap

JUDGE_MODEL = os.environ.get('LLM_JUDGE_MODEL', 'ollama:qwen3.5:4b-bf16')
JUDGE_MODELS = [JUDGE_MODEL]
JUDGE_NUM_PREDICT = int(os.environ.get('LLM_JUDGE_NUM_PREDICT', '1536'))
JUDGE_MAX_WORKERS = int(os.environ.get('LLM_JUDGE_MAX_WORKERS', '1'))
CRIMSON_BATCH_SIZE = int(os.environ.get('CRIMSON_BATCH_SIZE', '4'))
GREEN_SERVER_URL = 'http://127.0.0.1:8001'
GREEN_SERVER_BATCH_SIZE = int(os.environ.get('GREEN_SERVER_BATCH_SIZE', '1'))
HEADCT_ONE_DRIVE_FOLDER_URL = 'https://drive.google.com/drive/folders/1J3FLWLGYEhgnolkwsebWtpG6hAHpneKc'

def run_cmd(command, *, check=True, cwd=None, env=None, capture=False):
    print('Running:', ' '.join(map(str, command)), flush=True)
    if capture:
        return subprocess.run(command, check=check, cwd=cwd, env=env, text=True, capture_output=True)
    return subprocess.run(command, check=check, cwd=cwd, env=env)

def pip_install(*packages):
    run_cmd([sys.executable, '-m', 'pip', 'install', *packages])

def apt_install(*packages):
    if shutil.which('apt-get') is None:
        raise RuntimeError(f"apt-get is not available; cannot install system packages: {packages}")
    run_cmd(['apt-get', 'update', '-qq'])
    run_cmd(['apt-get', 'install', '-y', '-qq', *packages])

def require_gpu():
    if shutil.which('nvidia-smi') is None:
        raise RuntimeError('No NVIDIA GPU is visible. Use GPU/A100 runtime for this metric notebook.')
    run_cmd(['nvidia-smi'], check=False)

def healthy(url):
    try:
        import requests
        return requests.get(url.rstrip('/') + '/health', timeout=5).ok
    except Exception:
        return False

def refresh_manual_ollama_env():
    root = Path('/content/ollama')
    bin_dir = root / 'bin'
    lib_dir = root / 'lib/ollama'
    current_path = os.environ.get('PATH', '')
    if str(bin_dir) not in current_path.split(os.pathsep):
        os.environ['PATH'] = str(bin_dir) + os.pathsep + current_path
    current_library_path = os.environ.get('LD_LIBRARY_PATH', '')
    if str(lib_dir) not in current_library_path.split(os.pathsep):
        os.environ['LD_LIBRARY_PATH'] = str(lib_dir) + os.pathsep + current_library_path

def install_ollama_if_needed():
    refresh_manual_ollama_env()
    if shutil.which('ollama') is not None:
        print('Ollama binary found:', shutil.which('ollama'))
        return

    if shutil.which('zstd') is None:
        print('Installing zstd because current Ollama Linux packages require it.')
        apt_install('zstd')

    install_command = ['bash', '-lc', 'curl -fsSL https://ollama.com/install.sh | sh']
    print('Running:', ' '.join(install_command), flush=True)
    result = subprocess.run(install_command, text=True, capture_output=True, check=False)
    if result.stdout:
        print(result.stdout[-4000:])
    if result.returncode != 0:
        if result.stderr:
            print(result.stderr[-4000:])
        print('Ollama install script failed; trying manual /content install fallback.')
        root = Path('/content/ollama')
        archive = Path('/content/ollama-linux-amd64.tar.zst')
        root.mkdir(parents=True, exist_ok=True)
        run_cmd([
            'bash',
            '-lc',
            f'curl -fL https://ollama.com/download/ollama-linux-amd64.tar.zst -o {archive} && '
            f'(tar --zstd -C {root} -xf {archive} || tar -I zstd -C {root} -xf {archive}) && '
            f'test -x {root}/bin/ollama && chmod +x {root}/bin/ollama',
        ])
        refresh_manual_ollama_env()

    if shutil.which('ollama') is None:
        raise RuntimeError('Ollama binary was not found after installer and manual fallback.')
    run_cmd(['ollama', '--version'], check=False, env=os.environ.copy())

def setup_ollama_judge():
    pip_install('-q', 'requests')
    install_ollama_if_needed()
    import requests
    def ready():
        try:
            return requests.get('http://127.0.0.1:11434/api/tags', timeout=2).ok
        except Exception:
            return False
    if not ready():
        subprocess.Popen(['ollama', 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=os.environ.copy())
        for _ in range(90):
            if ready():
                break
            time.sleep(1)
    if not ready():
        raise RuntimeError('Ollama did not become ready.')
    for model_id in JUDGE_MODELS:
        run_cmd(['ollama', 'pull', model_id.removeprefix('ollama:')])
    os.environ['LLM_JUDGE_BACKEND'] = 'ollama'
    os.environ['LLM_JUDGE_MODELS'] = ','.join(JUDGE_MODELS)
    os.environ['LLM_JUDGE_NUM_PREDICT'] = str(JUDGE_NUM_PREDICT)
    os.environ['LLM_JUDGE_MAX_WORKERS'] = str(JUDGE_MAX_WORKERS)
    os.environ['LLM_JUDGE_TEMPERATURE'] = '0'
    print('Ollama judge ready:', JUDGE_MODELS)

def repair_scientific_stack():
    pins = ['numpy==1.26.4', 'scipy==1.12.0', 'scikit-learn==1.4.2', 'pandas==2.2.2']
    probe = r'''
import tempfile
from pathlib import Path
import numpy, scipy.sparse, sklearn, pandas
probe_path = Path(tempfile.gettempdir()) / "pandas_stack_probe.csv"
probe_path.write_text("a,b\n1,2\n", encoding="utf-8")
df = pandas.read_csv(probe_path)
assert len(df) == 1
print(numpy.__version__, scipy.__version__, sklearn.__version__, pandas.__version__)
'''
    result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=False)
    if result.returncode == 0:
        print('Scientific stack OK:', result.stdout.strip())
        return
    print('Scientific stack broken; repairing.')
    print((result.stderr or result.stdout)[-3000:])
    pip_install('-q', '--force-reinstall', '--no-cache-dir', *pins)

def setup_green_server():
    require_gpu()
    pip_install('-q', 'requests', 'tqdm', 'fastapi', 'uvicorn', 'nest_asyncio')
    if not healthy(GREEN_SERVER_URL):
        run_cmd([sys.executable, '-m', 'pip', 'uninstall', '-y', 'torch', 'torchvision', 'torchaudio', 'transformers', 'accelerate', 'peft', 'sentence-transformers', 'green-score'], check=False)
        run_cmd([sys.executable, '-m', 'pip', 'install', '-q', 'torch==2.2.2', 'torchvision==0.17.2', '--index-url', 'https://download.pytorch.org/whl/cu121'])
        pip_install('-q', 'transformers==4.38.2', 'accelerate==0.30.1', 'peft==0.10.0', 'sentencepiece==0.2.0', 'datasets==3.2.0', 'dill==0.3.8', 'protobuf==5.29.1', 'Pillow==10.3.0', 'numpy==1.26.4', 'scipy==1.12.0', 'scikit-learn==1.4.2', 'pandas==2.2.2', 'opencv-python==4.10.0.84')
        green_repo = Path('/content/GREEN')
        if green_repo.exists():
            shutil.rmtree(green_repo)
        run_cmd(['git', 'clone', 'https://github.com/Stanford-AIMI/GREEN.git', str(green_repo)])
        setup_py = green_repo / 'setup.py'
        text = setup_py.read_text(encoding='utf-8')
        text = text.replace('python_requires=\"==3.12.1\"', 'python_requires=\">=3.10\"')
        text = text.replace('dill==0.3.9', 'dill==0.3.8')
        setup_py.write_text(text, encoding='utf-8')
        pip_install('-q', '-e', str(green_repo))
        server_script = Path('/content/green_score_local_server.py')
        server_script.write_text(r'''
import gc
import os
import sys
import traceback
import types
os.environ["USE_FLAX"] = "0"
os.environ["USE_TF"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch

def ensure_numpy_rec():
    try:
        import numpy as np
        _ = np.rec.recarray
        return
    except Exception:
        pass
    import numpy as np
    records = None
    for module_name in ("numpy.core.records", "numpy._core.records"):
        try:
            records = __import__(module_name, fromlist=["recarray"])
            break
        except Exception:
            continue
    rec_module = types.ModuleType("numpy.rec")
    if records is not None:
        for name in dir(records):
            if not name.startswith("__"):
                setattr(rec_module, name, getattr(records, name))
    if not hasattr(rec_module, "recarray") and hasattr(np, "recarray"):
        rec_module.recarray = np.recarray
    if not hasattr(rec_module, "recarray"):
        raise ModuleNotFoundError("Could not construct numpy.rec compatibility module.")
    np.rec = rec_module
    sys.modules["numpy.rec"] = rec_module

ensure_numpy_rec()
from green_score import GREEN

MODEL_NAME = "StanfordAIMI/GREEN-radllama2-7b"
model = GREEN(MODEL_NAME)
model.batch_size = 1
app = FastAPI()

class ScoreRequest(BaseModel):
    references: list[str]
    hypotheses: list[str]

class ScoreOneRequest(BaseModel):
    reference: str
    hypothesis: str

def flush_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def as_float_list(values):
    return [float(x) for x in values]

@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_NAME, "cuda": torch.cuda.is_available()}

@app.post("/score")
def score(req: ScoreRequest):
    if len(req.references) != len(req.hypotheses):
        raise HTTPException(status_code=400, detail="references and hypotheses must have same length")
    if len(req.references) == 0:
        raise HTTPException(status_code=400, detail="empty input")
    flush_vram()
    try:
        with torch.no_grad():
            mean, std, scores, summary, result_df = model(req.references, req.hypotheses)
        return {
            "mean": float(mean),
            "std": float(std),
            "scores": as_float_list(scores),
            "summary": repr(summary),
        }
    except torch.cuda.OutOfMemoryError:
        flush_vram()
        raise HTTPException(status_code=500, detail="CUDA OOM. Try GREEN_SERVER_BATCH_SIZE=1 or shorter reports.")
    except Exception as exc:
        flush_vram()
        raise HTTPException(status_code=500, detail={"error": repr(exc), "traceback": traceback.format_exc()[-4000:]})
    finally:
        flush_vram()

@app.post("/score_one")
def score_one(req: ScoreOneRequest):
    flush_vram()
    try:
        with torch.no_grad():
            mean, std, scores, summary, result_df = model([req.reference], [req.hypothesis])
        return {
            "score": float(scores[0]),
            "summary": repr(summary),
        }
    except torch.cuda.OutOfMemoryError:
        flush_vram()
        raise HTTPException(status_code=500, detail="CUDA OOM. Try shorter reports.")
    except Exception as exc:
        flush_vram()
        raise HTTPException(status_code=500, detail={"error": repr(exc), "traceback": traceback.format_exc()[-4000:]})
    finally:
        flush_vram()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001)
''', encoding='utf-8')
        log = open('/content/green_server.log', 'a', encoding='utf-8')
        subprocess.Popen([sys.executable, str(server_script)], stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
        for _ in range(900):
            if healthy(GREEN_SERVER_URL):
                break
            time.sleep(2)
        if not healthy(GREEN_SERVER_URL):
            print(Path('/content/green_server.log').read_text(errors='ignore')[-5000:])
            raise RuntimeError('GREEN server did not become healthy.')
    os.environ['GREEN_SCORE_SERVER_URL'] = GREEN_SERVER_URL
    os.environ['GREEN_SERVER_BATCH_SIZE'] = str(GREEN_SERVER_BATCH_SIZE)
    print('GREEN server ready:', GREEN_SERVER_URL)

def setup_headct_one():
    if shutil.which('conda') is None:
        pip_install('-q', 'condacolab')
        import condacolab
        condacolab.install()
        raise SystemExit('condacolab installed and restarted runtime. Rerun this notebook from the top.')
    envs = subprocess.run(['conda', 'env', 'list'], capture_output=True, text=True, check=True).stdout
    if 'headct' not in envs:
        run_cmd(['conda', 'create', '-n', 'headct', 'python=3.8', '-y'])
        run_cmd(['conda', 'install', '-n', 'headct', '-c', 'conda-forge', 'lmdb', '-y'])
        run_cmd(['conda', 'run', '-n', 'headct', 'pip', 'install', 'https://download.pytorch.org/whl/cu111/torch-1.8.1%2Bcu111-cp38-cp38-linux_x86_64.whl', 'https://download.pytorch.org/whl/cu111/torchvision-0.9.1%2Bcu111-cp38-cp38-linux_x86_64.whl'])
        run_cmd(['conda', 'run', '-n', 'headct', 'pip', 'install', 'allennlp==2.2.0', 'allennlp-models==2.2.0'])
        run_cmd(['conda', 'run', '-n', 'headct', 'pip', 'install', 'transformers==4.1.0', 'spacy==3.0.9', 'owlready2==0.46', 'pandas', 'numpy', 'neraug', 'protobuf==3.20.3', 'gdown', 'safetensors'])
        run_cmd(['conda', 'run', '-n', 'headct', 'pip', 'uninstall', 'lmdb', '-y'], check=False)
        run_cmd(['conda', 'install', '-n', 'headct', '-c', 'conda-forge', 'python-lmdb', '-y'])
    repo = Path('/content/HeadCT-ONE')
    if not repo.exists():
        run_cmd(['git', 'clone', 'https://github.com/rajpurkarlab/HeadCT-ONE.git', str(repo)])
    result_root = repo / 'ner/result'
    result_root.mkdir(parents=True, exist_ok=True)
    entity_target = result_root / 'run_entity'
    relation_target = result_root / '0823_run_relation'
    if not entity_target.exists() or not relation_target.exists():
        cmd = ['conda', 'run', '-n', 'headct', 'gdown', '--folder', HEADCT_ONE_DRIVE_FOLDER_URL, '-O', str(result_root), '--remaining-ok']
        res = subprocess.run(cmd, text=True, capture_output=True)
        print(res.stdout[-4000:])
        print(res.stderr[-4000:])
        def find_checkpoint(names):
            wanted = {name.lower() for name in names}
            for p in sorted(result_root.rglob('*'), key=lambda x: (len(x.parts), str(x))):
                if p.is_dir() and p.name.lower() in wanted:
                    return p
            return None
        entity_source = find_checkpoint(['run_entity'])
        relation_source = find_checkpoint(['0823_run_relation', 'run_relation'])
        if entity_source and entity_source.resolve() != entity_target.resolve():
            shutil.copytree(entity_source, entity_target, dirs_exist_ok=True)
        if relation_source and relation_source.resolve() != relation_target.resolve():
            shutil.copytree(relation_source, relation_target, dirs_exist_ok=True)
        if not entity_target.exists() or not relation_target.exists():
            for p in sorted(result_root.rglob('*'))[:200]:
                print(p.relative_to(result_root))
            raise RuntimeError('HeadCT checkpoint folders missing after download.')
    headctone_py = repo / 'headctone.py'
    if headctone_py.exists():
        text = headctone_py.read_text(encoding='utf-8')
        text = text.replace('microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext', '/content/HeadCT-ONE/ner/result/run_entity')
        headctone_py.write_text(text, encoding='utf-8')
    pip_install('-q', 'huggingface-hub', 'safetensors')
    from huggingface_hub import snapshot_download
    import torch
    from safetensors.torch import load_file
    snapshot = Path(snapshot_download(repo_id='FremyCompany/BioLORD-2023-C'))
    safetensors_path = snapshot / 'model.safetensors'
    pytorch_bin = snapshot / 'pytorch_model.bin'
    if safetensors_path.exists() and not pytorch_bin.exists():
        torch.save(load_file(str(safetensors_path)), str(pytorch_bin))
    metric_file = repo / 'kg/get_metric_file.py'
    if metric_file.exists():
        text = metric_file.read_text(encoding='utf-8')
        text = text.replace('FremyCompany/BioLORD-2023-C', str(snapshot))
        text = text.replace('fma_ontology = get_ontology("./kg/fma/fma.owl").load()', '# fma_ontology = get_ontology("./kg/fma/fma.owl").load()')
        metric_file.write_text(text, encoding='utf-8')
    os.environ['HEADCT_ONE_REPO'] = str(repo)
    os.environ['HEADCT_ONE_PYTHON'] = 'conda run -n headct python'
    print('HEADCT_ONE_REPO:', os.environ['HEADCT_ONE_REPO'])
    print('HEADCT_ONE_PYTHON:', os.environ['HEADCT_ONE_PYTHON'])

pip_install('-q', 'requests', 'tqdm', 'pandas', 'pyyaml')
if METRIC_NAME == 'rougeL':
    pip_install('-q', 'rouge-score')
elif METRIC_NAME == 'ratescore':
    pip_install('-q', 'medspacy')
elif METRIC_NAME == 'radgraph_f1':
    pip_install('-q', 'radgraph', 'transformers==4.39.3')
elif METRIC_NAME == 'green':
    setup_green_server()
    repair_scientific_stack()
elif METRIC_NAME == 'crimson':
    repair_scientific_stack()
    pip_install('-q', 'crimson-score')
elif METRIC_NAME == 'vert':
    setup_ollama_judge()
elif METRIC_NAME == 'fineradscore':
    setup_ollama_judge()
    repo = Path('/content/external_metrics/FineRadScore')
    if not repo.exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        run_cmd(['git', 'clone', '--depth', '1', 'https://github.com/rajpurkarlab/FineRadScore.git', str(repo)])
    os.environ['FINERADSCORE_REPO'] = str(repo)
    print('FINERADSCORE_REPO:', os.environ['FINERADSCORE_REPO'])
elif METRIC_NAME == 'headct_one':
    setup_headct_one()
else:
    raise RuntimeError(f'Unknown METRIC_NAME: {METRIC_NAME}')

disk_report()
"""


SCORING_CELL = r"""
MIN_FREE_GB_FOR_SHARD = 5
RUN_METRIC_SHARD = True

if METRIC_NAME == 'green':
    os.environ['GREEN_SCORE_SERVER_URL'] = GREEN_SERVER_URL
    os.environ['GREEN_SERVER_BATCH_SIZE'] = str(GREEN_SERVER_BATCH_SIZE)

base_cmd = [
    sys.executable, '-u', 'score_metric_shards.py',
    '--output-dir', str(METRIC_OUTPUT_DIR),
    '--shard-dir', str(METRIC_SHARD_DIR),
    *SCORE_SCOPE_ARGS,
    '--metrics', METRIC_NAME,
    '--min-free-gb', str(MIN_FREE_GB_FOR_SHARD),
    '--on-unavailable', 'fail',
    '--crimson-api', 'hf',
    '--crimson-batch-size', str(CRIMSON_BATCH_SIZE),
    '--judge-backend', 'ollama',
    '--judge-models', *JUDGE_MODELS,
    '--judge-num-predict', str(JUDGE_NUM_PREDICT),
    '--judge-max-workers', str(JUDGE_MAX_WORKERS),
]

preflight_cmd = [*base_cmd, '--preflight']
run_checked(preflight_cmd)
display_csv_if_exists(METRIC_OUTPUT_DIR / 'metric_preflight.csv')

if RUN_METRIC_SHARD:
    run_checked(base_cmd)
    display_csv_if_exists(METRIC_SHARD_DIR / METRIC_NAME / 'metric_shard_availability.csv')
else:
    print('Set RUN_METRIC_SHARD = True to score this metric shard.')
    print(' '.join(map(str, base_cmd)))
"""


MERGE_NOTEBOOK = r"""
# Final merge and ranking for metric shards

Run this only after the metric shard notebooks have completed. It does not recompute metrics; it merges the shard CSVs from Drive and writes final summaries/rankings.
"""


MERGE_CELL = r"""
RUN_MERGE_AND_RANK = True

merge_cmd = [
    sys.executable, '-u', 'merge_metric_shards.py',
    '--output-dir', str(METRIC_OUTPUT_DIR),
    '--shard-dir', str(METRIC_SHARD_DIR),
    *SCORE_SCOPE_ARGS,
    '--fail-on-missing',
]

if RUN_MERGE_AND_RANK:
    run_checked(merge_cmd)
else:
    print('Set RUN_MERGE_AND_RANK = True to merge all completed metric shards.')
    print(' '.join(map(str, merge_cmd)))

for filename in [
    'metric_shard_merge_audit.csv',
    'metric_summary_scores.csv',
    'metric_ranked_prompts.csv',
    'metric_source_leaderboard.csv',
    'metric_best_prompt_by_model_task.csv',
]:
    display_csv_if_exists(METRIC_OUTPUT_DIR / filename, limit=100)
"""


def metric_notebook(metric: str, title: str) -> dict:
    return {
        "cells": [
            markdown_cell(f"# Metric shard: {title}\n\nThis notebook scores only `{metric}` into Drive shard files. It does not modify generated-output CSVs."),
            code_cell(f"METRIC_NAME = {metric!r}\nprint('Metric shard notebook:', METRIC_NAME)"),
            code_cell(COMMON_SETUP),
            code_cell(RUNNER_HELPERS),
            code_cell(DEPENDENCY_SETUP),
            code_cell(SCORING_CELL),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def merge_notebook() -> dict:
    return {
        "cells": [
            markdown_cell(MERGE_NOTEBOOK),
            code_cell(COMMON_SETUP),
            code_cell(RUNNER_HELPERS),
            code_cell(MERGE_CELL),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(path: Path, notebook: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for prefix, metric, title in METRICS:
        name = f"Metric_{prefix}_{metric}.ipynb"
        nb = metric_notebook(metric, title)
        write_notebook(OUT_DIR / name, nb)
        write_notebook(DESKTOP / name, nb)
    name = "Metric_99_merge_rank.ipynb"
    nb = merge_notebook()
    write_notebook(OUT_DIR / name, nb)
    write_notebook(DESKTOP / name, nb)


if __name__ == "__main__":
    main()
