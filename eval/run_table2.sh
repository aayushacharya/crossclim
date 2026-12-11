#!/bin/bash
# Table 2 (end-to-end results) on the 90-question template set, one local Ollama model, all systems in variants.py.
# Uses a private Ollama server (default http://127.0.0.1:11535, started on one GPU, see below) and one request at a
# time. Questions that end in an error (e.g. a server crash) are rerun once. Each system is scored when it finishes.
#
# Server (GPU 3 only; Vulkan off, or Ollama also sees the other GPUs):
#   CUDA_VISIBLE_DEVICES=3 OLLAMA_VULKAN=false OLLAMA_HOST=127.0.0.1:11535 OLLAMA_MODELS=$HOME/.ollama/models \
#   OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=30m nohup ollama serve &
# Run: cd eval && bash run_table2.sh qwen3.8:27b [variant ...]
set -u
[ -n "${CONDA_ENV:-}" ] && source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$CONDA_ENV"
export OLLAMA_HOST_URL=${OLLAMA_HOST_URL:-http://127.0.0.1:11535}
model=$1; shift
variants=${*:-full single nocrosswalk only_climate only_nasa only_esgf generic_mcp notools}
items=$PWD/output/template_dataset.jsonl  # absolute: run_system.py changes directory
tag=$(echo "$model" | tr ':.' '--')
out=${OUT_DIR:-table2_rerun}  # output/runs/table2 holds the paper runs; run_system.py resumes, so a new folder reruns everything
mkdir -p output/runs/$out
for v in $variants; do
  name=$out/${v}_${tag}_r1
  f=output/runs/${name}.jsonl
  echo "$(date '+%m-%d %H:%M') start $model $v"
  python run_system.py --backend ollama --model "$model" --items $items --field question --variant $v \
    --run-name $name --workers 1 >> output/runs/${name}.log 2>&1
  bad=$(python -c "import json; print(','.join(r['id'] for r in map(json.loads, open('$f')) if r['error'] or not r['answer']))")
  if [ -n "$bad" ]; then
    echo "$(date '+%m-%d %H:%M') rerun $model $v: $bad"
    python -c "import json; L=[l for l in open('$f') if json.loads(l)['id'] not in '$bad'.split(',')]; open('$f','w').writelines(L)"
    python run_system.py --backend ollama --model "$model" --items $items --field question --variant $v \
      --run-name $name --ids "$bad" --workers 1 >> output/runs/${name}.log 2>&1
  fi
  timeout 1800 python score.py $f --items $items > output/runs/${name}.score.txt 2>&1
  echo "$(date '+%m-%d %H:%M') done $model $v: $(grep '  ALL' output/runs/${name}.score.txt | cut -c1-120)"
done
