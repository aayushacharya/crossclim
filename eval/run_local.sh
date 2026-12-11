#!/bin/bash
# Planner (full) and single agent on local Ollama models, one model at a time, one request at a time
# (two parallel requests at a 96k context crashed the shared server). Only the 45 scored questions.
# Questions that end in an error (e.g. a server crash) are rerun once. Each run is scored.
# Run: cd eval && bash run_local.sh qwen3.8:27b llama3.3:latest deepseek-r1:70b
set -u
[ -n "${CONDA_ENV:-}" ] && source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$CONDA_ENV"
ids=$(python -c "import json; print(','.join(i['id'] for i in map(json.loads, open('output/benchmark_draft.jsonl')) if i['answerable'] and i['gold']))")
for model in "$@"; do
  tag=$(echo "$model" | tr ':.' '--')
  for v in full single; do
    f=output/runs/${v}_${tag}_r1.jsonl
    echo "$(date +%H:%M) start $model $v"
    python run_system.py --backend ollama --model "$model" --field question_draft --variant $v --run-name ${v}_${tag}_r1 \
      --ids "$ids" --workers 1 >> output/runs/${v}_${tag}_r1.log 2>&1
    bad=$(python -c "import json; print(','.join(r['id'] for r in map(json.loads, open('$f')) if r['error'] or not r['answer']))")
    if [ -n "$bad" ]; then
      echo "$(date +%H:%M) rerun $model $v: $bad"
      python -c "import json; L=[l for l in open('$f') if json.loads(l)['id'] not in '$bad'.split(',')]; open('$f','w').writelines(L)"
      python run_system.py --backend ollama --model "$model" --field question_draft --variant $v --run-name ${v}_${tag}_r1 \
        --ids "$bad" --workers 1 >> output/runs/${v}_${tag}_r1.log 2>&1
    fi
    timeout 1500 python score.py $f > output/runs/${v}_${tag}_r1.score.txt 2>&1
    echo "$(date +%H:%M) done $model $v: $(grep '  ALL' output/runs/${v}_${tag}_r1.score.txt | cut -c1-110)"
  done
done
