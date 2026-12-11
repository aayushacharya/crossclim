#!/bin/bash
# Table 2 on the 90-question template set with a Gemini model (paid API), all systems in variants.py, 4 workers.
# Same procedure as run_table2.sh: errored/empty answers rerun once, each system scored when it finishes.
# Run: cd eval && bash run_table2_gemini.sh gemini-2.5-flash [variant ...]
set -u
[ -n "${CONDA_ENV:-}" ] && source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate "$CONDA_ENV"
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
  python run_system.py --backend gemini --model "$model" --items $items --field question --variant $v \
    --run-name $name --workers 4 >> output/runs/${name}.log 2>&1
  bad=$(python -c "import json; print(','.join(r['id'] for r in map(json.loads, open('$f')) if r['error'] or not r['answer']))")
  if [ -n "$bad" ]; then
    echo "$(date '+%m-%d %H:%M') rerun $model $v: $bad"
    python -c "import json; L=[l for l in open('$f') if json.loads(l)['id'] not in '$bad'.split(',')]; open('$f','w').writelines(L)"
    python run_system.py --backend gemini --model "$model" --items $items --field question --variant $v \
      --run-name $name --ids "$bad" --workers 4 >> output/runs/${name}.log 2>&1
  fi
  timeout 1800 python score.py $f --items $items > output/runs/${name}.score.txt 2>&1
  echo "$(date '+%m-%d %H:%M') done $model $v: $(grep '  ALL' output/runs/${name}.score.txt | cut -c1-120)"
done
