"""
Global name vocabularies per answer key, so precision charges any named entity of the right kind
(including names a no-tools model recalls from memory), not only names in the run's own tables.
Writes output/vocab.json. Run: python build_vocab.py
"""
import json

from common import CLM_GRAPH, EVAL_DIR, GES_GRAPH, esgf_facet_counts, sparql_paged

datasets = [r[0] for r in sparql_paged(f"""SELECT DISTINCT ?l WHERE {{ GRAPH <{GES_GRAPH}> {{
  ?d a ges:Dataset ; rdfs:label ?l }} }} ORDER BY ?l""", page=1500)]
sources = [r[0] for r in sparql_paged(f"""SELECT DISTINCT ?n WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?s a clm:Source ; clm:name ?n }} }} ORDER BY ?n""", page=1500)]
rcms = [r[0] for r in sparql_paged(f"""SELECT DISTINCT ?n WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?s a clm:RCM ; clm:name ?n }} }} ORDER BY ?n""", page=1500)]
cmip6 = list(esgf_facet_counts(dict(project="CMIP6"), "source_id")["counts"])
cmip5 = list(esgf_facet_counts(dict(project="CMIP5"), "model")["counts"])
cordex = list(esgf_facet_counts(dict(project="CORDEX"), "rcm_name")["counts"])
vocab = dict(dataset=sorted(set(datasets)), source_id=sorted(set(sources) | set(cmip6) | set(cmip5)),
             rcm_name=sorted(set(rcms) | set(cordex)))
(EVAL_DIR / "output" / "vocab.json").write_text(json.dumps(vocab))
print({k: len(v) for k, v in vocab.items()})
