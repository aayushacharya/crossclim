"""
ESGF dataset search (esg-search Solr API).

ClimatePub4KG Source / Experiment / Variable names are the CMIP6 facet values
(source_id, experiment_id, variable_id), and RCM / Domain names the CORDEX ones
(rcm_name, domain), so graph results feed this directly.

Index nodes are tried in order; the first that answers wins.
  - NCI (Australia) comes first: as of 2026-11-30 CEDA's esg-search returns 404 and
    DKRZ times out. NCI serves the classic API with replicas (70 CMIP6 models for
    pr/historical; CORDEX facets by domain and rcm_name).
  - CEDA / DKRZ answer in ~1 s when up. Their indexes hold their own data plus
    replicas, so replicas are included by default: with replica=false, models
    whose originals live elsewhere (e.g. CESM2 at NCAR) disappear. Listed
    datasets are de-duplicated on master_id; per-model counts are records
    including replica copies.
  - The ORNL ESGF-1.5 bridge indexes the whole federation but takes ~1 min per
    query, rejects `fields`, and keeps only the last value of a repeated facet,
    so it is the last fallback and multi-value facets are filtered client-side.
"""

import os

import httpx

ESGF_INDEX_NODES = [
    node.strip() for node in os.getenv(
        "ESGF_INDEX_NODES",
        "https://esgf.nci.org.au/esg-search/search,"
        "https://esgf.ceda.ac.uk/esg-search/search,https://esgf-data.dkrz.de/esg-search/search,"
        "https://esgf-node.ornl.gov/esgf-1-5-bridge",
    ).split(",") if node.strip()
]
FIELDS = "id,master_id,replica,source_id,experiment_id,variable_id,table_id,member_id,grid_label,version,data_node,number_of_files,size"


def _first(value):
    return value[0] if isinstance(value, list) and value else value


CORDEX_FIELDS = ("id,master_id,replica,rcm_name,rcm_version,domain,driving_model,experiment,ensemble,variable,"
                 "time_frequency,institute,version,data_node,number_of_files,size")


def esgf_dataset_search(facets: dict[str, list[str]], limit: int = 40, timeout: float = 150.0,
                        include_replicas: bool = True, fields: str = FIELDS, count_facet: str = "source_id") -> dict:
    """source_counts holds dataset records per value of `count_facet` (source_id for CMIP6, rcm_name for CORDEX)."""
    errors = []
    for node in ESGF_INDEX_NODES:
        bridge = "esgf-1-5-bridge" in node
        params = [("type", "Dataset"), ("latest", "true"), ("format", "application/solr+json"),
                  ("limit", str(limit * 3 if limit and include_replicas else limit)), ("facets", count_facet)]
        if not include_replicas:
            params.append(("replica", "false"))
        if not bridge:
            params.append(("fields", fields))
        post_filters = {}
        for facet, values in facets.items():
            values = [v for v in values if v]
            if bridge and len(values) > 1:
                post_filters[facet] = set(values)
                continue
            params += [(facet, v) for v in values]

        try:
            response = httpx.get(node, params=params, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            facet_values = data.get("facet_counts", {}).get("facet_fields", {}).get(count_facet, [])
            counts = dict(zip(facet_values[::2], facet_values[1::2]))
            docs = data["response"]["docs"]
            total = data["response"]["numFound"]
        except Exception as exc:  # malformed or failed reply: try the next index node
            errors.append(f"{node}: {type(exc).__name__}: {str(exc)[:200]}")
            continue

        if post_filters:
            docs = [d for d in docs if all(_first(d.get(f)) in allowed for f, allowed in post_filters.items())]
            if count_facet in post_filters:
                counts = {k: v for k, v in counts.items() if k in post_filters[count_facet]}
                total = sum(counts.values())

        # One entry per dataset: prefer the original over replica copies.
        unique = {}
        for doc in sorted(docs, key=lambda d: bool(_first(d.get("replica")))):
            unique.setdefault(doc.get("master_id") or doc["id"].split("|")[0], doc)
        return dict(index_node=node, url=str(response.url), total=total, docs=list(unique.values())[:limit],
                    source_counts=counts, replicas_included=include_replicas)
    raise RuntimeError("ESGF search failed on all index nodes: " + "; ".join(errors))


FILE_FIELDS = "id,title,size,url,checksum,checksum_type,dataset_id,data_node"


def esgf_file_search(dataset_ids: list[str], limit: int = 100, timeout: float = 150.0) -> dict:
    """Files of ESGF datasets. dataset_ids are full ids including '|data_node'."""
    errors = []
    for node in ESGF_INDEX_NODES:
        bridge = "esgf-1-5-bridge" in node
        params = [("type", "File"), ("format", "application/solr+json"), ("limit", str(limit))]
        if not bridge:
            params.append(("fields", FILE_FIELDS))
        params += [("dataset_id", d) for d in dataset_ids]
        try:
            response = httpx.get(node, params=params, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            docs = data["response"]["docs"]
            total = data["response"]["numFound"]
        except Exception as exc:  # malformed or failed reply: try the next index node
            errors.append(f"{node}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        if bridge and len(dataset_ids) > 1:  # bridge keeps only the last repeated facet value
            docs = [d for d in docs if d.get("dataset_id") in dataset_ids]
        files = []
        for doc in docs:
            urls = {}
            for entry in doc.get("url", []):
                url, _, service = entry.split("|")
                urls[service] = url
            files.append(dict(dataset_id=doc.get("dataset_id"), file=doc.get("title"), size=doc.get("size"),
                              data_node=doc.get("data_node"), http_url=urls.get("HTTPServer"),
                              opendap_url=urls.get("OPENDAP", "").removesuffix(".html") or None,
                              checksum=_first(doc.get("checksum")), checksum_type=_first(doc.get("checksum_type"))))
        return dict(index_node=node, url=str(response.url), total=total, files=files)
    raise RuntimeError("ESGF file search failed on all index nodes: " + "; ".join(errors))
