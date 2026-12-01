#!/usr/bin/env python3
"""
Verify the 13 input human genes against MyGene.info (including HGNC IDs), NCBI Gene,
and Ensembl REST APIs, and query recognized web enrichment platforms:
g:Profiler, Enrichr, and PANTHER.
All raw responses are preserved in Results/Raw_Web_Platform_Results/.
"""

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_FILE = os.path.join(PROJECT_ROOT, "data", "enrichment", "Input_13_Genes.txt")
RAW_DIR = os.path.join(PROJECT_ROOT, "results", "functional_enrichment", "Raw_Web_Platform_Results")
os.makedirs(RAW_DIR, exist_ok=True)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    GENES = [line.strip() for line in f if line.strip()]

assert len(GENES) == 13, f"Expected 13 genes, got {len(GENES)}"


def http_json(url, method="GET", data=None, headers=None, timeout=15):
    hdrs = {"Accept": "application/json", "User-Agent": "ScientificEnrichmentPipeline/1.0"}
    if headers:
        hdrs.update(headers)
    body = None
    if data is not None:
        if isinstance(data, (dict, list)):
            body = json.dumps(data).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        elif isinstance(data, bytes):
            body = data
        else:
            body = str(data).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, dict(resp.headers), json.loads(raw)


def verify_genes():
    print("=== 1. Verifying genes via MyGene.info (HGNC), NCBI Gene, and Ensembl ===")
    hgnc_status = "unknown"
    try:
        http_json("https://rest.hgnc.org/fetch/symbol/ABCA8", timeout=4)
        hgnc_status = "available"
    except Exception as e:
        hgnc_status = f"unavailable ({e})"
    print(f"  Direct rest.hgnc.org probe: {hgnc_status}")

    results = []
    for g in GENES:
        entry = {"input_gene": g, "mygene": None, "ensembl": None, "ncbi": None}

        # MyGene.info exact symbol query
        try:
            q = urllib.parse.quote(f"symbol:{g}")
            _, _, d = http_json(
                f"https://mygene.info/v3/query?q={q}&species=human&fields=symbol,name,entrezgene,ensembl.gene,HGNC,alias,type_of_gene",
                timeout=10,
            )
            hits = [h for h in d.get("hits", []) if h.get("symbol") == g]
            if not hits and d.get("hits"):
                hits = d.get("hits", [])
            entry["mygene"] = hits[0] if hits else None
        except Exception as e:
            entry["mygene_error"] = str(e)

        # Ensembl REST
        try:
            _, _, d = http_json(
                f"https://rest.ensembl.org/xrefs/symbol/homo_sapiens/{urllib.parse.quote(g)}?content-type=application/json",
                timeout=10,
            )
            entry["ensembl"] = [x for x in d if x.get("type") == "gene"]
        except Exception as e:
            entry["ensembl_error"] = str(e)

        # NCBI E-utilities esearch + esummary
        try:
            term = urllib.parse.quote(f"{g}[Gene Name] AND Homo sapiens[Organism]")
            _, _, s = http_json(
                f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gene&term={term}&retmode=json",
                timeout=10,
            )
            ids = s.get("esearchresult", {}).get("idlist", [])
            if ids:
                id_str = ",".join(ids[:5])
                _, _, sm = http_json(
                    f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gene&id={id_str}&retmode=json",
                    timeout=10,
                )
                entry["ncbi"] = {uid: sm.get("result", {}).get(uid) for uid in ids[:5]}
        except Exception as e:
            entry["ncbi_error"] = str(e)

        results.append(entry)
        mg = entry["mygene"] or {}
        hgnc_val = mg.get("HGNC")
        entrez_val = mg.get("entrezgene")
        ens_mg = mg.get("ensembl", {})
        if isinstance(ens_mg, list):
            ens_mg_id = ";".join(x.get("gene", "") for x in ens_mg)
        elif isinstance(ens_mg, dict):
            ens_mg_id = ens_mg.get("gene")
        else:
            ens_mg_id = None
        ens_rest_ids = [x.get("id") for x in (entry["ensembl"] or [])]
        print(f"  {g:10s} -> Sym:{mg.get('symbol')} | HGNC:{hgnc_val} | Entrez:{entrez_val} | Ensembl:{ens_mg_id} (REST:{ens_rest_ids})")
        time.sleep(0.15)

    out_path = os.path.join(RAW_DIR, "gene_verification_hgnc_ncbi_ensembl.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "direct_hgnc_rest_probe": hgnc_status,
                "input_genes": GENES,
                "records": results,
            },
            f,
            indent=2,
        )
    print(f"Saved gene verification to {out_path}")


def query_gprofiler():
    print("\n=== 2. Querying g:Profiler (g:GOSt) ===")
    try:
        _, _, ver = http_json("https://biit.cs.ut.ee/gprofiler/api/util/data_versions?organism=hsapiens", timeout=20)
        with open(os.path.join(RAW_DIR, "gprofiler_data_versions.json"), "w", encoding="utf-8") as f:
            json.dump(ver, f, indent=2)
    except Exception as e:
        print(f"  g:Profiler version check warning: {e}")

    for label, method, thresh, all_res in [
        ("fdr_0.05", "fdr", 0.05, False),
        ("fdr_all_unfiltered", "fdr", 1.0, True),
        ("gSCS_0.05", "g_SCS", 0.05, False),
    ]:
        payload = {
            "organism": "hsapiens",
            "query": GENES,
            "sources": ["GO:BP", "GO:CC", "GO:MF", "KEGG"],
            "user_threshold": thresh,
            "significance_threshold_method": method,
            "all_results": all_res,
            "no_iea": False,
            "domain_scope": "annotated",
        }
        try:
            _, _, resp = http_json(
                "https://biit.cs.ut.ee/gprofiler/api/gost/profile/",
                method="POST",
                data=payload,
                timeout=45,
            )
            out_path = os.path.join(RAW_DIR, f"gprofiler_{label}.json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(resp, f, indent=2)
            res = resp.get("result", [])
            counts = {}
            for r in res:
                src = r.get("source")
                counts[src] = counts.get(src, 0) + 1
            print(f"  g:Profiler ({label}): total={len(res)}, by source={counts}")
        except Exception as e:
            print(f"  g:Profiler ({label}) ERROR: {e}")


def query_enrichr():
    print("\n=== 3. Querying Enrichr ===")
    boundary = "----ScientificBoundary7MA4YWxkTrZu0gW"
    genes_str = "\n".join(GENES)
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="list"\r\n\r\n{genes_str}\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="description"\r\n\r\n13_common_genes_hsapiens\r\n'
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    try:
        _, _, add_resp = http_json(
            "https://maayanlab.cloud/Enrichr/addList",
            method="POST",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            timeout=20,
        )
        user_list_id = add_resp.get("userListId")
        print(f"  Enrichr userListId: {user_list_id}")
        with open(os.path.join(RAW_DIR, "enrichr_addList.json"), "w", encoding="utf-8") as f:
            json.dump(add_resp, f, indent=2)

        _, _, view_resp = http_json(f"https://maayanlab.cloud/Enrichr/view?userListId={user_list_id}", timeout=20)
        with open(os.path.join(RAW_DIR, "enrichr_view.json"), "w", encoding="utf-8") as f:
            json.dump(view_resp, f, indent=2)

        libs = [
            "GO_Biological_Process_2025",
            "GO_Cellular_Component_2025",
            "GO_Molecular_Function_2025",
            "KEGG_2021_Human",
            "GO_Biological_Process_2023",
            "GO_Cellular_Component_2023",
            "GO_Molecular_Function_2023",
        ]
        for lib in libs:
            try:
                _, _, enr = http_json(
                    f"https://maayanlab.cloud/Enrichr/enrich?userListId={user_list_id}&backgroundType={lib}",
                    timeout=30,
                )
                rows = enr.get(lib, [])
                sig = [r for r in rows if len(r) > 6 and r[6] < 0.05]
                out_p = os.path.join(RAW_DIR, f"enrichr_{lib}.json")
                with open(out_p, "w", encoding="utf-8") as f:
                    json.dump(enr, f, indent=2)
                print(f"  Enrichr {lib}: total_terms={len(rows)}, adj_p<0.05={len(sig)}")
            except Exception as e:
                print(f"  Enrichr {lib} ERROR: {e}")
    except Exception as e:
        print(f"  Enrichr upload ERROR: {e}")


def query_panther():
    print("\n=== 4. Querying PANTHER Overrepresentation API ===")
    try:
        _, _, ds = http_json("https://pantherdb.org/services/oai/pantherdb/supportedannotdatasets", timeout=20)
        with open(os.path.join(RAW_DIR, "panther_supported_datasets.json"), "w", encoding="utf-8") as f:
            json.dump(ds, f, indent=2)
    except Exception as e:
        print(f"  PANTHER datasets check warning: {e}")

    annot_sets = {
        "GO_BP": "GO:0008150",
        "GO_CC": "GO:0005575",
        "GO_MF": "GO:0003674",
        "PANTHER_PATHWAY": "ANNOT_TYPE_ID_PANTHER_PATHWAY",
    }
    gene_csv = ",".join(GENES)
    for label, ds_id in annot_sets.items():
        params = urllib.parse.urlencode(
            {
                "geneInputList": gene_csv,
                "organism": "9606",
                "annotDataSet": ds_id,
                "enrichmentTestType": "FISHER",
                "correction": "FDR",
            }
        )
        url = f"https://pantherdb.org/services/oai/pantherdb/enrich/overrep?{params}"
        try:
            _, _, resp = http_json(url, method="POST", data=b"", timeout=45)
            out_p = os.path.join(RAW_DIR, f"panther_{label}.json")
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(resp, f, indent=2)
            res = resp.get("results", {}).get("result", [])
            if isinstance(res, dict):
                res = [res]
            sig = [
                r
                for r in res
                if isinstance(r, dict)
                and float(r.get("fdr", 1.0)) < 0.05
                and str(r.get("plus_minus", "+")) == "+"
            ]
            print(f"  PANTHER {label}: total={len(res)}, overrepresented FDR<0.05: {len(sig)}")
        except Exception as e:
            print(f"  PANTHER {label} ERROR: {e}")


if __name__ == "__main__":
    verify_genes()
    query_gprofiler()
    query_enrichr()
    query_panther()
    print("\nCompleted web platform queries.")
