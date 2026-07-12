import json
import mteb
import argparse
import os
from huggingface_hub import snapshot_download
from mteb.abstasks.AbsTaskRetrieval import AbsTaskRetrieval
from mteb.abstasks.TaskMetadata import TaskMetadata

def download_rank1_run_files(local_dir="rank1-run-files"):
    if not os.path.exists(local_dir) or not os.listdir(local_dir):
        print("⚠️  rank1-run-files not found! Downloading from huggingface_hub...")
        snapshot_download(
            repo_id="jhu-clsp/rank1-run-files",
            repo_type="dataset",
            local_dir=local_dir,
            local_dir_use_symlinks=False
        )
        print("✅ Download completed!")
    else:
        print(f"✅ rank1-run-files found at {local_dir}")

def get_rank1_path(dataset_name, subset, run_files_dir="rank1-run-files"):
    if dataset_name == "BrightRetrieval" and subset:
        return os.path.join(run_files_dir, f"{subset}_bm25_long_False", "score.json")
    
    # Map back to BEIR names for rank1 run files if needed
    beir_mapping = {
        "TRECCOVID": "trec-covid",
        "FiQA2018": "fiqa",
        "Touche2020": "webis-touche2020",
        "QuoraRetrieval": "quora",
        "DBPedia": "dbpedia-entity",
        "ClimateFEVER": "climate-fever",
        "NQ": "nq"
    }
    
    # Base names to check
    base_names = [dataset_name]
    if dataset_name.endswith("Retrieval"):
        base_names.append(dataset_name[:-9])
    if dataset_name in beir_mapping:
        base_names.append(beir_mapping[dataset_name])
    
    # Try multiple common patterns
    patterns = []
    for base in base_names:
        patterns.extend([
            os.path.join(run_files_dir, f"{base}_{subset}_predictions.json"),
            os.path.join(run_files_dir, f"{base}_default_predictions.json"),
            os.path.join(run_files_dir, f"{base}_predictions.json"),
            os.path.join(run_files_dir, f"{base}_{subset.split('-')[0]}_predictions.json"),
            os.path.join(run_files_dir, f"{base.lower()}_{subset}_predictions.json"),
            os.path.join(run_files_dir, f"{base.lower()}_default_predictions.json"),
            os.path.join(run_files_dir, f"{base.lower()}_predictions.json"),
            # specifically for datasets that only have dev splits like Quora
            os.path.join(run_files_dir, f"{base}_dev_predictions.json"),
            os.path.join(run_files_dir, f"{base.lower()}_dev_predictions.json")
        ])
    
    # remove duplicates and empty
    patterns = list(dict.fromkeys(p for p in patterns if p))
    
    for p in patterns:
        if os.path.exists(p):
            return p
            
    print(f"❌ Error: Cannot find rank1-run-files for {dataset_name} ({subset}). Checked:")
    for p in patterns:
        print(f"  - {p}")
    return None

def export_mteb_to_jsonl(dataset_name, output_jsonl, split="test", subset="default", run_files_dir="rank1-run-files", top_k=100):
    print(f"Loading MTEB task: {dataset_name} (subset: {subset}, split: {split})...")
    task = mteb.get_task(dataset_name)
    task.load_data(eval_splits=[split])
    
    # In newer MTEB versions (>=1.14), task.dataset is None and instead task.corpus/task.queries are used
    if getattr(task, "dataset", None) is None:
        if not hasattr(task, "corpus"):
            print(f"Error: task.dataset is None and no task.corpus found.")
            return
            
        print("Using task.corpus/task.queries API for newer MTEB versions")
        
        # Determine the dict structure (some tasks wrap in subset, some don't)
        if subset in task.corpus and split in task.corpus[subset]:
            corpus_raw = task.corpus[subset][split]
            queries_raw = task.queries[subset][split]
        elif split in task.corpus:
            corpus_raw = task.corpus[split]
            queries_raw = task.queries[split]
        else:
            print(f"Error: {subset}/{split} not found in task.corpus")
            return
            
        # Normalize corpus_map
        if isinstance(corpus_raw, dict):
            corpus_map = {str(k): v for k, v in corpus_raw.items()}
        else:
            corpus_map = {str(doc["id"]): doc for doc in corpus_raw}
            
        # Normalize queries_map
        if isinstance(queries_raw, dict):
            # In MTEB 1.2+, queries is {qid: query_text}
            if len(queries_raw) > 0 and isinstance(list(queries_raw.values())[0], str):
                queries_map = {str(k): {"text": v} for k, v in queries_raw.items()}
            else:
                queries_map = {str(k): v for k, v in queries_raw.items()}
        else:
            queries_map = {str(q["id"]): q for q in queries_raw}
            
    else:
        # Fallback for older MTEB versions
        if subset not in task.dataset or split not in task.dataset[subset]:
            print(f"Error: {subset}/{split} not found in task.dataset")
            return
            
        corpus_list = task.dataset[subset][split]["corpus"]
        queries_list = task.dataset[subset][split]["queries"]
        corpus_map = {str(doc["id"]): doc for doc in corpus_list}
        queries_map = {str(q["id"]): q for q in queries_list}
    
    top_ranked_path = get_rank1_path(dataset_name, subset, run_files_dir)
    if not top_ranked_path:
        return
        
    print(f"Loading BM25 predictions from: {top_ranked_path}")
    with open(top_ranked_path, 'r', encoding='utf-8') as f:
        top_ranked = json.load(f)
        
    print(f"Generating data to: {output_jsonl}")
    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)
    with open(output_jsonl, 'w', encoding='utf-8') as f_out:
        for qid, docs in top_ranked.items():
            if qid == "mteb_model_meta": continue
            qid = str(qid)
            if qid not in queries_map: continue
            
            q_text = queries_map[qid]["text"] if isinstance(queries_map[qid], dict) else queries_map[qid]
            
            # Sort docs by score if it's a dict, otherwise keep original order. Then slice to top_k.
            if isinstance(docs, dict):
                sorted_docs = sorted(docs.items(), key=lambda x: x[1], reverse=True)
                doc_ids = [k for k, v in sorted_docs][:top_k]
            else:
                doc_ids = list(docs)[:top_k]
            
            for did in doc_ids:
                did = str(did)
                if did not in corpus_map: continue
                
                d_info = corpus_map[did]
                if isinstance(d_info, dict):
                    title = d_info.get("title", "")
                    text = d_info.get("text", "")
                elif isinstance(d_info, str):
                    title = ""
                    text = d_info
                else:
                    title = ""
                    text = str(d_info)
                d_text = f"{title} {text}".strip()
                
                # dataset specific dataset name to keep compatibility with split logic
                # Bright datasets use subset name as domain, BEIR uses mapping
                beir_reverse_mapping = {
                    "TRECCOVID": "trec-covid",
                    "FiQA2018": "fiqa",
                    "Touche2020": "webis-touche2020",
                    "QuoraRetrieval": "quora",
                    "DBPedia": "dbpedia-entity",
                    "ClimateFEVER": "climate-fever",
                    "NQ": "nq",
                    "SciFact": "scifact",
                    "ArguAna": "arguana",
                    "SCIDOCS": "scidocs",
                    "NFCorpus": "nfcorpus"
                }
                
                if dataset_name == "BrightRetrieval":
                    domain = subset 
                else:
                    domain = beir_reverse_mapping.get(dataset_name, dataset_name.lower())
                
                row = {
                    "query_id": qid,
                    "query": q_text,
                    "doc_id": did,
                    "doc_text": d_text,
                    "domain": domain
                }
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                
    print(f"✅ Data exported to: {output_jsonl}")

class TRECDL2019(AbsTaskRetrieval):
    ignore_identical_ids = True

    metadata = TaskMetadata(
        name="TRECDL2019",
        dataset={
            "path": "whybe-choi/trec-dl-2019",
            "revision": "cbb055c2528c544edf84db8ec6aef1885ec8cfda",
        },
        description="TREC Deep Learning Track 2019 passage ranking task. The task involves retrieving relevant passages from the MS MARCO collection given web search queries. Queries have multi-graded relevance judgments.",
        reference="https://microsoft.github.io/msmarco/TREC-Deep-Learning-2019",
        type="Retrieval",
        category="s2p",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2019-01-01", "2019-12-31"),
        domains=[
            "Encyclopaedic",
            "Academic",
            "Blog",
            "News",
            "Medical",
            "Government",
            "Reviews",
            "Non-fiction",
            "Social",
            "Web",
        ],
        task_subtypes=["Question answering"],
        license="msr-la-nc",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
""",
        prompt={
            "query": "Given a web search query, retrieve relevant passages that answer the query"
        },
    )


class TRECDL2020(AbsTaskRetrieval):
    ignore_identical_ids = True

    metadata = TaskMetadata(
        name="TRECDL2020",
        dataset={
            "path": "whybe-choi/trec-dl-2020",
            "revision": "83d7d3532f3fa653f132da188bbaa852d959d6f9",
        },
        description="TREC Deep Learning Track 2020 passage ranking task. The task involves retrieving relevant passages from the MS MARCO collection given web search queries. Queries have multi-graded relevance judgments.",
        reference="https://microsoft.github.io/msmarco/TREC-Deep-Learning-2020",
        type="Retrieval",
        category="s2p",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2020-01-01", "2020-12-31"),
        domains=[
            "Encyclopaedic",
            "Academic",
            "Blog",
            "News",
            "Medical",
            "Government",
            "Reviews",
            "Non-fiction",
            "Social",
            "Web",
        ],
        task_subtypes=["Question answering"],
        license="msr-la-nc",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
""",
        prompt={
            "query": "Given a web search query, retrieve relevant passages that answer the query"
        },
    )


def export_dl_to_jsonl(dataset_name, output_jsonl, top_k=100):
    import os
    import json
    from collections import defaultdict
    from tqdm import tqdm
    
    # Use Custom MTEB Class to Load Query & Corpus Text safely and quickly
    print(f"[*] Loading Custom MTEB Task for {dataset_name} to get corpus and queries...")
    task = TRECDL2019() if dataset_name == "dl19" else TRECDL2020()
    task.load_data(eval_splits=["test"])
    
    # 1. Acquire Candidate Predictions directly from MTEB qrels (relevant_docs)
    print(f"[*] Parsing candidates directly from MTEB relevant_docs (qrels)...")
    predictions = defaultdict(list)
    
    # MTEB usually stores qrels in task.relevant_docs
    if hasattr(task, "relevant_docs"):
        # Format might be {"test": {"qid": {"did": score}}}
        qrels_data = task.relevant_docs.get("test", task.relevant_docs.get("default", {}).get("test", {}))
        for qid, docs in qrels_data.items():
            for did in docs.keys():
                predictions[str(qid)].append(str(did))
    else:
        print(f"❌ Error: Could not find relevant_docs in MTEB task for {dataset_name}.")
        return

    # Safely extract dictionaries mapped by string ID
    if getattr(task, "dataset", None) is None:
        corpus_raw = task.corpus.get("test", task.corpus.get("default", {}).get("test", {}))
        queries_raw = task.queries.get("test", task.queries.get("default", {}).get("test", {}))
        
        if isinstance(corpus_raw, dict):
            corpus_map = {str(k): v for k, v in corpus_raw.items()}
        else:
            corpus_map = {str(doc["id"]): doc for doc in corpus_raw}
            
        if isinstance(queries_raw, dict):
            if len(queries_raw) > 0 and isinstance(list(queries_raw.values())[0], str):
                queries_map = {str(k): {"text": v} for k, v in queries_raw.items()}
            else:
                queries_map = {str(k): v for k, v in queries_raw.items()}
        else:
            queries_map = {str(q["id"]): q for q in queries_raw}
    else:
        corpus_list = task.dataset["default"]["test"]["corpus"]
        queries_list = task.dataset["default"]["test"]["queries"]
        corpus_map = {str(doc["id"]): doc for doc in corpus_list}
        queries_map = {str(q["id"]): q for q in queries_list}
        
    # 3. Write final JSONL combining candidate TSV hits + text from MTEB dataset
    print(f"[*] Extracting documents and writing JSONL...")
    with open(output_jsonl, 'w', encoding='utf-8') as f_out:
        for qid, doc_ids in tqdm(predictions.items(), desc="Writing JSONL"):
            qid_str = str(qid)
            if qid_str not in queries_map: continue
            q_text = queries_map[qid_str]["text"] if isinstance(queries_map[qid_str], dict) else queries_map[qid_str]
            
            for did in doc_ids:
                did_str = str(did)
                if did_str not in corpus_map: continue
                
                d_info = corpus_map[did_str]
                if isinstance(d_info, dict):
                    title = d_info.get("title", "")
                    text = d_info.get("text", "")
                elif isinstance(d_info, str):
                    title = ""
                    text = d_info
                else:
                    title = ""
                    text = str(d_info)
                d_text = f"{title} {text}".strip()
                
                row = {
                    "query_id": qid_str,
                    "query": q_text,
                    "doc_id": did_str,
                    "doc_text": d_text,
                    "domain": dataset_name
                }
                f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"✅ DL Data exported to {output_jsonl} via Custom MTEB class + Qrels")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mteb_task", required=True)
    parser.add_argument("--subset", default="default")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", required=True)
    parser.add_argument("--run_files_dir", default="rank1-run-files")
    parser.add_argument("--top_k", type=int, default=100, help="Number of top documents to evaluate per query")
    parser.add_argument("--download", action="store_true", help="Download rank1-run-files if missing")
    args = parser.parse_args()
    
    if args.mteb_task.lower() in ["dl19", "dl20", "trecdl2019", "trecdl2020", "unknown"]:
        dataset_name = "dl19" if "19" in args.mteb_task.lower() else "dl20"
        export_dl_to_jsonl(dataset_name, args.output, args.top_k)
    else:
        if args.download:
            download_rank1_run_files(args.run_files_dir)
        export_mteb_to_jsonl(args.mteb_task, args.output, args.split, args.subset, args.run_files_dir, args.top_k)
