import argparse
import json
import logging
import os
import mteb
from mteb import MTEB

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from mteb.models import SearchProtocol
except ImportError:
    class SearchProtocol: pass

class OfflineJSONLReranker(SearchProtocol):
    """
    """
    def __init__(self, jsonl_path, score_field="score"):
        self.scores = {}
        logger.info(f"Loading pre-computed scores from: {jsonl_path} (using field: '{score_field}') ...")
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                data = json.loads(line)
                qid = str(data.get("query_id", data.get("qid", data.get("id", ""))))
                did = str(data.get("doc_id", data.get("did", "")))
                
                score = float(data.get(score_field, -10000.0))
                
                if qid not in self.scores:
                    self.scores[qid] = {}
                self.scores[qid][did] = score
        
        class DummyConfig: _commit_hash = "N/A"
        class DummyModelCard:
            model_name = "Offline-Pipeline-Reranker"
            base_model = "Offline-Pipeline-Reranker"
            base_model_revision = "main"
            language = ["en"]
        
        # MTEB internally uses these to build `{output_folder}/{model_name}/{revision}`. 
        # By setting them to empty/current dir equivalents, it dumps right into output_folder.
        class DummyModel:
            config = DummyConfig()
            name_or_path = "."
            mteb_model_meta = type('ModelMeta', (), {'name': '.', 'revision': '.', 'model_name_as_path': lambda self: '.'})()
        
        self.model = DummyModel()
        self.model.name_or_path = "."
        self.model_card_data = DummyModelCard()

    def index(self, *args, **kwargs):
        pass # 离线无需建索引

    def search(self, queries, **kwargs):
        """Native search for MTEB 2.x SearchProtocol"""
        return self._do_search(queries)

    def offline_search(self, queries):
        """Monkey-patched search for MTEB 1.x"""
        return self._do_search(queries)

    def _do_search(self, queries):
        results = {}
        # Handle both MTEB 1.x (dict) and 2.x (list/Dataset of dicts) query formats
        query_iterable = queries if isinstance(queries, dict) else queries
        for q in query_iterable:
            qid = str(q) if isinstance(queries, dict) else str(q["id"])
            
            # Fuzzy match QID for BrightRetrieval edge cases
            matched_qid = None
            if qid in self.scores and self.scores[qid]:
                matched_qid = qid
            elif f"{qid}.json" in self.scores and self.scores[f"{qid}.json"]:
                matched_qid = f"{qid}.json"
            elif qid.endswith(".json") and qid[:-5] in self.scores and self.scores[qid[:-5]]:
                matched_qid = qid[:-5]
            else:
                short_qid = qid.split("/")[-1]
                if short_qid in self.scores and self.scores[short_qid]:
                    matched_qid = short_qid
                elif short_qid.endswith(".json") and short_qid[:-5] in self.scores and self.scores[short_qid[:-5]]:
                    matched_qid = short_qid[:-5]

            if matched_qid is not None:
                results[qid] = self.scores[matched_qid]
            else:
                # Provide a dummy score for queries that have no candidates to prevent MTEB crash 
                # (MTEB's nAUC metric calculation crashes on empty lists: IndexError: list index out of range)
                logger.warning(f"Could not find candidates for QID: {qid} in scored JSONL. Returning dummy candidate.")
                # Return at least TWO dummy candidates, some metrics (like nAUC) fail with only 1.
                results[qid] = {"dummy_doc_1": -10000.0, "dummy_doc_2": -10001.0}
        return results

# MONKEY PATCH MTEB 1.x RetrievalEvaluator to bypass DenseRetrieval (encode)
try:
    import mteb.evaluation.evaluators as ev
    if hasattr(ev, "DenseRetrievalExactSearch"):
        old_search = ev.DenseRetrievalExactSearch.search
        
        def patch_search(self, corpus, queries, top_k, **kwargs):
            # Extract the actual model from the DRES wrapper
            original_model = self.model.model if hasattr(self.model, "model") else self.model
            if hasattr(original_model, "offline_search"):
                return original_model.offline_search(queries)
            return old_search(self, corpus, queries, top_k, **kwargs)
            
        ev.DenseRetrievalExactSearch.search = patch_search
        logger.info("Successfully monkey-patched MTEB 1.x DenseRetrievalExactSearch to support offline scores.")

    # MONKEY PATCH RetrievalEvaluator.evaluate to prevent nAUC crash when queries != qrels
    if hasattr(ev, "RetrievalEvaluator"):
        old_evaluate = ev.RetrievalEvaluator.evaluate
        @staticmethod
        def patch_evaluate(qrels, results, k_values, ignore_identical_ids=False):
            # Filter results to ONLY include keys present in qrels
            filtered_results = {k: v for k, v in results.items() if k in qrels}
            return old_evaluate(qrels, filtered_results, k_values, ignore_identical_ids)
        ev.RetrievalEvaluator.evaluate = patch_evaluate
        
        # We must also patch evaluate_abstention directly because it's prone to IndexError
        # if the shapes of conf_scores and metric_scores differ (which happens when queries > qrels)
        old_evaluate_abstention = ev.RetrievalEvaluator.evaluate_abstention
        @staticmethod
        def patch_evaluate_abstention(results, metric_scores):
            # Check if lengths match before attempting to calculate nAUC to prevent numpy IndexError
            if not metric_scores: return {}
            metric_len = len(list(metric_scores.values())[0])
            if len(results) != metric_len:
                logger.warning(f"Skipping nAUC calculation due to shape mismatch: results ({len(results)}) != metrics ({metric_len})")
                return {}
            return old_evaluate_abstention(results, metric_scores)
        ev.RetrievalEvaluator.evaluate_abstention = patch_evaluate_abstention
        
        logger.info("Successfully monkey-patched MTEB RetrievalEvaluator to prevent nAUC crashes.")
        
except Exception as e:
    logger.debug(f"Monkey patch skipped (likely MTEB 2.x): {e}")

def main():
    parser = argparse.ArgumentParser(description="Run MTEB evaluation from a scored JSONL file.")
    parser.add_argument("--mteb_task", type=str, required=True, help="MTEB task name (e.g., SciFact, BrightRetrieval)")
    parser.add_argument("--subset", type=str, default="default", help="MTEB subset name (e.g., biology, default)")
    parser.add_argument("--split", type=str, default="test", help="MTEB split name (e.g., test, standard)")
    parser.add_argument("--scored_jsonl", type=str, required=True, help="Path to scored JSONL output from pipeline")
    parser.add_argument("--score_field", type=str, default="score", help="The JSON key containing the score (e.g., pointwise_score)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save MTEB JSON reports")
    args = parser.parse_args()

    model = OfflineJSONLReranker(args.scored_jsonl, args.score_field)
    
    if args.mteb_task == "TRECDL2019":
        from prepare_eval_data_mteb import TRECDL2019
        tasks = [TRECDL2019()]
    elif args.mteb_task == "TRECDL2020":
        from prepare_eval_data_mteb import TRECDL2020
        tasks = [TRECDL2020()]
    else:
        tasks = mteb.get_tasks(tasks=[args.mteb_task])
        
    evaluation = MTEB(tasks=tasks)

    for task in evaluation.tasks:
        task.load_data(eval_splits=[args.split])

    logger.info(f"===> Running MTEB evaluation for Task: {args.mteb_task} | Subset: {args.subset} | Split: {args.split}")
    evaluation.run(
        model,
        output_folder=args.output_dir,
        eval_splits=[args.split],
        eval_subsets=[args.subset],
        overwrite_results=True
    )

if __name__ == "__main__":
    main()