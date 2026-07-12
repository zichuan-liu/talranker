import json
import argparse
from collections import defaultdict

def main():
    parser = argparse.ArgumentParser(description="Calculate pairwise accuracy from a JSONL file.")
    parser.add_argument("--file", '-i', type=str, default="", help="Path to the JSONL file")
    parser.add_argument("--score_key", '-s', type=str, default="pointwise_score", help="Key for the model score to evaluate")
    parser.add_argument("--label_key", type=str, default="label_type", help="Key indicating good/bad standard")
    parser.add_argument("--good_label", type=str, default="good", help="Value representing the positive/good label")
    parser.add_argument("--bad_label", type=str, default="bad", help="Value representing the negative/bad label")
    args = parser.parse_args()

    pairs = defaultdict(list)
    
    # Read the JSONL file and group by pair_id
    with open(args.file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            if "pair_id" in data:
                pairs[data["pair_id"]].append(data)

    correct_predictions = 0
    total_valid_pairs = 0
    ties = 0
    
    # Store metrics per error type
    error_type_stats = defaultdict(lambda: {'correct': 0, 'ties': 0, 'total': 0})

    for pair_id, items in pairs.items():
        if len(items) != 2:
            print(f"Warning: Pair {pair_id} has {len(items)} items instead of 2. Skipping.")
            continue
            
        good_item = None
        bad_item = None
        
        for item in items:
            if item.get(args.label_key) == args.good_label:
                good_item = item
            elif item.get(args.label_key) == args.bad_label:
                bad_item = item
                
        if good_item is None or bad_item is None:
            print(f"Warning: Pair {pair_id} doesn't have exactly one good and one bad item. Skipping.")
            continue
            
        if args.score_key not in good_item or args.score_key not in bad_item:
            print(f"Warning: Missing score key '{args.score_key}' in pair {pair_id}. Skipping.")
            continue
            
        good_score = float(good_item[args.score_key])
        bad_score = float(bad_item[args.score_key])
        
        total_valid_pairs += 1
        
        # We can extract error_type from either good_item or bad_item, assuming they share the same context
        error_types = good_item.get('error_type', [])
        if not isinstance(error_types, list):
            error_types = [error_types]
            
        if not error_types:
            error_types = ["Unknown"]
            
        if good_score > bad_score:
            correct_predictions += 1
            for et in error_types:
                error_type_stats[et]['correct'] += 1
                error_type_stats[et]['total'] += 1
        elif good_score == bad_score:
            ties += 1
            for et in error_types:
                error_type_stats[et]['ties'] += 1
                error_type_stats[et]['total'] += 1
        else:
            for et in error_types:
                error_type_stats[et]['total'] += 1

    if total_valid_pairs > 0:
        # Standard Pairwise Accuracy ignores ties or counts them as 0.5. 
        # Here we only count strictly greater as 1, but we can also display a tie-adjusted metric.
        acc = correct_predictions / total_valid_pairs
        acc_with_ties = (correct_predictions + 0.5 * ties) / total_valid_pairs
        
        print(f"--- Pairwise Accuracy Evaluation ---")
        print(f"File: {args.file}")
        print(f"Score Key: {args.score_key}")
        print(f"Total Valid Pairs: {total_valid_pairs}")
        print(f"Correct Pairs (Good > Bad): {correct_predictions}")
        print(f"Tied Pairs (Good == Bad): {ties}")
        print(f"Strict Pairwise Accuracy: {acc * 100:.2f}%")
        print(f"Tie-adjusted Pairwise Accuracy: {acc_with_ties * 100:.2f}%")
        
        if error_type_stats:
            print(f"\n--- Accuracy by Error Type ---")
            
            # First, calculate tie-adjusted accuracy for each error type
            et_metrics = []
            for et, stats in error_type_stats.items():
                et_total = stats['total']
                if et_total > 0:
                    et_acc_with_ties = (stats['correct'] + 0.5 * stats['ties']) / et_total
                    et_metrics.append((et, et_total, stats['correct'], stats['ties'], et_acc_with_ties))
            
            # Sort by Tie-adj Acc (descending), then by total count (descending)
            et_metrics.sort(key=lambda x: (x[4], x[1]), reverse=True)
            
            for et, et_total, correct, ties, et_acc_with_ties in et_metrics:
                print(f"[{et}] Total: {et_total} | Correct: {correct} | Ties: {ties} | Tie-adj Acc: {et_acc_with_ties * 100:.2f}%")
    else:
        print("No valid pairs found to evaluate.")

if __name__ == "__main__":
    main()
