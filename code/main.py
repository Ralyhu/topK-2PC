import warnings
warnings.filterwarnings("ignore", message="numpy.dtype size changed")

import argparse
import numpy as np
import json
import time
import os
from typing import Dict, Any, List
from algorithms.subroutines import commons
from algorithms.subroutines.commons import build_solution_two_sets
from itertools import combinations

from signed_graph.signed_graph import SignedGraph

from algorithms.topk_eigensign import topk_eigensign
from algorithms.topk_eigensign import topk_random_eigensign
from algorithms.topk_diverse_eigensign import topk_diverse_eigensign
from algorithms.topk_SCG import topk_SCG
from algorithms.topk_spectral import topk_SPONGE, topk_BNC
from algorithms.topk_sssnet import topk_SSSNET
from algorithms.topk_timbal import topk_timbal
from algorithms.topk_neural2pc import topk_neural2pc

from utilities.print_console import print_input

from datetime import datetime
import fcntl

def save_results(dataset: str, algorithm: str, results: Dict[str, Any]):
    output_dir = os.path.join("output", dataset)
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{algorithm}_results.json")

    results["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(output_file, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            try:
                existing_results = json.load(f)
                if not isinstance(existing_results, list):
                    existing_results = []
            except json.JSONDecodeError:
                existing_results = []

            updated = False
            for i, entry in enumerate(existing_results):
                if isinstance(entry, dict) and entry.get("parameters") == results.get("parameters"):
                    existing_results[i] = results
                    updated = True
                    break
            if not updated:
                existing_results.append(results)

            f.seek(0)
            f.truncate()
            json.dump(existing_results, f, indent=2, separators=(',', ': '))
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    print(f"Results saved to {output_file}")

def format_results(signed_graph, xs: List[np.ndarray], running_time: float, lambd: float) -> Dict[str, Any]:
    # precompute solutions as (S1, S2)
    solutions_sets = [build_solution_two_sets(x) for x in xs]
    # unique index pairs
    idx_pairs = list(combinations(range(len(xs)), 2))
    return {
        "solutions": [{"S1": list(S1), "S2": list(S2)} for S1, S2 in solutions_sets],
        "polarity_scores": [commons.evaluate_objective_function(signed_graph, x) for x in xs],
        "generalized_polarity_scores": commons.evaluate_sequence_generalized_objective_function(signed_graph, xs, lambd),
        "agreement_ratios": [commons.compute_agreement_ratio(signed_graph, x) for x in xs],
        "jaccard_similarity": [commons.jaccard_polarized_pair_similarity(*solutions_sets[i], *solutions_sets[j]) for i, j in idx_pairs],
        "cosine_similarity": [commons.cosine_polarized_pair_similarity(xs[i], xs[j]) for i, j in idx_pairs],
        "running_time": running_time
    }

def get_relevant_parameters(algorithm: str, args: argparse.Namespace) -> Dict[str, Any]:
    
    algorithm_params = {
        "topk": {"k": args.k},
        "topk_random": {"k": args.k, "b": args.b},
        "topk_diverse": {"k": args.k, "lambda": args.lambd},
        "topk_scg": {"k": args.k, "lambda": args.lambd},
        "topk_neural2pc": {"k": args.k, "lambda": args.lambd},
        "topk_sponge": {"k": args.k, "lambda": args.lambd},
        "topk_bnc": {"k": args.k, "lambda": args.lambd},
        "topk_sssnet": {"k": args.k, "lambda": args.lambd},
        "topk_timbal": {"k": args.k}
    }
    
    return {**algorithm_params[algorithm]}

if __name__ == '__main__':
    # create a parser
    parser = argparse.ArgumentParser(description='Algorithms for the 2PC problem')

    # create and read the arguments
    parser.add_argument('d', help='dataset', type=str)
    parser.add_argument('a', help='algorithm', type=str)
    parser.add_argument('-k', help='number of pairs of polarized communities', type=int, default=1)
    parser.add_argument('-p', '--print_results', help='print results inside each method', action='store_true', default=False)
    parser.add_argument('-lambd', help='Regularization factor for diversity', type=float, default=1.0)
    parser.add_argument('-b', help='multiplicative factor for topk_random', type=str, default='l1')

    args = parser.parse_args()

    # read the input graph
    signed_graph = SignedGraph(args.d)
    print_input(args.d, signed_graph.number_of_nodes, signed_graph.number_of_edges, args.a, args.k)

    # execute the algorithm and save results
    start_time = time.time()

    if args.a == 'topk':
        _, xs = topk_eigensign(signed_graph, args.k, print_results=args.print_results)
        results = format_results(signed_graph, xs, time.time() - start_time, args.lambd)
    
    elif args.a == 'topk_random':
        _, xs = topk_random_eigensign(signed_graph, args.b, args.k, print_results=args.print_results)
        results = format_results(signed_graph, xs, time.time() - start_time, args.lambd)

    elif args.a == 'topk_scg':
        _, xs = topk_SCG(signed_graph, args.k, args.lambd, print_results=args.print_results)
        results = format_results(signed_graph, xs, time.time() - start_time, args.lambd)

    elif args.a == 'topk_diverse':
        _, xs = topk_diverse_eigensign(signed_graph, args.k, args.lambd, print_results=args.print_results)
        results = format_results(signed_graph, xs, time.time() - start_time, args.lambd)

    elif args.a == 'topk_neural2pc':
        _, xs = topk_neural2pc(signed_graph, args.k, args.lambd, print_results=args.print_results)
        results = format_results(signed_graph, xs, time.time() - start_time, args.lambd)

    elif args.a == 'topk_sponge':
        _, xs = topk_SPONGE(signed_graph, args.k, args.lambd, print_results=args.print_results)
        results = format_results(signed_graph, xs, time.time() - start_time, args.lambd)

    elif args.a == 'topk_bnc':
        _, xs = topk_BNC(signed_graph, args.k, args.lambd, print_results=args.print_results)
        results = format_results(signed_graph, xs, time.time() - start_time, args.lambd)

    elif args.a == 'topk_sssnet':
        _, xs = topk_SSSNET(signed_graph, args.k, print_results=args.print_results)
        results = format_results(signed_graph, xs, time.time() - start_time, args.lambd)

    elif args.a == 'topk_timbal':
        _, xs = topk_timbal(signed_graph, args.k, print_results=args.print_results)
        results = format_results(signed_graph, xs, time.time() - start_time, args.lambd)

    # Add the relevant parameters to the results
    results["parameters"] = get_relevant_parameters(args.a, args)

    save_results(args.d, args.a, results)
