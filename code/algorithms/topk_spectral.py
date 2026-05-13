from algorithms.subroutines.commons import evaluate_objective_function
from utilities.time_measure import ExecutionTime
from utilities.print_console import print_end_algorithm

import numpy as np
import math

from signet.cluster import Cluster


def _topk_pairs_from_assignments(C, signed_graph, k):
    """
    Given C (length-N), with community ids in {0..K-1} and optional -1 for neutral,
    build x in {-1,0,1}^N for each unordered pair (i, j) with i < j:
      x[u] = +1 if C[u] == i
             -1 if C[u] == j
              0 otherwise (including neutral and other communities)
    Score each x by the polarity objective and return the top-k.
    """
    N = len(C)
    present = sorted({c for c in C if c != -1})
    candidates = []
    for a_idx in range(len(present)):
        i = present[a_idx]
        for b_idx in range(a_idx + 1, len(present)):
            j = present[b_idx]
            x = np.zeros(N)
            has_i = False
            has_j = False
            for u, c in enumerate(C):
                if c == i:
                    x[u] = 1
                    has_i = True
                elif c == j:
                    x[u] = -1
                    has_j = True
            if not (has_i and has_j):
                continue
            score = evaluate_objective_function(signed_graph, x)
            candidates.append((score, x))
    candidates.sort(key=lambda t: (-np.nan_to_num(t[0], nan=-np.inf)))
    topk = candidates[:k]
    xs = [x for _, x in topk]
    scores = [s for s, _ in topk]
    return xs, scores


def _compute_ap_an(signed_graph):
    # Build symmetric signed adjacency and split into positive and negative parts
    A = signed_graph.get_adjacency_matrix().copy()
    A = (A + A.T) / 2.0
    Ap = (A > 0)
    An = (A < 0)
    return Ap, An


def _k_conflicts_from_k_pairs(k_pairs: int) -> int:
    # Smallest integer l such that l*(l-1)/2 >= k_pairs
    return math.ceil((1 + math.sqrt(1 + 8 * k_pairs)) / 2)


def topk_SPONGE(signed_graph, k, lambd=1.0, print_results=True):
    # start of the algorithm
    execution_time = ExecutionTime()

    Ap, An = _compute_ap_an(signed_graph)
    K_conflict = _k_conflicts_from_k_pairs(k)

    clf = Cluster((Ap, An))
    C = clf.SPONGE_sym(k=K_conflict)

    solutions_topK, solutions_topK_objective_function = _topk_pairs_from_assignments(C, signed_graph, k)

    # end of the algorithm
    execution_time.end_algorithm()

    if print_results:
        print_end_algorithm(execution_time.execution_time_seconds, solutions_topK, signed_graph, solutions_topK_objective_function, thresholds=[])

    return execution_time.execution_time_seconds, solutions_topK


def topk_BNC(signed_graph, k, lambd=1.0, print_results=True):
    # start of the algorithm
    execution_time = ExecutionTime()

    Ap, An = _compute_ap_an(signed_graph)
    K_conflict = _k_conflicts_from_k_pairs(k)

    clf = Cluster((Ap, An))
    C = clf.spectral_cluster_bnc(k=K_conflict, normalisation='sym')

    solutions_topK, solutions_topK_objective_function = _topk_pairs_from_assignments(C, signed_graph, k)

    # end of the algorithm
    execution_time.end_algorithm()

    if print_results:
        print_end_algorithm(execution_time.execution_time_seconds, solutions_topK, signed_graph, solutions_topK_objective_function, thresholds=[])

    return execution_time.execution_time_seconds, solutions_topK


