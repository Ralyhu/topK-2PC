from algorithms.subroutines.commons import *
from scipy.sparse import diags
from utilities.time_measure import ExecutionTime
from utilities.print_console import print_end_algorithm
from algorithms.SCG import SCG
import math

def _topk_pairs_from_assignments(C, signed_graph, k):
    """
    Given C (length-N), with community ids in {1..K_conflict} and -1 for neutral,
    build x in {-1,0,1}^N for each unordered pair (i, j) with i < j:
      x[u] = +1 if C[u] == i
             -1 if C[u] == j
              0 otherwise (including neutral and other communities)
    Score each x by the polarity objective and return the top-k.
    """
    N = len(C)
    present = sorted({c for c in C if c != -1})
    print(present)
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

def topk_SCG(signed_graph, k, lambd=1.0, print_results=True):
    # start of the algorithm
    execution_time = ExecutionTime()

    solutions_topK = []
    solutions_topK_objective_function = []
    thresholds_topK = []
    N = signed_graph.number_of_nodes

    A = signed_graph.get_adjacency_matrix().copy() # adjacency matrix of the remaining graph
    # Return the smallest integer l such that l*(l-1)/2 >= k.
    k_conflict = math.ceil((1 + math.sqrt(1 + 8 * k)) / 2)
    print(k, k_conflict)
    C, Y, _, N, K, v_c, largest_eigenvalue, best_th = SCG(N, A, k_conflict, "max_obj")
    solutions_topK, solutions_topK_objective_function = _topk_pairs_from_assignments(C, signed_graph, k)

    # end of the algorithm
    execution_time.end_algorithm()

    # print algorithm's results
    if print_results:
        print_end_algorithm(execution_time.execution_time_seconds, solutions_topK, signed_graph, solutions_topK_objective_function, thresholds=thresholds_topK)

    # return the solution
    return execution_time.execution_time_seconds, solutions_topK
