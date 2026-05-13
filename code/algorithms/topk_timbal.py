from algorithms.subroutines.commons import build_solution, evaluate_objective_function
from utilities.time_measure import ExecutionTime
from utilities.print_console import print_end_algorithm

import numpy as np
import os
import sys

import scipy.sparse as sp


def _import_timbal_modules(base_dir):
    if base_dir not in sys.path:
        sys.path.append(base_dir)
    import timbal  # type: ignore
    import utils  # type: ignore
    return timbal, utils


def _indicator_to_assignment(indicator: np.ndarray, size: int) -> np.ndarray:
    x = np.zeros(size)
    pos_idx = np.where(indicator > 0)[0]
    neg_idx = np.where(indicator < 0)[0]
    x[pos_idx] = 1
    x[neg_idx] = -1
    return x


def topk_timbal(signed_graph, k, print_results=True,
                timbal_dir_relative="RH-TMBS-main/MBS-timbal",
                max_removals=1, samples=4, avg_size=200, subsample=False):
    # Set random seeds for reproducibility
    np.random.seed(0)
    import random
    random.seed(0)
    # start of the algorithm
    execution_time = ExecutionTime()

    # Resolve TIMBAL directory relative to project root
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    timbal_dir = os.path.join(project_root, timbal_dir_relative)
    timbal, utils = _import_timbal_modules(timbal_dir)

    solutions_topK = []
    solutions_topK_objective_function = []
    thresholds_topK = []

    N = signed_graph.number_of_nodes
    A_current = signed_graph.get_adjacency_matrix().copy().tocsr()

    for _ in range(k):
        # Stop if graph has no edges left 
        if A_current.nnz == 0:
            break

        try:
            remaining = timbal.process(A_current, max_removals=max_removals, samples=samples,
                                       avg_size=avg_size, subsample=subsample)
            print(remaining)
            # Build induced subgraph and get indicator partition (-1/1) using TIMBAL utils
            B = A_current[remaining, :][:, remaining]
            # utils.get_indicator_vector expects a balanced subgraph and returns -1/1 labels
            indicator_local = utils.get_indicator_vector(B)

            # Map local indicator to full assignment over original nodes
            x = np.zeros(N)
            # remaining indices are with respect to current matrix; we didn't reorder rows, so they map to original indices
            pos_local = np.where(indicator_local > 0)[0]
            neg_local = np.where(indicator_local < 0)[0]
            x[remaining[pos_local]] = 1
            x[remaining[neg_local]] = -1

            # If assignment is empty, stop
            if not np.any(x):
                break

            # Score and append
            score = evaluate_objective_function(signed_graph, x)
            solutions_topK.append(x)
            solutions_topK_objective_function.append(score)
            thresholds_topK.append(None)

            # Mask assigned nodes for the next iteration
            assigned = np.nonzero(x != 0)[0]
            if assigned.size == 0:
                break
            # Use LIL for efficient structural edits, then back to CSR
            A_current = A_current.tolil()
            A_current[assigned, :] = 0
            A_current[:, assigned] = 0
            A_current = A_current.tocsr()
        except Exception as exc:
            print(f"[topk_timbal] Error encountered, stopping early: {exc}", file=sys.stderr)
            break

    # end of the algorithm
    execution_time.end_algorithm()

    # print algorithm's results
    if print_results:
        print_end_algorithm(execution_time.execution_time_seconds, solutions_topK, signed_graph,
                            solutions_topK_objective_function, thresholds=thresholds_topK)

    # return the solution
    return execution_time.execution_time_seconds, solutions_topK


