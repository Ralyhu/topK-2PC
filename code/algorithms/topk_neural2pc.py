from algorithms.subroutines.commons import build_solution, evaluate_objective_function
from utilities.time_measure import ExecutionTime
from utilities.print_console import print_end_algorithm

import numpy as np
import scipy.sparse
import torch

from .sgnn_k2 import SignedGCN


def _build_edge_indices_from_A(A_csr, device):
    # A_csr is scipy.sparse.csr_matrix with entries in {-1, 0, +1}
    A_coo = A_csr.tocoo()
    rows = A_coo.row
    cols = A_coo.col
    data = A_coo.data
    pos_i = []
    pos_j = []
    neg_i = []
    neg_j = []
    for u, v, w in zip(rows, cols, data):
        if u == v:
            continue
        if w > 0:
            pos_i.append(u)
            pos_j.append(v)
        elif w < 0:
            neg_i.append(u)
            neg_j.append(v)
    # Make edges undirected (both directions)
    pos_edge_index = None
    neg_edge_index = None
    if len(pos_i) > 0:
        pos_edge_index = torch.LongTensor([pos_i + pos_j, pos_j + pos_i]).to(device)
    else:
        pos_edge_index = torch.LongTensor([[], []]).to(device)
    if len(neg_i) > 0:
        neg_edge_index = torch.LongTensor([neg_i + neg_j, neg_j + neg_i]).to(device)
    else:
        neg_edge_index = torch.LongTensor([[], []]).to(device)
    return pos_edge_index, neg_edge_index


def _train_single_pair(A_csr, epochs=200, lr=0.001, wd=0.01, layers=2, agg="add", gamma=1.0, dr=False, device=None, features=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    n = A_csr.shape[0]
    pos_edge_index, neg_edge_index = _build_edge_indices_from_A(A_csr, device)

    # Build signed adjacency in torch (sparse) for loss, and scipy for evaluation
    A_plus_entries = (A_csr > 0).astype(np.float32)
    A_minus_entries = (A_csr < 0).astype(np.float32) * -1.0
    A_M = (A_plus_entries + A_minus_entries).tocsr()

    pos_idx = pos_edge_index
    neg_idx = neg_edge_index

    # Determine input feature size
    in_size = features.shape[1] if features is not None else min(64, max(2, n // 2))
    hidden_size = 64

    if dr:
        model = SignedGCN(in_size, hidden_size, num_layers=layers, n_nodes=n, gamma=gamma, lamb=5, discrete_regularizer=wd, aggr=agg).to(device)
        wd_eff = 0.0
    else:
        model = SignedGCN(in_size, hidden_size, num_layers=layers, n_nodes=n, gamma=gamma, lamb=5, discrete_regularizer=None, aggr=agg).to(device)
        wd_eff = wd

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd_eff)

    # Features (reuse if provided, otherwise compute once for this call)
    if features is not None:
        x = features.to(torch.float).to(device)
    else:
        x = model.create_spectral_features(pos_idx, neg_idx, n)

    # Build torch sparse A for loss
    A_plus = torch.sparse_coo_tensor(pos_idx.tolist(), [1.0] * pos_idx.shape[1] if pos_idx.shape[1] > 0 else [], (n, n), device=device)
    A_minus = torch.sparse_coo_tensor(neg_idx.tolist(), [-1.0] * neg_idx.shape[1] if neg_idx.shape[1] > 0 else [], (n, n), device=device)
    A_torch = A_plus + A_minus

    def train_step():
        model.train()
        optimizer.zero_grad()
        z, assignments = model(x, pos_idx, neg_idx)
        loss = model.loss_polarity(assignments, A_torch)
        loss.backward()
        optimizer.step()
        return loss.item()

    def eval_step():
        model.eval()
        with torch.no_grad():
            z, assignments = model(x, pos_idx, neg_idx)
        # Use the same assignment scanning as in run_sgnn_k2
        obj, counts, s1, s2, dist_x = model.test_assignments(assignments.cpu(), A_M)
        return obj, counts, s1, s2

    best_obj = float("inf")
    best_s1 = set()
    best_s2 = set()
    for _ in range(epochs):
        train_step()
        obj, _, s1, s2 = eval_step()
        if obj <= best_obj:
            best_obj = obj
            best_s1 = s1
            best_s2 = s2

    # Convert to x in {-1,0,1}
    x_sol = np.zeros(n)
    for v in best_s1:
        x_sol[v] = 1
    for v in best_s2:
        x_sol[v] = -1
    score = -best_obj  # objective in test_assignments is negative of polarity
    return x_sol, score


def topk_neural2pc(signed_graph, k, lambd=1.0, print_results=True):
    # start of the algorithm
    execution_time = ExecutionTime()

    solutions_topK = []
    solutions_topK_objective_function = []
    thresholds_topK = []

    N = signed_graph.number_of_nodes
    A_current = signed_graph.get_adjacency_matrix().copy().tocsr()

    # Precompute spectral features once on the original graph and reuse
    device_feat = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base_pos_idx, base_neg_idx = _build_edge_indices_from_A(A_current, device_feat)
    base_in_size = min(64, max(2, N // 2))
    temp_model = SignedGCN(base_in_size, 64, num_layers=2, n_nodes=N, gamma=1.0, lamb=5, discrete_regularizer=None, aggr="add").to(device_feat)
    features = temp_model.create_spectral_features(base_pos_idx, base_neg_idx, N)

    for _ in range(k):
        # If graph is fully masked (no edges), stop early
        if A_current.nnz == 0:
            print("Graph is fully masked, stopping early")
            break
        # Train SGNN on current masked graph and extract one pair
        x, score = _train_single_pair(A_current, features=features)

        # Append
        solutions_topK.append(x)
        solutions_topK_objective_function.append(score)
        thresholds_topK.append(None)

        # Mask assigned nodes for the next iteration
        assigned = np.nonzero(x != 0)[0]
        if assigned.size == 0:
            # No more assignments possible
            break
        A_current = A_current.tolil()
        A_current[assigned, :] = 0
        A_current[:, assigned] = 0
        A_current = A_current.tocsr()

    # end of the algorithm
    execution_time.end_algorithm()

    # print algorithm's results
    if print_results:
        print_end_algorithm(execution_time.execution_time_seconds, solutions_topK, signed_graph, solutions_topK_objective_function, thresholds=thresholds_topK)

    # return the solution
    return execution_time.execution_time_seconds, solutions_topK


