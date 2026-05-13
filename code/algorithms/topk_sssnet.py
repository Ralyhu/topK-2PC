from algorithms.subroutines.commons import evaluate_objective_function
from utilities.time_measure import ExecutionTime
from utilities.print_console import print_end_algorithm

import numpy as np
import math
import scipy.sparse as sp
import torch

from torch_geometric_signed_directed.nn import SSSNET_node_clustering
from torch_geometric_signed_directed.data import SignedData
from torch_geometric_signed_directed.utils import Prob_Balanced_Normalized_Loss

from algorithms.topk_spectral import _topk_pairs_from_assignments


def _k_conflicts_from_k_pairs(k_pairs: int) -> int:
    return math.ceil((1 + math.sqrt(1 + 8 * k_pairs)) / 2)


def _build_signed_data_from_graph(signed_graph):
    A_M = signed_graph.get_adjacency_matrix().copy().tocsr()
    num_nodes = A_M.shape[0]
    data = SignedData(A=A_M)
    in_size = min(64, max(2, num_nodes // 2))
    data.set_spectral_adjacency_reg_features(in_size)
    data.separate_positive_negative()
    return data


def topk_SSSNET(signed_graph, k, epochs=200, lr=0.001, wd=0.0005, print_results=True):
    # start of the algorithm
    execution_time = ExecutionTime()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    K_conflict = _k_conflicts_from_k_pairs(k)
    data = _build_signed_data_from_graph(signed_graph).to(device)

    model = SSSNET_node_clustering(nfeat=data.x.shape[1], dropout=0.5, hop=2, fill_value=0.5,
                                   hidden=64, nclass=K_conflict).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    loss_func_pbnc = Prob_Balanced_Normalized_Loss(A_p=sp.csr_matrix(data.A_p), A_n=sp.csr_matrix(data.A_n))

    train_mask = np.array([True] * data.num_nodes)

    best_loss = float('inf')
    best_C = None

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        _, log_prob, _, prob = model(data.edge_index_p, data.edge_weight_p,
                                     data.edge_index_n, data.edge_weight_n, data.x)
        loss = loss_func_pbnc(prob[train_mask])
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            C_epoch = torch.argmax(prob, dim=1).detach().cpu().numpy().tolist()
            current_loss = loss.detach().item()
            if current_loss < best_loss:
                best_loss = current_loss
                best_C = C_epoch

    if best_C is None:
        with torch.no_grad():
            _, _, _, prob = model(data.edge_index_p, data.edge_weight_p,
                                  data.edge_index_n, data.edge_weight_n, data.x)
        best_C = torch.argmax(prob, dim=1).detach().cpu().numpy().tolist()

    solutions_topK, solutions_topK_objective_function = _topk_pairs_from_assignments(best_C, signed_graph, k)

    # end of the algorithm
    execution_time.end_algorithm()

    if print_results:
        print_end_algorithm(execution_time.execution_time_seconds, solutions_topK, signed_graph, solutions_topK_objective_function, thresholds=[])

    return execution_time.execution_time_seconds, solutions_topK


