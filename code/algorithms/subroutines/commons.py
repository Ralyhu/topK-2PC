from scipy.sparse.linalg import eigsh
from scipy.sparse import diags, issparse
import numpy as np

def jaccard_similarity(a: set, b: set) -> float:
    """
    Compute Jaccard similarity between two sets.
    """
    if not a and not b:
       return 0.0  # define Jaccard(∅,∅) = 0
    return len(a & b) / len(a | b)


def jaccard_polarized_pair_similarity(S1: set, S2: set, T1: set, T2: set) -> float:
    """
    Compute pair similarity between two polarized solutions (S1,S2) and (T1,T2).
    Invariant to swapping community labels.

    Parameters
    ----------
    S1, S2, T1, T2 : set
        Node sets of the two solutions.

    Returns
    -------
    float
        Similarity score in [0,1].
    """
    sim_direct = jaccard_similarity(S1, T1) + jaccard_similarity(S2, T2)
    sim_swapped = jaccard_similarity(S1, T2) + jaccard_similarity(S2, T1)
    return 0.5 * max(sim_direct, sim_swapped)

def cosine_similarity(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute the cosine similarity between two vectors x and y.

    Parameters
    ----------
    x, y : np.ndarray
        Input vectors of the same length.

    Returns
    -------
    float
        Cosine similarity in [-1, 1].
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    num = np.dot(x, y)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        return 0.0  # define sim=0 if one vector is zero
    return num / denom


def cosine_polarized_pair_similarity(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute the polarized-pair similarity (flip-invariant cosine similarity).
    Solutions x,y are typically in {-1,0,1}^n.

    Parameters
    ----------
    x, y : np.ndarray
        Input vectors of the same length.

    Returns
    -------
    float
        Similarity in [0, 1], invariant to swapping communities.
    """
    sim = abs(cosine_similarity(x, y))
    
    assert sim >= -1e-9 and sim <= 1 + 1e-9
    return sim

def evaluate_sequence_generalized_objective_function(signed_graph, xs, lambd):
    res = []
    N = signed_graph.number_of_nodes
    nodes_occurrence = np.ones(N)

    for x in xs:
        # build sparse diagonal B with current occurrences
        B = diags(nodes_occurrence, offsets=0, shape=(N, N), format='csc')
        # evaluate with current B
        res.append(evaluate_generalized_objective_function(signed_graph, x, B))
        # update occurrences based on nodes present in the solution x
        solution_nodes = build_solution(x)
        if solution_nodes:
            idx = np.fromiter(solution_nodes, dtype=int)
            nodes_occurrence[idx] += lambd
    return res


def evaluate_generalized_objective_function(signed_graph, x, B):
    # special case with no nodes in the solution
    if x.dot(x) == 0:
        return np.nan

    # obtain the adjacency matrix
    a = signed_graph.get_adjacency_matrix()

    # compute the objective function
    a_dot_x = a.dot(x)
    # B can be dense or sparse; both support .dot with ndarray
    b_dot_x = B.dot(x)
    return x.dot(a_dot_x) / x.dot(b_dot_x)

def evaluate_objective_function(signed_graph, x):
    # special case with no nodes in the solution
    if x.dot(x) == 0:
        return np.nan

    # obtain the adjacency matrix
    a = signed_graph.get_adjacency_matrix()

    # compute the objective function
    a_dot_x = a.dot(x)
    return x.dot(a_dot_x) / x.dot(x)

def build_solution(x):
    # return the nodes having the corresponding index of x different from 0
    return {node for node, element in enumerate(x) if element != 0}


def build_x(signed_graph, nodes, eigenvector=None):
    # get the maximum eigenvector of the adjacency matrix
    if eigenvector is None:
        a = signed_graph.get_adjacency_matrix()
        eigenvector = np.squeeze(eigsh(a, k=1, which='LA')[1])

    # build x from the signs of the minimum eigenvector
    return np.array([np.sign(element) if node in nodes else 0 for node, element in enumerate(eigenvector)])

def build_solution_two_sets(x):
    # Separate nodes into S1 (value 1) and S2 (value -1)
    S1 = {node for node, element in enumerate(x) if element == 1}
    S2 = {node for node, element in enumerate(x) if element == -1}
    return S1, S2

def build_x_from_two_sets(signed_graph, S1, S2):
    # Create a zero vector with length equal to the number of nodes in the graph
    x = np.zeros(signed_graph.number_of_nodes)
    
    # Set 1 for nodes in S1
    x[list(S1)] = 1
    
    # Set -1 for nodes in S2
    x[list(S2)] = -1
    
    return x

def get_edges_clusters(A, membership):
    cx = A.tocoo()
    int_p1 = 0
    int_p2 = 0
    int_n1 = 0
    int_n2 = 0
    inter_p = 0
    inter_n = 0
    for i,j,v in zip(cx.row, cx.col, cx.data):
        if (membership[i] == 1 or membership[i] == -1) and (membership[j] == 1 or membership[j] == -1):
            ci = membership[i]
            cj = membership[j]
            if ci == cj:
                if ci == 1:
                    if v == 1:
                        int_p1 += 1
                    elif v == -1:
                        int_n1 +=1
                elif ci == -1:
                    if v == 1:
                        int_p2 += 1
                    elif v == -1:
                        int_n2 +=1
            else:
                if v == 1:
                    inter_p += 1
                elif v == -1:
                    inter_n +=1
    # each edge is counted twice in the previous loop
    int_p1 /= 2
    int_p2 /= 2
    int_n1 /= 2
    int_n2 /= 2
    inter_p /= 2
    inter_n /= 2
    n1 = 0
    n2 = 0
    for v in membership:
        if v == 1:
            n1 += 1
        elif v == 2:
            n2 += 1
    if n1 >= n2:
        return int_p1, int_p2, int_n1, int_n2, inter_p, inter_n
    else:
        return int_p2, int_p1, int_n2, int_n1, inter_p, inter_n

def compute_agreement_ratio(signed_graph, x):
    A = signed_graph.get_adjacency_matrix()
    int_p1, int_p2, int_n1, int_n2, inter_p, inter_n = get_edges_clusters(A, x)
    m = int_p1 + int_p2 + int_n1 + int_n2 + inter_p + inter_n
    if m!= 0:
        ag_ratio = ((int_p1) + (int_p2) + (inter_n))/m
    else: 
        ag_ratio = 0.0
    return ag_ratio