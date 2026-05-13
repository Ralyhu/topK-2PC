import numpy as np
import scipy.sparse as sp
import os
import json

# previous seed used: 42

np.random.seed(45)
import random
random.seed(45)



def validate_graph(A, N, S1, S2):
    """Validate the generated graph for correctness.
    
    Parameters
    ----------
    A : scipy.sparse matrix
        Adjacency matrix
    N : int
        Number of nodes
    S1, S2 : lists
        Ground truth communities
        
    Returns
    -------
    bool
        True if validation passes, False otherwise
    """
    print("  Validating graph...")
    
    # Convert to dense for validation
    A_dense = A.toarray()
    
    # Check 1: All edge weights are -1, 0, or 1
    unique_weights = np.unique(A_dense)
    invalid_weights = unique_weights[~np.isin(unique_weights, [-1, 0, 1])]
    if len(invalid_weights) > 0:
        print(f"  ERROR: Found invalid edge weights: {invalid_weights}")
        return False
    print(f"  ✓ Edge weights valid: {unique_weights}")
    
    # Check 2: Matrix is symmetric
    if not np.allclose(A_dense, A_dense.T):
        print("  ERROR: Adjacency matrix is not symmetric")
        return False
    print("  ✓ Matrix is symmetric")
    
    # Check 3: Diagonal is zero
    if not np.allclose(np.diag(A_dense), 0):
        print("  ERROR: Diagonal contains non-zero values")
        return False
    print("  ✓ Diagonal is zero")
    
    # Check 4: All node IDs in communities are valid
    all_community_nodes = set()
    for i in range(len(S1)):
        all_community_nodes.update(S1[i])
        all_community_nodes.update(S2[i])
    
    invalid_nodes = all_community_nodes - set(range(N))
    if len(invalid_nodes) > 0:
        print(f"  ERROR: Found invalid node IDs in communities: {invalid_nodes}")
        return False
    print(f"  ✓ All community node IDs valid (0-{N-1})")
    
    # Check 5: No duplicate nodes within communities
    for i in range(len(S1)):
        if len(S1[i]) != len(set(S1[i])):
            print(f"  ERROR: Duplicate nodes in S1[{i}]")
            return False
        if len(S2[i]) != len(set(S2[i])):
            print(f"  ERROR: Duplicate nodes in S2[{i}]")
            return False
    print("  ✓ No duplicate nodes within communities")
    
    # Check 6: Count edges
    num_edges = np.sum(A_dense != 0) // 2  # Divide by 2 for undirected
    print(f"  ✓ Graph has {num_edges} edges")
    
    # Check 7: All nodes from 0 to N-1 appear in at least one edge
    nodes_with_edges = set()
    for i in range(N):
        for j in range(N):
            if A_dense[i, j] != 0:
                nodes_with_edges.add(i)
                nodes_with_edges.add(j)
    
    isolated_nodes = set(range(N)) - nodes_with_edges
    if len(isolated_nodes) > 0:
        print(f"  ERROR: Found isolated nodes (no edges): {len(isolated_nodes)}")
        return False
    print(f"  ✓ All nodes (0-{N-1}) have at least one edge")
    
    print("  ✓ All validations passed!")
    return True

def gen_kpair_mssbm(eta, rho, K, N, C_size):
    """Generate a signed graph using the k-pair modified signed SBM with split-overlap.

    Parameters
    ----------
    eta : float in [0,1]
        Noise parameter.
    rho : float in [0,1]
        Overlap rate among pairs.
    K : int
        Number of polarized pairs.
    N : int
        Total number of nodes.
    C_size : int
        Per-side community size n_c.
    """
    # Initialize community assignments: for each pair i, sides S1[i], S2[i]
    S1 = []
    S2 = []
    all_nodes = np.arange(N)
    available_nodes = set(all_nodes.tolist())

    # Helper to draw fresh nodes, using replacement only if the pool is exhausted
    def draw_fresh_nodes(num_needed, exclude):
        chosen = []
        pool = list(available_nodes.difference(exclude))
        if len(pool) >= num_needed:
            chosen = list(np.random.choice(pool, size=num_needed, replace=False))
            for x in chosen:
                if x in available_nodes:
                    available_nodes.remove(x)
            return chosen
        # take all available first
        chosen = pool.copy()
        for x in pool:
            if x in available_nodes:
                available_nodes.remove(x)
        remaining = num_needed - len(pool)
        # sample with replacement from all nodes excluding currently chosen and exclude
        forbid = set(chosen).union(exclude)
        fallback_pool = np.array(list(set(range(N)).difference(forbid)))
        if fallback_pool.size == 0:
            fallback_pool = np.array(list(range(N)))
        extra = list(np.random.choice(fallback_pool, size=remaining, replace=True))
        chosen.extend(extra)
        return chosen

    # First pair: disjoint sampling
    s1_first = list(np.random.choice(list(available_nodes), size=C_size, replace=False))
    for x in s1_first:
        available_nodes.remove(x)
    s2_first = list(np.random.choice(list(available_nodes), size=C_size, replace=False))
    for x in s2_first:
        available_nodes.remove(x)
    S1.append(s1_first)
    S2.append(s2_first)

    # Subsequent pairs with split-overlap
    reuse_count = int(np.floor(rho * C_size))
    for i in range(1, K):
        # choose two distinct previous pairs
        if i == 1:
            j1, j2 = 0, 0  # will fix to be distinct below
        else:
            choices = list(range(i))
            j1 = int(np.random.choice(choices))
            choices.remove(j1)
            j2 = int(np.random.choice(choices))
        if j1 == j2:
            j2 = (j1 + 1) % i

        # reuse from corresponding sides
        reuse_s1 = []
        reuse_s2 = []
        if reuse_count > 0:
            reuse_s1 = list(np.random.choice(S1[j1], size=reuse_count, replace=False))
            reuse_s2 = list(np.random.choice(S2[j2], size=reuse_count, replace=False))

        # fill remaining with fresh nodes
        need_s1 = C_size - len(reuse_s1)
        need_s2 = C_size - len(reuse_s2)
        fresh_s1 = draw_fresh_nodes(need_s1, exclude=set(reuse_s1 + reuse_s2))
        fresh_s2 = draw_fresh_nodes(need_s2, exclude=set(reuse_s1 + reuse_s2 + fresh_s1))

        S1.append(reuse_s1 + fresh_s1)
        S2.append(reuse_s2 + fresh_s2)

    # Build adjacency matrix based on MSSBM rules
    A = np.zeros((N, N), dtype=float)

    # Probabilities
    # For non-sharing pairs: edge exists with probability eta; sign is uniform ±1

    # Within same pair edges
    for i in range(K):
        s1 = np.array(S1[i])
        s2 = np.array(S2[i])
        # within same side: mostly positive
        for group in [s1, s2]:
            if group.size >= 2:
                idx = np.triu_indices(group.size, k=1)
                r = np.random.rand(idx[0].size)
                vals = np.zeros(idx[0].size, dtype=int)
                # thresholds: +1 with 1-eta, -1 with eta/2, 0 with eta/2
                thr_pos = 1.0 - eta
                thr_neg = thr_pos + eta / 2.0
                vals[r < thr_pos] = 1
                vals[(r >= thr_pos) & (r < thr_neg)] = -1
                # map back to A
                rows = group[idx[0]]
                cols = group[idx[1]]
                A[rows, cols] = vals
                A[cols, rows] = vals
        # across opposite sides of same pair: mostly negative
        if s1.size > 0 and s2.size > 0:
            r = np.random.rand(s1.size, s2.size)
            # -1 with 1-eta, +1 with eta/2, 0 with eta/2
            neg_mask = r < (1.0 - eta)
            pos_mask = (r >= (1.0 - eta)) & (r < (1.0 - eta + eta / 2.0))
            block = np.zeros((s1.size, s2.size), dtype=int)
            block[neg_mask] = -1
            block[pos_mask] = 1
            # assign and symmetrize block
            A[np.ix_(s1, s2)] = block
            A[np.ix_(s2, s1)] = block.T

    # All other edges (nodes not sharing any planted pair): +/- with prob q_other each, 0 otherwise
    # Build mask of node pairs that share at least one planted pair
    share_pair = np.zeros((N, N), dtype=bool)
    for i in range(K):
        U = np.array(list(set(S1[i]) | set(S2[i])), dtype=int)
        if U.size > 1:
            share_pair[np.ix_(U, U)] = True
    np.fill_diagonal(share_pair, False)

    upper = np.triu_indices(N, k=1)
    mask_unset = (A[upper] == 0)
    mask_other = (~share_pair[upper])
    mask_fill = mask_unset & mask_other
    num_fill = int(mask_fill.sum())
    if num_fill > 0:
        r_exist = np.random.rand(num_fill)
        exist_mask = r_exist < eta
        vals = np.zeros(num_fill, dtype=int)
        if exist_mask.any():
            # assign sign uniformly among existing edges
            r_sign = np.random.rand(int(exist_mask.sum()))
            vals_exist = np.where(r_sign < 0.5, 1, -1)
            vals[exist_mask] = vals_exist
        A[upper[0][mask_fill], upper[1][mask_fill]] = vals
        # Symmetrize by copying to lower triangle
        A[upper[1][mask_fill], upper[0][mask_fill]] = vals

    np.fill_diagonal(A, 0.0)
    return N, sp.csr_matrix(A), S1, S2

basePath_in = "/afs/enea.it/por/user/tagarell/private/topK-2PC/datasets/"

# Default experimental grid per specification
Ns = [1000]
Ks = [2, 5]
Ks = [5]
#C_size = 30 # set automatically based on N and K
etas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
#etas = [0.0]
rhos = [0.0, 0.5, 1.0]
rhos = [0.25, 0.75]
#rhos = [0.5]
n_runs = 1

for N in Ns:
    for K in Ks:
        for rho in rhos:
            for eta in etas:
                # Set C_size so that total nodes in all K pairs is 20% of N
                # Each pair has 2 communities of size C_size, so total nodes in all pairs: 2 * K * C_size
                # Set 2 * K * C_size = 0.2 * N => C_size = int(0.2 * N / (2 * K))
                C_size = int(0.2 * N / (2 * K))
                out_dir = (
                    basePath_in
                    + "syn_mssbm_"
                    + "K" + str(K)
                    + "_rho" + str(rho)
                    + "_eta" + str(eta)
                    + "_N" + str(N)
                    + "_nc" + str(C_size)
                    + "/"
                )
                print("Printing eta=" + str(eta) + ", rho=" + str(rho) + " : " + str(out_dir))
                if not os.path.exists(out_dir):
                    os.makedirs(out_dir)
                for run in range(n_runs):
                    file_path = out_dir + "sample_" + str(run) + "/"
                    if not os.path.exists(file_path):
                        os.makedirs(file_path)
                    file_path += "graph.txt"
                    N_gen, A, S1, S2 = gen_kpair_mssbm(eta, rho, K, N, C_size)
                    
                    # Validate the generated graph
                    if not validate_graph(A, N_gen, S1, S2):
                        print(f"  ERROR: Graph validation failed for {out_dir}")
                        #continue
                    
                    cx = A.tocoo()
                    num_non_zeros = cx.nnz
                    print(f"Number of non-zero elements/edges: {num_non_zeros}")
                    with open(file_path, "w+") as f:
                        header = "# " + str(N_gen) + "\n"
                        f.write(header)
                        for i,j,v in zip(cx.row, cx.col, cx.data):
                            if i < j:
                                edge = str(i) + "\t" + str(j) + "\t" + str(int(v)) + "\n"
                                f.write(edge)
                    # save ground-truth communities
                    gt = {
                        "K": K,
                        "N": N_gen,
                        "n_c": C_size,
                        "eta": eta,
                        "rho": rho,
                        "S1": [list(map(int, group)) for group in S1],
                        "S2": [list(map(int, group)) for group in S2],
                    }
                    with open(out_dir + "sample_" + str(run) + "/ground_truth.json", "w+") as fgt:
                        json.dump(gt, fgt)