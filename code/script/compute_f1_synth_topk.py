import json
import os
import numpy as np
import scipy
from scipy.stats import mode
import networkx as nx

ROOT = "/afs/enea.it/por/user/tagarell/private/topK-2PC"

# Algorithms for which decomposability analysis is performed
DECOMPOSABILITY_ALGORITHMS = ["topk_diverse", "topk", "topk_neural2pc", "topk_scg"]

def load_graph_from_dataset(dataset_rel):
    """Load graph from dataset directory."""
    dataset_rel = dataset_rel + ".txt"
    graph_path = os.path.join(ROOT, "datasets", dataset_rel)
    if not os.path.exists(graph_path):
        return None
    
    # Read the graph file
    with open(graph_path, 'r') as f:
        lines = f.readlines()
    
    # First line contains number of nodes
    n_nodes = int(lines[0].replace('# ', '').strip())
    
    # Create NetworkX graph
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    
    # Add edges
    for line in lines[1:]:
        if line.strip():
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                u, v, sign = int(parts[0]), int(parts[1]), int(parts[2])
                G.add_edge(u, v, sign=sign)
    
    return G

def check_decomposability(pred_pair, graph, debug=False):
    """
    Check if a predicted pair solution can be decomposed into two disconnected components.
    
    Args:
        pred_pair: Tuple of (S1, S2) where S1 and S2 are sets of nodes
        graph: NetworkX graph object
        debug: Whether to print debug information
    
    Returns:
        dict: Contains decomposition information
    """
    if graph is None:
        return {"decomposable": False, "reason": "No graph provided"}
    
    S1, S2 = pred_pair
    all_nodes = set(S1) | set(S2)
    
    if debug:
        print(f"    Checking decomposability for nodes: {len(all_nodes)} total")
        print(f"    S1: {len(S1)} nodes, S2: {len(S2)} nodes")
    
    # Create subgraph with only the nodes in the predicted pair
    subgraph = graph.subgraph(all_nodes)
    
    # Check if the subgraph is connected
    if nx.is_connected(subgraph):
        return {"decomposable": False, "reason": "Subgraph is connected", "num_components": 1}
    
    # Get connected components
    components = list(nx.connected_components(subgraph))
    num_components = len(components)
    
    if debug:
        print(f"    Found {num_components} connected components")
        for i, comp in enumerate(components):
            print(f"      Component {i+1}: {len(comp)} nodes")
    
    if num_components < 2:
        return {"decomposable": False, "reason": f"Only {num_components} component(s)", "num_components": num_components}
    
    # For each component, create a predicted pair by splitting nodes into S1 and S2 based on original assignment
    component_pairs = []
    for i, comp in enumerate(components):
        comp_s1 = [node for node in comp if node in S1]
        comp_s2 = [node for node in comp if node in S2]
        
        if comp_s1 or comp_s2:  # Only include if component has nodes from either side
            component_pairs.append({
                "component_index": i,
                "nodes": list(comp),
                "s1": comp_s1,
                "s2": comp_s2,
                "size": len(comp)
            })
    
    if debug:
        print(f"    Generated {len(component_pairs)} component pairs for evaluation")
        for i, pair in enumerate(component_pairs):
            print(f"      Component {i+1}: S1={len(pair['s1'])} nodes, S2={len(pair['s2'])} nodes")
    
    return {
        "decomposable": True, 
        "reason": f"Found {num_components} disconnected components", 
        "num_components": num_components,
        "components": [list(comp) for comp in components],
        "component_pairs": component_pairs
    }

def f1_sets(a, b, eps=1e-12):
    """Compute F1 score between two sets."""
    a_set = set(a)
    b_set = set(b)
    inter = len(a_set & b_set)
    if len(a_set) + len(b_set) == 0:
        return 1.0
    return (2.0 * inter) / (len(a_set) + len(b_set) + eps)

def pair_alignment_score(gt_pair, pred_pair, graph=None, algorithm=None, debug=False):
    """Compute alignment between ground truth and predicted pair using set-based accuracy approach."""
    gt_s1, gt_s2 = gt_pair
    pr_s1, pr_s2 = pred_pair
    
    if debug:
        print(f"  GT sizes: S1={len(gt_s1)}, S2={len(gt_s2)}")
        print(f"  PR sizes: S1={len(pr_s1)}, S2={len(pr_s2)}")
        print(f"  GT S1 sample: {sorted(gt_s1)[:5]}...")
        print(f"  PR S1 sample: {sorted(pr_s1)[:5]}...")
    
    # Check decomposability only for specific methods
    decomposability_info = None
    best_score = 0.0
    best_component = None
    
    if graph is not None and algorithm is not None:
        if algorithm in DECOMPOSABILITY_ALGORITHMS:
            decomposability_info = check_decomposability(pred_pair, graph, debug=debug)
            if debug:
                print(f"  Decomposability: {decomposability_info['decomposable']} - {decomposability_info['reason']}")
            
            # If decomposable, evaluate each component as a separate predicted pair
            if decomposability_info['decomposable'] and 'component_pairs' in decomposability_info:
                if debug:
                    print(f"  Evaluating {len(decomposability_info['component_pairs'])} connected components...")
                
                for i, comp_pair in enumerate(decomposability_info['component_pairs']):
                    # Create predicted pair from this component
                    comp_pred_pair = (comp_pair['s1'], comp_pair['s2'])
                    
                    # Evaluate F1 score for this component
                    f1_s1_s1 = f1_sets(gt_s1, comp_pair['s1'])
                    f1_s2_s2 = f1_sets(gt_s2, comp_pair['s2'])
                    f1_same = 0.5 * (f1_s1_s1 + f1_s2_s2)
                    
                    f1_s1_s2 = f1_sets(gt_s1, comp_pair['s2'])
                    f1_s2_s1 = f1_sets(gt_s2, comp_pair['s1'])
                    f1_flip = 0.5 * (f1_s1_s2 + f1_s2_s1)
                    
                    comp_score = max(f1_same, f1_flip)
                    
                    if debug:
                        print(f"    Component {i+1}: F1={comp_score:.3f} (same={f1_same:.3f}, flip={f1_flip:.3f})")
                    
                    if comp_score > best_score:
                        best_score = comp_score
                        best_component = {
                            'component_index': i,
                            'component_pair': comp_pair,
                            'score': comp_score,
                            'f1_same': f1_same,
                            'f1_flip': f1_flip
                        }
                
                if debug and best_component:
                    print(f"  Best component: Component {best_component['component_index']+1} with F1={best_component['score']:.3f}")
                
                # Update decomposability info with best component
                decomposability_info['best_component'] = best_component
                decomposability_info['best_score'] = best_score
    
    # If no decomposition was found or not decomposable, use original method
    if best_component is None:
        # Try both polarity assignments and take the better one
        # Same polarity: S1->S1, S2->S2
        f1_s1_s1 = f1_sets(gt_s1, pr_s1)
        f1_s2_s2 = f1_sets(gt_s2, pr_s2)
        f1_same = 0.5 * (f1_s1_s1 + f1_s2_s2)
        
        # Flipped polarity: S1->S2, S2->S1  
        f1_s1_s2 = f1_sets(gt_s1, pr_s2)
        f1_s2_s1 = f1_sets(gt_s2, pr_s1)
        f1_flip = 0.5 * (f1_s1_s2 + f1_s2_s1)
        
        best_score = max(f1_same, f1_flip)
        
        if debug:
            print(f"  Original method: F1={best_score:.3f} (same={f1_same:.3f}, flip={f1_flip:.3f})")
    
    if debug:
        print(f"  Final score: {best_score:.3f}")
    
    # Return both the score and decomposability information
    if decomposability_info is not None:
        return best_score, decomposability_info
    else:
        return best_score

def greedy_pr_rec_f1(scores):
    # scores: K x ell matrix with s(i,j)
    if scores.size == 0:
        return 0.0, 0.0, 0.0
    K, ell = scores.shape
    rec = float(np.mean(np.max(scores, axis=1)))
    prec = float(np.mean(np.max(scores, axis=0)))
    if (prec + rec) == 0:
        f1 = 0.0
    else:
        f1 = 2 * prec * rec / (prec + rec)
    return prec, rec, f1

def compute_accuracy(C, nC, K, EPS=1E-10):
    """ compute accuracy of the SBM model """
    modes = []
    for i in range(K):
        values = [x for x in C[i*nC:(i+1)*nC] if x != -1]
        if values == []: modes += [-1]
        else: modes += [mode(values)[0]]
    pred_total, pred_correct, rec_num = [0 for i in range(K)], [0 for i in range(K)], [0 for i in range(K)]
    for i in range(len(C)):
        if C[i]>0: pred_total[C[i]-1] += 1
        k = int(i/nC)
        if k<K and i<nC*K and C[i]==modes[k] and C[i]>0:
            pred_correct[C[i]-1] += 1
            rec_num[C[i]-1] += 1
    precs = [pred_correct[i]/(pred_total[i]+EPS) for i in range(K) if pred_total[i]>0]
    recs = [min(nC,rec_num[i])/nC for i in range(K)]
    prec = np.mean(precs)
    rec = np.mean(recs)
    f1_score = 2*prec*rec/(prec+rec+EPS)
    return prec, rec, precs, recs, f1_score

# List of algorithms to run
#algorithms = ["greedy+", "greedy++", "greedy", "eigensign"]
algorithms = ["topk_diverse", "topk", "topk_random", "topk_timbal", "topk_neural2pc", "topk_scg", "topk_bnc", "topk_sssnet", "topk_sponge"]
#algorithms = ["topk_neural2pc"]

Ns = [1000]
Ks = [2, 5]
Ks = [5]
#C_size = 30 # set automatically based on N and K
etas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
#etas = [0.0]
rhos = [0.0, 0.25, 0.5, 0.75, 1.0]
#rhos = [0.0]
#rhos = [0.5]
n_runs = 1


# Compute greedy precision/recall/F1 for each synthetic dataset and algorithm
results = {}
for N in Ns:
    for K in Ks:
        for rho in rhos:
            key = (N, K, rho)
            results[key] = {}
            for eta in etas:
                C_size = int(0.2 * N / (2 * K))
                dataset_rel = f"syn_mssbm_K{K}_rho{rho}_eta{eta}_N{N}_nc{C_size}/sample_0/graph"
                gt_path = os.path.join(ROOT, "datasets", dataset_rel.replace("/graph", ""), "ground_truth.json")
                # preload ground truth once per eta
                if not os.path.exists(gt_path):
                    continue
                with open(gt_path) as f:
                    gt = json.load(f)
                gt_pairs = list(zip(gt["S1"], gt["S2"]))
                K_gt = len(gt_pairs)
                if K_gt == 0:
                    continue
                results[key][eta] = {}
                # Load graph once per dataset
                graph = load_graph_from_dataset(dataset_rel)
                if graph is None:
                    print(f"Warning: Could not load graph for {dataset_rel}")
                
                for algorithm in algorithms:
                    print(f"Processing {algorithm} for {dataset_rel}")
                    print("--------------------------------")
                    res_path = os.path.join(ROOT, "output", dataset_rel, f"{algorithm}_results.json")
                    if not os.path.exists(res_path):
                        continue
                    with open(res_path) as f:
                        res = json.load(f)
                    if not res:
                        continue
                    sols = res[0].get("solutions", [])
                    pred_pairs = [(s["S1"], s["S2"]) for s in sols]
                    
                    # Extract polarity scores if available
                    polarity_scores = res[0].get("polarity_scores", [])
                    if not polarity_scores:
                        polarity_scores = [0.0] * len(pred_pairs)  # Default to 0 if not available
                    
                    # Extract diversity scores if available
                    jaccard_similarity = res[0].get("jaccard_similarity", [])
                    cosine_similarity = res[0].get("cosine_similarity", [])
                    if not jaccard_similarity:
                        jaccard_similarity = [0.0]  # Default to 0 if not available
                    if not cosine_similarity:
                        cosine_similarity = [0.0]  # Default to 0 if not available
                    
                    ell = len(pred_pairs)
                    if ell == 0:
                        continue
                    S = np.zeros((K_gt, ell), dtype=float)
                    decomposability_info = {}  # Store decomposability info for each pair
                    for i in range(K_gt):
                        for j in range(ell):
                            debug = (i == 0 and j == 0)  # Debug first pair only
                            debug = False
                            result = pair_alignment_score(gt_pairs[i], pred_pairs[j], graph=graph, algorithm=algorithm, debug=debug)
                            if isinstance(result, tuple):
                                S[i, j], decomposability_info[(i, j)] = result
                            else:
                                S[i, j] = result
                    prec, rec, f1 = greedy_pr_rec_f1(S)
                    # Calculate average scores
                    avg_polarity = float(np.mean(polarity_scores)) if polarity_scores else 0.0
                    avg_jaccard = float(np.mean(jaccard_similarity)) if jaccard_similarity else 0.0
                    avg_cosine = float(np.mean(cosine_similarity)) if cosine_similarity else 0.0
                    results[key][eta][algorithm] = {
                        "prec": prec,
                        "rec": rec,
                        "f1": f1,
                        "polarity": avg_polarity,
                        "jaccard": avg_jaccard,
                        "cosine": avg_cosine,
                        "decomposability": decomposability_info,
                    }

# Pretty print grouped comparison: for each (N,K,rho), show algorithms vs etas with F1
for (N, K, rho), eta_dict in results.items():
    C_size = int(0.2 * N / (2 * K))
    if not eta_dict:
        continue
    # Preserve the declared order in `algorithms` and include only those present
    present_algs = {alg for v in eta_dict.values() for alg in v.keys()}
    all_algs = [alg for alg in algorithms if alg in present_algs]
    all_etas = sorted(eta_dict.keys())
    header = ["eta"] + all_algs
    print(f"\nN={N} C_size={C_size}  K={K}  rho={rho}")
    print("\t".join(header))
    for eta in all_etas:
        row = [f"{eta}"]
        for alg in all_algs:
            if alg in eta_dict[eta]:
                row.append(f"{eta_dict[eta][alg]['f1']:.4f}")
            else:
                row.append("-")
        print("\t".join(row))
    
    # Add average scores as the last line
    avg_row = ["avg"]
    for alg in all_algs:
        f1_scores = []
        for eta in all_etas:
            if alg in eta_dict[eta]:
                f1_scores.append(eta_dict[eta][alg]['f1'])
        if f1_scores:
            avg_f1 = np.mean(f1_scores)
            avg_row.append(f"{avg_f1:.4f}")
        else:
            avg_row.append("-")
    print("\t".join(avg_row))
    
    # Print polarity score table
    print(f"\nPolarity Scores for N={N} C_size={C_size} K={K} rho={rho}:")
    print("\t".join(header))
    for eta in all_etas:
        row = [f"{eta}"]
        for alg in all_algs:
            if alg in eta_dict[eta]:
                row.append(f"{eta_dict[eta][alg]['polarity']:.4f}")
            else:
                row.append("-")
        print("\t".join(row))
    
    # Add average polarity scores as the last line
    avg_polarity_row = ["avg"]
    for alg in all_algs:
        polarity_scores = []
        for eta in all_etas:
            if alg in eta_dict[eta]:
                polarity_scores.append(eta_dict[eta][alg]['polarity'])
        if polarity_scores:
            avg_polarity = np.mean(polarity_scores)
            avg_polarity_row.append(f"{avg_polarity:.4f}")
        else:
            avg_polarity_row.append("-")
    print("\t".join(avg_polarity_row))
    
    # Print Jaccard similarity table
    print(f"\nJaccard Similarity for N={N} C_size={C_size} K={K} rho={rho}:")
    print("\t".join(header))
    for eta in all_etas:
        row = [f"{eta}"]
        for alg in all_algs:
            if alg in eta_dict[eta]:
                row.append(f"{eta_dict[eta][alg]['jaccard']:.4f}")
            else:
                row.append("-")
        print("\t".join(row))
    
    # Add average Jaccard scores as the last line
    avg_jaccard_row = ["avg"]
    for alg in all_algs:
        jaccard_scores = []
        for eta in all_etas:
            if alg in eta_dict[eta]:
                jaccard_scores.append(eta_dict[eta][alg]['jaccard'])
        if jaccard_scores:
            avg_jaccard = np.mean(jaccard_scores)
            avg_jaccard_row.append(f"{avg_jaccard:.4f}")
        else:
            avg_jaccard_row.append("-")
    print("\t".join(avg_jaccard_row))
    
    # Print Cosine similarity table
    print(f"\nCosine Similarity for N={N} C_size={C_size} K={K} rho={rho}:")
    print("\t".join(header))
    for eta in all_etas:
        row = [f"{eta}"]
        for alg in all_algs:
            if alg in eta_dict[eta]:
                row.append(f"{eta_dict[eta][alg]['cosine']:.4f}")
            else:
                row.append("-")
        print("\t".join(row))
    
    # Add average Cosine scores as the last line
    avg_cosine_row = ["avg"]
    for alg in all_algs:
        cosine_scores = []
        for eta in all_etas:
            if alg in eta_dict[eta]:
                cosine_scores.append(eta_dict[eta][alg]['cosine'])
        if cosine_scores:
            avg_cosine = np.mean(cosine_scores)
            avg_cosine_row.append(f"{avg_cosine:.4f}")
        else:
            avg_cosine_row.append("-")
    print("\t".join(avg_cosine_row))
    
    # Print decomposability statistics (only for algorithms that were analyzed)
    analyzed_algs = [alg for alg in all_algs if alg in DECOMPOSABILITY_ALGORITHMS]
    
    if analyzed_algs:
        print(f"\nDecomposability Analysis for N={N} K={K} rho={rho}:")
        for alg in analyzed_algs:
            decomposable_count = 0
            total_pairs = 0
            component_evaluations = 0
            for eta in all_etas:
                if alg in eta_dict[eta] and 'decomposability' in eta_dict[eta][alg]:
                    decomposability_info = eta_dict[eta][alg]['decomposability']
                    for (i, j), info in decomposability_info.items():
                        total_pairs += 1
                        if info['decomposable']:
                            decomposable_count += 1
                            # Count component-based evaluations
                            if 'component_pairs' in info:
                                component_evaluations += len(info['component_pairs'])
            if total_pairs > 0:
                decomposable_rate = decomposable_count / total_pairs
                avg_components = component_evaluations / max(decomposable_count, 1)
                print(f"  {alg}: {decomposable_count}/{total_pairs} pairs decomposable ({decomposable_rate:.2%})")
                if component_evaluations > 0:
                    print(f"    {component_evaluations} component evaluations, avg {avg_components:.1f} components per decomposable pair")
            else:
                print(f"  {alg}: No decomposability data available")
