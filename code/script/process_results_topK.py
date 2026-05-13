import os
import json
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Algorithm display names for the plot
algorithm_names = {
    "topk_diverse": "Greedy-DivTopKPC",
    "topk": 'Eigen',
    "topk_random": "R-Eigen",
    "topk_timbal": "Timbal",
    "topk_neural2pc": "Neural2PC",
    "topk_scg": "SCG",
    "topk_bnc": "BNC",
    "topk_sssnet": "SSSNet",
    "topk_sponge": "SPONGE"
}


def process_results(output_folder, datasets, methods):
    # Structure: results[k_value][method][dataset] = metrics
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for dataset in datasets:
        for method in methods:
            filename = f"{dataset}/{method}_results.json"
            file_path = os.path.join(output_folder, filename)
            
            if not os.path.exists(file_path):
                print(f"Warning: File not found - {file_path}")
                continue
            
            with open(file_path, 'r') as f:
                #print(f"Processing file: {file_path}")
                data = json.load(f)
            
            if data:  # Ensure there's at least one result
                for result in data:
                    # Extract k value from parameters
                    k_value = result['parameters']['k']
                    
                    # Extract metrics from this k value
                    polarity_scores = result['polarity_scores']
                    agreement_ratios = result['agreement_ratios']
                    solutions = result['solutions']
                    running_time = result['running_time']
                    jaccard_similarity = result.get('jaccard_similarity', [])
                    cosine_similarity = result.get('cosine_similarity', [])
                    
                    # Calculate metrics for this k value
                    sum_polarity = sum(polarity_scores)
                    avg_polarity = np.mean(polarity_scores) if polarity_scores else 0.0
                    num_solutions = len(solutions)
                    avg_agreement_ratio = np.mean(agreement_ratios) if agreement_ratios else 0.0
                    avg_jaccard_similarity = np.mean(jaccard_similarity) if jaccard_similarity else 0.0
                    avg_cosine_similarity = np.mean(cosine_similarity) if cosine_similarity else 0.0
                    
                    # Solution sizes (determine which is max and min for each solution)
                    max_sizes = []
                    min_sizes = []
                    for sol in solutions:
                        s1_size = len(sol['S1'])
                        s2_size = len(sol['S2'])
                        max_size = max(s1_size, s2_size)
                        min_size = min(s1_size, s2_size)
                        max_sizes.append(max_size)
                        min_sizes.append(min_size)
                    avg_max_size = np.mean(max_sizes) if max_sizes else 0.0
                    avg_min_size = np.mean(min_sizes) if min_sizes else 0.0
                    
                    results[k_value][method][dataset] = {
                        'sum_polarity': sum_polarity,
                        'avg_polarity': avg_polarity,
                        'num_solutions': num_solutions,
                        'avg_max_size': avg_max_size,
                        'avg_min_size': avg_min_size,
                        'avg_agreement_ratio': avg_agreement_ratio,
                        'avg_jaccard_similarity': avg_jaccard_similarity,
                        'avg_cosine_similarity': avg_cosine_similarity,
                        'running_time': running_time
                    }

    return results

def print_results(results):
    # Get all k values and sort them
    k_values = sorted(results.keys())
    
    for k in k_values:
        print(f"\n{'='*170}")
        print(f"RESULTS FOR k = {k}")
        print(f"{'='*170}")
        
        # Get all methods for this k value
        methods = list(results[k].keys())
        
        # Print header
        print(f"{'Dataset':<15} {'Method':<15} {'Sum Polarity':<12} {'Avg Polarity':<12} {'# Solutions':<10} {'Avg Max Size':<12} {'Avg Min Size':<12} {'Avg Agreement':<12} {'Jaccard Sim':<12} {'Cosine Sim':<12} {'Time':<10}")
        print("-" * 170)
        
        # Print results for each dataset and method
        for dataset in sorted(results[k][methods[0]].keys()):
            for method in methods:
                if dataset in results[k][method]:
                    data = results[k][method][dataset]
                    print(f"{dataset:<15} {method:<15} {data['sum_polarity']:<12.2f} {data['avg_polarity']:<12.2f} {data['num_solutions']:<10} {data['avg_max_size']:<12.1f} {data['avg_min_size']:<12.1f} {data['avg_agreement_ratio']:<12.3f} {data['avg_jaccard_similarity']:<12.3f} {data['avg_cosine_similarity']:<12.3f} {data['running_time']:<10.2f}")
                else:
                    print(f"{dataset:<15} {method:<15} {'N/A':<12} {'N/A':<12} {'N/A':<10} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<10}")
            print("-" * 170)

def compute_averages_across_k(results):
    # Aggregate metrics across all k for each method and dataset
    # Structure: averages[method][dataset][metric] = { 'mean': float, 'std': float }
    aggregates = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for k_value, methods_dict in results.items():
        for method, datasets_dict in methods_dict.items():
            for dataset, metrics in datasets_dict.items():
                for metric_name, metric_value in metrics.items():
                    aggregates[method][dataset][metric_name].append(metric_value)

    averages = defaultdict(lambda: defaultdict(dict))
    for method, datasets_dict in aggregates.items():
        for dataset, metric_lists in datasets_dict.items():
            averaged_metrics = {}
            for metric_name, values in metric_lists.items():
                if values:
                    mean_val = float(np.mean(values))
                    std_val = float(np.std(values))
                else:
                    mean_val = 0.0
                    std_val = 0.0
                averaged_metrics[metric_name] = { 'mean': mean_val, 'std': std_val }
            averages[method][dataset] = averaged_metrics

    return averages

def print_averages_table(averages):
    print(f"\n{'='*170}")
    print("AVERAGES ACROSS ALL k VALUES")
    print(f"{'='*170}")

    # Determine all methods and a unified set of datasets
    methods = ["topk_diverse", "topk", "topk_random", "topk_timbal", "topk_neural2pc", "topk_scg", "topk_bnc", "topk_sssnet", "topk_sponge"]

    if not methods:
        print("No data to average.")
        return

    # Build a unified dataset list from all methods
    dataset_set = set()
    for method in methods:
        dataset_set.update(averages[method].keys())
    datasets_sorted = sorted(dataset_set)

    # Header
    print(f"{'Dataset':<15} {'Method':<15} {'Sum Polarity':<18} {'Avg Polarity':<18} {'# Solutions':<18} {'Avg Max Size':<18} {'Avg Min Size':<18} {'Avg Agreement':<18} {'Jaccard Sim':<18} {'Cosine Sim':<18} {'Time':<18}")
    print("-" * 170)

    def fmt(metric_dict, decimals):
        if not metric_dict:
            return "N/A"
        mean_val = metric_dict.get('mean', 0.0)
        std_val = metric_dict.get('std', 0.0)
        return f"{mean_val:.{decimals}f} \\pm {std_val:.{decimals}f}"

    for dataset in datasets_sorted:
        for method in methods:
            data = averages.get(method, {}).get(dataset)
            if data:
                print(
                    f"{dataset:<15} {method:<15} "
                    f"{fmt(data.get('sum_polarity'), 2):<18} "
                    f"{fmt(data.get('avg_polarity'), 2):<18} "
                    f"{fmt(data.get('num_solutions'), 2):<18} "
                    f"{fmt(data.get('avg_max_size'), 1):<18} "
                    f"{fmt(data.get('avg_min_size'), 1):<18} "
                    f"{fmt(data.get('avg_agreement_ratio'), 3):<18} "
                    f"{fmt(data.get('avg_jaccard_similarity'), 3):<18} "
                    f"{fmt(data.get('avg_cosine_similarity'), 3):<18} "
                    f"{fmt(data.get('running_time'), 2):<18}"
                )
            else:
                print(f"{dataset:<15} {method:<15} {'N/A':<18} {'N/A':<18} {'N/A':<18} {'N/A':<18} {'N/A':<18} {'N/A':<18} {'N/A':<18} {'N/A':<18} {'N/A':<18}")
        print("-" * 170)

def _compute_ranks_for_dataset(metric_by_method, higher_is_better=True):
    # metric_by_method: {method: value}
    # Return average-rank handling ties (assign average of positions for ties)
    items = [(m, v) for m, v in metric_by_method.items() if v is not None]
    if not items:
        return {}
    # Sort by metric (descending if higher is better)
    items.sort(key=lambda x: (x[1] is None, x[1]), reverse=higher_is_better)
    ranks = {}
    i = 0
    n = len(items)
    while i < n:
        j = i
        # Find tie group
        while j + 1 < n and items[j + 1][1] == items[i][1]:
            j += 1
        # Average rank for positions i..j (1-indexed ranks)
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[items[k][0]] = avg_rank
        i = j + 1
    return ranks

def compute_average_ranks_vs_k(results, methods, metric_key, higher_is_better=True, transform=None):
    # Returns: {k_value: {method: avg_rank_across_datasets}}
    avg_ranks_by_k = {}
    for k_value, methods_dict in results.items():
        # Collect datasets present across any method for this k
        dataset_set = set()
        for method in methods:
            dataset_set.update(methods_dict.get(method, {}).keys())
        # Initialize accumulators
        rank_sums = {method: 0.0 for method in methods}
        rank_counts = {method: 0 for method in methods}
        # Compute ranks per dataset
        for dataset in sorted(dataset_set):
            metric_by_method = {}
            for method in methods:
                val = None
                if dataset in methods_dict.get(method, {}):
                    raw_val = methods_dict[method][dataset].get(metric_key)
                    if raw_val is not None:
                        val = transform(raw_val) if transform else raw_val
                metric_by_method[method] = val
            # Filter out methods without value for this dataset
            present = {m: v for m, v in metric_by_method.items() if v is not None}
            if len(present) < 2:
                continue
            ranks = _compute_ranks_for_dataset(present, higher_is_better=higher_is_better)
            for method, r in ranks.items():
                rank_sums[method] += r
                rank_counts[method] += 1
        # Average ranks
        avg_ranks = {}
        for method in methods:
            if rank_counts[method] > 0:
                avg_ranks[method] = rank_sums[method] / rank_counts[method]
            else:
                avg_ranks[method] = None
        avg_ranks_by_k[k_value] = avg_ranks
    return avg_ranks_by_k

def print_average_ranks_tables(results, methods):
    # avg_polarity: higher is better
    avg_rank_polarity = compute_average_ranks_vs_k(
        results,
        methods,
        metric_key='avg_polarity',
        higher_is_better=True,
        transform=None,
    )
    # cosine distance = 1 - cosine similarity; higher is better (as requested)
    avg_rank_cosdist = compute_average_ranks_vs_k(
        results,
        methods,
        metric_key='avg_cosine_similarity',
        higher_is_better=True,  # higher cosine distance is better after transform
        transform=lambda v: 1.0 - float(v),
    )

    # Prepare ordered k list
    k_values = sorted(results.keys())

    def print_table(title, avg_rank_by_k):
        print(f"\n{'='*170}")
        print(title)
        print(f"{'='*170}")
        header = ["k"] + methods
        print("\t".join(header))
        for k in k_values:
            row_vals = [str(k)]
            for m in methods:
                r = avg_rank_by_k.get(k, {}).get(m)
                row_vals.append(f"{r:.2f}" if isinstance(r, (int, float)) and r is not None else "-")
            print("\t".join(row_vals))

    print_table("AVERAGE RANK vs k (higher better): avg_polarity", avg_rank_polarity)
    print_table("AVERAGE RANK vs k (higher better): cosine distance = 1 - cosine sim", avg_rank_cosdist)

    return avg_rank_polarity, avg_rank_cosdist

def _get_method_styles(methods):
    # Deterministic color/style mapping for methods (confirmed mapping)
    fixed_colors = {
        'topk': '#1f77b4',
        'topk_random': '#ff7f0e',
        'topk_timbal': '#2ca02c',
        'topk_neural2pc': '#d62728',
        'topk_scg': '#9467bd',
        'topk_bnc': '#8c564b',
        'topk_sssnet': '#e377c2',
        'topk_sponge': '#7f7f7f',
        'topk_diverse': '#17becf',
    }
    styles = {}
    for method in methods:
        styles[method] = {
            'color': fixed_colors.get(method, '#000000'),
            'marker': 'o',
            'markersize': 8.0,
            'linewidth': 2.5,
        }
    return styles

def save_methods_legend(methods, method_styles, outfile):
    # Create standalone legend PDF on a single row
    handles = []
    labels = []
    for method in methods:
        style = method_styles.get(method, {})
        handle = Line2D([0], [0],
                        color=style.get('color', 'black'),
                        marker=style.get('marker', 'o'),
                        linewidth=style.get('linewidth', 1.8),
                        markersize=style.get('markersize', 4.5))
        handles.append(handle)
        # Use display names where available
        labels.append(algorithm_names.get(method, method))
    fig = plt.figure(figsize=(8.0, 0.6))
    fig.legend(handles=handles, labels=labels, loc='center', ncol=5, frameon=False, fontsize=19, columnspacing=0.9)
    plt.axis('off')
    out_dir = os.path.dirname(outfile)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close(fig)

def plot_average_ranks(avg_rank_by_k, methods, title, ylabel, outfile, allowed_k_values=None, method_styles=None):
    # Prepare data
    if allowed_k_values is None:
        k_values = sorted(avg_rank_by_k.keys())
    else:
        # Keep order of allowed_k_values and include only those present
        present = set(avg_rank_by_k.keys())
        k_values = [k for k in allowed_k_values if k in present]
    # For consistent legend order use provided methods list
    plt.figure(figsize=(5.0, 3.2))
    positions = list(range(len(k_values)))
    if method_styles is None:
        method_styles = _get_method_styles(methods)
    methods = ["topk", "topk_random", "topk_timbal", "topk_neural2pc", 
             "topk_scg", "topk_bnc", "topk_sssnet", "topk_sponge", "topk_diverse"]
    for method in methods:
        y = []
        x = []
        for idx, k in enumerate(k_values):
            r = avg_rank_by_k.get(k, {}).get(method)
            if isinstance(r, (int, float)) and r is not None:
                x.append(positions[idx])
                y.append(r)
        if x:
            style = method_styles.get(method, {})
            plt.plot(
                x,
                y,
                marker=style.get('marker', 'o'),
                markersize=style.get('markersize', 15),
                linewidth=style.get('linewidth', 15),
                color=style.get('color', None),
                label=method,
            )
    #plt.title(title, fontsize=10)
    plt.xlabel('k', fontsize=19)
    plt.ylabel(ylabel, fontsize=19)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.margins(x=0.03, y=0.05)
    if k_values:
        plt.xticks(positions, k_values, fontsize=19)
    plt.yticks(fontsize=10)
    plt.tick_params(axis='both', which='major', labelsize=19)
    # Legend intentionally omitted; a standalone legend PDF is produced separately
    plt.tight_layout(pad=0.2)
    # Ensure output directory exists
    out_dir = os.path.dirname(outfile)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    output_folder = "./output_paper/"
    
    # List of datasets and methods to process
    datasets = ["bitcoin", "cloister", "congress", "epinions", "highlandtribes", "slashdot", "twitterreferendum", "wikiconflict", "wikielections", "wikipolitics", "word"]
    # datasets = ["word"]  # Currently processing only word dataset
    # Uncomment the line above to process only word dataset, or use the full list below
    methods = ["topk_diverse", "topk", "topk_random", "topk_timbal", "topk_neural2pc", "topk_scg", "topk_bnc", "topk_sssnet", "topk_sponge"]
    
    results = process_results(output_folder, datasets, methods)
    print_results(results)
    # Compute and print averages across all k values
    averages = compute_averages_across_k(results)
    print_averages_table(averages)
    # Print average ranks vs k for requested metrics
    avg_rank_polarity, avg_rank_cosdist = print_average_ranks_tables(results, methods)
    # Prepare consistent styles and standalone legend
    methods = ["topk", "topk_random", "topk_timbal", "topk_neural2pc", 
             "topk_scg", "topk_bnc", "topk_sssnet", "topk_sponge", "topk_diverse"]
    method_styles = _get_method_styles(methods)
    save_methods_legend(
        methods,
        method_styles,
        outfile=os.path.join('.', 'plot', 'methods_legend.pdf')
    )
    # Plot and save line charts (without legends)
    plot_average_ranks(
        avg_rank_polarity,
        methods,
        title='Average Rank vs k (higher better): avg_polarity',
        ylabel='Average Rank',
        outfile=os.path.join('.', 'plot', 'avg_rank_vs_k_avg_polarity.pdf'),
        allowed_k_values=[2, 3, 5, 10],
        method_styles=method_styles,
    )
    plot_average_ranks(
        avg_rank_cosdist,
        methods,
        title='Average Rank vs k (higher better): cosine distance = 1 - cosine sim',
        ylabel='Average Rank',
        outfile=os.path.join('.', 'plot', 'avg_rank_vs_k_cosine_distance.pdf'),
        allowed_k_values=[2, 3, 5, 10],
        method_styles=method_styles,
    )
