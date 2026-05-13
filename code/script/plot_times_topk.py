import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict

# Set style
sns.set(style="whitegrid", font_scale=2.2)

# Disable LaTeX rendering to avoid LaTeX dependency issues
import matplotlib
matplotlib.rcParams['text.usetex'] = False

# Define the root path
ROOT = "/afs/enea.it/por/user/tagarell/private/topK-2PC"

# Define datasets to include (real datasets, not synthetic)
datasets = ["bitcoin", "cloister", "congress", "epinions", "highlandtribes", 
           "slashdot", "twitterreferendum", "wikiconflict", "wikielections", 
           "wikipolitics", "word"]

# Define algorithms
algorithms = ["topk", "topk_random", "topk_timbal", "topk_neural2pc", 
             "topk_scg", "topk_bnc", "topk_sssnet", "topk_sponge", "topk_diverse"]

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

# Fixed method-to-color mapping (confirmed)
method_colors = {
    "topk": "#1f77b4",
    "topk_random": "#ff7f0e",
    "topk_timbal": "#2ca02c",
    "topk_neural2pc": "#d62728",
    "topk_scg": "#9467bd",
    "topk_bnc": "#8c564b",
    "topk_sssnet": "#e377c2",
    "topk_sponge": "#7f7f7f",
    "topk_diverse": "#17becf",
}

# Palette dict keyed by display names used as hue labels
palette_by_display_name = {algorithm_names[k]: method_colors[k] for k in algorithms}
ordered_display_names = [algorithm_names[k] for k in algorithms]

# Dataset display names for the plot
dataset_names = {
    "bitcoin": "Bitcoin",
    "cloister": "Cloister", 
    "congress": "Congress",
    "epinions": "Epinions",
    "highlandtribes": "HTribes",
    "slashdot": "Slashdot",
    "twitterreferendum": "TwitterRef",
    "wikiconflict": "WikiCon",
    "wikielections": "WikiEle",
    "wikipolitics": "WikiPol",
    "word": "Word"
}

def extract_running_times():
    """Extract running times from all result files, organized by K value"""
    times_data = defaultdict(lambda: defaultdict(dict))
    
    for dataset in datasets:
        dataset_path = os.path.join(ROOT, "output_paper", dataset)
        if not os.path.exists(dataset_path):
            print(f"Warning: Dataset {dataset} not found")
            continue
            
        for algorithm in algorithms:
            result_file = os.path.join(dataset_path, f"{algorithm}_results.json")
            if not os.path.exists(result_file):
                print(f"Warning: Result file for {algorithm} on {dataset} not found")
                continue
                
            try:
                with open(result_file, 'r') as f:
                    data = json.load(f)
                
                # Extract running times and K values for each run
                for run in data:
                    if 'running_time' in run and 'parameters' in run:
                        k_value = run['parameters'].get('k', 'unknown')
                        running_time = run['running_time']
                        
                        if k_value not in times_data[dataset][algorithm]:
                            times_data[dataset][algorithm][k_value] = []
                        times_data[dataset][algorithm][k_value].append(running_time)
                
                # Calculate average for each K value
                for k_value in times_data[dataset][algorithm]:
                    avg_time = np.mean(times_data[dataset][algorithm][k_value])
                    print(f"{dataset} - {algorithm} - K={k_value}: {avg_time:.3f}s")
                    
            except Exception as e:
                print(f"Error reading {result_file}: {e}")
                continue
    
    return times_data

def create_plots_by_k(times_data):
    """Create separate timing plots for each K value"""
    # Find all unique K values
    all_k_values = set()
    for dataset in times_data:
        for algorithm in times_data[dataset]:
            for k_value in times_data[dataset][algorithm]:
                all_k_values.add(k_value)
    
    all_k_values = sorted([k for k in all_k_values if k != 'unknown'])
    print(f"\nFound K values: {all_k_values}")
    
    for k_value in all_k_values:
        print(f"\nCreating plot for K={k_value}...")
        
        # Convert to DataFrame format for this K value
        data_for_plot = []
        
        for dataset in datasets:
            if dataset not in times_data:
                continue
                
            row = {'dataset': dataset_names.get(dataset, dataset)}
            has_data = False
            
            for algorithm in algorithms:
                if (algorithm in times_data[dataset] and 
                    k_value in times_data[dataset][algorithm]):
                    # Use average time for this K value
                    avg_time = np.mean(times_data[dataset][algorithm][k_value])
                    row[algorithm_names[algorithm]] = avg_time
                    has_data = True
                else:
                    row[algorithm_names[algorithm]] = None
            
            if has_data:
                data_for_plot.append(row)
        
        if not data_for_plot:
            print(f"No data found for K={k_value}")
            continue
        
        # Convert to DataFrame
        df = pd.DataFrame(data_for_plot)
        
        # Display the DataFrame
        print(f"\nDataFrame for K={k_value}:")
        print(df)
        
        # Convert the DataFrame to long format
        df_long = df.melt(id_vars='dataset', var_name='method', value_name='time')
        
        # Remove rows with NaN values
        df_long = df_long.dropna()
        
        if df_long.empty:
            print(f"No valid data for K={k_value}")
            continue
        
        # Create the grouped bar plot
        plt.figure(figsize=(16, 7))
        
        # Use a logarithmic scale for the y-axis
        plt.yscale('log')
        
        # Define the y-ticks as powers of 10
        yticks = [10**i for i in range(-3, 4)]
        
        # Use fixed palette and explicit hue order
        ax = sns.barplot(
            data=df_long,
            x='dataset',
            y='time',
            hue='method',
            palette=palette_by_display_name,
            hue_order=ordered_display_names,
        )
        ax.set(xlabel=None)
        
        # Rotate x-axis labels for better readability
        plt.xticks(rotation=15)
        
        # Set y-ticks
        #plt.yticks(yticks, ['1e-3', '1e-2', '1e-1', '1e0', '1e1', '1e2', '1e3'])
        plt.yticks(yticks, ['$10^{-3}$', '$10^{-2}$', '$10^{-1}$', '$10^{0}$', '$10^{1}$', '$10^{2}$', '$10^{3}$'])        
        # Add labels
        #plt.ylabel('runtime (s)')
        
        # Move legend outside the bars
        plt.legend(bbox_to_anchor=(0.48, 1.6), loc='upper center', ncol=5, frameon=False, fontsize=19)
        
        # Show the plot
        plt.tight_layout()
        
        # Save the plot
        filename = f'times_plot_topk_K{k_value}.pdf'
        plt.savefig(filename)
        print(f"Plot saved as '{filename}'")
        
        plt.show()

def create_average_plot(times_data):
    """Create a single plot with average times across all K values"""
    print("\nCreating average plot across all K values...")
    
    # Convert to DataFrame format with averages
    data_for_plot = []
    
    for dataset in datasets:
        if dataset not in times_data:
            continue
            
        row = {'dataset': dataset_names.get(dataset, dataset)}
        has_data = False
        
        for algorithm in algorithms:
            if algorithm in times_data[dataset]:
                # Calculate average across all K values for this algorithm
                all_times = []
                for k_value in times_data[dataset][algorithm]:
                    all_times.extend(times_data[dataset][algorithm][k_value])
                
                if all_times:
                    avg_time = np.mean(all_times)
                    row[algorithm_names[algorithm]] = avg_time
                    has_data = True
                else:
                    row[algorithm_names[algorithm]] = None
            else:
                row[algorithm_names[algorithm]] = None
        
        if has_data:
            data_for_plot.append(row)
    
    if not data_for_plot:
        print("No data found for average plot")
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(data_for_plot)
    
    # Display the DataFrame
    print("\nDataFrame (averaged across all K values):")
    print(df)
    
    # Convert the DataFrame to long format
    df_long = df.melt(id_vars='dataset', var_name='method', value_name='time')
    
    # Remove rows with NaN values
    df_long = df_long.dropna()
    
    if df_long.empty:
        print("No valid data for average plot")
        return
    
    # Create the grouped bar plot
    plt.figure(figsize=(16, 7))
    
    # Use a logarithmic scale for the y-axis
    plt.yscale('log')
    
    # Define the y-ticks as powers of 10
    yticks = [10**i for i in range(-3, 4)]
    
    # Use fixed palette and explicit hue order
    ax = sns.barplot(
        data=df_long,
        x='dataset',
        y='time',
        hue='method',
        palette=palette_by_display_name,
        hue_order=ordered_display_names,
    )
    ax.set(xlabel=None)
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=15)
    
    # Set y-ticks
    plt.yticks(yticks, ['1e-3', '1e-2', '1e-1', '1e0', '1e1', '1e2', '1e3'])
    
    # Add labels
    #plt.ylabel('runtime (s)')
    #plt.title('Algorithm Runtime Comparison (Averaged across all K values)')
    
    # Move legend outside the bars
    plt.legend(bbox_to_anchor=(0.48, 1.6), loc='upper center', ncol=5, frameon=False, fontsize=19)
    
    # Show the plot
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('times_plot_topk_average.pdf')
    print("Plot saved as 'times_plot_topk_average.pdf'")
    
    plt.show()

def main():
    """Main function"""
    print("Extracting running times from topK results...")
    times_data = extract_running_times()
    
    print("\nCreating plots for each K value...")
    create_plots_by_k(times_data)
    
    print("\nCreating average plot across all K values...")
    create_average_plot(times_data)

if __name__ == "__main__":
    main()
