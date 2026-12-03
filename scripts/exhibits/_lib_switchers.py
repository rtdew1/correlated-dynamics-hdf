# scripts/exhibits/_lib_switchers.py: defines plot_switchers_parameters(), the panel plot of Figure 9.
# Not imported: fig09_switchers.py reads this file, raises base_font_size, and exec()s it in its own
# namespace, which must also define compute_summary_stats (from _lib_targeting).
def plot_switchers_parameters(
    num_samples,
    switchers_list,
    brand_par_names,
    category_name,
    hdf_beta_draws,
    cml_beta_draws,
    seed=None,
    color0='blue',
    color1='green',
    lty0='solid',
    lty1='dashed',
    filename=None,
    name0='HDF',
    name1='CML'
):
    """
    Samples individuals from a switchers list and plots their parameter estimates
    with 95% credible intervals for parameters starting with {category_name}.

    Parameters:
    - num_samples (int): Number of individuals to sample.
    - switchers_list (list): Generic list of individuals (e.g., switchers).
    - brand_par_names (list): List of parameter names.
    - hdf_beta_draws (numpy.ndarray): HDF model draws 
    - cml_beta_draws (numpy.ndarray): CML model draws 
    - seed (int, optional): Seed for random sampling. Default None (unseeded).
    - name0, name1 (str): legend names of the two models (e.g. name1='GPDH' to compare HDF with GPDH).

    Raises:
    - ValueError: If the switchers_list is empty.

    Displays:
    - A grid of plots comparing HDF and CML model estimates for {category_name} parameters.
    """
    import random
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    # Base font size for larger text throughout the plots
    base_font_size = 16

    available_people = len(switchers_list)
    
    if available_people == 0:
        raise ValueError("No individuals found in the provided switchers list.")
    elif available_people < num_samples:
        print(f"Only {available_people} individuals available. Sampling all of them.")
        sampled_people = switchers_list
    else:
        if seed is not None:
            random.seed(seed)
        sampled_people = random.sample(switchers_list, num_samples)
    
    # Identify the parameters for the {category_name} category:
    param_indices = [idx for idx, name in enumerate(brand_par_names) if name.startswith(category_name)]

    # Get parameter names for titles
    param_names = [brand_par_names[idx] for idx in param_indices]
    
    if not param_indices:
        raise ValueError(f'No parameters found that start with {category_name}.')
    
    # Extract dimensions
    n_draws, n_params, n_people, n_time = hdf_beta_draws.shape
    time_points = np.arange(1, n_time + 1)
    num_people = len(sampled_people)
    num_params = len(param_indices)
    
    # Set figure size
    fig_width = 5 * num_params  
    fig_height = 4 * num_people  
    
    fig, axes = plt.subplots(
        num_people, num_params,
        figsize=(fig_width, fig_height),
        sharex=True,
        sharey=False
    )
    
    # Ensure axes is a 2D array for consistent indexing
    if num_people == 1 and num_params == 1:
        axes = np.array([[axes]])
    elif num_people == 1:
        axes = axes.reshape(1, -1)
    elif num_params == 1:
        axes = axes.reshape(-1, 1)
    
    for i, person in enumerate(sampled_people):
        for j, param_idx in enumerate(param_indices):
            ax = axes[i, j]
            
            # Extract draws for the specific person and parameter across all time points
            try:
                hdf_param_draws = hdf_beta_draws[:, param_idx, person, :]  # Shape: (n_draws, n_time)
                cml_param_draws = cml_beta_draws[:, param_idx, person, :]  # Shape: (n_draws, n_time)
            except IndexError:
                raise IndexError(f"Person index {person} or parameter index {param_idx} is out of bounds.")
            
            # Compute summary statistics
            hdf_median, hdf_lower, hdf_upper = compute_summary_stats(hdf_param_draws)
            cml_median, cml_lower, cml_upper = compute_summary_stats(cml_param_draws)
            
            # Plot HDF Model
            hdf_line, = ax.plot(time_points, hdf_median, label=f'{name0} Median', color=color0, linestyle=lty0)
            hdf_fill = ax.fill_between(time_points, hdf_lower, hdf_upper, color=color0, alpha=0.3, label=f'{name0} 95% CI')
            
            # Plot CML Model
            cml_line, = ax.plot(time_points, cml_median, label=f'{name1} Median', color=color1, linestyle=lty1)
            cml_fill = ax.fill_between(time_points, cml_lower, cml_upper, color=color1, alpha=0.3, label=f'{name1} 95% CI')
            
            # Add a horizontal line at y=0
            ax.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
            
            # Set titles and labels with larger fonts
            if i == 0:
                # Top row: set parameter names as column titles
                param_name = brand_par_names[param_idx]
                ax.set_title(f'{param_name}', fontsize=base_font_size)
            
            if j == 0:
                # First column: set person identifiers as row labels
                ax.set_ylabel(f'Person {person}\nParameter Value', fontsize=base_font_size)
            else:
                ax.set_ylabel('')
            
            # Set x-axis label only for the bottom plots
            if i == num_people - 1:
                ax.set_xlabel('Time', fontsize=base_font_size)
            else:
                ax.set_xlabel('')
            
            # Customize tick labels with larger font sizes
            ax.tick_params(axis='both', which='major', labelsize=base_font_size - 2)
    
    # Create custom legend handles for a unified legend
    legend_handles = [
        Line2D([0], [0], color=color0, lw=2, label=f'{name0} Median'),
        Patch(facecolor=color0, alpha=0.3, label=f'{name0} 95% CI'),
        Line2D([0], [0], color=color1, lw=2, label=f'{name1} Median'),
        Patch(facecolor=color1, alpha=0.3, label=f'{name1} 95% CI')
    ]
    
    # Place the legend to the right of all subplots
    fig.legend(handles=legend_handles, loc='center left', bbox_to_anchor=(1.0, 0.5), fontsize=base_font_size)
    
    # Adjust layout to prevent overlap and leave space for the legend on the right
    plt.tight_layout(rect=[0, 0, 0.97, 1])
    
    # Display the grid of plots
    if filename:
        plt.savefig(filename, bbox_inches='tight')
    plt.show()

