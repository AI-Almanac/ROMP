import numpy as np
import matplotlib.pyplot as plt
import os
from momp.stats.score import compute_reliability_table
from momp.utils.printing import tuple_to_str


def plot_reliability_diagram(combined_forecast_obs, *, model, verification_window, day_bins,
                             save_fig, dir_fig, extract_bins=True, show_plot=True, **kwargs):
    """Plot reliability diagram from forecast-observation pairs."""
    results_df = compute_reliability_table(
        combined_forecast_obs,
        day_bins=day_bins,
        extract_bins=extract_bins,
    )

    print("\nReliability Analysis:")
    print("Bin Range\t\tN_Forecasts\tMean_Forecast_Prob\tReliability\tFrequency\tError_Bar")
    print("-" * 90)
    for _, row in results_df.iterrows():
        print(
            f"{row['Bin_Range']}\t\t{int(row['N_Forecasts'])}\t\t"
            f"{row['Mean_Forecast_Prob']:.3f}\t\t\t{row['Observed_Frequency']:.3f}\t\t"
            f"{row['Frequency']:.3f}\t\t{row['Error_Bar']:.3f}"
        )

    bin_centers = ((results_df["Bin_Lower"] + results_df["Bin_Upper"]) / 2.0).to_numpy(dtype=float)
    mean_forecast_prob = results_df["Mean_Forecast_Prob"].to_numpy(dtype=float)
    reliability_y = results_df["Observed_Frequency"].to_numpy(dtype=float)
    frequency = results_df["Frequency"].to_numpy(dtype=float)
    error_bars = np.nan_to_num(results_df["Error_Bar"].to_numpy(dtype=float), nan=0.0)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    valid_bins = ~np.isnan(reliability_y) & ~np.isnan(mean_forecast_prob)
    ax.errorbar(mean_forecast_prob[valid_bins], reliability_y[valid_bins],
                yerr=error_bars[valid_bins], fmt='o-',
                color='blue', linewidth=2, markersize=8, capsize=5, capthick=2,
                label='Reliability')

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Perfect Reliability')

    ax2 = ax.twinx()
    ax2.set_yscale('log')
    ax2.bar(bin_centers, frequency, width=0.08, alpha=0.3, color='gray', label='Frequency')
    positive_freqs = [f for f in frequency if f > 0]
    if positive_freqs:
        ax2.set_ylim(min(positive_freqs) * 0.5, max(positive_freqs) * 2)
    else:
        ax2.set_ylim(1e-4, 1.0)
    ax2.set_ylabel('Forecast frequency', fontsize=12)

    ax.set_xlabel('Forecast Probability', fontsize=12)
    ax.set_ylabel('Observed Frequency', fontsize=12)

    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    if save_fig:
        os.makedirs(dir_fig, exist_ok=True)
        window_str = tuple_to_str(verification_window)
        fig_fn = os.path.join(dir_fig, f'reliability_{model}_{window_str}.png')
        fig.savefig(fig_fn, dpi=600, bbox_inches='tight')
        print(f"Figure saved to: {fig_fn}")

    plt.tight_layout()
    if show_plot:
        plt.show()

    return fig, ax, results_df

