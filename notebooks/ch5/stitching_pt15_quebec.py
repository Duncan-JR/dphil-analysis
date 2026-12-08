# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Stitching pt15 · Québec genealogy
#
# The 500- and 5,000-diploid cohorts are nested subsets of the same simulated
# chr9q genealogy. Full HMM and Greedy use the same reference and sample HMM
# settings within each cohort. Greedy uses conditioned gaps, admits focal
# seeds with derived AF ≤ 0.05, and uses a minimum focal length equivalent to
# 100 kb at mean site density.
#
# Greedy keeps a zero-rate block when one donor covers it entirely and trims
# focal endpoints that would split a block.

# %%
import logging
import pathlib

import IPython.display as ipython_display

from ch5 import nb_plot, nb_utils

logging.basicConfig(level=logging.INFO, format="%(message)s")
repository = pathlib.Path.cwd()
matching_data = repository.parent / "tsinfer-match-eval/data"
artifacts = repository.parent / "tmp/greedy_loop_20261127/artifacts"
boundary_dir = repository / "data/ch5/stitching_pt15_quebec_boundary"
output_dir = repository / "data/ch5/stitching_pt15_quebec_resident"
boundary_runs = {
    "quebec_chr9q_n500": "boundary_quality_012",
    "quebec_chr9q_n5000": "boundary_resident_014",
}
config = nb_utils.paramsearch_load_config({
    "base_dir": repository,
    "data_dir": matching_data / "quebec/test1/diagnostics/quebec_test1",
    "performance_dir": matching_data / "performance/quebec_test1",
    "cache_dir": output_dir,
    "dating_cache_dir": boundary_dir,
    "greedy_dating_replacements": {
        name: {
            "method": "boundary_greedy",
            "stitched": artifacts / run / "samples_raw.trees",
        }
        for name, run in boundary_runs.items()
    },
    "boundary_masks": {
        name: boundary_dir / f"{name.rsplit('_', 1)[-1]}_focal_mask.npz"
        for name in boundary_runs
    },
    "workers": None,
    "helper_threads": 1,
    "mutation_rate": 2.35e-8,
    "dating": {
        "post_process": {"split_ultimate": True, "erase_flanks": True},
        "preprocess": {"delete_intervals": [], "split_disjoint": True},
        "estimation": {
            "method": "variational_gamma",
            "time_units": "generations",
            "set_metadata": True,
            "progress": False,
            "singletons_phased": True,
        },
    },
    "frequency_bins": {
        "cutoffs": [0.01, 0.5],
        "labels": ["DAF < 0.01", "0.01 ≤ DAF < 0.5", "DAF ≥ 0.5"],
    },
})
plot_data = nb_utils.prepare_scaling_data(config)
cohort_labels = {
    "quebec_chr9q_n500": "500 diploids",
    "quebec_chr9q_n5000": "5,000 diploids",
}
method_labels = {"full_hmm": "Full HMM", "greedy": "Greedy"}
method_colors = {"full_hmm": "#545454", "greedy": "#D55E00"}
ipython_display.display(plot_data.cohorts)

# %% [markdown]
# ## Resident matching
#
# The timed window starts after reference preparation, worker setup and sample
# genotype preload. It covers matching and draining results into the output
# tables. Shutdown, finalisation and called-allele validation follow it. The
# second figure shows sample preload beside the resident window, with both
# stages measured after worker readiness.
#
# Both methods used 96 matchers. At 5,000 diploids each method has two
# saved runs with 16 sample readers. At 500 each method has one saved run:
# Full HMM used two readers and Greedy used 16. Reader count affects the
# separate preload comparison. The Full HMM controls were collected in
# earlier runs. Bars show medians and dots mark the individual observations.
# Speedup divides median Full HMM wall time by median method wall time.
#
# Resident matching was **20.87× faster** for Greedy at 5,000 diploids
# (11.39 s versus 237.68 s). The single 500-diploid measurements give
# **11.04×** (0.499 s versus 5.505 s).

# %%
resident_trials = {
    "quebec_chr9q_n500": ("setup_resident_n500", "boundary_quality_012"),
    "quebec_chr9q_n5000": (
        "gate_resident_007/pair_0_full_hmm", "gate_resident_007/pair_1_full_hmm",
        "boundary_resident_012", "boundary_resident_014",
    ),
}
benchmark = nb_utils.quebec_resident_benchmark(artifacts, resident_trials)
benchmark.runs.to_csv(output_dir / "resident_trials.csv", index=False)
benchmark.summary.to_csv(output_dir / "resident_summary.csv", index=False)
benchmark.memory.to_csv(output_dir / "resident_memory_samples.csv", index=False)
ipython_display.display(benchmark.summary[[
    "dataset", "method", "trial_count", "workers", "sample_readers", "wall_s",
    "speedup", "haplotypes_per_s", "first_result_s", "effective_cores", "peak_uss_gib",
]].round(3))
nb_plot.save_cohort_figure(
    plot_data,
    nb_plot.plot_resident_performance(
        benchmark,
        {
            "wall_s": "Resident wall time (s)", "speedup": "Speedup vs Full HMM (×)",
            "haplotypes_per_s": "Throughput (haplotypes/s)",
            "first_result_s": "Time to first result (s)", "peak_uss_gib": "Peak USS (GiB)",
            "effective_cores": "Average busy cores",
        },
        cohort_labels=cohort_labels, method_labels=method_labels, method_colors=method_colors,
        log_metrics=("wall_s", "haplotypes_per_s", "first_result_s"),
        figsize=(12, 6.3), dpi=120,
    ),
    "resident_performance",
)

# %% [markdown]
# ### Preload, worker CPU and search workload
#
# The preload + match subtotal measures the cost of bringing the sample calls
# into memory after the workers are ready and then matching. The CPU stack
# decomposes process CPU from the resident window. Native search is the sum
# of worker thread CPU in the whole-span HMM or in Greedy's gap searches.
# The other CPU category includes path conversion, mutation extraction,
# coordination and uninstrumented work inside the resident window. Per-haplotype
# timing traces were disabled for these trials.
#
# Gap-site fractions count the realized partition before native endpoint
# padding. A native window is a whole path for Full HMM or a conditioned
# gap for Greedy. Several Greedy windows can be processed in one batch.

# %%
resident = benchmark.summary
ipython_display.display(resident[[
    "dataset", "method", "preload_s", "preload_plus_match_s", "preload_plus_match_speedup",
    "finalise_s", "cpu_s", "native_search_cpu_s", "cover_cpu_s",
    "focal_percent", "gap_percent", "native_windows_per_haplotype",
    "native_batches_per_haplotype",
]].round(3))
nb_plot.save_cohort_figure(
    plot_data,
    nb_plot.plot_cohort_stacks(
        resident,
        {"Preload + match wall time (s)": {"preload_s": "Sample preload", "wall_s": "Resident match"}},
        cohort_labels=cohort_labels, method_labels=method_labels,
        colors={"Sample preload": "#E69F00", "Resident match": "#0072B2"},
        figsize=(10, 3.5), dpi=120,
    ),
    "resident_preload_and_match",
)
nb_plot.save_cohort_figure(
    plot_data,
    nb_plot.plot_cohort_stacks(
        resident,
        {"Resident CPU (core-s)": {
            "native_search_cpu_s": "Native search", "cover_cpu_s": "Focal cover",
            "assembly_cpu_s": "Output assembly", "other_cpu_s": "Other CPU",
        }},
        cohort_labels=cohort_labels, method_labels=method_labels,
        colors={"Native search": "#7B61A8", "Focal cover": "#009E73",
                "Output assembly": "#0072B2", "Other CPU": "#B8B8B8"},
        share_y=False, figsize=(10, 3.5), dpi=120,
    ),
    "resident_cpu_breakdown",
)
nb_plot.save_cohort_figure(
    plot_data,
    nb_plot.plot_cohort_stacks(
        resident,
        {"Inference sites (%)": {"focal_percent": "Focal", "gap_percent": "Native search domain"}},
        cohort_labels=cohort_labels, method_labels=method_labels,
        colors={"Focal": "#009E73", "Native search domain": "#E69F00"},
        figsize=(10, 3.5), dpi=120,
    ),
    "resident_search_workload",
)

# %% [markdown]
# At 5,000 diploids, adding sample preload gives **60.89 s for Greedy** and **367.95 s for Full HMM** (6.04×). Greedy searches gaps covering 0.50% of inference sites before endpoint padding. Native search falls from 22,407 to 680 core-seconds, and total resident CPU falls from 22,479 to 828 core-seconds. Peak sampled USS rises from 27.75 to 61.56 GiB.

# %% [markdown]
# ### Memory within the resident window
#
# USS is private memory summed across the process tree. The time axis below
# scales each trial to its own resident duration so both methods are visible.
# Each point is an observed sample. Memory sampling is roughly every 0.5 s,
# so the 500-diploid Greedy trace has sparse coverage.

# %%
nb_plot.save_cohort_figure(
    plot_data,
    nb_plot.plot_resident_memory(
        benchmark.memory, cohort_labels=cohort_labels, method_labels=method_labels,
        method_colors=method_colors, figsize=(10, 3.5), dpi=120,
    ),
    "resident_memory",
)

# %% [markdown]
# ## Focal coverage and copying events
#
# Coverage is the proportion of haplotype × inference-site pairs covered by
# focal copying. For the event stacks, use the boundary-only mask to classify
# both methods on the same sites. A switch is focal or gap when both
# adjacent sites share that category, and a seam switch when the category
# changes. Terminal sample mutations represent mismatches, including reversions.
# Called-allele validation checks the reconstructed genotypes separately.

# %%
if __name__ == "__main__":
    paths = nb_utils.quebec_boundary_paths(config)
    coverage = nb_utils.quebec_boundary_coverage(paths)
    coverage.to_csv(output_dir / "focal_coverage.csv", index=False)
    ipython_display.display(coverage.round(3))
    events = paths.groupby(["dataset", "method"], sort=False)[[
        "focal_switches", "gap_switches", "seam_switches", "switches",
        "focal_mismatches", "gap_mismatches", "sample_mutations",
    ]].mean().reset_index()
    events.to_csv(output_dir / "copying_summary.csv", index=False)
    ipython_display.display(events.round(3))
    nb_plot.save_cohort_figure(
        plot_data,
        nb_plot.plot_cohort_stacks(
            events,
            {
                "Mean switches per haplotype": {
                    "focal_switches": "Focal", "gap_switches": "Gap", "seam_switches": "Seam",
                },
                "Mean mismatches per haplotype": {
                    "focal_mismatches": "Focal", "gap_mismatches": "Gap",
                },
            },
            cohort_labels=cohort_labels, method_labels=method_labels,
            colors={"Focal": "#009E73", "Gap": "#E69F00", "Seam": "#7B61A8"},
            figsize=(11, 6), dpi=120,
        ),
        "copying_events",
    )

# %% [markdown]
# Greedy covers 97.03% and 99.50% of inference sites in the 500- and
# 5,000-diploid cohorts. Relative to Full HMM, Greedy adds
# 38.70 and 18.58 switches per haplotype and removes 18.05 and 8.36 mismatches,
# respectively. Most additional switches are at seams, especially for 500
# diploids. The 5,000-diploid cohort also gains 8.27 focal switches per
# haplotype. Mismatches fall sharply within focal coverage and rise in gaps.

# %% [markdown]
# ### Full HMM–Greedy parent agreement
#
# Within each region and cohort, pool the haplotype × inference-site pairs.
# Agreement means the two paths copy the same reference ancestor at that
# site. Focal and gap percentages each use their own site count as the
# denominator. Both paths use the same Greedy focal/gap mask.

# %%
if __name__ == "__main__":
    parent_agreement = nb_utils.quebec_parent_agreement(paths)
    parent_agreement.to_csv(output_dir / "parent_agreement.csv", index=False)
    ipython_display.display(parent_agreement.round(3))
    nb_plot.save_cohort_figure(
        plot_data,
        nb_plot.plot_parent_agreement_by_region(
            parent_agreement, cohort_labels=cohort_labels,
            region_labels={"focal": "Focal regions", "gap": "Gaps"},
            colors={"agree": "#007F5F", "disagree": "#D6DCE5"},
            figsize=(9, 3.8), dpi=120,
        ),
        "parent_agreement_by_region",
    )

# %% [markdown]
# ## Saved-path log weights
#
# The log weight scores each saved copying path conditional on its starting
# parent in each inference interval. For recombination probability r and n
# haplotypes, a stay has weight 1 − r + r/n and a switch to a specified donor
# has weight r/n. Match and mismatch weights at called sites are 1 − p and p.
# Missing calls have weight 1. A switch at a zero-rate transition inside an
# inference interval would have zero weight.
#
# The all-stay, all-match terms cancel when subtracting the Full HMM log
# weight for the same haplotype. Positive emission differences indicate
# fewer mismatches, and negative transition differences indicate a greater
# switch penalty. The diamond marks the sum of the two contributions. These
# are Viterbi path weights. A forward likelihood would sum over paths.

# %%
if __name__ == "__main__":
    weights = nb_utils.quebec_boundary_weight_summary(paths)
    weights.to_csv(output_dir / "path_weight_summary.csv", index=False)
    ipython_display.display(weights.round(3))
    nb_plot.save_cohort_figure(
        plot_data,
        nb_plot.plot_cohort_stacks(
            weights,
            {"Mean log-weight change vs Full HMM": {
                "transition_delta": "Transition", "emission_delta": "Emission",
            }},
            cohort_labels=cohort_labels,
            method_labels=method_labels,
            colors={"Transition": "#7B61A8", "Emission": "#009E73"},
            total_label="Net change", figsize=(10, 3.7), dpi=120,
        ),
        "path_weights",
    )

# %% [markdown]
# The emission gain recovers only part of the additional transition penalty.
# Greedy loses a mean 1,097.5 log-weight units per haplotype versus
# Full HMM for 500 diploids and 518.9 for 5,000. All 22,000 scored paths
# have finite weight.

# %% [markdown]
# ## Mutation ages against simulation truth
#
# Date the four saved trees with tsdate variational gamma and use posterior
# mutation means in generations. The mutation rate of 2.35 × 10⁻⁸ per bp per
# generation is the pt14 analysis assumption. The saved truth provenance
# does not record a mutation rate.
#
# Within each cohort, match finite single-mutation sites across both
# inferred trees and truth by position and ancestral/derived allele. Recurrence
# and polarity differences can exclude sites. The retention table shows the
# effect of this intersection. Full HMM derived allele frequency defines the
# strata. The age-density plots clip the display at the 99.9th percentile;
# the reported errors and correlations use all matched ages.

# %%
if __name__ == "__main__":
    dated = nb_utils.perf_scaling_date_all(config)
    dated["method"] = dated.method.replace({"boundary_greedy": "greedy"})
    ages = nb_utils.perf_scaling_mutation_correlations(config, dated)
    ipython_display.display(nb_utils.conditioning_review_age_retention(config).round(3))
    ipython_display.display(ages.loc[ages.reference_method.eq("truth")].round(4))
    nb_plot.save_cohort_figure(
        plot_data,
        nb_plot.plot_age_correlations(
            plot_data, ages, frequency_bin="all",
            metrics={
                "pearson_r": "Pearson r", "spearman_r": "Spearman ρ",
                "median_absolute_error_generations": "Median absolute error (generations)",
            },
            cohort_labels=cohort_labels, method_colors=method_colors,
            method_labels=method_labels, panel_width=4.3, panel_height=3.2,
        ),
        "mutation_age_summary",
    )
    nb_plot.save_cohort_figure(
        plot_data,
        nb_plot.plot_age_density(
            plot_data, ages, "truth",
            cohort_labels=cohort_labels, method_colors=method_colors, method_labels=method_labels,
            panel_width=5.2, panel_height=3.5, age_hexbin_gridsize=65,
            age_maximum_quantile=0.999, age_minimum=1, show_cutoff=False,
        ),
        "mutation_age_density_vs_truth",
    )

# %% [markdown]
# - **500 diploids** (411,700 shared mutations). Median absolute error is 586.1 generations for Full HMM and 590.7 for Greedy. Pearson r against truth is 0.789 and 0.789, respectively.
# - **5,000 diploids** (1,092,579 shared mutations). Median absolute error is 61.4 generations for Full HMM and 60.8 for Greedy. Pearson r against truth is 0.831 and 0.831, respectively.
