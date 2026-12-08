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
# # Stitching pt16 · Québec benchmark scaling
#
# These single trials used 171 matching workers and two sample readers. The
# nested cohorts contain 500, 5,000 and 50,000 diploid individuals. The
# 500- and 5,000-diploid greedy trials used a 5% focal allele-frequency cutoff
# and a disk-backed pack. At 50,000 the grouped greedy trial used a 1% cutoff
# and packed directly into RAM, sharing that array across timing modes. The
# 50,000 original-layout greedy trial was cancelled. These changes in cutoff
# and preparation matter when comparing greedy timings across cohorts.

# %%
import logging
import pathlib

import IPython.display as ipython_display

from ch5 import nb_plot, nb_utils

repository = pathlib.Path.cwd()
scale_dir = repository / "data/ch5/stitching_pt15_quebec_scale"
scale_sources = scale_dir / "inputs"
scale_labels = {
    "full_hmm": "Full HMM",
    "original": "Greedy, original layout",
    "grouped": "Greedy, grouped layout",
}
scale_colors = {"full_hmm": "#545454", "original": "#0072B2", "grouped": "#D55E00"}
scale_suites = [
    (panel, scale_sources / f"n{size}_{panel}")
    for size in (500, 5_000, 50_000)
    for panel in scale_labels
    if (size, panel) != (50_000, "original")
]
scale = nb_utils.quebec_scale_results(scale_suites)
scale.to_csv(scale_dir / "scale_summary.csv", index=False)
ipython_display.display(scale[[
    "diploids", "mode", "panel", "af_cutoff", "wall_s", "speedup_vs_full_hmm",
    "reference_prepare", "reference_reload", "sample_loading_remapping",
    "resident_sample_preload", "coordinator_matching_drain",
    "ancestor_blocks_read", "packed_calls", "peak_uss_gib", "focal_percent",
]].round(3))
nb_plot.benchmark_save_figure(
    nb_plot.plot_quebec_scale_wall_times(
        scale, labels=scale_labels, colors=scale_colors, figsize=(10.5, 4.2), dpi=125,
    ),
    "scale_wall_times", output_dir=scale_dir,
)

# %% [markdown]
# At 5,000 diploids, grouping cut ancestor preparation from 104.2 to 24.2 s.
# The grouped greedy run still spent 547.9 s in sample loading and remapping,
# which overlapped the 549.3 s matching drain.
#
# At 50,000 diploids, grouped Greedy took **2 h 15 min from reference** versus
# **3 h 14 min for Full HMM** (1.43×). Resident matching took **4 min 9 s**
# versus **3 h 4 min** (44.3×). The resident window excludes sample preload,
# which took 2 h 3 min for Greedy and 1 h 50 min for Full HMM. In the streamed
# Greedy run, sample loading and remapping took 2 h 11 min and overlapped the
# matching drain. Ancestor packing took 203 s and read 126,452 chunks.
#
# The 539.8 GB ancestor array was reused for the resident trial, which read
# zero ancestor genotype chunks. Greedy covered 99.71% of the sample ×
# inference-site pairs. Peak sampled resident USS was about 875 GiB for Greedy
# and 119 GiB for Full HMM. The Full HMM sample slabs use file mappings, so USS
# alone does not capture their full storage and page-cache footprint.
# The plots below validate copying paths and date the saved trees. The
# December benchmark did not run exhaustive called-allele validation.

# %% [markdown]
# ## Inputs for path and age validation
#
# Use the streamed Full HMM and grouped Greedy trees from the December
# benchmarks. Both copying paths are classified against the same Greedy
# focal/gap partition. Reuse the two smaller saved masks and replay the 50,000
# mask at the 1% cutoff. Check the domain, focal and gap counts against the
# streamed Greedy diagnostic for every haplotype in all three cohorts.

# %%
logging.basicConfig(level=logging.INFO, format="%(message)s")
output_dir = repository / "data/ch5/stitching_pt16_quebec"
matching_data = repository.parent / "tsinfer-match-eval/data/quebec"
suite_root = repository.parent / "tmp/quebec_n50000_20261202_2c154R"
direct_root = repository.parent / "tmp/quebec_direct_20261204_WVhBHP"
old_results = suite_root / "repo/data/performance"
direct_results = direct_root / "repo/data/performance"
cohort_labels = {f"quebec_chr9q_n{n}": f"{n:,} diploids" for n in (500, 5_000, 50_000)}
method_labels = {"full_hmm": "Full HMM", "greedy": "Greedy"}
method_colors = {"full_hmm": "#545454", "greedy": "#D55E00"}
small_masks = repository / "data/ch5/stitching_pt15_quebec_boundary"
cohorts = []
for n, cutoff, minimum_sites in [(500, 0.05, 620), (5_000, 0.05, 1667), (50_000, 0.01, 4051)]:
    name = f"quebec_chr9q_n{n}"
    full_suite = old_results / f"quebec_n50000_20261202_n{n}_original_full_hmm"
    greedy_suite = old_results / f"quebec_n50000_20261202_n{n}_grouped_greedy"
    inputs = matching_data / "test1"
    masks = small_masks
    if n == 50_000:
        greedy_suite = direct_results / "quebec_20261204_direct_af01_n50000_grouped_greedy"
        inputs = suite_root / "inputs"
        masks = output_dir
    cohorts.append({
        "name": name, "af_cutoff": cutoff, "min_region_size_kb": 100,
        "min_focal_region_size": minimum_sites,
        "sample_list": matching_data / f"chr9q_n{n}.csv",
        "reference": inputs / "ancestors" / f"{name}_inferred_ancestors.trees",
        "native_config": inputs / "configs" / f"{name}_ancestor_inference.toml",
        "mask": masks / f"n{n}_focal_mask.npz",
        "full_hmm": next(full_suite.glob("*_from_reference_*/samples_raw.trees")),
        "greedy": next(greedy_suite.glob("*_from_reference_*/samples_raw.trees")),
    })
config = nb_utils.quebec_science_inputs({
    "data_dir": matching_data,
    "cache_dir": output_dir,
    "mutation_rate": 2.35e-8,
    "dating": {
        "post_process": {"split_ultimate": True, "erase_flanks": True},
        "preprocess": {"delete_intervals": [], "split_disjoint": True},
        "estimation": {
            "method": "variational_gamma", "time_units": "generations",
            "set_metadata": True, "progress": False, "singletons_phased": True,
        },
    },
    "frequency_bins": {
        "cutoffs": [0.01, 0.5],
        "labels": ["DAF < 0.01", "0.01 ≤ DAF < 0.5", "DAF ≥ 0.5"],
    },
}, cohorts, truth=matching_data / "chr9q_truth.trees")
plot_data = nb_utils.prepare_scaling_data(config)

# %% [markdown]
# ## Resident matching
#
# The timed window starts after reference preparation, worker setup and sample
# genotype preload. It covers matching and draining results into the output
# tables. Shutdown, finalisation and called-allele validation follow it. The
# second figure shows sample preload beside the resident window, with both
# stages measured after worker readiness.
#
# One trial per method and cohort used 171 matchers and two sample readers.
# Greedy uses the grouped ancestor layout throughout. The two smaller
# cohorts used a 5% focal allele-frequency cutoff and a disk-backed pack.
# The 50,000-diploid run used a 1% cutoff and shared its in-memory pack with
# the streamed trial. The corresponding streamed comparisons are above.
# Speedup divides the Full HMM resident wall time by Greedy resident wall time.

# %%
validation_dir = output_dir
resident_trials = {
    f"quebec_chr9q_n{size}": (f"n{size}_full_hmm", f"n{size}_greedy")
    for size in (500, 5_000, 50_000)
}
benchmark = nb_utils.quebec_resident_benchmark(
    repository / "data/ch5/stitching_pt15_quebec_validation/inputs", resident_trials,
)
benchmark.runs.to_csv(validation_dir / "resident_trials.csv", index=False)
benchmark.summary.to_csv(validation_dir / "resident_summary.csv", index=False)
benchmark.memory.to_csv(validation_dir / "resident_memory_samples.csv", index=False)
ipython_display.display(benchmark.summary[[
    "dataset", "method", "trial_count", "workers", "sample_readers", "wall_s",
    "speedup", "haplotypes_per_s", "first_result_s", "effective_cores", "peak_uss_gib",
]].round(3))
nb_plot.benchmark_save_figure(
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
    "resident_performance", output_dir=validation_dir,
)

# %% [markdown]
# ### Preload, worker CPU and search workload
#
# The preload + match subtotal measures the cost of bringing the sample calls
# into memory after the workers are ready and then matching. The CPU stack
# decomposes process CPU from the resident window. Native search is the sum
# of worker thread CPU in the whole-span HMM or in Greedy's gap searches.
# The other CPU category includes path conversion, mutation extraction,
# coordination and other work inside the resident window. The CPU plots use
# stage counters, with separate vertical scales for each cohort.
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
nb_plot.benchmark_save_figure(
    nb_plot.plot_cohort_stacks(
        resident,
        {"Preload + match wall time (s)": {"preload_s": "Sample preload", "wall_s": "Resident match"}},
        cohort_labels=cohort_labels, method_labels=method_labels,
        colors={"Sample preload": "#E69F00", "Resident match": "#0072B2"},
        share_y=False,
        figsize=(10, 3.5), dpi=120,
    ),
    "resident_preload_and_match", output_dir=validation_dir,
)
nb_plot.benchmark_save_figure(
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
    "resident_cpu_breakdown", output_dir=validation_dir,
)
nb_plot.benchmark_save_figure(
    nb_plot.plot_cohort_stacks(
        resident,
        {"Inference sites (%)": {"focal_percent": "Focal", "gap_percent": "Native search domain"}},
        cohort_labels=cohort_labels, method_labels=method_labels,
        colors={"Focal": "#009E73", "Native search domain": "#E69F00"},
        figsize=(10, 3.5), dpi=120,
    ),
    "resident_search_workload", output_dir=validation_dir,
)

# %% [markdown]
# At 50,000 diploids, resident matching took 248.8 s for Greedy and
# 11,022.4 s for Full HMM (44.3×). Including the sample preload reduces
# the speedup to 2.32×. Greedy's gaps span 0.288% of inference sites before
# endpoint padding. Peak sampled resident USS is about 875 GiB for Greedy
# and 119 GiB for Full HMM, whose mapped sample slabs also use the page cache.

# %% [markdown]
# ### Memory within the resident window
#
# USS is private memory summed across the process tree. The time axis below
# scales each trial to its own resident duration so both methods are visible.
# Each point is an observed sample. The target interval is 0.5 s. Short
# windows may have sparse coverage, and gaps can occur at large RSS.

# %%
nb_plot.benchmark_save_figure(
    nb_plot.plot_resident_memory(
        benchmark.memory, cohort_labels=cohort_labels, method_labels=method_labels,
        method_colors=method_colors, figsize=(10, 3.5), dpi=120,
    ),
    "resident_memory", output_dir=validation_dir,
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
# ## Mutation ages against simulation truth
#
# Date the six saved trees with tsdate variational gamma and use posterior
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
    dated = nb_utils.quebec_date_saved_trees(config)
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
