from .arms import match_arms, scale, sham, sign_flip_p, single_contrasts
from .bounds import group_bounds, upper_bounds
from .calibrated import break_even, calibrated_passes, choose_experiments
from .claims import CLAIMS, claim_counts, claim_table, content_evidence, direction_meaning, required_evidence
from .core import (
    DESIGNS,
    DIRECTIONS,
    EXPERIMENT_ORDERS,
    INFEASIBLE,
    SELECTIVE,
    ZERO_FAILING,
    ZERO_PASSING,
    Z_DEFAULT,
    Z_EXACT,
    bound_factor,
    classify,
    cluster_bootstrap,
    contrast_table,
    critical,
    critical_value,
    delta_05,
    delta_05_status,
    difference_dof,
    difference_se,
    direction_test,
    dof_coverage,
    expected_zero_failing_passes,
    experiment_numbers,
    half_width,
    lower_bound,
    nonresponsive_pass_probability,
    observed_direction_error,
    own_direction,
    p0,
    poisson_binomial_pmf,
    ratio,
    report,
    same_sign_test,
    sample_size,
    simulation_threshold,
    summarize,
    threshold,
)
from .cost import RULES, error_rates, expected_loss, human_sample_size, pass_probabilities, shrunken_effects, state_rates, switch_points
from .decision import (
    COST_RATIOS,
    all_or_none,
    case_by_case,
    decision_curve,
    design_check,
    experiments_needed,
    required_correlation,
    simulator_test,
    stated_risk,
)
from .matched import matched
from .matched_report import matched_report
from .neutral import neutral_text, neutral_texts, token_counter

__version__ = "0.8.0"
