//! Native numeric and explicitly mixed modelling. No Python runtime is used.
#![forbid(unsafe_code)]
mod iv_minimax_regret_blend_command;
mod iv_minimax_curve_center_command;
mod iv_terminal_work_command;
mod iv_work_charge_modes_command;
mod iv_accel_reference_order_command;
mod iv_drift_reference_order_command;
mod device_csv;
mod iv_two_point_rate_linked_command;
mod iv_two_point_rate_linked_residual_command;
mod iv_complete_grid_ridge_command;
mod iv_shared_curve_gain_command;
mod iv_curve_plane_command;
mod iv_finite_mode_curve_command;
mod evaluation_projection;
mod iv_held_lot_transfer_command;
mod iv_held_lot_power_command;
mod iv_reference_gain_contrast_command;
mod iv_attained_read_command;
mod iv_affine_gain_target_command;
mod iv_calibrated_summary_region_command;
mod iv_minimax_next_read_command;
mod iv_adaptive_read_command;
mod iv_noisy_complementary_reveal_command;
mod iv_complementary_reveal_command;
mod iv_minimax_pair_command;
mod iv_shared_offset_loss_command;
mod iv_paired_forecast_loss_command;
mod iv_affine_curve_score_command;
mod iv_shared_affine_curve_command;
mod iv_clock_fiber_curve_command;
mod iv_multivoltage_shared_gain_command;
mod fet_command;
mod iv_five_point_hankel_command;
mod group_max_command;
mod prepare_command;
mod predict_saved;
mod observed_command;
mod pool_command;
mod training_input;
mod mean_inference;
mod ridge_inference;
mod iv_paired_reference_ridge_command;
mod numeric_json;
mod rram_command;
mod iv_fixed_waveform_replay;
mod iv_phase_lag_rectangle;
mod repeat_endpoint_command;
mod iv_shape_command;
mod iv_signed_shape_command;
mod iv_monotone_branch_command;
mod iv_secant_branch_command;
mod iv_common_error_pair_command;
mod iv_regime_union_command;
mod iv_regime_minimax_read_command;
mod iv_read_ratio_command;
mod iv_tube_command;
mod iv_read_score;
mod iv_read_point_score;
mod iv_geometry_score;
mod iv_geometry_command;
mod iv_geometry_residual_command;
mod iv_geometry_families_command;
mod iv_factorial_curve_command;
mod iv_inverse_series_command;
mod iv_inverse_offset_command;
mod iv_offset_trajectory_command;
mod iv_offset_coupon_command;
mod iv_paired_offset_coupon_command;
mod iv_crossover_command;
mod iv_timed_crossover_command;
mod iv_range_aperture_drift_command;
mod iv_reference_aperture_drift_command;
mod iv_reference_aperture_design_command;
mod iv_point_deadline_command;
mod iv_reference_plan_extended;
mod iv_finite_fusion_command;
mod iv_future_prefix_command;
mod iv_affine_first_crossing_command;
mod iv_adaptive_buffered_command;
mod iv_joint_forecast_calibration_command;
mod iv_forecast_opportunity_score_command;
mod iv_pinned_forecast_adc_command;
mod iv_curvature_span_plan_command;
mod iv_pinned_adc_menu_command;
mod iv_pinned_adc_reference_command;
mod iv_paired_service_support_command;
mod iv_history_fixture_contrast_command;
mod iv_paired_loop_area_command;
mod iv_paired_affine_history_command;
mod iv_two_point_shared_drift_command;
mod iv_curvature_aperture_bank_command;
mod iv_curvature_aperture_command;
mod iv_discrete_peano_command;
mod iv_discrete_peano_score_command;
mod iv_discrete_peano_contrast_command;
mod iv_discrete_peano_contrast_score_command;
mod iv_mixed_peano_command;
mod iv_mixed_peano_contrast_command;
mod iv_discrete_peano_bank_command;
mod iv_two_point_curvature_command;
mod iv_two_point_rate_box_command;
mod iv_two_point_rate_curvature_command;
mod iv_three_point_curvature_command;
mod iv_three_point_curvature_algebraic_command;
mod iv_three_point_error_box_command;
mod iv_calibration_bonferroni_command;
mod iv_calibrated_forecast_command;
mod iv_forecast_adc_threshold_command;
mod iv_shared_nuisance_adc_command;
mod iv_two_point_report_plane_command;
mod iv_finite_adc_codebook_command;
mod iv_fused_deadline_command;
mod iv_fusion_shared_nuisance_command;
mod iv_shared_nuisance_section_command;
mod iv_continuous_boxcar_command;
mod iv_causal_contrast_command;
mod iv_island_edge_command;
mod iv_joint_centroid_command;
mod iv_cross_bias_edge_command;
mod iv_island_triple_command;
mod iv_shared_lead_design_command;
mod iv_shared_lead_command;
mod iv_shared_lead_tree_command;
mod iv_shared_lead_tree_score;
mod iv_ragged_one_pole_command;
mod iv_equal_step_two_pole_command;
mod iv_reference_mode_observability_command;
mod iv_multi_reference_fifth_command;
mod iv_reference_pair_plan_command;
mod iv_asynchronous_transfer_command;
mod iv_monitor_transfer_command;
mod iv_drift_center_command;
mod iv_center_standard_command;
mod iv_signed_bow_inverse_command;
mod iv_mirror_standards_command;
mod iv_cubic_mirror_design_command;
mod iv_drift_reuse_challenge_command;
mod iv_repeat_drift_command;
mod iv_spacetime_standard_order_command;
mod iv_owner_mode_calibration_command;
mod iv_paired_mode_calibration_command;
mod iv_censored_owner_calibration_command;
mod iv_ridge_owner_mode_command;
mod iv_owner_mode_score_command;
mod iv_ridge_paired_mode_command;
mod iv_ridge_censored_score_command;
mod iv_clockbox_standard_order_command;
mod iv_paired_current_horizon_command;
mod iv_paired_mode_score_command;
mod iv_fourth_odd_standard_command;
mod iv_cubic_reference_band_command;
mod iv_spacetime_clock_box_command;
mod iv_phase_mode_reference_command;
mod iv_shared_origin_clock_bundle_command;
mod iv_clock_threshold_command;
mod iv_continuous_clock_probe_command;
mod iv_clockbox_reference_pair_command;
mod iv_repeat_drift_transfer_command;
mod iv_spacetime_reference_band_command;
mod iv_spacetime_reference_pair_command;
mod iv_fifth_c2_errors_command;
mod iv_sparse_decaying_pole_command;
mod iv_banded_two_mode_reference_command;
mod iv_common_decay_contrast_command;
mod iv_shared_zero_decay_command;
mod iv_owner_robust_blend_command;
mod iv_fifth_c2_command;
mod iv_shared_lead_tree_box_command;
mod iv_shared_lead_tree_box_score;
mod iv_shared_lead_forest_command;
mod iv_shared_lead_forest_score;
mod iv_fourth_square_command;
mod iv_fourth_square_score;
mod iv_square_joint_command;
mod iv_square_joint_score;
mod iv_square_geometry_command;
mod iv_square_geometry_score;
mod iv_square_transfer_command;
mod iv_square_transfer_score;
mod iv_square_quotient_command;
mod iv_square_quotient_score;
mod iv_joint_lead_plan;
mod iv_folded_terminal_command;
mod iv_registered_terminal_command;
mod iv_conditional_chord_terminal_command;
mod iv_conditional_chord_terminal_score;
mod iv_held_raw_joint_command;
mod iv_held_raw_joint_score;
mod iv_short_clock_moments_command;
mod iv_short_clock_moments_score;
mod iv_short_seventh_joint_command;
mod iv_short_seventh_joint_score;
mod iv_short_range_bridge_command;
mod iv_short_range_availability;
mod iv_third_short_workflow;
mod iv_swapped_reference_command;
mod iv_short_range_bridge_score;
mod iv_four_read_terminal_command;
mod iv_four_read_terminal_plan;
mod iv_four_read_terminal_plan_issue;
mod iv_four_read_terminal_score;
mod iv_registered_terminal_score;
mod iv_folded_terminal_score;
mod iv_joint_lead_forecast;
mod iv_joint_lead_forecast_score;
mod iv_joint_lead_score;
mod iv_square_next_command;
mod iv_square_next_score;
mod iv_square_frozen_bounds_command;
mod iv_square_frozen_bounds_score;
mod iv_reciprocal_exact_command;
mod iv_reciprocal_exact_score;
mod iv_reciprocal_extended_command;
mod iv_reciprocal_extended_score;
mod iv_reciprocal_idle_command;
mod iv_sealed_affine_fifth_command;
mod iv_boxed_affine_fifth_command;
mod iv_equal_step_one_pole_command;
mod iv_shared_lead_algebraic_command;
mod iv_shared_lead_algebraic_score;
mod iv_shared_lead_forest_joint_score;
mod iv_shared_scale_command;
mod iv_scale_band_command;
mod iv_waveform_gain_command;
mod iv_three_point_shared_offset_command;
mod iv_read_point_command;
mod iv_read_command;
mod iv_hurdle_command;
mod iv_pool_command;
mod iv_hurdle_score_command;
mod iv_tube_compare_command;
mod iv_certificate_command;
mod repeat_score_command;
mod saved_command;
mod saved_groups;
use clotho_core::classification::{LogisticClassifier, MajorityClassifier};
use clotho_core::classification_metrics::{binary_metrics, BinaryMetrics};
use clotho_core::evaluation::{grouped_kfold, regression_metrics};
use clotho_core::input_support::{FeatureColumn, FeatureValues};
use clotho_core::knn::KnnRegressor;
use clotho_core::preprocessing::Preprocessor;
use clotho_core::regression::{MeanRegressor, RidgeRegressor};
use clotho_core::selection::{nested_grouped_regression, RegressionCandidate};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const MAX_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ESTIMATOR_FEATURES: usize = 100;
const HELP: &str = "Clotho native modelling (experimental)\n\npool-saved --manifest REPORTS.json --out NEW.json (scalar pooling; no roster verification)\ngroup-max-intervals --manifest INPUT.json --out NEW.json --exact-binary64 true (declared group rosters; no query labels, fitting or provenance)\n  Schema clotho.group-max-request.v1: coverage [numerator,denominator];\n  calibration_roster and query_roster entries [group,row]; calibration_rows entries\n  [group,row,observed,prediction]; query_centers entries [group,row,center].\nfit-repeat-endpoint --train TRAIN.json [--bins 22] --out NEW.json\npredict-repeat-endpoint --artifact MODEL.json --query QUERY.json --out NEW.json\nscore-repeat-endpoint --input PAIRED.json --out NEW.json\npredict-shape-iv --artifact SHAPE.json --query GRID_AND_PRIOR.json --out NEW.json\npredict-signed-shape-iv --shape SHAPE.json --backbone SINH.json --query PREREAD.json --out NEW.json\nfit-iv-tube --input CALIBRATION.json --out NEW.json\nfit-iv-local-tube --training TRAIN.json --input CALIBRATION.json --out NEW.json\npredict-iv-tube --artifact RADIUS.json --query QUERY.json --out NEW.json\ncompare-iv-tubes --input PAIRED_CURVES.json --out NEW.json\nfit-iv-ordinal-tube --input ORDINAL_TRAIN_CAL.json --out NEW.json\npredict-iv-ordinal-tube --artifact ORDINAL.json --out NEW.json\nfit-iv-hurdle --input TRAIN.json --out NEW.json\npredict-iv-hurdle --artifact MODEL.json --query QUERY.json --out NEW.json\nscore-iv-pool --input PAIRED.json --out NEW.json\nscore-iv-hurdle --input PAIRED.json --out NEW.json\nfit-iv-pool --input OOF_TRAIN.json --out NEW.json\npredict-iv-pool --artifact MODEL.json --query QUERY.json --out NEW.json\niv-waveform-gain --input SIGNED_BANDS.json --output NEW.json (observed-knot compatibility; exact bounds)\ncompare-iv-scale-band --input DECLARED_BANDS.json --out NEW.json\nscore-iv-scale-band --input SCORED_BANDS.json --out NEW.json\ncompare-iv-shared-scale --input ORDERED_SWEEPS.json --out NEW.json\nscore-iv-shared-scale --input SCORED_SWEEPS.json --out NEW.json\nsearch-iv-inverse-offset --input OFFSET_SEARCH.json --out NEW.json\naudit-iv-offset-common-resistance --input SIGNED_BRANCHES.json --out NEW.json\naudit-iv-island-edge --input REGISTERED_ISLAND_COUPONS.json --out NEW.json\npredict-iv-island-triple --input CALIBRATED_SIGNED_TRIPLE_KNOTS.json --out NEW.json\nscore-iv-island-triple --prediction ISSUED.json --input HELD_TRIPLE_KNOTS.json --out NEW.json\naudit-iv-joint-centroid --input ABBA_EFFECTIVE_POINTS.json --out NEW.json\naudit-iv-cross-bias-edge --input TWO_BIAS_COUPONS.json --out NEW.json\npredict-iv-shared-lead-anchor --input ALGEBRAIC_TREE_QUERY.json --out NEW.json\npredict-iv-reciprocal-three-port --input SIX_POINT_QUERY.json --out NEW.json\nfit-iv-square-quotient-shrunk --input TRAIN.json --out MODEL.json\npredict-iv-joint-lead-registered --input QUERY.json --out NEW.json\npredict-iv-joint-lead-terminal --input QUERY.json --out NEW.json\npredict-iv-folded-terminal --input QUERY.json --out NEW.json (exact qualified static current support, possibly disconnected)\npredict-iv-registered-terminal --input QUERY.json --out NEW.json (source-conditioned static support at frozen terminal voltage)\ncalibrate-iv-swapped-reference --input QUERY.json --out NEW.json (joint bias bounds from four swapped reference reads)\nplan-iv-reference-aperture --input DESIGN.json --out PLAN.json (exact worst remaining contrast width; label-free operator bank)\nplan-iv-pinned-reference-aperture --input DESIGN.json --out PLAN.json (unequal endpoints; exact worst report section)\nplan-iv-finite-reference-by-deadline --input DESIGN.json --out PLAN.json (conditional finite reads; preserve no-arrival prior)\nplan-iv-finite-reference-portfolio --input DESIGN.json --out PLAN.json (minimax over jointly declared receipt masks, single-read action)\ndesign-iv-finite-reference-fusion --input DESIGN.json --out NEW.json (sharp worst conditional width with independent errors)\nplan-iv-future-prefix --input DESIGN.json --out PLAN.json (strictly before future physical target)\nfit-iv-joint-forecast-calibration --input QUERY.json --out ARTIFACT.json (one maximum score per physical owner)\nfreeze-iv-forecast-opportunities --calibration ARTIFACT.json --input ROSTER_QUERY.json --out NEW.json (declared offered cohort)\nscore-iv-forecast-opportunities --calibration ARTIFACT.json --manifest ROSTER.json --input OUTCOMES.json --out NEW.json (post-target, accountable offered/issued denominators)\nplan-iv-pinned-forecast-adc --input QUERY.json --out NEW.json (physical units and asymmetric read noise)\nplan-iv-curvature-span --input DESIGN.json --out NEW.json (equal-budget two-read spans, no values)\nplan-iv-pinned-adc-menu --input QUERY.json --out NEW.json (qualified finite threshold menu)\nplan-iv-pinned-adc-reference --input QUERY.json --out NEW.json (one programmed comparator and shared affine reference)\nfreeze-iv-paired-service-arms --input QUERY.json --out FROZEN.json (freeze all offered opportunities)\nbound-iv-paired-service-success --prediction FROZEN.json --input POST.json --out NEW.json (both arms share each unknown truth)\nissue-iv-two-point-shared-drift --input QUERY.json --out NEW.json (same affine calibration error across both reads)\nplan-iv-curvature-aperture-bank --input QUERY.json --out NEW.json (same-budget real window design)\nissue-iv-curvature-aperture --input QUERY.json --out NEW.json (qualified past operators to future aperture)\nissue-iv-discrete-peano --input QUERY.json --out NEW.json [--bind-query true] (sharp finite positive apertures; may intersect)\nscore-iv-discrete-peano --query FROZEN.json --prediction ISSUED.json --input HELD.json --out NEW.json (same finite operator and delayed hard band)\nissue-iv-discrete-peano-contrast --input QUERY.json --out NEW.json (sharp difference of two future finite means)\nissue-iv-mixed-peano --input QUERY.json --out NEW.json (mixed boxcar/atom apertures and certified irrational endpoints)\nplan-iv-discrete-peano-bank --input DESIGN.json --out NEW.json (cost-matched overlapped windows)\nissue-iv-two-point-curvature --input QUERY.json --out NEW.json (sharp independently qualified future point interval)\nissue-iv-three-point-curvature --input QUERY.json --out NEW.json (sharp future point from three qualified received exact points)\nissue-iv-three-point-error-box --input QUERY.json --out NEW.json (sharp signed Cartesian point errors)\nissue-iv-two-point-rate-curvature --input QUERY.json --out NEW.json (exact same-path rate and curvature)\nissue-iv-two-point-rate-box --input QUERY.json --out NEW.json (qualified signed error boxes, joint rate and curvature)\ncompare-iv-owner-calibration --input QUERY.json --out NEW.json (equal total error budget; whole-owner nominal comparison)\nplan-iv-calibrated-forecast --calibration ARTIFACT.json --input QUERY.json --out PLAN.json (same-information prospective comparison)\nissue-iv-calibrated-forecast --calibration ARTIFACT.json --prediction PLAN.json --input RECEIPT.json --out NEW.json (digest-bound as-of issue)\nplan-iv-forecast-adc-threshold --input QUERY.json --out NEW.json (same k bins, target-aware vs uniform)\ndesign-iv-shared-nuisance-adc --input QUERY.json --out NEW.json (one common analog offset before coding)\nissue-iv-future-prefix --prediction PLAN.json --input RECEIPT.json --out NEW.json (registered as-of receipt only)\nplan-iv-adaptive-buffered-fusion --input DESIGN.json --out NEW.json (one bit and one prebuffered read vs fixed full pair)\ndesign-iv-finite-adc-codebook --input DESIGN.json --out NEW.json (certify closed code coverage and retain exact code sections)\ncondition-iv-finite-reference-fusion --input SECTION.json --out NEW.json (use one actual report packet; no fitting)\nplan-iv-fused-reference-deadline --input DESIGN.json --out NEW.json (joint receipt masks, fair same-budget best-one baseline)\ndesign-iv-shared-nuisance-fusion --input DESIGN.json --out NEW.json (one shared nuisance, with separate residuals)\ncondition-iv-shared-nuisance-fusion --input SECTION.json --out NEW.json (replay one common nuisance and every original report)\ndesign-iv-continuous-boxcar --input DESIGN.json --out NEW.json (uniform continuous mean, exact point cuts)\ncondition-iv-continuous-boxcar --prediction DESIGN_RESULT.json --input OBSERVATIONS.json --out NEW.json\nplan-iv-point-by-deadline --input DESIGN.json --out PLAN.json (guaranteed gain by issue, not only if a result arrives)\nissue-iv-point-by-deadline --prediction PLAN.json --input RECEIPT.json --out ISSUED.json (use the frozen selected receipt or retain the prior)\npredict-iv-causal-contrast --input QUERY.json --out ISSUED.json (freeze a signed point contrast from an available raw prefix)\nscore-iv-causal-contrast --prediction ISSUED.json --input OBSERVED.json --out SCORED.json (one trajectory for delayed point and contrast bands)\npredict-iv-short-range-bridge --input QUERY.json --out ISSUED.json (preissue with shared calibrated range drift)\npredict-iv-short-range-available --input QUERY.json --out ISSUED.json (audit actual result availability before live issue)\nscore-iv-short-range-bridge --prediction ISSUED.json --input HELD.json --out NEW.json (same bridge and two delayed raw standards)\nscore-iv-short-range-available --prediction ISSUED.json --input HELD.json --out NEW.json (retain original live or retrospective issue semantics)\nfreeze-iv-third-short-bank --input BANK_QUERY.json --out BANK.json (register operators and hard errors without candidate outcomes)\nissue-iv-third-short-window --prediction BANK.json --input PRIOR.json --out ISSUED.json (select using only the two prior readings and calibrations)\nscore-iv-third-short-window --prediction ISSUED.json --input HELD.json --out NEW.json (score the one frozen third operator with original witnesses)\nfreeze-iv-third-short-minimax --input BANK_QUERY.json --out BANK.json (precommit minimax diameter instead of island separation)\nissue-iv-third-short-minimax --prediction BANK.json --input PRIOR.json --out ISSUED.json (label-free affine third-read width with two-world certificates)\nscore-iv-third-short-minimax --prediction ISSUED.json --input HELD.json --out NEW.json (only the frozen selected operator)\npredict-iv-short-seventh-joint --input QUERY.json --out ISSUED.json (freeze joint seventh SHORT and second-size support)\nscore-iv-short-seventh-joint --prediction ISSUED.json --input HELD.json --out NEW.json (bind two delayed raw standards without refitting)\nplan-iv-short-clock-moments --input QUERY.json --out ISSUED.json (label-free SHORT weights from attained aperture moments)\nscore-iv-short-clock-moments --prediction ISSUED.json --input HELD.json --out NEW.json (exact simultaneous delayed raw-band cubic profile)\npredict-iv-held-raw-joint --input QUERY.json --out ISSUED.json (training-only joint second-size and corrected SHORT support)\nscore-iv-held-raw-joint --prediction ISSUED.json --input HELD.json --out NEW.json (frozen joint compatibility and exact five-band repair)\npredict-iv-conditional-chord-terminal --input QUERY.json --out ISSUED.json (one raw voltage from a same-branch prefix and two anchors)\nscore-iv-conditional-chord-terminal --prediction ISSUED.json --input HELD.json --out NEW.json (delayed hard voltage band at the preissued attained current)\npredict-iv-four-read-terminal --input QUERY.json --out NEW.json (exact current support at a frozen terminal voltage after three attained reads)\nplan-iv-four-read-terminal --input DESIGN.json --out PLAN.json (label-free finite candidate screening)\nissue-planned-iv-four-read-terminal --plan PLAN.json --out ISSUED.json (replay exact plan and preissue its selection)\n  Forecast modes distinguish fixed registered coordinates from qualified terminal voltage inversion.\nprepare-iv-joint-lead-fixture --input QUERY.json --out NEW.json\nprepare-iv-joint-lead-secants --input QUERY.json --out NEW.json\nprepare-iv-joint-lead-pair --input QUERY.json --out NEW.json\nprepare-iv-joint-lead-outer --input QUERY.json --out NEW.json\nprepare-iv-joint-lead-stable --input QUERY.json --out NEW.json\nprepare-iv-joint-lead-triplet --input QUERY.json --out NEW.json\n  Joint-lead v1: explicit cohort, measurement plane, branch and state for all issue and score files.\n  Pair and outer commands bind two exact held voltages; no held currents in an issue.\n  Outer search can exclude or hold; a positive needs a separate exact shared-lead witness.\nscore-iv-joint-lead-registered --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-joint-lead-terminal --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-folded-terminal --prediction ISSUED.json --input HELD.json --out NEW.json (replay exact support, including gaps and isolated algebraic points)\nscore-iv-registered-terminal --prediction ISSUED.json --input HELD.json --out NEW.json (replay source-conditioned support for one frozen terminal setting)\nscore-iv-four-read-terminal --prediction ISSUED.json --input HELD.json --out NEW.json (replay exact common-source support and score a delayed fourth read)\nscore-iv-joint-lead-fixture --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-joint-lead-secants --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-joint-lead-pair --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-joint-lead-outer --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-joint-lead-stable --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-joint-lead-triplet --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-preheld-bridge --input QUERY.json --out NEW.json\npredict-iv-square-dc-independent-fourth --input QUERY.json --out NEW.json\npredict-iv-square-short-finite --input QUERY.json --out NEW.json\npredict-iv-square-density-transfer --input QUERY.json --out NEW.json\nscore-iv-square-preheld-bridge --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-square-dc-independent-fourth --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-square-short-finite --prediction ISSUED.json --input HELD.json --out NEW.json\nscore-iv-square-density-transfer --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-relative-contrast --input QUERY.json --out NEW.json\nscore-iv-square-relative-contrast --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-port-derivative --input QUERY.json --out NEW.json\nscore-iv-square-port-derivative --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-short-uncertain --input QUERY.json --out NEW.json\nscore-iv-square-short-uncertain --prediction ISSUED.json --input HELD.json --out NEW.json\nfit-iv-square-quotient --input TRAIN.json --out MODEL.json\ncalibrate-iv-square-quotient --model MODEL.json --input INDEPENDENT_LOTS.json --out CALIBRATION.json\npredict-iv-square-quotient --model MODEL.json [--calibration CALIBRATION.json] --input QUERY.json --out ISSUED.json\nscore-iv-square-quotient --model MODEL.json [--calibration CALIBRATION.json] --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-registered-port --input QUERY.json --out NEW.json\nscore-iv-square-registered-port --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-short-spectrum --input QUERY.json --out NEW.json\nscore-iv-square-short-spectrum --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-registered-current --input QUERY.json --out NEW.json\nscore-iv-square-registered-current --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-peano-lead --input QUERY.json --out NEW.json\nscore-iv-square-peano-lead --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-smooth-five --input QUERY.json --out NEW.json\nscore-iv-square-smooth-five --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-square-contact-crowding --input QUERY.json --out NEW.json\nscore-iv-square-contact-crowding --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-fourth-square-fixed-current-joint --input QUERY.json --out NEW.json\nscore-iv-fourth-square-fixed-current-joint --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-fourth-square-cubic-registered --input QUERY.json --out NEW.json\nscore-iv-fourth-square-cubic-registered --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-fourth-square-curvature-box --input QUERY.json --out NEW.json\nscore-iv-fourth-square-curvature-box --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-fourth-square-paired-density --input QUERY.json --out NEW.json\nscore-iv-fourth-square-paired-density --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-fourth-square-fixed-current --input QUERY.json --out NEW.json\nscore-iv-fourth-square-fixed-current --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-fourth-square-sparse-density --input QUERY.json --out NEW.json\nscore-iv-fourth-square-sparse-density --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-fourth-square-cubic --input QUERY.json --out NEW.json\nscore-iv-fourth-square-cubic --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-fourth-square-state-crossover --input QUERY.json --out NEW.json\nscore-iv-fourth-square-state-crossover --prediction ISSUED.json --input HELD.json --out NEW.json\npredict-iv-reciprocal-multiquadratic --input QUERY.json --out NEW.json\nscore-iv-reciprocal-multiquadratic --prediction ISSUED.json --input HELD_BAND.json --out NEW.json\npredict-iv-reciprocal-loaded-idle --input QUERY.json --out NEW.json\nscore-iv-reciprocal-loaded-idle --prediction ISSUED.json --input HELD_BAND.json --out NEW.json\npredict-iv-reciprocal-four-port --input QUERY.json --out NEW.json\nscore-iv-reciprocal-four-port --prediction ISSUED.json --input HELD_BAND.json --out NEW.json\ncondition-iv-reciprocal-five-pair --prediction ISSUED.json --input HELD_PAIR_BAND.json --out NEW.json\nscore-iv-reciprocal-five-joint --prediction ISSUED.json --input HELD_PAIR_TRIPLE_BANDS.json --out NEW.json\npredict-iv-reciprocal-five-port --input FIVE_POINT_QUERY.json --out NEW.json\npredict-iv-reciprocal-algebraic-port --input SIX_POINT_QUERY.json --out NEW.json\npredict-iv-reciprocal-idle --input OPEN_IDLE_QUERY.json --out NEW.json\nscore-iv-reciprocal-algebraic-port --prediction ISSUED.json --input HELD_TRIPLE_BAND.json --out NEW.json\nscore-iv-reciprocal-five-port --prediction ISSUED.json --input HELD_TRIPLE_BAND.json --out NEW.json\nscore-iv-shared-lead-algebraic --prediction ISSUED.json --input HELD_TRIPLE_BAND.json --out NEW.json\npredict-iv-shared-lead-forest --input ALL_READING_BOUNDS.json --out NEW.json\nscore-iv-shared-lead-forest-joint --prediction ISSUED.json --input HELD_PAIR_TRIPLE_BANDS.json --out NEW.json\nscore-iv-shared-lead-forest --prediction ISSUED.json --input HELD_TRIPLE_BAND.json --out NEW.json\n  Pass trunk_ohm as an exact calibrated value or as a finite hard search bracket;\n  a bracket returns conservative outer hulls, never endpoint attainment.\npredict-iv-shared-lead-tree-box --input PAIR_BOUNDS.json --out NEW.json\nscore-iv-shared-lead-tree-box --prediction ISSUED.json --input HELD_TRIPLE_BAND.json --out NEW.json\n  Exact positive singles; choose mode two_pairs or three_pairs. Closed hard bounds\n  apply only to pair slots [AB,AC,BC]; not a joint uncertain-single model.\npredict-iv-shared-lead-tree --input TWO_PAIR_POINTS.json --out NEW.json\naudit-iv-shared-lead-tree --input THREE_PAIR_POINTS.json --out NEW.json\n  Exact positive siemens points; ordered branch_ids and pairs_s [AB,AC,BC].\n  common_qualified_path attests unchanged state, independent background correction,\n  and open/high-impedance unselected branches, not inputs clamped to 0 V.\nscore-iv-shared-lead-tree --prediction ISSUED.json --input HELD_TRIPLE_BAND.json --out NEW.json\npredict-iv-shared-lead --input CALIBRATED_BRANCHES.json --out NEW.json\nvalidate-iv-shared-lead --prediction ISSUED.json --input NONFIT_PAIR.json --out NEW.json\nplan-iv-shared-lead-pair --input SINGLE_BRANCH_CONDUCTANCES.json --out NEW.json\npredict-iv-shared-lead-count --input IDENTICAL_BRANCH_CURRENTS.json --out NEW.json\nplan-iv-timed-port-crossover --input REGISTERED_TIMED_BOUNDS.json --out NEW.json\ncondition-iv-timed-port-crossover --prediction ISSUED.json --input TIMED_DELIVERED_READS.json --out NEW.json\nplan-iv-port-crossover --input FROZEN_PORT_BOUNDS.json --out NEW.json\ncondition-iv-port-crossover --prediction ISSUED.json --input FOUR_PORT_READS.json --out NEW.json\naudit-iv-affine-coupon --input FOUR_SAME_PORT_READS.json --out NEW.json\ncondition-iv-noisy-probe --input QUALIFIED_INVERSE_READ.json --out NEW.json\nrank-iv-inverse-density-probes --input DENSITY_DESIGN.json --out NEW.json\nplan-iv-paired-offset-coupon --input TRAINING_AND_PAIRS.json --out NEW.json\ncondition-iv-paired-offset-coupon --prediction ISSUED.json --input PAIRED_OBSERVATION.json --out NEW.json\nplan-iv-offset-coupon --input TRAINING_AND_COUPONS.json --out NEW.json\ncondition-iv-offset-coupon --prediction ISSUED.json --input COUPON_OBSERVATION.json --out NEW.json\npredict-iv-offset-trajectory --input REGISTERED_BRANCHES.json --out NEW.json\nscore-iv-offset-trajectory --prediction ISSUED.json --input HELD_BRANCHES.json --out NEW.json\naudit-iv-inverse-series --input ALIGNED_BRANCH_INTERVALS.json --out NEW.json\npredict-iv-factorial-corner --input THREE_TRAIN_CORNERS.json --out NEW.json\nscore-iv-factorial-corner --prediction ISSUED.json --input HELD_CORNER.json --out NEW.json\ncompare-iv-geometry-families --input TWO_TRAIN_ANCHORS_AND_QUERY.json --out NEW.json\nfit-iv-geometry-residual --input TWO_TRAIN_ANCHORS.json --out NEW.json\npredict-iv-geometry-residual --artifact MODEL.json --input DIAMETER.json --out NEW.json\nscore-iv-geometry-residual --input PAIRED_KNOTS.json --out NEW.json\nfit-iv-geometry --input SIGNED_CURVES.json --out NEW.json\npredict-iv-geometry --artifact GEOMETRY_MODEL.json --input QUERY.json --out NEW.json\nscore-iv-geometry --input PAIRED_CURVES.json --out NEW.json\nfit-iv-read-point --input PAIRED_TRAINING.json --out NEW.json\npredict-iv-read-point --artifact READ_POINT_MODEL.json --input QUERY.json --out NEW.json\nscore-iv-read-point --input PAIRED_POINTS.json --out NEW.json\nfit-iv-read --input CALIBRATED_CURVES.json --out NEW.json\npredict-iv-read --artifact READ_MODEL.json --input QUERY.json --out NEW.json\nscore-iv-read --input PAIRED_BOUNDS.json --out NEW.json\nscore-iv-certificates --input PAIRED.json --out NEW.json\nprepare-observed --query QUERY.csv --observed LABELS.csv --row-id NAME --saved-contract CONTRACT.json --out NEW.json\ncompare-saved --observed SERIES.json --model SERIES.json --baseline SERIES.json --out NEW.json [--query QUERY] [--groups GROUPS.json] (declared keys; optional v2 query byte binding; no fitting or provenance verification)\ncompare-saved-order --observed SERIES.json --model SERIES.json --baseline SERIES.json --out NEW.json [--query QUERY] (exact absolute-error win counts; equal row weighting)\nprepare-measurements --csv FILE --partitions FILE --training-targets FILE --identity lot,wafer,device --features A,B --group-prefix 1 --out NEW_DIRECTORY\nextract-rram --csv FILE --max-bracket-v V --accept-assumptions true --out NEW_DIRECTORY [--feature-row-unit device|device-condition] [--require-sampled-readpoints true] [--include-source-locations true]\nextract-fet --csv FILE --criterion-a A --polarity positive|negative --max-bracket-v V --window-min-v V --window-max-v V --accept-assumptions true --out NEW_DIRECTORY\nfit --csv FILE --target NAME --features A,B --model knn|ridge|mean|logistic|majority --out MODEL.json [--k 5] [--alpha 1] [--preprocess mixed] [--categorical A,B] [--large-training true] [--mean-inference true (mean only) | --ridge-inference true (numeric ridge only)]\npredict --artifact MODEL.json --csv FILE --out PREDICTIONS.csv [--mean-inference true | --ridge-inference true (label-free numeric CSV, no saved export)] [--threshold 0.5] [--row-id NAME --saved-contract CONTRACT.json (regression v2 JSON output)]\nevaluate --csv FILE --target NAME --features A,B --group NAME --model knn|ridge|mean|logistic|majority --folds 5 --out NEW_DIRECTORY [--k 5] [--alpha 1] [--threshold 0.5] [--preprocess mixed] [--categorical A,B]\ninspect-evaluation --bundle DIRECTORY (aggregate-only JSON to stdout; not provenance or group-row verification)\ncompare --csv FILE --target NAME --features A,B --group NAME --candidates mean,ridge:1,knn:3 --outer-folds 5 --inner-folds 3 --max-fits 200 --out NEW_DIRECTORY\n\nStrict finite numeric features are the default. Mixed mode imputes empty numeric cells\nand encodes explicitly named categorical features using training rows only. All other\nfeatures remain numeric; NA and null are literal categorical strings, not missing.\nEvaluation holds out whole groups and fits preprocessing inside each training fold.\nAt most 100 encoded features per estimator. No Python, downloads or telemetry.\nOutputs must not already exist. Default model files contain private raw training data; opt-in mean/ridge inference files contain a summary, not a confidentiality guarantee.\n";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Knn,
    Ridge,
    Mean,
    Logistic,
    Majority,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    schema_version: String,
    model: Kind,
    features: Vec<String>,
    target: String,
    k: usize,
    alpha: f64,
    training_x: Vec<Vec<f64>>,
    training_y: Vec<f64>,
    /// Raw selected feature cells, in `features` order. Empty cells are missing.
    /// Presence selects mixed preprocessing, including all-numeric imputation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    training_rows: Option<Vec<Vec<String>>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    categorical_features: Vec<String>,
}
enum Model {
    Knn(KnnRegressor),
    Ridge(RidgeRegressor),
    Mean(MeanRegressor),
    Logistic(LogisticClassifier),
    Majority(MajorityClassifier),
}
/// Source rows are split before any preprocessing is fitted.
enum SourceRows {
    Numeric(Vec<Vec<f64>>),
    Mixed(Vec<Vec<String>>),
}
impl SourceRows {
    fn select(&self, indices: &[usize]) -> Self {
        match self {
            Self::Numeric(rows) => {
                Self::Numeric(indices.iter().map(|&i| rows[i].clone()).collect())
            }
            Self::Mixed(rows) => Self::Mixed(indices.iter().map(|&i| rows[i].clone()).collect()),
        }
    }
}
struct Fitted {
    model: Model,
    preprocessing: Option<Preprocessor>,
    features: Vec<String>,
    categorical_features: Vec<String>,
}
impl Fitted {
    fn feature_count(&self) -> usize {
        self.preprocessing
            .as_ref()
            .map_or(self.features.len(), |p| p.feature_names().len())
    }
    fn predict(&self, rows: &SourceRows) -> Result<Vec<f64>> {
        match (&self.preprocessing, rows) {
            (None, SourceRows::Numeric(x)) => self.model.predict(x),
            (Some(preprocessing), SourceRows::Mixed(rows)) => {
                let columns = mixed_columns(rows, &self.features, &self.categorical_features)?;
                self.model.predict(&preprocessing.transform(&columns)?)
            }
            _ => Err("Prediction preprocessing mode differs from training".into()),
        }
    }
}
impl Artifact {
    fn is_binary(&self) -> bool {
        matches!(self.model, Kind::Logistic | Kind::Majority)
    }
    fn preprocessing_mode(&self) -> &'static str {
        if self.training_rows.is_some() {
            "mixed"
        } else {
            "numeric"
        }
    }
    fn take_rows(&mut self) -> SourceRows {
        match self.training_rows.take() {
            Some(rows) => SourceRows::Mixed(rows),
            None => SourceRows::Numeric(std::mem::take(&mut self.training_x)),
        }
    }
    fn set_rows(&mut self, rows: SourceRows) {
        match rows {
            SourceRows::Numeric(rows) => {
                self.training_x = rows;
                self.training_rows = None;
            }
            SourceRows::Mixed(rows) => {
                self.training_x.clear();
                self.training_rows = Some(rows);
            }
        }
    }
    fn fit(&self) -> Result<Fitted> {
        if ![
            "clotho.numeric.v1",
            "clotho.numeric.v2",
            "clotho.numeric.v3",
        ]
        .contains(&self.schema_version.as_str())
            || (self.schema_version == "clotho.numeric.v1" && self.is_binary())
        {
            return Err("Unsupported model schema".into());
        }
        validate_features(&self.features, &self.target, None)?;
        validate_categorical(
            &self.features,
            &self.categorical_features,
            self.training_rows.is_some(),
        )?;
        if self.schema_version != "clotho.numeric.v3" && self.training_rows.is_some() {
            return Err("Mixed preprocessing requires model schema clotho.numeric.v3".into());
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err("alpha must be finite and nonnegative".into());
        }
        let preprocessing;
        let transformed;
        let x = if let Some(rows) = &self.training_rows {
            if !self.training_x.is_empty() {
                return Err(
                    "Mixed artifacts must contain raw rows only, not training_x values".into(),
                );
            }
            let columns = mixed_columns(rows, &self.features, &self.categorical_features)?;
            let fitted = Preprocessor::fit(&columns)?;
            if fitted.feature_names().len() > MAX_ESTIMATOR_FEATURES {
                return Err(
                    "Mixed preprocessing exceeds the estimator limit of 100 encoded features"
                        .into(),
                );
            }
            transformed = fitted.transform(&columns)?;
            preprocessing = Some(fitted);
            &transformed
        } else {
            if self
                .training_x
                .iter()
                .any(|r| r.len() != self.features.len())
            {
                return Err("Artifact feature width mismatch".into());
            }
            preprocessing = None;
            &self.training_x
        };
        let model = match self.model {
            Kind::Knn => Model::Knn(KnnRegressor::fit(x, &self.training_y, self.k)?),
            Kind::Ridge => Model::Ridge(RidgeRegressor::fit(x, &self.training_y, self.alpha)?),
            Kind::Mean => Model::Mean(MeanRegressor::fit(x, &self.training_y)?),
            Kind::Logistic => {
                Model::Logistic(LogisticClassifier::fit(x, &self.training_y, self.alpha)?)
            }
            Kind::Majority => Model::Majority(MajorityClassifier::fit(x, &self.training_y)?),
        };
        Ok(Fitted {
            model,
            preprocessing,
            features: self.features.clone(),
            categorical_features: self.categorical_features.clone(),
        })
    }
}
impl Model {
    fn predict(&self, x: &[Vec<f64>]) -> Result<Vec<f64>> {
        Ok(match self {
            Self::Knn(m) => m.predict(x)?,
            Self::Ridge(m) => m.predict(x)?,
            Self::Mean(m) => m.predict(x)?,
            Self::Logistic(m) => m.predict_proba(x)?,
            Self::Majority(m) => m.predict_proba(x)?,
        })
    }
}
struct Table {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
}
fn read_bounded(path: &str) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("Input exceeds 64 MiB limit".into());
    }
    Ok(bytes)
}
// Write fit JSON into a bounded private buffer. The final path is created
// only after serialization succeeds, and every archive fits the reload cap.
struct ArtifactBuffer {
    bytes: Vec<u8>,
    limit: usize,
}

impl Write for ArtifactBuffer {
    fn write(&mut self, chunk: &[u8]) -> io::Result<usize> {
        let end = self
            .bytes
            .len()
            .checked_add(chunk.len())
            .filter(|&end| end <= self.limit)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Model artifact exceeds the 64 MiB reload limit",
                )
            })?;
        if end > self.bytes.capacity() {
            let capacity = end
                .checked_next_power_of_two()
                .unwrap_or(self.limit)
                .min(self.limit);
            self.bytes
                .try_reserve_exact(capacity - self.bytes.len())
                .map_err(|_| io::Error::new(io::ErrorKind::Other, "Unable to buffer model artifact"))?;
        }
        self.bytes.extend_from_slice(chunk);
        Ok(chunk.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn artifact_bytes(artifact: &Artifact) -> Result<Vec<u8>> {
    let mut buffer = ArtifactBuffer {
        bytes: Vec::new(),
        limit: MAX_BYTES as usize,
    };
    serde_json::to_writer_pretty(&mut buffer, artifact)?;
    Ok(buffer.bytes)
}

#[cfg(test)]
mod artifact_buffer_tests {
    use super::*;

    #[test]
    fn complete_cap_is_accepted_and_the_next_chunk_is_not_appended() {
        let mut buffer = ArtifactBuffer {
            bytes: Vec::new(),
            limit: 7,
        };
        buffer.write_all(b"abc").unwrap();
        assert!(buffer.write_all(b"defgh").is_err());
        assert_eq!(buffer.bytes, b"abc");
        buffer.write_all(b"defg").unwrap();
        assert!(buffer.write_all(b"h").is_err());
        assert_eq!(buffer.bytes, b"abcdefg");
    }
}

fn table(path: &str) -> Result<Table> {
    table_bytes(&read_bounded(path)?)
}
fn table_bytes(bytes: &[u8]) -> Result<Table> {
    table_bytes_with_limit(bytes, 20_000)
}
fn table_bytes_with_limit(bytes: &[u8], row_limit: usize) -> Result<Table> {
    let mut rdr = csv::ReaderBuilder::new()
        .flexible(false)
        .from_reader(bytes);
    let headers: Vec<String> = rdr.headers()?.iter().map(str::to_owned).collect();
    let mut seen = HashSet::new();
    if headers.is_empty()
        || headers
            .iter()
            .any(|s| s.is_empty() || s.trim() != s || s.contains('\0') || !seen.insert(s.clone()))
    {
        return Err(
            "CSV headers must be nonempty, unique and without surrounding whitespace or NUL".into(),
        );
    }
    let mut rows = Vec::new();
    for record in rdr.records() {
        let record = record?;
        if rows.len() >= row_limit {
            return Err(if row_limit == 20_000 {
                "CSV exceeds 20,000 row limit".into()
            } else {
                "CSV exceeds 32,768 training row limit".into()
            });
        }
        rows.push(record.iter().map(str::to_owned).collect());
    }
    if rows.is_empty() {
        return Err("CSV must contain data rows".into());
    }
    Ok(Table { headers, rows })
}
impl Table {
    fn column(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|s| s == name)
            .ok_or_else(|| "Required CSV column is missing".into())
    }
    fn feature_rows(&self, artifact: &Artifact) -> Result<SourceRows> {
        if artifact.training_rows.is_some() {
            Ok(SourceRows::Mixed(self.raw_features(&artifact.features)?))
        } else {
            Ok(SourceRows::Numeric(self.numeric(&artifact.features)?))
        }
    }
    fn raw_features(&self, names: &[String]) -> Result<Vec<Vec<String>>> {
        let columns = names
            .iter()
            .map(|name| self.column(name))
            .collect::<Result<Vec<_>>>()?;
        Ok(self
            .rows
            .iter()
            .map(|row| columns.iter().map(|&i| row[i].clone()).collect())
            .collect())
    }
    fn numeric(&self, names: &[String]) -> Result<Vec<Vec<f64>>> {
        let cols = names
            .iter()
            .map(|s| self.column(s))
            .collect::<Result<Vec<_>>>()?;
        self.rows
            .iter()
            .map(|row| {
                cols.iter()
                    .map(|&i| {
                        let value = row[i].parse::<f64>().map_err(|_| {
                            "Numeric columns must contain explicit numbers, without missing values"
                        })?;
                        if !value.is_finite() {
                            return Err("Numeric columns must be finite".into());
                        }
                        reject_cell_underflow(&row[i], value)?;
                        Ok(value)
                    })
                    .collect()
            })
            .collect()
    }
    fn target(&self, name: &str) -> Result<Vec<f64>> {
        Ok(self
            .numeric(&[name.to_owned()])?
            .into_iter()
            .map(|r| r[0])
            .collect())
    }
    fn groups(&self, name: &str) -> Result<Vec<String>> {
        let i = self.column(name)?;
        self.rows
            .iter()
            .map(|r| {
                if r[i].trim().is_empty() || r[i].contains('\0') {
                    Err("Group IDs must be nonempty and contain no NUL".into())
                } else {
                    Ok(r[i].clone())
                }
            })
            .collect()
    }
}
fn validate_features(features: &[String], target: &str, group: Option<&str>) -> Result<()> {
    let mut seen = HashSet::new();
    if features.is_empty()
        || features.len() > 100
        || target.trim().is_empty()
        || features.iter().any(|f| {
            f.is_empty()
                || f.trim() != f
                || f.contains('\0')
                || f == target
                || group == Some(f.as_str())
                || !seen.insert(f)
        })
    {
        return Err("Supply 1-100 unique feature names excluding target and group".into());
    }
    if group == Some(target) {
        return Err("Target and group must differ".into());
    }
    Ok(())
}
fn validate_categorical(features: &[String], categorical: &[String], mixed: bool) -> Result<()> {
    if !mixed && !categorical.is_empty() {
        return Err("categorical features require --preprocess mixed".into());
    }
    let mut seen = HashSet::new();
    if categorical.iter().any(|name| {
        name.is_empty()
            || name.trim() != name
            || name.contains('\0')
            || !features.contains(name)
            || !seen.insert(name)
    }) {
        return Err(
            "Categorical names must be unique, nonempty members of the selected features".into(),
        );
    }
    Ok(())
}
fn preprocessing_options(
    opts: &HashMap<String, String>,
    features: &[String],
) -> Result<(bool, Vec<String>)> {
    let mixed = match opts.get("--preprocess").map(String::as_str) {
        None => false,
        Some("mixed") => true,
        _ => return Err("preprocess must be mixed; omit it for strict numeric mode".into()),
    };
    if opts.contains_key("--categorical") && !mixed {
        return Err("categorical features require --preprocess mixed".into());
    }
    let categorical: Vec<String> = opts
        .get("--categorical")
        .map(|names| names.split(',').map(|s| s.trim().to_owned()).collect())
        .unwrap_or_default();
    validate_categorical(features, &categorical, mixed)?;
    Ok((mixed, categorical))
}
// Called only after parsing a finite numeric cell. A mathematically nonzero
// decimal must not silently become a zero feature, regression target, or label.
// Exponent digits do not determine whether the significand is zero.
fn token_underflows_to_zero(text: &str, value: f64) -> bool {
    value == 0.0
        && text.split(['e', 'E']).next().unwrap_or("").bytes()
            .any(|byte| (b'1'..=b'9').contains(&byte))
}

fn reject_cell_underflow(text: &str, value: f64) -> Result<()> {
    if token_underflows_to_zero(text, value) {
        return Err("Nonzero numeric cell underflows binary64".into());
    }
    Ok(())
}

fn mixed_columns(
    rows: &[Vec<String>],
    features: &[String],
    categorical: &[String],
) -> Result<Vec<FeatureColumn>> {
    if rows.iter().any(|row| row.len() != features.len()) {
        return Err("Artifact feature width mismatch".into());
    }
    features.iter().enumerate().map(|(i, name)| {
        let values = if categorical.contains(name) {
            FeatureValues::Categorical(rows.iter().map(|row| {
                if row[i].is_empty() { None } else { Some(row[i].clone()) }
            }).collect())
        } else {
            FeatureValues::Numeric(rows.iter().map(|row| {
                if row[i].is_empty() { return Ok(None); }
                let value = row[i].parse::<f64>().map_err(|_| "Mixed numeric columns must contain explicit numbers or empty cells; declare string columns with --categorical")?;
                if !value.is_finite() { return Err("Numeric columns must be finite".into()); }
                reject_cell_underflow(&row[i], value)?;
                Ok(Some(value))
            }).collect::<Result<Vec<_>>>()?)
        };
        Ok(FeatureColumn { name: name.clone(), values })
    }).collect()
}
fn args() -> Result<(String, HashMap<String, String>)> {
    let mut a = std::env::args().skip(1);
    let cmd = a.next().unwrap_or_else(|| "--help".to_owned());
    let mut options = HashMap::new();
    while let Some(key) = a.next() {
        if !key.starts_with("--") || options.contains_key(&key) {
            return Err("Invalid or duplicate option".into());
        }
        let value = a.next().ok_or("Each option requires a value")?;
        if value.starts_with("--") {
            return Err("Each option requires a value".into());
        }
        options.insert(key, value);
    }
    Ok((cmd, options))
}
fn required<'a>(opts: &'a HashMap<String, String>, key: &str) -> Result<&'a str> {
    opts.get(key)
        .map(String::as_str)
        .ok_or_else(|| format!("Missing required option {key}").into())
}
fn number<T: std::str::FromStr>(
    opts: &HashMap<String, String>,
    key: &str,
    default: &str,
) -> Result<T> {
    opts.get(key)
        .map(String::as_str)
        .unwrap_or(default)
        .parse()
        .map_err(|_| format!("Invalid numeric option {key}").into())
}
// Validate decimal conversion before enforcing a model's semantic range.
fn binary64_option(text: &str, name: &str) -> Result<f64> {
    let value = text.parse().map_err(|_| format!("Invalid numeric option {name}"))?;
    if token_underflows_to_zero(text, value) {
        return Err(format!("Nonzero numeric option underflows binary64: {name}").into());
    }
    Ok(value)
}

fn floating_option(opts: &HashMap<String, String>, key: &str, default: &str) -> Result<f64> {
    binary64_option(opts.get(key).map(String::as_str).unwrap_or(default), key)
}

fn create_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut f = options.open(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}
fn predictions_bytes(values: &[f64]) -> Result<Vec<u8>> {
    let mut w = csv::Writer::from_writer(Vec::new());
    w.write_record(["row_index", "prediction"])?;
    for (i, y) in values.iter().enumerate() {
        w.write_record([i.to_string(), y.to_string()])?;
    }
    Ok(w.into_inner()?)
}
fn run() -> Result<()> {
    let (cmd, opts) = args()?;
    if matches!(cmd.as_str(), "issue-iv-three-point-curvature-algebraic" | "score-iv-three-point-curvature-algebraic") {
        return iv_three_point_curvature_algebraic_command::run(&cmd, &opts);
    }
    if cmd == "predict-iv-shared-affine-curve" {
        return iv_shared_affine_curve_command::run(&opts);
    }
    if cmd == "freeze-iv-summary-region" || cmd == "score-iv-summary-region" {
        return iv_affine_curve_score_command::run_mode(&opts, cmd == "score-iv-summary-region", true);
    }
    if cmd == "plan-iv-accel-reference-order" {
        return iv_accel_reference_order_command::run(&opts);
    }
    if cmd == "plan-iv-drift-reference-order" {
        return iv_drift_reference_order_command::run(&opts);
    }
    if matches!(cmd.as_str(), "predict-iv-ridge-work-charge-modes" | "predict-iv-ridge-conditioned-work-charge" | "score-iv-ridge-conditioned-curve") {
        return iv_complete_grid_ridge_command::run(&cmd, &opts);
    }
    if matches!(cmd.as_str(), "predict-iv-ridge-terminal-work" | "predict-iv-ridge-work-charge") {
        return iv_complete_grid_ridge_command::run(&cmd, &opts);
    }
    if cmd == "predict-iv-work-charge-envelope" {
        return iv_terminal_work_command::work_charge::run(&opts);
    }
    if cmd == "predict-iv-work-charge-modes" {
        return iv_work_charge_modes_command::run(&opts);
    }
    if cmd == "predict-iv-terminal-work" {
        return iv_terminal_work_command::run(&opts);
    }
    if cmd == "predict-iv-minimax-curve-center" {
        return iv_minimax_curve_center_command::run(&opts);
    }
    if cmd == "predict-iv-drop-guarded-regret-blend" {
        return iv_minimax_regret_blend_command::run_mode(&opts, true);
    }
    if cmd == "predict-iv-minimax-regret-blend" {
        return iv_minimax_regret_blend_command::run(&opts);
    }
    if cmd == "score-iv-shared-plane-square-loss" {
        return iv_shared_offset_loss_command::run_square(&opts);
    }
    if cmd == "score-iv-shared-plane-interval-loss" {
        return iv_shared_offset_loss_command::run_plane(&opts);
    }
    if cmd == "score-iv-shared-offset-interval-loss" {
        return iv_shared_offset_loss_command::run(&opts);
    }
    if cmd == "freeze-iv-paired-forecast-loss" || cmd == "score-iv-paired-forecast-loss" {
        return iv_paired_forecast_loss_command::run(&opts, cmd == "score-iv-paired-forecast-loss");
    }
    if cmd == "freeze-iv-affine-curve" || cmd == "score-iv-affine-curve" {
        return iv_affine_curve_score_command::run(&opts, cmd == "score-iv-affine-curve");
    }
    if cmd == "plan-iv-minimax-mixed-pair" {
        return iv_minimax_pair_command::mixed::run(&opts);
    }
    if matches!(cmd.as_str(), "plan-iv-noisy-complementary-reveal" | "choose-iv-noisy-complementary-reveal" | "apply-iv-noisy-complementary-reveal") {
        return iv_noisy_complementary_reveal_command::run(&cmd, &opts);
    }
    if matches!(cmd.as_str(), "plan-iv-complementary-reveal" | "choose-iv-complementary-reveal" | "apply-iv-complementary-reveal") {
        return iv_complementary_reveal_command::run(&cmd, &opts);
    }
    if cmd == "choose-iv-adaptive-second-read" {
        return iv_adaptive_read_command::choose(&opts);
    }
    if cmd == "apply-iv-adaptive-second-read" {
        return iv_adaptive_read_command::apply(&opts);
    }
    if cmd == "plan-iv-adaptive-second-read" {
        return iv_adaptive_read_command::run(&opts);
    }
    if cmd == "plan-iv-minimax-read-pair" {
        return iv_minimax_pair_command::run(&opts);
    }
    if cmd == "plan-iv-minimax-next-read" {
        return iv_minimax_next_read_command::run(&opts);
    }
    if cmd == "predict-iv-calibrated-summary-region" {
        return iv_calibrated_summary_region_command::run(&opts);
    }
    if cmd == "condition-iv-attained-read" {
        return iv_attained_read_command::run(&opts);
    }
    if cmd == "predict-iv-affine-gain-target" {
        return iv_affine_gain_target_command::run(&opts);
    }
    if cmd == "audit-iv-multivoltage-shared-gain" {
        return iv_multivoltage_shared_gain_command::run(&opts);
    }
    if cmd == "audit-iv-reference-gain-contrast" {
        return iv_reference_gain_contrast_command::run(&opts);
    }
    if cmd == "plan-iv-held-lot-power" {
        return iv_held_lot_power_command::run(&opts);
    }
    if cmd == "score-iv-held-lot-transfer" {
        return iv_held_lot_transfer_command::run(&opts);
    }
    if matches!(cmd.as_str(), "predict-iv-ridge-window-drop" | "predict-iv-ridge-rail-window-ratio") {
        return iv_complete_grid_ridge_command::run(&cmd, &opts);
    }
    if cmd == "predict-iv-rail-window-ratio" {
        return iv_curve_plane_command::rail_window_ratio::run(&opts);
    }
    if cmd == "predict-iv-curve-rail-support" {
        return iv_curve_plane_command::rails::run(&opts);
    }
    if cmd == "predict-iv-window-read-ratio" {
        return iv_curve_plane_command::window_ratio::run(&opts);
    }
    if cmd == "predict-iv-paired-gain-area" {
        return iv_curve_plane_command::paired_area::run(&opts);
    }
    if matches!(cmd.as_str(), "issue-iv-curve-plane" | "score-iv-curve-plane" | "predict-iv-window-drop") {
        return iv_curve_plane_command::run(&cmd, &opts);
    }
    if matches!(cmd.as_str(), "fit-iv-shared-curve-gain" | "issue-iv-shared-curve-gain" | "score-iv-shared-curve-gain") {
        return iv_shared_curve_gain_command::run(&cmd, &opts);
    }
    if matches!(cmd.as_str(), "fit-iv-finite-mode-curve" | "issue-iv-finite-mode-curve" | "score-iv-finite-mode-curve") {
        return iv_finite_mode_curve_command::run(&cmd, &opts);
    }
    if matches!(cmd.as_str(), "fit-iv-gap-basis-ridge" | "predict-iv-gap-basis-ridge") { return iv_complete_grid_ridge_command::run(&cmd, &opts); }
    if matches!(cmd.as_str(), "issue-iv-ridge-curve-plane" | "score-iv-ridge-curve-plane") {
        return iv_complete_grid_ridge_command::run(&cmd, &opts);
    }
    if matches!(cmd.as_str(), "fit-iv-complete-grid-ridge" | "predict-iv-complete-grid-ridge" | "lift-iv-complete-grid-gain-line" | "lift-iv-complete-grid-affine-plane" | "fit-iv-branch-basis-ridge" | "predict-iv-branch-basis-ridge" | "fit-iv-oof-basis-ridge" | "predict-iv-oof-basis-ridge") {
        return iv_complete_grid_ridge_command::run(&cmd, &opts);
    }
    if cmd == "inspect-evaluation" {
        return evaluation_projection::run(&opts);
    }
    if cmd == "issue-iv-two-point-report-plane" {
        return iv_two_point_report_plane_command::run(&opts);
    }
    if cmd == "group-max-intervals" {
        return group_max_command::run(&opts);
    }
    if matches!(cmd.as_str(), "fit-iv-paired-reference-ridge" | "predict-iv-paired-reference-ridge"
        | "fit-iv-paired-reference-oof-blend" | "predict-iv-paired-reference-oof-blend") {
        return iv_paired_reference_ridge_command::run(&cmd, &opts);
    }
    if cmd == "fit-repeat-endpoint" || cmd == "predict-repeat-endpoint" {
        return repeat_endpoint_command::run(&opts, cmd == "fit-repeat-endpoint");
    }
    if cmd == "score-repeat-endpoint" {
        return repeat_score_command::run(&opts);
    }
    if cmd == "predict-shape-iv" {
        return iv_shape_command::run(&opts);
    }
    if cmd == "fit-iv-tube" || cmd == "predict-iv-tube" || cmd == "fit-iv-local-tube" {
        return iv_tube_command::run(&opts, &cmd);
    }
    if ["compare-iv-tubes","fit-iv-ordinal-tube","predict-iv-ordinal-tube"].contains(&cmd.as_str()) {
        return iv_tube_compare_command::run(&opts, &cmd);
    }
    if cmd == "fit-iv-hurdle" || cmd == "predict-iv-hurdle" {
        return iv_hurdle_command::run(&opts, &cmd);
    }
    if cmd == "score-iv-hurdle" || cmd == "score-iv-pool" {
        return iv_hurdle_score_command::run(&opts, cmd == "score-iv-pool");
    }
    if cmd == "fit-iv-pool" || cmd == "predict-iv-pool" {
        return iv_pool_command::run(&opts, &cmd);
    }
    if cmd == "audit-iv-offset-common-resistance" {
        return iv_offset_coupon_command::run_common_r(&opts);
    }
    if cmd == "score-iv-shared-lead-tree-box" {
        return iv_shared_lead_tree_box_score::run(&opts);
    }
    match cmd.as_str() {
        "fit-iv-square-quotient" => return iv_square_quotient_command::fit(&opts),
        "issue-iv-three-point-shared-offset" => return iv_three_point_shared_offset_command::run(&opts),
        "fit-iv-square-quotient-shrunk" => return iv_square_quotient_command::fit_shrunk(&opts),
        "calibrate-iv-square-quotient" => return iv_square_quotient_command::calibrate(&opts),
        "predict-iv-square-quotient" => return iv_square_quotient_command::predict(&opts),
        "score-iv-square-quotient" => return iv_square_quotient_score::run(&opts),
        _ => {}
    }
    if cmd == "score-iv-folded-terminal" {
        return iv_folded_terminal_score::run(&opts);
    }
    if cmd == "score-iv-registered-terminal" {
        return iv_registered_terminal_score::run(&opts);
    }
    if cmd == "calibrate-iv-swapped-reference" {
        return iv_swapped_reference_command::run(&opts);
    }
    if matches!(cmd.as_str(),"freeze-iv-third-short-bank"|"issue-iv-third-short-window"|"score-iv-third-short-window"|"freeze-iv-third-short-minimax"|"issue-iv-third-short-minimax"|"score-iv-third-short-minimax") {
        return iv_third_short_workflow::run(&cmd,&opts);
    }
    if matches!(cmd.as_str(),"plan-iv-point-by-deadline"|"issue-iv-point-by-deadline") {
        return iv_point_deadline_command::run(&cmd,&opts);
    }

    match cmd.as_str() {
        "fit-iv-joint-forecast-calibration" => return iv_joint_forecast_calibration_command::run(&opts),
        "freeze-iv-forecast-opportunities" | "score-iv-forecast-opportunities" => return iv_forecast_opportunity_score_command::run(&cmd, &opts),
        "plan-iv-pinned-forecast-adc" => return iv_pinned_forecast_adc_command::run(&opts),
        "plan-iv-curvature-span" => return iv_curvature_span_plan_command::run(&opts),
        "plan-iv-pinned-adc-menu" => return iv_pinned_adc_menu_command::run(&opts),
        "plan-iv-pinned-adc-reference" => return iv_pinned_adc_reference_command::run(&opts),
        "freeze-iv-paired-service-arms" | "bound-iv-paired-service-success" => return iv_paired_service_support_command::run(&cmd, &opts),
        "audit-iv-paired-affine-history" => return iv_paired_affine_history_command::run(&opts),
        "predict-iv-curvature-history-target" => return iv_paired_affine_history_command::curved::run(&opts),
        "predict-iv-common-decay-contrast" => return iv_common_decay_contrast_command::run(&opts),
        "predict-iv-shared-zero-decay" => return iv_shared_zero_decay_command::run(&opts),
        "predict-iv-asynchronous-transfer" => return iv_asynchronous_transfer_command::run(&opts),
        "issue-iv-signed-bow-inverse" => return iv_signed_bow_inverse_command::run(&opts),
        "qualify-iv-monitor-transfer" => return iv_monitor_transfer_command::run(&opts),
        "predict-iv-spacetime-reference-pair" => return iv_spacetime_reference_pair_command::run(&opts),
        "predict-iv-spacetime-clock-box" => return iv_spacetime_clock_box_command::run(&opts),
        "plan-iv-shared-origin-clock-bundle" => return iv_shared_origin_clock_bundle_command::run(&opts),
        "plan-iv-continuous-clock-probe" => return iv_continuous_clock_probe_command::run(&opts),
        "plan-iv-clock-threshold" => return iv_clock_threshold_command::run(&opts),
        "score-iv-clock-fiber-curve" => return iv_clock_fiber_curve_command::scoring::run(&opts),
        "predict-iv-clock-fiber-curve" => return iv_clock_fiber_curve_command::run(&opts),
        "predict-iv-past-timing-reference" => return iv_phase_mode_reference_command::past_timing::run(&opts),
        "predict-iv-phase-mode-reference" => return iv_phase_mode_reference_command::run(&opts),
        "predict-iv-clockbox-reference-pair" => return iv_clockbox_reference_pair_command::run(&opts),
        "predict-iv-repeat-drift-transfer" => return iv_repeat_drift_transfer_command::run(&opts),
        "predict-iv-spacetime-reference-band" => return iv_spacetime_reference_band_command::run(&opts),
        "predict-iv-cubic-reference-band" => return iv_cubic_reference_band_command::run(&opts),
        "plan-iv-fourth-odd-standard" => return iv_fourth_odd_standard_command::run(&opts),
        "plan-iv-spacetime-standard-order" => return iv_spacetime_standard_order_command::run(&opts),
        "calibrate-iv-censored-owner-band" => return iv_censored_owner_calibration_command::run(&opts),
        "calibrate-iv-paired-mode-band" => return iv_paired_mode_calibration_command::run(&opts),
        "calibrate-iv-owner-mode-band" => return iv_owner_mode_calibration_command::run(&opts),
        "predict-iv-ridge-owner-mode-band" => return iv_ridge_owner_mode_command::run(&opts),
        "score-iv-owner-mode-band" => return iv_owner_mode_score_command::run(&opts),
        "score-iv-ridge-censored-owner-band" => return iv_ridge_censored_score_command::run(&opts),
        "predict-iv-ridge-censored-owner-band" => return iv_ridge_paired_mode_command::censored::run(&opts),
        "predict-iv-ridge-paired-mode-band" => return iv_ridge_paired_mode_command::run(&opts),
        "plan-iv-clockbox-reference-order" => return iv_clockbox_standard_order_command::run(&opts),
        "predict-iv-paired-current-horizon" => return iv_paired_current_horizon_command::run(&opts),
        "issue-iv-drift-reuse-challenge" | "score-iv-drift-reuse-challenge" => return iv_drift_reuse_challenge_command::run(&cmd, &opts),
        "score-iv-ridge-paired-mode-band" => return iv_paired_mode_score_command::run(&opts),
        "identify-iv-repeat-drift" => return iv_repeat_drift_command::run(&opts),
        "plan-iv-cubic-mirror-design" => return iv_cubic_mirror_design_command::run(&opts),
        "issue-iv-mirror-standards" | "score-iv-mirror-standards" => return iv_mirror_standards_command::run(&cmd, &opts),
        "forecast-iv-drift-center" => return iv_drift_center_command::run(&opts),
        "issue-iv-center-standard" | "score-iv-center-standard" => return iv_center_standard_command::run(&cmd, &opts),
        "fit-iv-owner-robust-blend" | "fit-iv-owner-banded-blend" | "predict-iv-owner-robust-blend" => return iv_owner_robust_blend_command::run(&cmd, &opts),
        "predict-iv-paired-history-target" => return iv_paired_affine_history_command::transfer::run(&opts),
        "bound-iv-history-fixture-contrast" => return iv_history_fixture_contrast_command::run(&opts),
        "issue-iv-two-point-shared-drift" => return iv_two_point_shared_drift_command::run(&opts),
        "plan-iv-curvature-aperture-bank" => return iv_curvature_aperture_bank_command::run(&opts),
        "issue-iv-curvature-aperture" => return iv_curvature_aperture_command::run(&opts),
        "issue-iv-discrete-peano" => return iv_discrete_peano_command::run(&opts),
        "score-iv-discrete-peano" => return iv_discrete_peano_score_command::run(&opts),
        "score-iv-discrete-peano-contrast" => return iv_discrete_peano_contrast_score_command::run(&opts),
        "issue-iv-discrete-peano-contrast" => return iv_discrete_peano_contrast_command::run(&opts),
        "issue-iv-mixed-peano-contrast" => return iv_mixed_peano_contrast_command::run(&opts),
        "issue-iv-mixed-peano" => return iv_mixed_peano_command::run(&opts),
        "plan-iv-discrete-peano-bank" => return iv_discrete_peano_bank_command::run(&opts),
        "issue-iv-two-point-curvature" => return iv_two_point_curvature_command::run(&opts),
        "issue-iv-three-point-curvature" | "iv-three-point-curvature" => return iv_three_point_curvature_command::run(&opts),
        "issue-iv-three-point-error-box" => return iv_three_point_error_box_command::run(&opts),
        "issue-iv-two-point-rate-curvature" => return iv_two_point_rate_curvature_command::run(&opts),
        "issue-iv-two-point-rate-box" => return iv_two_point_rate_box_command::run(&opts),
        "compare-iv-owner-calibration" => return iv_calibration_bonferroni_command::run(&opts),
        "plan-iv-calibrated-forecast" | "issue-iv-calibrated-forecast" => return iv_calibrated_forecast_command::run(&cmd, &opts),
        "plan-iv-forecast-adc-threshold" => return iv_forecast_adc_threshold_command::run(&opts),
        "design-iv-shared-nuisance-adc" => return iv_shared_nuisance_adc_command::run(&opts),
        "plan-iv-future-prefix" | "issue-iv-future-prefix" => return iv_future_prefix_command::run(&cmd, &opts),
        "design-iv-finite-adc-codebook" => return iv_finite_adc_codebook_command::run(&opts),
        "plan-iv-adaptive-buffered-fusion" => return iv_adaptive_buffered_command::run(&opts),
        "design-iv-finite-reference-fusion" | "condition-iv-finite-reference-fusion" => {
            return iv_finite_fusion_command::run(&cmd, &opts);
        }
        "plan-iv-fused-reference-deadline" => return iv_fused_deadline_command::run(&opts),
        "design-iv-shared-nuisance-fusion" => return iv_fusion_shared_nuisance_command::run(&opts),
        "condition-iv-shared-nuisance-fusion" => return iv_shared_nuisance_section_command::run(&opts),
        "design-iv-continuous-boxcar" | "condition-iv-continuous-boxcar" => {
            return iv_continuous_boxcar_command::run(&cmd, &opts);
        }
        _ => {}
    }
    if matches!(cmd.as_str(),"plan-iv-pinned-reference-aperture"|"plan-iv-finite-reference-by-deadline"|"plan-iv-finite-reference-portfolio") {
        return iv_reference_plan_extended::run(&cmd,&opts);
    }
    if matches!(cmd.as_str(),"predict-iv-causal-contrast"|"score-iv-causal-contrast") {
        return iv_causal_contrast_command::run(&cmd,&opts);
    }
    if cmd == "predict-iv-affine-first-crossing" {
        return iv_affine_first_crossing_command::run(&opts);
    }
    if cmd == "plan-iv-reference-aperture" {
        return iv_reference_aperture_design_command::run(&opts);
    }
    if cmd == "predict-iv-short-range-available" {
        return iv_short_range_availability::run(&opts);
    }
    if cmd == "predict-iv-short-range-bridge" {
        return iv_short_range_bridge_command::run(&opts);
    }
    if cmd == "score-iv-short-range-available" {
        return iv_short_range_availability::score(&opts);
    }
    if cmd == "score-iv-short-range-bridge" {
        return iv_short_range_bridge_score::run(&opts);
    }
    if cmd == "predict-iv-short-seventh-joint" {
        return iv_short_seventh_joint_command::run(&opts);
    }
    if cmd == "score-iv-short-seventh-joint" {
        return iv_short_seventh_joint_score::run(&opts);
    }
    if cmd == "plan-iv-short-clock-moments" {
        return iv_short_clock_moments_command::run(&opts);
    }
    if cmd == "score-iv-short-clock-moments" {
        return iv_short_clock_moments_score::run(&opts);
    }
    if cmd == "predict-iv-held-raw-joint" {
        return iv_held_raw_joint_command::run(&opts);
    }
    if cmd == "score-iv-held-raw-joint" {
        return iv_held_raw_joint_score::run(&opts);
    }
    if cmd == "predict-iv-conditional-chord-terminal" {
        return iv_conditional_chord_terminal_command::run(&opts);
    }
    if cmd == "score-iv-conditional-chord-terminal" {
        return iv_conditional_chord_terminal_score::run(&opts);
    }
    if cmd == "score-iv-four-read-terminal" {
        return iv_four_read_terminal_score::run(&opts);
    }
    if cmd == "plan-iv-four-read-terminal" {
        return iv_four_read_terminal_plan::run(&opts);
    }
    if cmd == "issue-planned-iv-four-read-terminal" {
        return iv_four_read_terminal_plan_issue::run(&opts);
    }
    if cmd == "predict-iv-four-read-terminal" {
        return iv_four_read_terminal_command::run(&opts);
    }
    if cmd == "predict-iv-registered-terminal" {
        return iv_registered_terminal_command::run(&opts);
    }
    if cmd == "predict-iv-folded-terminal" {
        return iv_folded_terminal_command::run(&opts);
    }
    if let Some(mode) = iv_joint_lead_forecast::Mode::identify(&cmd, "predict-") {
        return iv_joint_lead_forecast::run(&opts, mode);
    }
    if let Some(mode) = iv_joint_lead_plan::Mode::identify(&cmd, "prepare-") {
        return iv_joint_lead_plan::run(&opts, mode);
    }
    if let Some(mode) = iv_joint_lead_forecast::Mode::identify(&cmd, "score-") {
        return iv_joint_lead_forecast_score::run(&opts, mode);
    }
    if let Some(mode) = iv_joint_lead_plan::Mode::identify(&cmd, "score-") {
        return iv_joint_lead_score::run(&opts, mode);
    }
    if let Some(mode) = iv_square_next_command::Mode::identify(&cmd, "predict-") {
        return iv_square_next_command::run(&opts, mode);
    }
    if let Some(mode) = iv_square_next_command::Mode::identify(&cmd, "score-") {
        return iv_square_next_score::run(&opts, mode);
    }
    if let Some(mode) = iv_square_frozen_bounds_command::Mode::identify(&cmd, "predict-") {
        return iv_square_frozen_bounds_command::run(&opts, mode);
    }
    if let Some(mode) = iv_square_frozen_bounds_command::Mode::identify(&cmd, "score-") {
        return iv_square_frozen_bounds_score::run(&opts, mode);
    }
    if let Some(mode) = iv_square_transfer_command::Mode::identify(&cmd, "predict-") {
        return iv_square_transfer_command::run(&opts, mode);
    }
    if let Some(mode) = iv_square_transfer_command::Mode::identify(&cmd, "score-") {
        return iv_square_transfer_score::run(&opts, mode);
    }
    if let Some(mode) = iv_square_geometry_command::Mode::identify(&cmd, "predict-") {
        return iv_square_geometry_command::run(&opts, mode);
    }
    if let Some(mode) = iv_square_geometry_command::Mode::identify(&cmd, "score-") {
        return iv_square_geometry_score::run(&opts, mode);
    }
    if let Some(mode) = iv_square_joint_command::Mode::identify(&cmd, "predict-") {
        return iv_square_joint_command::run(&opts, mode);
    }
    if let Some(mode) = iv_square_joint_command::Mode::identify(&cmd, "score-") {
        return iv_square_joint_score::run(&opts, mode);
    }
    if let Some(mode) = iv_fourth_square_command::Mode::identify(&cmd, "predict-") {
        return iv_fourth_square_command::run(&opts, mode);
    }
    if let Some(mode) = iv_fourth_square_command::Mode::identify(&cmd, "score-") {
        return iv_fourth_square_score::run(&opts, mode);
    }
    if let Some((mode, scoring)) = match cmd.as_str() {
        "predict-iv-reciprocal-multiquadratic" => Some((iv_reciprocal_exact_command::Mode::Multi, false)),
        "predict-iv-reciprocal-loaded-idle" => Some((iv_reciprocal_exact_command::Mode::Loaded, false)),
        "predict-iv-reciprocal-four-port" => Some((iv_reciprocal_exact_command::Mode::Four, false)),
        "score-iv-reciprocal-multiquadratic" => Some((iv_reciprocal_exact_command::Mode::Multi, true)),
        "score-iv-reciprocal-loaded-idle" => Some((iv_reciprocal_exact_command::Mode::Loaded, true)),
        "score-iv-reciprocal-four-port" => Some((iv_reciprocal_exact_command::Mode::Four, true)),
        _ => None,
    } {
        return if scoring { iv_reciprocal_exact_score::run(&opts, Some(mode), false) }
            else { iv_reciprocal_exact_command::run(&opts, mode) };
    }
    if cmd == "score-iv-reciprocal-five-joint" || cmd == "condition-iv-reciprocal-five-pair" {
        return iv_reciprocal_exact_score::run(&opts, None, cmd == "condition-iv-reciprocal-five-pair");
    }
    if cmd == "predict-iv-reciprocal-five-port" || cmd == "predict-iv-reciprocal-algebraic-port" {
        return iv_reciprocal_extended_command::run(&opts, cmd == "predict-iv-reciprocal-five-port");
    }
    if cmd == "predict-iv-reciprocal-idle" {
        return iv_reciprocal_idle_command::run(&opts);
    }
    if cmd == "score-iv-reciprocal-five-port" || cmd == "score-iv-reciprocal-algebraic-port" {
        return iv_reciprocal_extended_score::run(&opts, cmd == "score-iv-reciprocal-five-port");
    }
    if cmd == "score-iv-shared-lead-forest-joint" {
        return iv_shared_lead_forest_joint_score::run(&opts);
    }
    if cmd == "score-iv-shared-lead-algebraic" {
        return iv_shared_lead_algebraic_score::run(&opts);
    }
    if cmd == "predict-iv-shared-lead-anchor" || cmd == "predict-iv-reciprocal-three-port" {
        return iv_shared_lead_algebraic_command::run(&opts, cmd == "predict-iv-shared-lead-anchor");
    }
    if cmd == "score-iv-shared-lead-forest" {
        return iv_shared_lead_forest_score::run(&opts);
    }
    if cmd == "predict-iv-shared-lead-forest" {
        return iv_shared_lead_forest_command::run(&opts);
    }
    if cmd == "predict-iv-shared-lead-tree-box" {
        return iv_shared_lead_tree_box_command::run(&opts);
    }
    if cmd == "score-iv-shared-lead-tree" {
        return iv_shared_lead_tree_score::run(&opts);
    }
    if cmd == "predict-iv-shared-lead-tree" || cmd == "audit-iv-shared-lead-tree" {
        return iv_shared_lead_tree_command::run(&opts, cmd == "audit-iv-shared-lead-tree");
    }
    if cmd == "predict-iv-shared-lead" || cmd == "validate-iv-shared-lead" {
        return iv_shared_lead_command::run(&opts,cmd == "validate-iv-shared-lead");
    }
    if cmd == "plan-iv-shared-lead-pair" || cmd == "predict-iv-shared-lead-count" {
        return iv_shared_lead_design_command::run(&opts,cmd == "plan-iv-shared-lead-pair");
    }
    if cmd == "audit-iv-equal-step-one-pole" {
        return iv_equal_step_one_pole_command::run(&opts);
    }
    if cmd == "predict-iv-boxed-affine-fifth" {
        return iv_boxed_affine_fifth_command::run(&opts);
    }
    if cmd == "predict-iv-sealed-affine-fifth" || cmd == "score-iv-sealed-affine-fifth" {
        return iv_sealed_affine_fifth_command::run(&opts, cmd == "score-iv-sealed-affine-fifth");
    }
    if cmd == "audit-iv-cross-bias-edge" {
        return iv_cross_bias_edge_command::run(&opts);
    }
    if cmd == "audit-iv-joint-centroid" {
        return iv_joint_centroid_command::run(&opts);
    }
    if cmd == "predict-iv-island-triple" || cmd == "score-iv-island-triple" {
        return iv_island_triple_command::run(&opts, cmd == "score-iv-island-triple");
    }
    if cmd == "audit-iv-island-edge" {
        return iv_island_edge_command::run(&opts);
    }
    if cmd == "condition-iv-range-aperture-drift" {
        return iv_reference_aperture_drift_command::run(&opts);
    }
    if cmd == "bound-iv-range-aperture-drift" {
        return iv_range_aperture_drift_command::run(&opts);
    }
    if cmd == "plan-iv-timed-port-crossover" || cmd == "condition-iv-timed-port-crossover" {
        return iv_timed_crossover_command::run(&opts, cmd == "condition-iv-timed-port-crossover");
    }
    if cmd == "plan-iv-port-crossover" || cmd == "condition-iv-port-crossover" {
        return iv_crossover_command::run(&opts, cmd == "condition-iv-port-crossover");
    }
    if cmd == "audit-iv-affine-coupon" || cmd == "condition-iv-noisy-probe" {
        return iv_crossover_command::run_aux(&opts, cmd == "audit-iv-affine-coupon");
    }
    if cmd == "rank-iv-inverse-density-probes" {
        return iv_paired_offset_coupon_command::run_density(&opts);
    }
    if cmd == "plan-iv-paired-offset-coupon" || cmd == "condition-iv-paired-offset-coupon" {
        return iv_paired_offset_coupon_command::run(&opts, cmd == "condition-iv-paired-offset-coupon");
    }
    if cmd == "plan-iv-offset-coupon" || cmd == "condition-iv-offset-coupon" {
        return iv_offset_coupon_command::run(&opts, cmd == "condition-iv-offset-coupon");
    }
    if cmd == "predict-iv-offset-trajectory" || cmd == "score-iv-offset-trajectory" {
        return iv_offset_trajectory_command::run(&opts, cmd == "score-iv-offset-trajectory");
    }
    if cmd == "search-iv-inverse-offset" {
        return iv_inverse_offset_command::run(&opts);
    }
    if cmd == "audit-iv-inverse-series" {
        return iv_inverse_series_command::run(&opts);
    }
    if cmd == "score-iv-factorial-corner" {
        return iv_factorial_curve_command::run_score(&opts);
    }
    if cmd == "predict-iv-factorial-corner" {
        return iv_factorial_curve_command::run(&opts);
    }
    if cmd == "compare-iv-geometry-families" {
        return iv_geometry_families_command::run(&opts);
    }
    if ["fit-iv-geometry-residual", "predict-iv-geometry-residual", "score-iv-geometry-residual"].contains(&cmd.as_str()) {
        return iv_geometry_residual_command::run(&opts, &cmd);
    }
    if cmd == "iv-waveform-gain" {
        return iv_waveform_gain_command::run(&opts);
    }
    if ["compare-iv-scale-band", "score-iv-scale-band"].contains(&cmd.as_str()) {
        return iv_scale_band_command::run(&opts, &cmd);
    }
    if ["compare-iv-shared-scale", "score-iv-shared-scale"].contains(&cmd.as_str()) {
        return iv_shared_scale_command::run(&opts, &cmd);
    }
    if ["fit-iv-geometry", "predict-iv-geometry", "score-iv-geometry"].contains(&cmd.as_str()) {
        return iv_geometry_command::run(&opts, &cmd);
    }
    if ["fit-iv-read-point", "predict-iv-read-point", "score-iv-read-point"].contains(&cmd.as_str()) {
        return iv_read_point_command::run(&opts, &cmd);
    }
    if ["fit-iv-read", "predict-iv-read", "score-iv-read"].contains(&cmd.as_str()) {
        return iv_read_command::run(&opts, &cmd);
    }
    if cmd == "score-iv-certificates" {
        return iv_certificate_command::run(&opts);
    }
    if cmd == "predict-signed-shape-iv" {
        return iv_signed_shape_command::run(&opts);
    }
    if cmd == "pool-saved" {
        return pool_command::run(&opts);
    }
    if cmd == "prepare-observed" {
        return observed_command::run(&opts);
    }
    if cmd == "compare-saved" || cmd == "compare-saved-order" {
        return saved_command::run(&opts, cmd == "compare-saved-order");
    }
    if cmd == "plan-iv-phase-lag-rectangle" {
        return iv_phase_lag_rectangle::run(&opts);
    }
    if cmd == "extract-iv-fixed-prefix" || cmd == "extract-iv-fixed-targets" {
        return iv_fixed_waveform_replay::run(&opts, cmd == "extract-iv-fixed-prefix");
    }
    if cmd == "extract-rram" {
        return rram_command::run(&opts);
    }
    if cmd == "issue-iv-two-point-rate-linked-residual" {
        return iv_two_point_rate_linked_residual_command::run(&opts);
    }
    if cmd == "issue-iv-two-point-rate-linked" {
        return iv_two_point_rate_linked_command::run(&opts);
    }
    if cmd == "prepare-measurements" {
        return prepare_command::run(&opts);
    }
    if cmd == "audit-iv-five-point-hankel" {
        return iv_five_point_hankel_command::run(&opts);
    }
    if cmd == "predict-iv-fifth-c2" {
        return iv_fifth_c2_command::run(&opts);
    }
    if cmd == "predict-iv-banded-two-mode-reference" {
        return iv_banded_two_mode_reference_command::run(&opts);
    }
    if cmd == "audit-iv-sparse-decaying-pole" {
        return iv_sparse_decaying_pole_command::run(&opts);
    }
    if cmd == "predict-iv-fifth-c2-errors" {
        return iv_fifth_c2_errors_command::run(&opts);
    }
    if cmd == "plan-iv-two-mode-reference-pair" {
        return iv_reference_pair_plan_command::run(&opts);
    }
    if cmd == "predict-iv-multi-reference-fifth" {
        return iv_multi_reference_fifth_command::run(&opts);
    }
    if cmd == "predict-iv-two-mode-reference" {
        return iv_reference_mode_observability_command::run(&opts);
    }
    if cmd == "audit-iv-equal-step-two-pole" {
        return iv_equal_step_two_pole_command::run(&opts);
    }
    if cmd == "audit-iv-ragged-one-pole" {
        return iv_ragged_one_pole_command::run(&opts);
    }
    if cmd == "predict-iv-read-ratio" {
        return iv_read_ratio_command::run(&opts);
    }
    if cmd == "plan-iv-regime-minimax-read" {
        return iv_regime_minimax_read_command::run(&opts);
    }
    if cmd == "predict-iv-regime-union" {
        return iv_regime_union_command::run(&opts);
    }
    if cmd == "predict-iv-paired-loop-area" {
        return iv_paired_loop_area_command::run(&opts);
    }
    if cmd == "predict-iv-common-error-pair" {
        return iv_common_error_pair_command::run(&opts);
    }
    if cmd == "predict-iv-secants-chord" {
        return iv_secant_branch_command::run_chord(&opts);
    }
    if cmd == "predict-iv-secants-target" {
        return iv_secant_branch_command::run_target(&opts);
    }
    if cmd == "predict-iv-secants" {
        return iv_secant_branch_command::run(&opts);
    }
    if cmd == "predict-iv-monotone-branch" {
        return iv_monotone_branch_command::run(&opts);
    }
    if cmd == "extract-fet" {
        return fet_command::run(&opts);
    }
    if cmd == "--help" || cmd == "help" {
        print!("{HELP}");
        println!("fit-iv-paired-reference-oof-blend --input TRAIN.json --out MODEL.json");
        println!("predict-iv-paired-reference-oof-blend --artifact MODEL.json --input QUERY.json --out NEW.json");
        println!("fit-iv-paired-reference-ridge --input TRAIN.json --out MODEL.json");
        println!("predict-iv-paired-reference-ridge --artifact MODEL.json --input QUERY.json --out NEW.json");
        println!("predict-iv-rail-window-ratio --input QUERY.json --out NEW.json");
        println!("predict-iv-curve-rail-support --input QUERY.json --out NEW.json");
        println!("predict-iv-ridge-rail-window-ratio --artifact MODEL --query LIFT_QUERY --lift LIFT --plan PLAN --qualification CERT --issue ISSUE --out NEW.json");
        println!("predict-iv-ridge-window-drop --artifact MODEL --query LIFT_QUERY --lift LIFT --qualification CERT --plan PLAN --issue ISSUE --input ACTION --out NEW");
        println!("predict-iv-window-read-ratio --input QUERY.json --out NEW.json");
        println!("predict-iv-window-drop --plan PLAN.json --issue ISSUE.json --input ACTION.json --out NEW.json");
        println!("predict-iv-paired-gain-area --h1-plan H1.json --h1-issue I1.json --h2-plan H2.json --h2-issue I2.json --input REFERENCE.json --out NEW.json");
        println!("issue-iv-curve-plane --input PLAN.json --out ISSUE.json");
        println!("score-iv-curve-plane --plan PLAN.json --issue ISSUE.json --input HELD.json --out SCORE.json");
        println!("fit-iv-shared-curve-gain --input FIT.json --out ARTIFACT.json");
        println!("issue-iv-shared-curve-gain --artifact ARTIFACT.json --input QUERY.json --out ISSUE.json");
        println!("score-iv-shared-curve-gain --artifact ARTIFACT.json --issue ISSUE.json --input HELD.json --out SCORE.json");
        println!("fit-iv-complete-grid-ridge --input TRAIN.json --out MODEL.json");
        println!("fit-iv-gap-basis-ridge --input TRAIN.json --out MODEL.json");
        println!("predict-iv-gap-basis-ridge --artifact MODEL.json --input QUERY.json --out NEW.json");
        println!("fit-iv-oof-basis-ridge --input TRAIN.json --out MODEL.json");
        println!("predict-iv-oof-basis-ridge --artifact MODEL.json --input QUERY.json --out NEW.json");
        println!("fit-iv-branch-basis-ridge --input TRAIN.json --out MODEL.json");
        println!("predict-iv-branch-basis-ridge --artifact MODEL.json --input QUERY.json --out NEW.json");
        println!("issue-iv-ridge-curve-plane --artifact MODEL --query LIFT_QUERY --lift LIFT --plan PLAN --qualification CERT --out ISSUE");
        println!("score-iv-ridge-curve-plane --artifact MODEL --query LIFT_QUERY --lift LIFT --plan PLAN --qualification CERT --issue ISSUE --input HELD --out SCORE");
        println!("lift-iv-complete-grid-affine-plane --artifact MODEL.json --input QUERY.json --out NEW.json");
        println!("lift-iv-complete-grid-gain-line --artifact MODEL.json --input QUERY.json --out NEW.json");
        println!("fit/issue/score-iv-finite-mode-curve (whole-owner common-mode curve support; see docs)");
        println!("predict-iv-complete-grid-ridge --artifact MODEL.json --input QUERY.json --out NEW.json");
        println!("predict-iv-monotone-branch --input REGISTERED_BRANCH.json --out NEW.json");
        println!("predict-iv-secants --input REGISTERED_BRANCH.json --out NEW.json");
        println!("predict-iv-secants-target --input REGISTERED_TARGET.json --out NEW.json");
        println!("predict-iv-secants-chord --input REGISTERED_CHORD.json --out NEW.json");
        println!("predict-iv-paired-loop-area --input REGISTERED_PAIRED_LOOP.json --out NEW.json");
        println!("predict-iv-common-error-pair --input ATTAINED_PAIR.json --out NEW.json");
        println!("plan-iv-regime-minimax-read --input REGISTERED_MENU_AND_REGIMES.json --out NEW.json");
        println!("predict-iv-regime-union --input ATTAINED_PAIR_AND_REGIMES.json --out NEW.json");
        println!("predict-iv-read-ratio --input REGISTERED_KNOT_PAIR.json --out NEW.json");
        println!("issue-iv-two-point-rate-linked-residual --input QUERY.json --out NEW.json (shared affine calibration plus signed point residuals)");
        println!("issue-iv-two-point-rate-linked --input QUERY.json --out NEW.json (one affine calibration variable, joint rate and curvature)");
        println!("issue-iv-two-point-report-plane --input QUERY.json --out NEW.json (explicit latent, shared or reset raw target)");
        println!("issue-iv-three-point-curvature-algebraic --input QUERY.json --out NEW.json");
        println!("score-iv-three-point-curvature-algebraic --input QUERY.json --issued FROZEN.json --observed HELD.json --out NEW.json");
        println!("condition-iv-attained-read --plan PLAN.json --seal SEAL.json [--input READ.json --receipt RECEIPT.json] --out NEW.json");
        println!("predict-iv-affine-gain-target --input PRIOR_AND_TARGET_BOUNDS.json --out NEW.json");
        println!("plan-iv-minimax-mixed-pair --input REGISTERED_MIXED_PAIRS.json --out NEW.json");
        println!("plan-iv-noisy-complementary-reveal --input MENU.json --out NEW.json");
        println!("choose-iv-noisy-complementary-reveal --input MENU.json --first FIRST.json --out NEW.json");
        println!("apply-iv-noisy-complementary-reveal --input MENU.json --first FIRST.json --choice CHOICE.json --second SECOND.json --out NEW.json");
        println!("plan-iv-complementary-reveal --input MENU.json --out NEW.json");
        println!("choose-iv-complementary-reveal --input MENU.json --first FIRST.json --out NEW.json");
        println!("apply-iv-complementary-reveal --input MENU.json --first FIRST.json --choice CHOICE.json --second SECOND.json --out NEW.json");
        println!("choose-iv-adaptive-second-read --input REGISTERED_MENU.json --first FIRST_RECEIPT.json --out NEW.json");
        println!("apply-iv-adaptive-second-read --input REGISTERED_MENU.json --first FIRST_RECEIPT.json --choice FROZEN_CHOICE.json --second SECOND_RECEIPT.json --out NEW.json");
        println!("plan-iv-adaptive-second-read --input REGISTERED_MENU.json --out NEW.json");
        println!("plan-iv-minimax-read-pair --input REGISTERED_PAIRS.json --out NEW.json");
        println!("plan-iv-minimax-next-read --input PREDECLARED.json --out NEW.json (worst-case equal-cost read choice)");
        println!("predict-iv-calibrated-summary-region --input FROZEN_DESIGN.json --out NEW.json (exact two-functional I-V region)");
        println!("freeze-iv-summary-region --input PLAN.json --out FROZEN.json");
        println!("score-iv-summary-region --prediction FROZEN.json --seal SEAL.json --input HELD.json --receipt RECEIPT.json --out NEW.json");
        println!("score-iv-shared-offset-interval-loss --plan PLAN.json --seal SEAL.json --held HELD.json --receipt RECEIPT.json --out NEW.json");
        println!("plan-iv-accel-reference-order --input QUERY.json --out NEW.json");
        println!("plan-iv-drift-reference-order --input QUERY.json --out NEW.json");
        println!("score-iv-ridge-conditioned-curve --artifact MODEL --query QUERY --lift LIFT --plan PLAN --qualification CERT --evidence MODES --issue ISSUE --forecast F --receipt RECEIPT --held OBS --out NEW.json");
        println!("predict-iv-ridge-conditioned-work-charge --artifact MODEL --query QUERY --lift LIFT --plan PLAN --qualification CERT --evidence MODES --issue ISSUE --out NEW.json");
        println!("predict-iv-ridge-work-charge-modes --artifact MODEL --query QUERY --lift LIFT --plan PLAN --qualification CERT --issue ISSUE --out NEW.json");
        println!("predict-iv-ridge-work-charge --artifact MODEL --query LIFT_QUERY --lift LIFT --plan PLAN --qualification CERT --issue ISSUE --out NEW.json");
        println!("predict-iv-ridge-terminal-work --artifact MODEL --query LIFT_QUERY --lift LIFT --plan PLAN --qualification CERT --issue ISSUE --out NEW.json");
        println!("predict-iv-work-charge-envelope --input QUERY.json --out NEW.json");
        println!("predict-iv-work-charge-modes --input QUERY.json --out NEW.json");
        println!("predict-iv-terminal-work --input QUERY.json --out NEW.json");
        println!("predict-iv-minimax-curve-center --input QUERY.json --out NEW.json");
        println!("predict-iv-drop-guarded-regret-blend --input QUERY.json --out NEW.json");
        println!("predict-iv-minimax-regret-blend --input QUERY.json --out NEW.json");
        println!("score-iv-shared-plane-square-loss --plan PLAN.json --seal SEAL.json --held HELD.json --receipt RECEIPT.json --out NEW.json");
        println!("score-iv-shared-plane-interval-loss --plan PLAN.json --seal SEAL.json --held HELD.json --receipt RECEIPT.json --out NEW.json");
        println!("freeze-iv-paired-forecast-loss --input PLAN.json --out FROZEN.json");
        println!("score-iv-paired-forecast-loss --prediction FROZEN.json --seal SEAL.json [--input HELD.json --receipt RECEIPT.json] --out NEW.json");
        println!("freeze-iv-affine-curve --input PLAN.json --out FROZEN.json");
        println!("score-iv-affine-curve --prediction FROZEN.json --seal SEAL.json --input HELD.json --receipt RECEIPT.json --out NEW.json");
        println!("predict-iv-shared-affine-curve --input REGISTERED_CURVE.json --out NEW.json (shared gain and offset, no target readings)");
        println!("audit-iv-multivoltage-shared-gain --input QUALIFIED_ROWS.json --out NEW.json");
        println!("audit-iv-reference-gain-contrast --input MEASURED_BANDS.json --out NEW.json");
        println!("plan-iv-phase-lag-rectangle --input REGISTERED_PREFIX_MENU.json --out NEW.json");
        println!("extract-iv-fixed-prefix --plan PLAN.json --csv PREFIX.csv --split held --arm NAME --out NEW.csv");
        println!("extract-iv-fixed-targets --plan PLAN.json --csv SUFFIX.csv --split held --out NEW.csv");
        println!("plan-iv-held-lot-power --input DESIGN.json --out NEW.json (exact complete-roster material-margin power)");
        println!("score-iv-held-lot-transfer --manifest FROZEN_ROSTER.json --input OWNER_LOSSES.json --out NEW.json");
        println!("issue-iv-discrete-peano-contrast --bind-query true --input QUERY.json --out ISSUED.json\nscore-iv-discrete-peano-contrast --query QUERY.json --prediction ISSUED.json --input HELD.json --out NEW.json (signed hard difference of two registered, delivered acquisitions)");
        println!("issue-iv-mixed-peano-contrast --input QUERY.json --out NEW.json (mixed boxcar and atom future contrast)");
        println!("audit-iv-ragged-one-pole --input QUERY.json --out NEW.json (four achieved points, fixed rate, one shared curvature)");
        println!("audit-iv-equal-step-two-pole --input FIVE_POINTS.json --out NEW.json (two independently fixed fixture rates)");
        println!("predict-iv-multi-reference-fifth --input QUERY.json --out NEW.json (3 or 4 pretarget common-route reads; fifth fixture polytope vs every single pair)");
        println!("predict-iv-two-mode-reference --input REFERENCE.json --out NEW.json (fifth-point fixture only; two prior monitors)");
        println!("plan-iv-two-mode-reference-pair --input DESIGN.json --out NEW.json (two pretarget reference slots; exact worst halfwidth)");
        println!("predict-iv-fifth-c2-errors --input PREFIX.json --out NEW.json (same signed errors and path, future report)");
        println!("audit-iv-sparse-decaying-pole --input PACKET.json --out NEW.json (exact positive decaying-rate membership with at most one nonpoint raw band)");
        println!("predict-iv-banded-two-mode-reference --input QUERY.json --out NEW.json (same load; banded modes; attained 0,2 to 4)");
        println!("predict-iv-fifth-c2 --input PREFIX.json --out NEW.json (sharp conditional next point; registered half-pole)");
        println!("bound-iv-range-aperture-drift --input QUERY.json --out NEW.json");
        println!("audit-iv-five-point-hankel --input PACKET.json --out NEW.json (signed conditional rank-one diagnostic)");
        println!("condition-iv-range-aperture-drift --input INDEPENDENT_REFERENCE.json --out NEW.json");
        println!("predict-iv-affine-first-crossing --input REGISTERED_GRID.json --out NEW.json");
        println!("audit-iv-paired-affine-history --input QUERY.json --out NEW.json (common line across matched history differences)");
        println!("predict-iv-curvature-history-target --input QUERY.json --out NEW.json");
        println!("predict-iv-common-decay-contrast --input QUERY.json --out NEW.json");
        println!("predict-iv-shared-zero-decay --input QUERY.json --out NEW.json");
        println!("predict-iv-asynchronous-transfer --input QUERY.json --out NEW.json");
        println!("issue-iv-signed-bow-inverse --input QUERY.json --out NEW.json");
        println!("qualify-iv-monitor-transfer --input QUERY.json --out NEW.json");
        println!("predict-iv-spacetime-reference-pair --input QUERY.json --out NEW.json");
        println!("predict-iv-spacetime-clock-box --input QUERY.json --out NEW.json");
        println!("plan-iv-shared-origin-clock-bundle --input QUERY.json --out NEW.json");
        println!("plan-iv-continuous-clock-probe --input QUERY.json --out NEW.json");
        println!("plan-iv-clock-threshold --input QUERY.json --out NEW.json");
        println!("score-iv-clock-fiber-curve --plan Q --design DESIGN --input READ --receipt RECEIPT --forecast FORECAST --publication SEAL --held HELD --out NEW");
        println!("predict-iv-clock-fiber-curve --plan Q --design DESIGN --input READ --receipt RECEIPT --out NEW");
        println!("predict-iv-past-timing-reference --plan PLAN.json --input READOUT.json --receipt RECEIPT.json --out NEW.json");
        println!("predict-iv-phase-mode-reference --input QUERY.json --out NEW.json");
        println!("predict-iv-clockbox-reference-pair --input QUERY.json --out NEW.json");
        println!("predict-iv-repeat-drift-transfer --calibration RAW.json --identified ISSUED.json --input TRANSFER.json --out NEW.json");
        println!("predict-iv-spacetime-reference-band --input QUERY.json --out NEW.json");
        println!("predict-iv-cubic-reference-band --input QUERY.json --out NEW.json");
        println!("plan-iv-fourth-odd-standard --input DESIGN.json --out NEW.json (equal-budget prospective odd cubic detection)");
        println!("plan-iv-spacetime-standard-order --input QUERY.json --out NEW.json");
        println!("calibrate-iv-censored-owner-band --plan PLAN --input CAL --seal SEAL --out NEW");
        println!("calibrate-iv-paired-mode-band --plan PLAN.json --input CAL.json --out NEW.json");
        println!("calibrate-iv-owner-mode-band --input CAL.json --out NEW.json");
        println!("score-iv-owner-mode-band --plan PLAN --issue ISSUE --seal SEAL --held HELD --out NEW.json");
        println!("predict-iv-ridge-owner-mode-band --artifact MODEL --calibration CAL --cal-issued CALOUT --cal-query CALQUERY --input QUERY --modes MODES --out NEW.json");
        println!("score-iv-ridge-censored-owner-band --artifact MODEL --plan PLAN --calibration CAL --cal-seal PLANSEAL --cal-issued CALOUT --cal-query CQ --input Q --issue ISSUE --seal FUTURESEAL --held ACQUISITIONS --out NEW");
        println!("predict-iv-ridge-censored-owner-band --artifact MODEL --plan PLAN --calibration CAL --cal-seal PLANSEAL --cal-issued CALOUT --cal-query CQ --input Q --out NEW");
        println!("predict-iv-ridge-paired-mode-band --artifact MODEL --plan PLAN --calibration CAL --cal-issued CALOUT --cal-query CQ --input Q --out NEW");
        println!("plan-iv-clockbox-reference-order --input QUERY.json --out NEW.json");
        println!("predict-iv-paired-current-horizon --input QUERY.json --out NEW.json");
        println!("issue-iv-drift-reuse-challenge --plan PLAN --history HISTORY --out ISSUE; score-iv-drift-reuse-challenge --plan PLAN --history HISTORY --issue ISSUE --receipt RECEIPT --replicate REPLICATE --out NEW");
        println!("score-iv-ridge-paired-mode-band --artifact MODEL --plan PLAN --calibration CAL --cal-issued CALOUT --cal-query CQ --input Q --issue ISSUE --seal SEAL --held HELD --out NEW");
        println!("identify-iv-repeat-drift --input Q.json --out NEW.json");
        println!("plan-iv-cubic-mirror-design --input QUERY.json --out NEW.json");
        println!("issue-iv-mirror-standards --input QUERY.json --out ISSUE.json; score-iv-mirror-standards --input QUERY.json --issue ISSUE.json --reveal REVEAL.json --out NEW.json");
        println!("forecast-iv-drift-center --input QUERY.json --out NEW.json");
        println!("issue-iv-center-standard --input QUERY.json --out ISSUE.json; score-iv-center-standard --input QUERY.json --issue ISSUE.json --reveal REVEAL.json --out NEW.json");
        println!("fit-iv-owner-robust-blend --input TRAIN.json --out FIT.json");
        println!("fit-iv-owner-banded-blend --input TRAIN_BANDS.json --out FIT.json");
        println!("predict-iv-owner-robust-blend --artifact FIT.json --input QUERY.json --out NEW.json");
        println!("predict-iv-paired-history-target --input QUERY.json --out NEW.json");
        println!("bound-iv-history-fixture-contrast --input QUERY.json --out NEW.json (two histories, two attained reads each)");
        println!("predict-iv-boxed-affine-fifth --query QUERY.json --out NEW.json (four signed-error points, pre-target only)");
        println!("predict-iv-sealed-affine-fifth --input QUERY.json --out NEW.json (three exact points plus one signed-error point)");
        println!("score-iv-sealed-affine-fifth --prediction ISSUED.json --seal EXTERNAL.json --input HELD.json --out NEW.json");
        println!("audit-iv-equal-step-one-pole --input FOUR_POINTS.json --out NEW.json (exact retrospective one-pole feasible rates)");
        println!("issue-iv-three-point-shared-offset --input QUERY.json --out NEW.json (three received reports, latent or named raw target)");
        return Ok(());
    }
    if cmd == "--version" {
        println!("clotho native {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let allowed: &[&str] = match cmd.as_str() {
        "compare" => &[
            "--csv",
            "--target",
            "--features",
            "--group",
            "--candidates",
            "--outer-folds",
            "--inner-folds",
            "--max-fits",
            "--out",
        ],
        "fit" => &[
            "--mean-inference",
            "--ridge-inference",
            "--large-training",
            "--csv",
            "--target",
            "--features",
            "--model",
            "--out",
            "--k",
            "--alpha",
            "--preprocess",
            "--categorical",
        ],
        "predict" => &[
            "--mean-inference", "--ridge-inference", "--artifact", "--csv", "--out", "--threshold", "--row-id", "--saved-contract",
        ],
        "evaluate" => &[
            "--csv",
            "--target",
            "--features",
            "--model",
            "--out",
            "--k",
            "--alpha",
            "--preprocess",
            "--categorical",
            "--group",
            "--folds",
            "--threshold",
        ],
        _ => return Err("Unknown command; use --help".into()),
    };
    if opts.keys().any(|k| !allowed.contains(&k.as_str())) {
        return Err("Unknown option for command".into());
    }
    let output = Path::new(required(&opts, "--out")?);
    if output.symlink_metadata().is_ok() {
        return Err("Output already exists; choose a new path".into());
    }
    let mean_inference = opts.contains_key("--mean-inference");
    if mean_inference && (opts.get("--mean-inference").map(String::as_str) != Some("true")
        || (cmd == "fit" && (opts.get("--model").map(String::as_str) != Some("mean")
            || opts.contains_key("--preprocess") || opts.contains_key("--categorical"))))
    {
        return Err("mean-inference must be true and requires strict numeric mean".into());
    }
    let ridge_inference = opts.contains_key("--ridge-inference");
    if ridge_inference
        && (opts.get("--ridge-inference").map(String::as_str) != Some("true")
            || mean_inference
            || (cmd == "fit"
                && (opts.get("--model").map(String::as_str) != Some("ridge")
                    || opts.contains_key("--preprocess")
                    || opts.contains_key("--categorical")))
            || (cmd == "predict"
                && ["--threshold", "--row-id", "--saved-contract"]
                    .iter()
                    .any(|key| opts.contains_key(*key))))
    {
        return Err("ridge-inference must be true and requires strict numeric Ridge without mean, threshold or saved export".into());
    }
    let saved_export = cmd == "predict" && opts.contains_key("--saved-contract");
    if cmd == "predict" && saved_export != opts.contains_key("--row-id") {
        return Err("--row-id and --saved-contract must be supplied together".into());
    }
    let query_bytes = if saved_export {
        Some(read_bounded(required(&opts, "--csv")?)?)
    } else {
        None
    };
    // Export hashes the same bytes parsed here, never a second read of the path.
    let extended_training = opts.contains_key("--large-training");
    if extended_training && (opts.get("--large-training").map(String::as_str) != Some("true")
        || cmd != "fit"
        || !matches!(opts.get("--model").map(String::as_str), Some("mean" | "ridge"))
        || opts.contains_key("--preprocess") || opts.contains_key("--categorical"))
    {
        return Err("large-training must be true and requires strict numeric mean/ridge fit".into());
    }
    let data = match &query_bytes {
        Some(bytes) => table_bytes(bytes)?,
        None if extended_training => training_input::load(required(&opts, "--csv")?)?,
        None => table(required(&opts, "--csv")?)?,
    };
    if cmd == "compare" {
        return compare_regression(output, &data, &opts);
    }
    if cmd == "predict" && ridge_inference {
        return ridge_inference::predict(&opts, output, &data);
    }
    if cmd == "predict" && mean_inference {
        return mean_inference::predict(&opts, output, &data, query_bytes.as_deref());
    }
    if cmd == "predict" {
        let artifact_bytes = read_bounded(required(&opts, "--artifact")?)?;
        numeric_json::reject_numeric_underflow(&artifact_bytes)?;
        let artifact: Artifact =
            serde_json::from_slice(&artifact_bytes).map_err(
                |error| {
                    // Serde's Display may include private raw values or field names.
                    format!(
                        "Invalid model JSON at line {}, column {}",
                        error.line(),
                        error.column()
                    )
                },
            )?;
        let export = if saved_export {
            if opts.contains_key("--threshold") {
                return Err("threshold is not supported for saved regression export".into());
            }
            Some(predict_saved::Export::prepare(
                required(&opts, "--saved-contract")?,
                required(&opts, "--row-id")?,
                &data,
                &artifact,
            )?)
        } else {
            None
        };
        let model = artifact.fit()?;
        let x = data.feature_rows(&artifact)?;
        let probabilities = model.predict(&x)?;
        if let (Some(export), Some(bytes)) = (export, query_bytes) {
            create_file(output, &export.bytes(&probabilities, &bytes)?)?;
        } else if artifact.is_binary() {
            let threshold = threshold_option(&opts)?;
            let mut w = csv::Writer::from_writer(Vec::new());
            w.write_record(["row_index", "positive_probability", "predicted_label"])?;
            for (i, p) in probabilities.iter().enumerate() {
                w.write_record([
                    i.to_string(),
                    p.to_string(),
                    usize::from(*p >= threshold).to_string(),
                ])?;
            }
            create_file(output, &w.into_inner()?)?;
        } else {
            if opts.contains_key("--threshold") {
                return Err("threshold applies only to binary models".into());
            }
            create_file(output, &predictions_bytes(&probabilities)?)?;
        }
        println!("Wrote {} predictions", probabilities.len());
        return Ok(());
    }
    let features: Vec<String> = required(&opts, "--features")?
        .split(',')
        .map(|s| s.trim().to_owned())
        .collect();
    let target = required(&opts, "--target")?.to_owned();
    let group = opts.get("--group").map(String::as_str);
    validate_features(&features, &target, group)?;
    let model = match required(&opts, "--model")? {
        "knn" => Kind::Knn,
        "ridge" => Kind::Ridge,
        "mean" => Kind::Mean,
        "logistic" => Kind::Logistic,
        "majority" => Kind::Majority,
        _ => return Err("Model must be knn, ridge, mean, logistic or majority".into()),
    };
    let (mixed, categorical_features) = preprocessing_options(&opts, &features)?;
    let mut artifact = Artifact {
        schema_version: "clotho.numeric.v3".to_owned(),
        model,
        features: features.clone(),
        target: target.clone(),
        k: number(&opts, "--k", "5")?,
        alpha: floating_option(&opts, "--alpha", "1")?,
        training_x: if mixed {
            Vec::new()
        } else {
            data.numeric(&features)?
        },
        training_y: data.target(&target)?,
        training_rows: if mixed {
            Some(data.raw_features(&features)?)
        } else {
            None
        },
        categorical_features,
    };
    if cmd == "fit" {
        if ridge_inference {
            return ridge_inference::export(&artifact, output);
        }
        if mean_inference {
            return mean_inference::export(&artifact, output);
        }
        artifact.fit()?;
        let bytes = artifact_bytes(&artifact)?;
        create_file(output, &bytes)?;
        println!(
            "Wrote model specification and private training data ({} rows)",
            artifact.training_y.len()
        );
        return Ok(());
    }
    let groups = data.groups(required(&opts, "--group")?)?;
    let n_folds = number(&opts, "--folds", "5")?;
    if !(2..=20).contains(&n_folds) {
        return Err("CLI folds must be between 2 and 20".into());
    }
    let folds = grouped_kfold(&groups, n_folds)?;
    let full_x = artifact.take_rows();
    let full_y = std::mem::take(&mut artifact.training_y);
    if artifact.is_binary() {
        return evaluate_binary(
            output,
            artifact,
            &full_x,
            &full_y,
            GroupContext {
                name: required(&opts, "--group")?,
                values: &groups,
            },
            &folds,
            threshold_option(&opts)?,
        );
    }
    if opts.contains_key("--threshold") {
        return Err("threshold applies only to binary models".into());
    }
    let mut pred = vec![0.0; full_y.len()];
    let mut assigned = vec![false; full_y.len()];
    let mut fold_ids = vec![0; full_y.len()];
    let mut fold_metrics = Vec::new();
    for (i, fold) in folds.iter().enumerate() {
        artifact.set_rows(full_x.select(&fold.train_indices));
        artifact.training_y = fold.train_indices.iter().map(|&j| full_y[j]).collect();
        let model = artifact.fit()?;
        let test_x = full_x.select(&fold.test_indices);
        let test_y: Vec<_> = fold.test_indices.iter().map(|&j| full_y[j]).collect();
        let p = model.predict(&test_x)?;
        let m = regression_metrics(&test_y, &p)?;
        fold_metrics.push(serde_json::json!({"fold":i,"n_train":fold.train_indices.len(),"n_test":fold.test_indices.len(),"encoded_feature_count":model.feature_count(),"mae":m.mae,"rmse":m.rmse,"r2":m.r2}));
        for (&j, &value) in fold.test_indices.iter().zip(&p) {
            if assigned[j] {
                return Err("Internal duplicate held-out assignment".into());
            }
            pred[j] = value;
            assigned[j] = true;
            fold_ids[j] = i;
        }
    }
    if assigned.iter().any(|done| !*done) {
        return Err("Internal incomplete held-out assignment".into());
    }
    let m = regression_metrics(&full_y, &pred)?;
    let mut group_rows: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, g) in groups.iter().enumerate() {
        group_rows.entry(g.as_str()).or_default().push(i);
    }
    let mut group_metrics = Vec::new();
    let mut group_maes = Vec::new();
    let mut group_rmses = Vec::new();
    let mut worst_mae = 0.0_f64;
    for (name, indices) in &group_rows {
        let truth: Vec<_> = indices.iter().map(|&i| full_y[i]).collect();
        let predicted: Vec<_> = indices.iter().map(|&i| pred[i]).collect();
        let gm = regression_metrics(&truth, &predicted)?;
        group_maes.push(gm.mae);
        group_rmses.push(gm.rmse);
        worst_mae = worst_mae.max(gm.mae);
        group_metrics.push(serde_json::json!({"group":name,"n_rows":indices.len(),"mae":gm.mae,"rmse":gm.rmse,"r2":gm.r2}));
    }
    // MAE against zeros is a stable nonnegative mean, using core scaling and
    // compensation rather than dividing subnormal group values before summing.
    let zeros = vec![0.0; group_rows.len()];
    let macro_mae = regression_metrics(&zeros, &group_maes)?.mae;
    let macro_rmse = regression_metrics(&zeros, &group_rmses)?.mae;
    let metrics = serde_json::json!({"schema_version":"clotho.grouped_evaluation.v1","preprocess":artifact.preprocessing_mode(),"categorical_features":artifact.categorical_features,"model":artifact.model,"features":features,"target":target,"group":group,"n_rows":full_y.len(),"n_groups":group_rows.len(),"n_folds":folds.len(),"k":artifact.k,"alpha":artifact.alpha,"selection":"fixed hyperparameters; no tuning","split":"largest groups first; least-loaded fold; lexical tie break","pooled_row_weighted":{"mae":m.mae,"rmse":m.rmse,"r2":m.r2},"equal_group_weighted":{"mean_group_mae":macro_mae,"mean_group_rmse":macro_rmse,"worst_group_mae":worst_mae},"groups":group_metrics,"folds":fold_metrics});
    let mut w = csv::Writer::from_writer(Vec::new());
    w.write_record(["row_index", "fold", "target", "prediction"])?;
    for i in 0..pred.len() {
        w.write_record([
            i.to_string(),
            fold_ids[i].to_string(),
            full_y[i].to_string(),
            pred[i].to_string(),
        ])?;
    }
    let csv = w.into_inner()?;
    let json = serde_json::to_vec_pretty(&metrics)?;
    // All parsing, training and serialization complete before publishing anything.
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(output)?;
    create_file(&output.join("predictions.csv"), &csv)?;
    create_file(&output.join("metrics.json"), &json)?;
    create_file(&output.join("COMPLETE"), b"clotho.grouped_evaluation.v1\n")?;
    println!(
        "Wrote {} out-of-fold predictions; MAE={:.6}, RMSE={:.6}",
        pred.len(),
        m.mae,
        m.rmse
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(2);
    }
}

fn threshold_option(opts: &HashMap<String, String>) -> Result<f64> {
    let t = floating_option(opts, "--threshold", "0.5")?;
    if !t.is_finite() || !(0.0..=1.0).contains(&t) {
        return Err("threshold must be finite and between 0 and 1".into());
    }
    Ok(t)
}
fn binary_json(m: &BinaryMetrics) -> serde_json::Value {
    serde_json::json!({"accuracy":m.accuracy,"balanced_accuracy":m.balanced_accuracy,"precision":m.precision,"recall":m.recall,"f1":m.f1,"log_loss":m.log_loss,"brier":m.brier,"roc_auc":m.roc_auc,"n_positive":m.n_positive,"n_negative":m.n_negative,"tp":m.tp,"fp":m.fp,"tn":m.tn,"fn":m.fn_})
}
struct GroupContext<'a> {
    name: &'a str,
    values: &'a [String],
}
fn evaluate_binary(
    output: &Path,
    mut artifact: Artifact,
    x: &SourceRows,
    y: &[f64],
    group_context: GroupContext<'_>,
    folds: &[clotho_core::evaluation::Fold],
    threshold: f64,
) -> Result<()> {
    let group = group_context.name;
    let groups = group_context.values;
    let mut pred = vec![0.0; y.len()];
    let mut assigned = vec![false; y.len()];
    let mut fold_ids = vec![0; y.len()];
    let mut fold_metrics = Vec::new();
    for (i, fold) in folds.iter().enumerate() {
        artifact.set_rows(x.select(&fold.train_indices));
        artifact.training_y = fold.train_indices.iter().map(|&j| y[j]).collect();
        let model = artifact.fit()?;
        let tx = x.select(&fold.test_indices);
        let ty: Vec<_> = fold.test_indices.iter().map(|&j| y[j]).collect();
        let p = model.predict(&tx)?;
        let metrics = binary_metrics(&ty, &p, threshold)?;
        fold_metrics.push(serde_json::json!({"fold":i,"n_train":fold.train_indices.len(),"n_test":fold.test_indices.len(),"encoded_feature_count":model.feature_count(),"metrics":binary_json(&metrics)}));
        for (&j, &value) in fold.test_indices.iter().zip(&p) {
            if assigned[j] {
                return Err("Internal duplicate held-out assignment".into());
            }
            pred[j] = value;
            assigned[j] = true;
            fold_ids[j] = i;
        }
    }
    if assigned.iter().any(|a| !*a) {
        return Err("Internal incomplete held-out assignment".into());
    }
    let metrics = binary_metrics(y, &pred, threshold)?;
    let mut group_rows: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, g) in groups.iter().enumerate() {
        group_rows.entry(g.as_str()).or_default().push(i);
    }
    let mut group_metrics = Vec::new();
    let mut group_losses = Vec::new();
    let mut group_accuracies = Vec::new();
    let mut balanced = Vec::new();
    for (group, indices) in &group_rows {
        let gy: Vec<_> = indices.iter().map(|&i| y[i]).collect();
        let gp: Vec<_> = indices.iter().map(|&i| pred[i]).collect();
        let m = binary_metrics(&gy, &gp, threshold)?;
        group_losses.push(m.log_loss);
        group_accuracies.push(m.accuracy);
        if let Some(v) = m.balanced_accuracy {
            balanced.push(v);
        }
        group_metrics.push(
            serde_json::json!({"group":group,"n_rows":indices.len(),"metrics":binary_json(&m)}),
        );
    }
    let zeros = vec![0.0; group_rows.len()];
    let mean_loss = regression_metrics(&zeros, &group_losses)?.mae;
    let mean_accuracy = regression_metrics(&zeros, &group_accuracies)?.mae;
    let mean_balanced = if balanced.is_empty() {
        None
    } else {
        Some(regression_metrics(&vec![0.0; balanced.len()], &balanced)?.mae)
    };
    let report = serde_json::json!({"schema_version":"clotho.grouped_binary_evaluation.v1","preprocess":artifact.preprocessing_mode(),"categorical_features":artifact.categorical_features,"group":group,"model":artifact.model,"features":artifact.features,"target":artifact.target,"n_rows":y.len(),"n_groups":group_rows.len(),"n_folds":folds.len(),"alpha":artifact.alpha,"threshold":threshold,"positive_label":1,"selection":"fixed hyperparameters and threshold; no tuning","split":"largest groups first; least-loaded fold; lexical tie break; not class stratified","pooled_row_weighted":binary_json(&metrics),"equal_group_weighted":{"mean_group_log_loss":mean_loss,"mean_group_accuracy":mean_accuracy,"mean_defined_group_balanced_accuracy":mean_balanced,"balanced_accuracy_group_denominator":balanced.len()},"folds":fold_metrics,"groups":group_metrics});
    let mut w = csv::Writer::from_writer(Vec::new());
    w.write_record([
        "row_index",
        "fold",
        "target",
        "positive_probability",
        "predicted_label",
    ])?;
    for i in 0..y.len() {
        w.write_record([
            i.to_string(),
            fold_ids[i].to_string(),
            y[i].to_string(),
            pred[i].to_string(),
            usize::from(pred[i] >= threshold).to_string(),
        ])?;
    }
    let csv = w.into_inner()?;
    let json = serde_json::to_vec_pretty(&report)?;
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(output)?;
    create_file(&output.join("predictions.csv"), &csv)?;
    create_file(&output.join("metrics.json"), &json)?;
    create_file(
        &output.join("COMPLETE"),
        b"clotho.grouped_binary_evaluation.v1\n",
    )?;
    println!(
        "Wrote {} held-out binary probabilities; log loss={:.6}, Brier={:.6}",
        y.len(),
        metrics.log_loss,
        metrics.brier
    );
    Ok(())
}

fn candidate_json(candidate: &RegressionCandidate) -> serde_json::Value {
    match candidate {
        RegressionCandidate::Mean => serde_json::json!({"model":"mean"}),
        RegressionCandidate::Ridge { alpha } => serde_json::json!({"model":"ridge","alpha":alpha}),
        RegressionCandidate::Knn { k } => serde_json::json!({"model":"knn","k":k}),
    }
}
fn compare_regression(output: &Path, data: &Table, opts: &HashMap<String, String>) -> Result<()> {
    let features: Vec<String> = required(opts, "--features")?
        .split(',')
        .map(|s| s.trim().to_owned())
        .collect();
    let target = required(opts, "--target")?;
    let group = required(opts, "--group")?;
    validate_features(&features, target, Some(group))?;
    let mut candidates = Vec::new();
    for token in required(opts, "--candidates")?.split(',').map(str::trim) {
        let candidate = if token == "mean" {
            RegressionCandidate::Mean
        } else if let Some(alpha) = token.strip_prefix("ridge:") {
            RegressionCandidate::Ridge {
                alpha: binary64_option(alpha, "ridge candidate alpha")?,
            }
        } else if let Some(k) = token.strip_prefix("knn:") {
            RegressionCandidate::Knn {
                k: k.parse().map_err(|_| "Invalid kNN candidate k")?,
            }
        } else {
            return Err("Candidates must be mean, ridge:ALPHA or knn:K".into());
        };
        candidates.push(candidate);
    }
    let x = data.numeric(&features)?;
    let y = data.target(target)?;
    let groups = data.groups(group)?;
    let outer = number(opts, "--outer-folds", "5")?;
    let inner = number(opts, "--inner-folds", "3")?;
    let max_fits = number(opts, "--max-fits", "200")?;
    let report = nested_grouped_regression(&x, &y, &groups, outer, inner, &candidates, max_fits)?;
    let mut fold_ids = vec![0; y.len()];
    let mut folds = Vec::new();
    for (i, fold) in report.outer_folds.iter().enumerate() {
        for &row in &fold.test_indices {
            fold_ids[row] = i;
        }
        let scores:Vec<_>=fold.inner_candidate_scores.iter().map(|score|{
            let failure=score.failure.as_ref().map(|f|serde_json::json!({"inner_fold":f.inner_fold_index,"stage":format!("{:?}",f.stage),"error":f.error.to_string()}));
            serde_json::json!({"candidate_index":score.candidate_index,"pooled_inner_rmse":score.pooled_rmse,"failure":failure,"attempted_fits":score.fit_count})
        }).collect();
        let truth: Vec<_> = fold.test_indices.iter().map(|&j| y[j]).collect();
        let pred: Vec<_> = fold
            .test_indices
            .iter()
            .map(|&j| report.out_of_fold_predictions[j])
            .collect();
        let m = regression_metrics(&truth, &pred)?;
        folds.push(serde_json::json!({"outer_fold":i,"n_train":fold.train_indices.len(),"n_test":fold.test_indices.len(),"selected_candidate_index":fold.selected_candidate_index,"selected_candidate":candidate_json(&candidates[fold.selected_candidate_index]),"inner_candidate_scores":scores,"attempted_fits":fold.fit_count,"outer_metrics":{"mae":m.mae,"rmse":m.rmse,"r2":m.r2}}));
    }
    let m = &report.pooled_metrics;
    let manifest = serde_json::json!({"schema_version":"clotho.nested_regression.v1","features":features,"target":target,"group":group,"n_rows":y.len(),"n_groups":groups.iter().collect::<HashSet<_>>().len(),"outer_folds":outer,"inner_folds":inner,"candidates":candidates.iter().map(candidate_json).collect::<Vec<_>>(),"selection":"pooled inner out-of-fold RMSE; exact ties first candidate","preprocessing":"strict numeric; scaling fitted independently by each estimator","split":"deterministic group-disjoint largest-first","max_fits":max_fits,"planned_fits":report.planned_fit_count,"attempted_fits":report.fit_count,"pooled_outer_metrics":{"mae":m.mae,"rmse":m.rmse,"r2":m.r2},"folds":folds});
    let mut w = csv::Writer::from_writer(Vec::new());
    w.write_record(["row_index", "outer_fold", "target", "prediction"])?;
    for i in 0..y.len() {
        w.write_record([
            i.to_string(),
            fold_ids[i].to_string(),
            y[i].to_string(),
            report.out_of_fold_predictions[i].to_string(),
        ])?;
    }
    let csv = w.into_inner()?;
    let json = serde_json::to_vec_pretty(&manifest)?;
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(output)?;
    create_file(&output.join("predictions.csv"), &csv)?;
    create_file(&output.join("selection.json"), &json)?;
    create_file(&output.join("COMPLETE"), b"clotho.nested_regression.v1\n")?;
    println!(
        "Wrote {} nested held-out predictions; {} of {} planned fits attempted",
        y.len(),
        report.fit_count,
        report.planned_fit_count
    );
    Ok(())
}
