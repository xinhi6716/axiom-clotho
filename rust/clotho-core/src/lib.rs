//! Incremental Rust core: source diagnostics, mixed-feature preprocessing,
//! regression, binary classification and group-disjoint evaluation. The native
//! CLI uses these algorithms without Python; legacy workflows are not fully
//! migrated or replaced. See `docs/RUST_NATIVE_WORKFLOW.md`,
//! `docs/RUST_BINARY_AND_MIXED.md` and `docs/RUST_MIGRATION_STATUS.md`.
#![forbid(unsafe_code)]

pub mod evaluation;
pub mod input_support;
mod interval_width;
pub mod knn;
pub mod numeric_bytes;
pub mod regression;
pub mod iv_paired_reference_ridge;
pub mod iv_paired_reference_oof_blend;
pub mod iv_noisy_complementary_reveal;
pub mod iv_complementary_reveal;

pub mod iv_monotone_branch;
pub mod iv_secant_branch;
pub mod iv_common_error_pair;
pub mod iv_regime_union;
pub mod iv_read_ratio;
pub mod classification_metrics;
pub mod preprocessing;

pub mod classification;

pub mod selection;
pub mod iv_held_lot_transfer;
pub mod iv_held_lot_power;

pub mod fet;
pub mod iv_five_point_hankel;

pub mod measurement;
pub mod iv_paired_loop_area;
pub mod availability_contract;
pub mod iv_point_deadline;

pub mod rram;

pub mod saved_comparison;
mod saved_mae_lattice;

pub mod group_max_calibration;

pub mod group_max_intervals;

pub mod group_interval_diagnostics;

pub mod group_interval_comparison;

pub mod group_interval_strata;

pub mod repeat_transition;

pub mod repeat_persistence;

pub mod repeat_point_score;

pub mod repeat_macro_score;

pub mod iv_shape_basis;
pub mod iv_complete_grid_ridge;
pub mod iv_oof_basis_ridge;
pub mod iv_branch_residual_basis;
pub mod iv_complete_grid_gain_line;
pub mod iv_shared_curve_gain;
pub mod iv_curve_plane;
pub mod iv_finite_mode_curve;

pub mod iv_shape_map;

pub mod iv_shape_correction;

pub mod iv_signed_sinh_inference;

pub mod iv_first_hit_set;

pub mod iv_tube_rank;

pub mod iv_current_envelope;

pub mod iv_certificate_skill;

pub mod iv_local_spread;

pub mod iv_tube_compare;

pub mod iv_ordinal_tube;

pub mod iv_hurdle_anchors;

pub mod iv_hurdle_kernel;

pub mod iv_hurdle_predict;

pub mod iv_hurdle_scores;

pub mod iv_pool_rps;

pub mod iv_pool_simplex;
pub mod iv_owner_robust_blend;

pub mod iv_pool_predict;

pub mod iv_pool_folds;

pub mod iv_read_plan;

pub mod iv_read_projection;

pub mod iv_read_calibration;

pub mod iv_read_parameterization;

pub mod iv_read_point_ridge;

pub mod iv_read_point_median;

pub mod iv_geometry_fixed;

pub mod iv_geometry_exponent;

pub mod iv_geometry_model;

pub mod iv_shared_scale_ratio;

pub mod iv_shared_scale_first;

pub mod iv_shared_scale_joint;

pub mod iv_shared_scale_support;

pub mod iv_scale_discrepancy_first;

pub mod iv_scale_discrepancy_joint;

pub mod iv_scale_discrepancy_audit;

pub mod iv_scale_discrepancy_model;

pub mod iv_waveform_gain_knot;

pub mod iv_waveform_gain_join;

pub mod iv_waveform_gain_score;

pub mod iv_geometry_residual;

pub mod iv_geometry_smooth;

pub mod iv_geometry_endpoint_audit;

pub mod iv_geometry_residual_model;

pub mod iv_geometry_log_affine;

pub mod iv_geometry_periarea;

pub mod iv_geometry_families;

pub mod iv_geometry_family_decision;

pub mod iv_geometry_log_band;

pub mod iv_factorial_geometry;

pub mod iv_factorial_additive;

pub mod iv_factorial_curve;

pub mod iv_factorial_morphology;

pub mod iv_factorial_score;

pub mod iv_monotone_inverse;

pub mod iv_effective_geometry;

pub mod iv_inverse_series_support;

pub mod iv_inverse_series_audit;

pub mod iv_inverse_series_project;

pub mod iv_interval_partition;

pub mod iv_rect_offset_domain;

pub mod iv_inverse_offset_search;

pub mod iv_inverse_forward_envelope;

pub mod iv_inverse_offset_forward;

pub mod iv_sampled_first_attainment;

pub mod iv_shared_leaf_curve;

pub mod iv_shared_leaf_events;

pub mod iv_inverse_offset_trajectory;

pub mod iv_offset_common_resistance;

pub mod iv_offset_coupon_condition;

pub mod iv_offset_coupon_design;

pub mod iv_inverse_offset_coupon;

pub mod iv_offset_coupon_contrast;

pub mod iv_offset_abba_observation;

pub mod iv_inverse_offset_pair;

pub mod iv_inverse_density_probe;

pub mod iv_port_crossover;

pub mod iv_affine_coupon_projection;
pub mod iv_island_edge_layout;
pub mod iv_island_triple_layout;
pub mod iv_island_triple_forecast;
pub mod iv_island_edge_invariant;
pub mod iv_cross_bias_edge;
pub mod iv_shared_lead_count_envelope;
pub mod iv_shared_lead_pair_design;
pub mod iv_shared_lead_heterogeneous;
pub mod iv_shared_lead_tree;
pub mod iv_shared_lead_tree_audit;
pub mod iv_shared_lead_tree_box;
pub mod iv_shared_lead_tree_box_two;
pub(crate) mod iv_forest_rational;
pub mod iv_shared_lead_forest_fixed;
pub mod iv_shared_lead_forest_slab;
pub(crate) mod iv_forest_quadratic;
pub mod iv_shared_lead_forest_anchor;
pub mod iv_reciprocal_three_port;
pub mod iv_joint_crossover_centroid;

pub mod iv_crossover_target_plan;

pub mod iv_inverse_noisy_probe;

pub mod iv_weighted_port_crossover;

pub mod iv_port_triplet_drift;

pub mod iv_timed_crossover_plan;

pub mod iv_crossover_voltage_admission;
pub mod iv_reciprocal_five_port;
pub mod iv_reciprocal_algebraic_port;
pub mod iv_reciprocal_idle_transfer;
pub mod iv_shared_lead_forest_joint;
pub mod iv_reciprocal_multiquadratic;
pub mod iv_reciprocal_loaded_idle;
pub mod iv_reciprocal_four_port;
pub mod iv_fourth_square_fixed_current;
pub mod iv_fourth_square_sparse_density;
pub mod iv_fourth_square_cubic;
pub mod iv_fourth_square_state_crossover;
pub mod iv_fourth_square_cubic_registered;
pub mod iv_fourth_square_curvature_box;
pub mod iv_fourth_square_paired_density;
pub mod iv_square_five_smooth;
pub mod iv_square_peano_lead;
pub mod iv_square_current_registration;
pub mod iv_square_contact_crowding;
pub mod iv_square_quotient_fit;
pub mod iv_square_short_spectrum;
pub mod iv_square_registered_port_iv;
pub mod iv_square_quotient_calibration;
pub mod iv_square_quotient_shrinkage;
pub mod iv_square_relative_contrast;
pub mod iv_square_short_uncertain;
pub mod iv_square_port_derivative;

pub mod iv_square_preheld_bridge;

pub mod iv_square_dc_independent_fourth;

pub mod iv_square_short_finite;

pub mod iv_square_density_transfer;

pub mod iv_square_lead_coupon;

pub mod iv_square_joint_exact_pair;

pub mod iv_square_lead_secants;

pub mod iv_square_joint_lead_outer;

pub mod iv_square_lead_shared_singleton;

pub mod iv_square_lead_current_sharing;

pub mod iv_square_joint_stable_lead;

pub mod iv_square_joint_exact_triplet;
pub mod iv_ragged_one_pole;
pub mod iv_equal_step_two_pole;
pub mod iv_reference_mode_observability;
pub mod iv_multi_reference_fifth;
pub mod iv_reference_pair_plan;
pub mod iv_asynchronous_transfer;
pub mod iv_monitor_transfer;
pub mod iv_drift_center;
pub mod iv_center_standard;
pub mod iv_signed_bow_inverse;
pub mod iv_mirror_standards;
pub mod iv_cubic_mirror_design;
pub mod iv_drift_reuse_challenge;
pub mod iv_repeat_drift;
pub mod iv_spacetime_standard_order;
pub mod iv_clockbox_standard_order;
pub mod iv_owner_mode_band;
pub mod iv_paired_current_horizon;
pub mod iv_fourth_odd_standard;
pub mod iv_cubic_reference_band;
pub mod iv_spacetime_clock_box;
pub mod iv_phase_mode_reference;
pub mod iv_clock_threshold;
pub mod iv_shared_origin_clock_bundle;
pub mod iv_continuous_clock_probe;
pub mod iv_censored_owner_rank;
pub mod iv_clockbox_reference_pair;
pub mod iv_clock_fiber_curve;
pub mod iv_spacetime_reference_band;
pub mod iv_spacetime_reference_pair;
pub mod iv_sparse_decaying_pole;
pub mod iv_banded_two_mode_reference;
pub mod iv_common_decay_contrast;
pub mod iv_fifth_c2;

pub mod iv_square_affine_terminal_envelope;

pub mod iv_square_lead_common_gain;

pub mod iv_square_joint_stable_triplet;

pub(crate) mod iv_terminal_cubic;
pub mod iv_square_folded_terminal;
pub mod iv_square_registered_strip;
pub mod iv_three_point_shared_offset;
pub mod iv_square_equal_total_gain;

pub(crate) mod iv_cubic_closed_support;
pub mod iv_square_registered_terminal;
pub mod iv_square_folded_voltage_band;
pub mod iv_square_held_standards_joint;
pub mod iv_square_four_read_terminal;
pub mod iv_four_read_discriminability;
pub mod iv_multiplicity_shape_free_graph;
pub mod iv_square_independent_strip_fixture;
pub mod iv_square_common_offset_joint;
pub mod iv_read_order_balance;
pub mod iv_square_shared_chord;
pub mod iv_square_shared_drift;
pub mod iv_square_conditional_chord;
pub mod iv_multiplicity_aperture_moments;
pub mod iv_square_raw_curvature_contrast;
pub mod iv_read_order_finite_aperture;

pub mod iv_multiplicity_held_raw_joint;
pub mod iv_short_bipolar_bank;
pub mod iv_swapped_reference;
pub mod iv_joint_raw_time_bridge;
pub mod iv_causal_last_anchor;
pub mod iv_forced_extremum_drift;
pub mod iv_short_clock_moments;
pub mod iv_range_aperture_contrast;
pub mod iv_bridge_time_transfer;
pub mod iv_registered_peak_envelope;
pub mod iv_opposite_peak_orders;
pub mod iv_multiplicity_robust_design;

pub mod iv_finite_reference_fusion;
pub mod iv_finite_reference_section;
pub mod iv_fusion_shared_nuisance;
pub mod iv_continuous_boxcar;
pub mod iv_fused_deadline;
pub mod iv_shared_nuisance_section;

pub mod iv_sealed_affine_fifth;
pub mod iv_boxed_affine_fifth;
pub mod iv_future_prefix_gate;
pub mod iv_affine_first_crossing;
pub mod iv_finite_adc_codebook;
pub mod iv_adaptive_buffered_fusion;

pub mod iv_joint_forecast_calibration;
pub mod iv_forecast_opportunity_score;
pub mod iv_pinned_forecast_adc;
pub mod iv_curvature_span_plan;
pub mod iv_pinned_adc_menu;
pub mod iv_pinned_adc_reference;
pub mod iv_paired_service_support;
pub mod iv_history_fixture_contrast;
pub mod iv_paired_affine_history;
pub mod iv_two_point_shared_drift;
pub mod iv_curvature_aperture_bank;
pub mod iv_curvature_aperture;
pub mod iv_discrete_peano;
pub mod iv_discrete_peano_score;
pub mod iv_discrete_peano_contrast;
pub mod iv_discrete_peano_contrast_score;
pub mod iv_mixed_peano;
pub mod iv_mixed_peano_contrast;
pub mod iv_discrete_peano_bank;
pub mod iv_two_point_curvature;
pub mod iv_two_point_rate_box;
pub mod iv_two_point_rate_linked;
pub mod iv_equal_step_one_pole;
pub mod iv_two_point_rate_curvature;
pub mod iv_three_point_curvature;
pub mod iv_three_point_error_box;
pub mod iv_calibration_bonferroni;
pub mod iv_calibrated_forecast;
pub mod iv_forecast_adc_threshold;
pub mod iv_shared_nuisance_adc;

pub mod iv_two_point_report_plane;

pub mod iv_three_point_curvature_algebraic;

pub mod iv_reference_gain_contrast;
pub mod iv_paired_forecast_loss;
pub mod iv_shared_offset_loss;
pub mod iv_shared_plane_loss;
pub mod iv_shared_plane_square;
pub mod iv_minimax_regret_blend;
pub mod iv_minimax_curve_center;
pub mod iv_terminal_work;
pub mod iv_work_charge;
pub mod iv_work_charge_modes;
pub mod iv_accel_reference_order;
pub mod iv_drift_reference_order;
pub mod iv_affine_gain_target;
pub mod iv_calibrated_summary_region;
pub mod iv_shared_affine_curve;
pub mod iv_multivoltage_shared_gain;
