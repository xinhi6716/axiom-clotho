use clotho_core::measurement::*;
fn key(l: &str, d: &str) -> Vec<String> {
    vec![l.into(), "W".into(), d.into()]
}
fn fixture() -> (
    Vec<DeviceFeatures>,
    Vec<DevicePartition>,
    Vec<TrainingEndpoint>,
) {
    (
        vec![
            DeviceFeatures {
                identity: key("B", "D"),
                values: vec![2.0],
            },
            DeviceFeatures {
                identity: key("A", "D"),
                values: vec![1.0],
            },
        ],
        vec![
            DevicePartition {
                identity: key("A", "D"),
                partition: Partition::Train,
            },
            DevicePartition {
                identity: key("B", "D"),
                partition: Partition::Predict,
            },
        ],
        vec![TrainingEndpoint {
            identity: key("A", "D"),
            target: 3.0,
        }],
    )
}
#[test]
fn exact_join_and_future_target_absence() {
    let (f, p, t) = fixture();
    let r = prepare_measurements(&f, &p, &t, 1).unwrap();
    assert_eq!(r.training[0].identity, key("A", "D"));
    assert_eq!(r.training[0].values, vec![1.0]);
    assert_eq!(r.training[0].target, Some(3.0));
    assert_eq!(r.prediction[0].target, None);
}
#[test]
fn row_permutations_are_invariant() {
    let (mut f, mut p, t) = fixture();
    let a = prepare_measurements(&f, &p, &t, 1).unwrap();
    f.reverse();
    p.reverse();
    assert_eq!(a, prepare_measurements(&f, &p, &t, 1).unwrap());
}
#[test]
fn future_endpoints_forbidden() {
    let (f, p, mut t) = fixture();
    t.push(TrainingEndpoint {
        identity: key("B", "D"),
        target: 7.0,
    });
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::EndpointMismatch
    );
}
#[test]
fn missing_endpoint_forbidden() {
    let (f, p, _) = fixture();
    assert_eq!(
        prepare_measurements(&f, &p, &[], 1).unwrap_err(),
        JoinError::EndpointMismatch
    );
}
#[test]
fn orphan_partition_forbidden() {
    let (f, mut p, t) = fixture();
    p[1].identity = key("C", "D");
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::PartitionMismatch
    );
}
#[test]
fn duplicate_sources_forbidden() {
    let (mut f, p, t) = fixture();
    f.push(f[0].clone());
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::DuplicateIdentity
    );
    let (f, mut p, t) = fixture();
    p.push(p[0].clone());
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::DuplicateIdentity
    );
    let (f, p, mut t) = fixture();
    t.push(t[0].clone());
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::DuplicateIdentity
    );
}
#[test]
fn physical_group_overlap_forbidden() {
    let (mut f, mut p, t) = fixture();
    f[0].identity = key("A", "D2");
    p[1].identity = key("A", "D2");
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::GroupOverlap
    );
    assert!(prepare_measurements(&f, &p, &t, 3).is_ok());
}
#[test]
fn exact_tuple_not_delimiter_concatenation() {
    let (mut f, mut p, mut t) = fixture();
    let a = vec!["A|B".into(), "C".into(), "D".into()];
    let b = vec!["A".into(), "B|C".into(), "D".into()];
    f[1].identity = a.clone();
    p[0].identity = a.clone();
    t[0].identity = a;
    f[0].identity = b.clone();
    p[1].identity = b;
    assert!(prepare_measurements(&f, &p, &t, 2).is_ok());
}
#[test]
fn nonfinite_features_and_targets_fail() {
    let (mut f, p, t) = fixture();
    f[0].values[0] = f64::NAN;
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::InvalidFeatures
    );
    let (f, p, mut t) = fixture();
    t[0].target = f64::INFINITY;
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::InvalidEndpoint
    );
}
#[test]
fn identity_width_and_padding_fail() {
    let (mut f, p, t) = fixture();
    f[0].identity.push("extra".into());
    assert!(prepare_measurements(&f, &p, &t, 1).is_err());
    let (mut f, p, t) = fixture();
    f[0].identity[0] = " secret ".into();
    let e = prepare_measurements(&f, &p, &t, 1).unwrap_err();
    assert_eq!(e, JoinError::InvalidIdentity);
    assert!(!e.to_string().contains("secret"));
}
#[test]
fn missing_partition_or_empty_cohort_fail() {
    let (f, mut p, t) = fixture();
    p.pop();
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::PartitionMismatch
    );
    assert_eq!(
        prepare_measurements(&[], &[], &[], 1).unwrap_err(),
        JoinError::ResourceLimit
    );
}
#[test]
fn ragged_feature_matrix_rejected() {
    let (mut f, p, t) = fixture();
    f[0].values.push(2.0);
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::InvalidFeatures
    );
}
#[test]
fn canonical_order_is_invariant_with_multiple_rows_per_partition() {
    let (mut f, mut p, mut t) = fixture();
    for (lot, device, partition, target) in [
        ("A", "D0", Partition::Train, Some(8.0)),
        ("B", "D0", Partition::Predict, None),
    ] {
        f.push(DeviceFeatures {
            identity: key(lot, device),
            values: vec![4.0],
        });
        p.push(DevicePartition {
            identity: key(lot, device),
            partition,
        });
        if let Some(target) = target {
            t.push(TrainingEndpoint {
                identity: key(lot, device),
                target,
            });
        }
    }
    let expected = prepare_measurements(&f, &p, &t, 1).unwrap();
    assert_eq!(
        expected
            .training
            .iter()
            .map(|r| r.identity[2].as_str())
            .collect::<Vec<_>>(),
        vec!["D", "D0"]
    );
    assert_eq!(
        expected
            .prediction
            .iter()
            .map(|r| r.identity[2].as_str())
            .collect::<Vec<_>>(),
        vec!["D", "D0"]
    );
    f.reverse();
    p.reverse();
    t.reverse();
    assert_eq!(expected, prepare_measurements(&f, &p, &t, 1).unwrap());
}
#[test]
fn grouping_and_empty_partitions_are_rejected() {
    let (f, mut p, t) = fixture();
    for prefix in [0, 4, usize::MAX] {
        assert_eq!(
            prepare_measurements(&f, &p, &t, prefix).unwrap_err(),
            JoinError::InvalidGrouping
        );
    }
    p[1].partition = Partition::Train;
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::EmptyPartition
    );
    p[0].partition = Partition::Predict;
    p[1].partition = Partition::Predict;
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::EmptyPartition
    );
}
#[test]
fn padded_partition_and_endpoint_keys_are_never_normalized() {
    let (f, mut p, t) = fixture();
    p[0].identity[0] = " A".into();
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::InvalidIdentity
    );
    let (f, p, mut t) = fixture();
    t[0].identity[0] = "A ".into();
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::InvalidIdentity
    );
}
#[test]
fn unrelated_endpoint_cannot_substitute_for_missing_training_endpoint() {
    let (f, p, mut t) = fixture();
    t[0].identity = key("C", "D");
    assert_eq!(
        prepare_measurements(&f, &p, &t, 1).unwrap_err(),
        JoinError::EndpointMismatch
    );
}

#[test]
fn maximum_roster_keeps_composite_order_and_training_only_targets() {
    fn long_identity(i: usize) -> Vec<String> {
        vec![
            format!("{}{i:05}", "晶".repeat(123)),
            "軸".repeat(128),
            "量".repeat(128),
            "測".repeat(128),
            "晶".repeat(128),
            "片".repeat(128),
        ]
    }

    let features: Vec<_> = (0..20_000)
        .rev()
        .map(|i| DeviceFeatures {
            identity: long_identity(i),
            values: vec![i as f64],
        })
        .collect();
    let partitions: Vec<_> = (0..20_000)
        .map(|i| DevicePartition {
            identity: long_identity(i),
            partition: if i % 2 == 0 {
                Partition::Train
            } else {
                Partition::Predict
            },
        })
        .collect();
    let mut endpoints: Vec<_> = (0..20_000)
        .rev()
        .step_by(2)
        .map(|i| TrainingEndpoint {
            identity: long_identity(i - 1),
            target: -((i - 1) as f64),
        })
        .collect();

    let result = prepare_measurements(&features, &partitions, &endpoints, 2).unwrap();
    assert_eq!(
        (result.training.len(), result.prediction.len()),
        (10_000, 10_000)
    );
    for (i, (train, predict)) in result.training.iter().zip(&result.prediction).enumerate() {
        for (row, index, expected_target) in [
            (train, 2 * i, Some(-((2 * i) as f64))),
            (predict, 2 * i + 1, None),
        ] {
            assert_eq!(row.identity, partitions[index].identity);
            assert_eq!(row.group, partitions[index].identity[..2]);
            assert_eq!(row.values, [index as f64]);
            assert_eq!(row.target, expected_target);
        }
    }

    // No length-only substitution when a held-out key replaces a training key.
    endpoints[0].identity = long_identity(19_999);
    assert_eq!(
        prepare_measurements(&features, &partitions, &endpoints, 2).unwrap_err(),
        JoinError::EndpointMismatch
    );
}

#[test]
fn named_join_aligns_permuted_features_and_fails_closed_on_equal_width_alias() {
    let (_, p, t) = fixture();
    let schema = ["voltage".into(), "current".into()];
    let mut rows = vec![
        NamedDeviceFeatures {
            identity: key("A", "D"),
            values: vec![("voltage".into(), 1.0), ("current".into(), 2.0)],
        },
        NamedDeviceFeatures {
            identity: key("B", "D"),
            values: vec![("current".into(), -0.0), ("voltage".into(), 4.0)],
        },
    ];
    let result = prepare_named_measurements(&schema, &rows, &p, &t, 1).unwrap();
    assert_eq!(result.training[0].values, vec![1.0, 2.0]);
    assert_eq!(result.prediction[0].values, vec![4.0, 0.0]);
    assert!(result.prediction[0].values[1].is_sign_negative());
    assert_eq!(result.prediction[0].target, None);
    for wrong in ["current", "private-unknown"] {
        rows[1].values[1].0 = wrong.into();
        let error = prepare_named_measurements(&schema, &rows, &p, &t, 1).unwrap_err();
        assert_eq!(error, JoinError::InvalidFeatures);
        assert!(!error.to_string().contains(wrong));
    }
}

#[test]
fn named_join_checks_declared_schema_measurements_and_endpoint_scope() {
    let (_, p, mut t) = fixture();
    let schema = ["voltage".into(), "current".into()];
    let row = |lot| NamedDeviceFeatures {
        identity: key(lot, "D"),
        values: vec![("voltage".into(), 1.0), ("current".into(), 2.0)],
    };
    let rows = [row("A"), row("B")];
    assert_eq!(
        prepare_named_measurements(&["voltage".into(), "voltage".into()], &rows, &p, &t, 1)
            .unwrap_err(),
        JoinError::InvalidFeatures
    );
    let mut incomplete = rows.clone();
    incomplete[1].values.pop();
    assert_eq!(
        prepare_named_measurements(&schema, &incomplete, &p, &t, 1).unwrap_err(),
        JoinError::InvalidFeatures
    );
    let mut nonfinite = rows.clone();
    nonfinite[1].values[0].1 = f64::NAN;
    assert_eq!(
        prepare_named_measurements(&schema, &nonfinite, &p, &t, 1).unwrap_err(),
        JoinError::InvalidFeatures
    );
    t.push(TrainingEndpoint {
        identity: key("B", "D"),
        target: 7.0,
    });
    assert_eq!(
        prepare_named_measurements(&schema, &rows, &p, &t, 1).unwrap_err(),
        JoinError::EndpointMismatch
    );
}

#[test]
fn interleaved_partitions_and_exact_prefixes_keep_targets_bound_to_training_keys() {
    let identities = [
        vec!["a".into(), "b:c".into(), "3".into()],
        vec!["a:b".into(), "c".into(), "2".into()],
        vec!["b".into(), "c".into(), "1".into()],
        vec!["a:b".into(), "c".into(), "0".into()],
        vec!["b".into(), "c".into(), "9".into()],
    ];
    let features: Vec<_> = identities.iter().enumerate().map(|(i, identity)| DeviceFeatures {
        identity: identity.clone(),
        values: vec![i as f64],
    }).collect();
    let mut partitions: Vec<_> = [2, 4, 0, 1, 3].into_iter().map(|i| DevicePartition {
        identity: identities[i].clone(),
        partition: if i == 1 || i == 3 { Partition::Predict } else { Partition::Train },
    }).collect();
    let mut endpoints: Vec<_> = [4, 0, 2].into_iter().map(|i| TrainingEndpoint {
        identity: identities[i].clone(), target: i as f64 * 2.0,
    }).collect();
    let prepared = prepare_measurements(&features, &partitions, &endpoints, 2).unwrap();
    assert_eq!(prepared.training.iter().map(|r| r.target).collect::<Vec<_>>(), [
        Some(0.0), Some(4.0), Some(8.0),
    ]);
    assert_eq!(prepared.prediction.iter().map(|r| (r.values[0],r.target)).collect::<Vec<_>>(), [
        (3.0, None), (1.0, None),
    ]);
    // Any transition within one prefix is a group overlap, and it is checked
    // before endpoints (including a deliberately nonfinite one).
    partitions[3].partition = Partition::Train;
    endpoints[0].target = f64::INFINITY;
    assert_eq!(
        prepare_measurements(&features, &partitions, &endpoints, 2),
        Err(JoinError::GroupOverlap),
    );
}

#[test]
fn named_slot_tracking_preserves_wide_reordering_and_exact_zero() {
    let (features, partitions, endpoints) = fixture();
    let feature_order: Vec<_> = (0..100).map(|i| format!("f{i:03}")).collect();
    let mut named: Vec<_> = features.into_iter().map(|r| NamedDeviceFeatures {
        identity: r.identity,
        values: feature_order.iter().enumerate().rev().map(|(i, name)| {
            (name.clone(), if i == 64 { -0.0 } else { i as f64 })
        }).collect(),
    }).collect();
    let got = prepare_named_measurements(&feature_order, &named, &partitions, &endpoints, 1).unwrap();
    for row in got.training.iter().chain(&got.prediction) {
        assert_eq!(row.values[63], 63.0);
        assert_eq!(row.values[64].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(row.values[99], 99.0);
    }
    named[0].values[0].0 = feature_order[5].clone();
    assert_eq!(
        prepare_named_measurements(&feature_order, &named, &partitions, &endpoints, 1),
        Err(JoinError::InvalidFeatures)
    );
}

#[test]
fn ordered_rosters_and_indexed_fallback_keep_duplicate_precedence() {
    let (mut features, partitions, endpoints) = fixture();
    features.reverse();
    let ordered = prepare_measurements(&features, &partitions, &endpoints, 1).unwrap();
    features.reverse();
    assert_eq!(
        prepare_measurements(&features, &partitions, &endpoints, 1),
        Ok(ordered)
    );

    // Invalid values on the duplicate row precede the duplicate itself.
    let mut repeated = features[0].clone();
    repeated.values[0] = f64::NAN;
    features.push(repeated);
    assert_eq!(
        prepare_measurements(&features, &partitions, &endpoints, 1),
        Err(JoinError::InvalidFeatures)
    );

    // A later bad row must not mask an earlier duplicate.
    let last = features.len() - 1;
    features[last].values[0] = 0.0;
    let mut invalid = features[0].clone();
    invalid.identity[0] = " invalid".into();
    features.push(invalid);
    assert_eq!(
        prepare_measurements(&features, &partitions, &endpoints, 1),
        Err(JoinError::DuplicateIdentity)
    );
}

#[test]
fn named_join_matches_positional_output_for_independently_ordered_rosters() {
    let schema: Vec<_> = ["v", "i", "t"].into_iter().map(String::from).collect();
    let check = |rows: &[PreparedRow]| {
        rows.iter().map(|r| {
            (
                r.identity.clone(),
                r.group.clone(),
                r.values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                r.target.map(f64::to_bits),
            )
        }).collect::<Vec<_>>()
    };
    for count in [2, 9, 31, 128] {
        let identity = |i| vec![if i % 2 == 0 { "批次甲" } else { "批次乙" }.into(), format!("D{i:05}")];
        let values = |i| vec![if i % 3 == 0 { -0.0 } else { 0.0 }, i as f64, f64::from_bits(1)];
        let positional: Vec<_> = (0..count).map(|i| DeviceFeatures {
            identity: identity(i),
            values: values(i),
        }).collect();
        let mut named: Vec<_> = (0..count).map(|i| NamedDeviceFeatures {
            identity: identity(i),
            values: schema.iter().cloned().zip(values(i)).collect(),
        }).collect();
        for (i, row) in named.iter_mut().enumerate() {
            row.values.rotate_left(i % schema.len());
        }
        let mut partitions: Vec<_> = (0..count).rev().map(|i| DevicePartition {
            identity: identity(i),
            partition: if i % 2 == 0 { Partition::Train } else { Partition::Predict },
        }).collect();
        let mut endpoints: Vec<_> = (0..count).step_by(2).map(|i| TrainingEndpoint {
            identity: identity(i),
            target: -(i as f64),
        }).collect();
        for shift in 0..count {
            named.rotate_left(shift);
            partitions.rotate_right((shift + 1) % count);
            let endpoint_count = endpoints.len();
            endpoints.rotate_right(shift % endpoint_count);
            let actual = prepare_named_measurements(&schema, &named, &partitions, &endpoints, 1)
                .unwrap();
            let reference = prepare_measurements(&positional, &partitions, &endpoints, 1).unwrap();
            assert_eq!(check(&actual.training), check(&reference.training));
            assert_eq!(check(&actual.prediction), check(&reference.prediction));
        }
    }
}

#[test]
fn named_join_preserves_validation_before_duplicate_and_cross_roster_errors() {
    let (features, mut partitions, mut endpoints) = fixture();
    let schema = vec!["feature".into()];
    let mut named: Vec<_> = features.into_iter().map(|r| NamedDeviceFeatures {
        identity: r.identity,
        values: vec![("feature".into(), r.values[0])],
    }).collect();
    named.push(named[0].clone());
    let mut invalid = named[1].clone();
    invalid.values[0].1 = f64::INFINITY;
    named.push(invalid);
    assert_eq!(
        prepare_named_measurements(&schema, &named, &partitions, &endpoints, 1),
        Err(JoinError::InvalidFeatures),
    );
    named[3].identity[0] = " bad".into();
    assert_eq!(
        prepare_named_measurements(&schema, &named, &partitions, &endpoints, 1),
        Err(JoinError::InvalidIdentity),
    );
    named.pop();
    partitions[0].identity[0] = " bad".into();
    endpoints[0].target = f64::NAN;
    assert_eq!(
        prepare_named_measurements(&schema, &named, &partitions, &endpoints, 1),
        Err(JoinError::DuplicateIdentity),
    );
    named.pop();
    assert_eq!(
        prepare_named_measurements(&schema, &named, &partitions, &endpoints, 1),
        Err(JoinError::InvalidIdentity),
    );
}

#[test]
fn partition_mismatch_outranks_earlier_group_overlap_in_both_join_paths() {
    let rows = [key("A", "1"), key("A", "2"), key("B", "3")];
    let features = rows.iter().map(|identity| DeviceFeatures {
        identity: identity.clone(), values: vec![1.0],
    }).collect::<Vec<_>>();
    let order = vec!["x".to_string()];
    let named = rows.iter().map(|identity| NamedDeviceFeatures {
        identity: identity.clone(), values: vec![("x".into(), 1.0)],
    }).collect::<Vec<_>>();
    let invalid = [TrainingEndpoint { identity: rows[0].clone(), target: f64::NAN }];
    let mut parts = rows.iter().enumerate().map(|(i, identity)| DevicePartition {
        identity: identity.clone(),
        partition: if i == 1 { Partition::Predict } else { Partition::Train },
    }).collect::<Vec<_>>();
    for variant in 0..4 {
        let mut candidate = parts.clone();
        match variant {
            0 => { candidate.pop(); }
            1 => candidate[2].identity = key("C", "3"),
            2 => candidate.push(DevicePartition {
                identity: key("C", "4"), partition: Partition::Train,
            }),
            _ => candidate.swap(0, 2),
        }
        let expected = Err(if variant == 3 { JoinError::GroupOverlap }
                           else { JoinError::PartitionMismatch });
        assert_eq!(prepare_measurements(&features, &candidate, &invalid, 1), expected);
        assert_eq!(prepare_named_measurements(&order, &named, &candidate, &invalid, 1), expected);
    }
    parts[1].partition = Partition::Train;
    assert_eq!(prepare_measurements(&features, &parts, &invalid, 1),
               Err(JoinError::EmptyPartition));
    assert_eq!(prepare_named_measurements(&order, &named, &parts, &invalid, 1),
               Err(JoinError::EmptyPartition));
}
