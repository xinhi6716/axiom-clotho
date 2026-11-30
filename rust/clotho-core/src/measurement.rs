//! Exact composite-identity joins for measurement features and separately
//! supplied training endpoints. No model fitting or inferred/missing labels.
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceFeatures {
    pub identity: Vec<String>,
    pub values: Vec<f64>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Partition {
    Train,
    Predict,
}
#[derive(Clone, Debug)]
pub struct DevicePartition {
    pub identity: Vec<String>,
    pub partition: Partition,
}
#[derive(Clone, Debug)]
pub struct TrainingEndpoint {
    pub identity: Vec<String>,
    pub target: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedRow {
    pub identity: Vec<String>,
    pub group: Vec<String>,
    pub values: Vec<f64>,
    pub target: Option<f64>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedMeasurements {
    pub training: Vec<PreparedRow>,
    pub prediction: Vec<PreparedRow>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinError {
    ResourceLimit,
    InvalidIdentity,
    DuplicateIdentity,
    InvalidFeatures,
    InvalidEndpoint,
    PartitionMismatch,
    EndpointMismatch,
    EmptyPartition,
    GroupOverlap,
    InvalidGrouping,
}
impl fmt::Display for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Measurement join rejected: {:?}", self)
    }
}
impl std::error::Error for JoinError {}
fn valid_id(key: &[String], width: usize) -> bool {
    key.len() == width && key.iter().all(|s| valid_id_part(s))
}

fn valid_id_part(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if s.is_ascii() {
        // ASCII scalars and bytes agree in length. Among non-control
        // ASCII bytes, only the space is trimmed by str::trim.
        bytes.len() <= 128
            && bytes[0] != b' '
            && bytes[bytes.len() - 1] != b' '
            && !bytes.iter().any(u8::is_ascii_control)
    } else {
        s.trim() == s && s.chars().count() <= 128 && !s.chars().any(char::is_control)
    }
}
enum OrderedRoster<'a, T> {
    Borrowed(&'a [T], bool),
    Indexed(BTreeMap<&'a [String], &'a T>),
}

enum RosterIter<'i, 'a, T> {
    Borrowed(std::slice::Iter<'a, T>),
    Reversed(std::iter::Rev<std::slice::Iter<'a, T>>),
    Indexed(std::collections::btree_map::Values<'i, &'a [String], &'a T>),
}

impl<'a, T> Iterator for RosterIter<'_, 'a, T> {
    type Item = &'a T;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Borrowed(rows) => rows.next(),
            Self::Reversed(rows) => rows.next(),
            Self::Indexed(rows) => rows.next().copied(),
        }
    }
}

impl<'a, T> OrderedRoster<'a, T> {
    fn iter(&self) -> RosterIter<'_, 'a, T> {
        match self {
            Self::Borrowed(rows, false) => RosterIter::Borrowed(rows.iter()),
            Self::Borrowed(rows, true) => RosterIter::Reversed(rows.iter().rev()),
            Self::Indexed(rows) => RosterIter::Indexed(rows.values()),
        }
    }
}

fn checked_roster<'a, T>(
    rows: &'a [T],
    key: impl Fn(&T) -> &[String],
    check: impl Fn(&T) -> Result<(), JoinError>,
) -> Result<OrderedRoster<'a, T>, JoinError> {
    let descending = rows.first().map(&key) > rows.last().map(&key);
    if rows.windows(2).all(|w| {
        if descending { key(&w[0]) > key(&w[1]) } else { key(&w[0]) < key(&w[1]) }
    }) {
        for row in rows {
            check(row)?;
        }
        Ok(OrderedRoster::Borrowed(rows, descending))
    } else {
        let mut index = BTreeMap::new();
        for row in rows {
            // Validate and check duplicates in arrival order. Doing all the
            // value checks before indexing would change error precedence.
            check(row)?;
            if index.insert(key(row), row).is_some() {
                return Err(JoinError::DuplicateIdentity);
            }
        }
        Ok(OrderedRoster::Indexed(index))
    }
}

/// Output order is canonical lexicographic composite identity order within each
/// partition. `group_prefix` uses exact tuple components, never delimiter joins.
/// No acquisition, blinding, causal independence or source authenticity is
/// established by these identity checks. Caller supplies physically valid keys.
pub fn prepare_measurements(
    features: &[DeviceFeatures],
    partitions: &[DevicePartition],
    endpoints: &[TrainingEndpoint],
    group_prefix: usize,
) -> Result<PreparedMeasurements, JoinError> {
    if features.is_empty()
        || features.len() > 20000
        || partitions.len() > 20000
        || endpoints.len() > 20000
    {
        return Err(JoinError::ResourceLimit);
    }
    let width = features[0].identity.len();
    if width == 0 || width > 6 || group_prefix == 0 || group_prefix > width {
        return Err(JoinError::InvalidGrouping);
    }
    let n_features = features[0].values.len();
    if n_features == 0 || n_features > 100 {
        return Err(JoinError::InvalidFeatures);
    }
    // Strictly ordered tuple keys prove uniqueness without building trees.
    // Independently unordered rosters retain the original ordered index.
    let by_feature = checked_roster(features, |row| &row.identity, |row| {
        if !valid_id(&row.identity, width) {
            return Err(JoinError::InvalidIdentity);
        }
        if row.values.len() != n_features || row.values.iter().any(|v| !v.is_finite()) {
            return Err(JoinError::InvalidFeatures);
        }
        Ok(())
    })?;
    join_measurements(
        &by_feature,
        |row| &row.identity,
        |row| row.values.clone(),
        partitions,
        endpoints,
        width,
        group_prefix,
    )
}

fn join_measurements<T>(
    by_feature: &OrderedRoster<'_, T>,
    identity: impl Fn(&T) -> &[String],
    values: impl Fn(&T) -> Vec<f64>,
    partitions: &[DevicePartition],
    endpoints: &[TrainingEndpoint],
    width: usize,
    group_prefix: usize,
) -> Result<PreparedMeasurements, JoinError> {
    let by_partition = checked_roster(partitions, |row| &row.identity, |row| {
        if !valid_id(&row.identity, width) {
            return Err(JoinError::InvalidIdentity);
        }
        Ok(())
    })?;
    let mut feature_keys = by_feature.iter().map(&identity);
    let mut train_count = 0;
    let mut group_overlap = false;
    let mut previous = None;
    for row in by_partition.iter() {
        if feature_keys.next() != Some(row.identity.as_slice()) {
            return Err(JoinError::PartitionMismatch);
        }
        train_count += usize::from(row.partition == Partition::Train);
        // Exact tuple prefixes are contiguous in canonical key order.
        // Keep walking after an overlap: roster mismatch has precedence.
        let prefix = &row.identity[..group_prefix];
        if let Some((last_prefix, last_partition)) = previous {
            group_overlap |= last_partition != row.partition && last_prefix == prefix;
        }
        previous = Some((prefix, row.partition));
    }
    if feature_keys.next().is_some() {
        return Err(JoinError::PartitionMismatch);
    }
    if train_count == 0 || train_count == partitions.len() {
        return Err(JoinError::EmptyPartition);
    }
    if group_overlap {
        return Err(JoinError::GroupOverlap);
    }
    let training_keys = || {
        by_partition.iter().filter_map(|row| {
            (row.partition == Partition::Train).then_some(row.identity.as_slice())
        })
    };
    let targets = checked_roster(endpoints, |row| &row.identity, |row| {
        if !valid_id(&row.identity, width) {
            return Err(JoinError::InvalidIdentity);
        }
        if !row.target.is_finite() {
            return Err(JoinError::InvalidEndpoint);
        }
        Ok(())
    })?;
    if targets.iter().map(|r| r.identity.as_slice()).ne(training_keys()) {
        return Err(JoinError::EndpointMismatch);
    }
    let mut training = Vec::with_capacity(train_count);
    let mut prediction = Vec::with_capacity(partitions.len() - train_count);
    // The validated targets contain exactly the ordered train subsequence.
    let mut target_rows = targets.iter();
    for (row, partition) in by_feature.iter().zip(by_partition.iter()) {
        let key = identity(row);
        debug_assert_eq!(key, partition.identity.as_slice());
        let target = match partition.partition {
            Partition::Train => {
                let target = target_rows.next().ok_or(JoinError::EndpointMismatch)?;
                debug_assert_eq!(key, target.identity.as_slice());
                Some(target.target)
            }
            Partition::Predict => None,
        };
        let prepared = PreparedRow {
            group: key[..group_prefix].to_vec(),
            values: values(row),
            target,
            identity: key.to_vec(),
        };
        match partition.partition {
            Partition::Train => training.push(prepared),
            Partition::Predict => prediction.push(prepared),
        }
    }
    debug_assert!(target_rows.next().is_none());
    Ok(PreparedMeasurements {
        training,
        prediction,
    })
}

/// One device's separately declared feature names and values.
#[derive(Clone, Debug, PartialEq)]
pub struct NamedDeviceFeatures {
    pub identity: Vec<String>,
    pub values: Vec<(String, f64)>,
}

/// Align every row to the caller's frozen feature order before identity joining.
/// A name match does not establish units, measurement meaning or provenance.
pub fn prepare_named_measurements(
    feature_order: &[String],
    features: &[NamedDeviceFeatures],
    partitions: &[DevicePartition],
    endpoints: &[TrainingEndpoint],
    group_prefix: usize,
) -> Result<PreparedMeasurements, JoinError> {
    if features.is_empty()
        || features.len() > 20000
        || partitions.len() > 20000
        || endpoints.len() > 20000
    {
        return Err(JoinError::ResourceLimit);
    }
    let width = feature_order.len();
    if width == 0 || width > 100 {
        return Err(JoinError::InvalidFeatures);
    }
    let mut positions = HashMap::with_capacity(width);
    for (i, name) in feature_order.iter().enumerate() {
        if !valid_id(std::slice::from_ref(name), 1) || positions.insert(name.as_str(), i).is_some()
        {
            return Err(JoinError::InvalidFeatures);
        }
    }
    let identity_width = features[0].identity.len();
    if identity_width == 0
        || identity_width > 6
        || group_prefix == 0
        || group_prefix > identity_width
    {
        return Err(JoinError::InvalidGrouping);
    }
    struct AlignedNamed<'a> {
        identity: &'a [String],
        values: Cell<Vec<f64>>,
    }

    let mut aligned = Vec::with_capacity(features.len());
    for row in features {
        if !valid_id(&row.identity, identity_width) {
            return Err(JoinError::InvalidIdentity);
        }
        if row.values.len() != width {
            return Err(JoinError::InvalidFeatures);
        }
        let mut values = vec![0.0; width];
        let mut assigned = 0_u128;
        for (declared, (name, value)) in row.values.iter().enumerate() {
            // An exact match to an already validated frozen name needs no
            // per-row text validation; matching the position avoids a lookup.
            let i = if name == &feature_order[declared] {
                declared
            } else {
                *positions.get(name.as_str()).ok_or(JoinError::InvalidFeatures)?
            };
            let bit = 1_u128 << i; // width is capped at 100 above.
            if !value.is_finite() || assigned & bit != 0 {
                return Err(JoinError::InvalidFeatures);
            }
            assigned |= bit;
            values[i] = *value;
        }
        // Exactly width distinct assignments into width slots cover all slots.
        aligned.push(AlignedNamed {
            identity: &row.identity,
            values: Cell::new(values),
        });
    }
    // Until all named rows pass validation, do not report a duplicate key.
    // The positional join must do its own value checks, but these aligned
    // inputs are already checked. After the rosters are matched, each row
    // is emitted exactly once; transfer the owned aligned values to it.
    let by_feature = checked_roster(&aligned, |row| row.identity, |_| Ok(()))?;
    join_measurements(
        &by_feature,
        |row| row.identity,
        |row| row.values.take(),
        partitions,
        endpoints,
        identity_width,
        group_prefix,
    )
}

#[cfg(test)]
mod identity_tests {
    use super::*;

    #[test]
    fn ascii_and_unicode_identity_parts_match_original_scalar_rule() {
        let reference = |s: &str| !s.is_empty()
            && s.trim() == s
            && s.chars().count() <= 128
            && !s.chars().any(char::is_control);
        for c in (0..=255).filter_map(char::from_u32).chain([
            '\u{202f}', '\u{3000}', '\u{200b}', '\u{1f680}', '晶',
        ]) {
            for s in [c.to_string(), format!("{c}x"), format!("x{c}"), format!("x{c}x")] {
                assert_eq!(valid_id_part(&s), reference(&s), "{s:?}");
            }
        }
        for length in [0, 127, 128, 129] {
            for scalar in ['A', '晶', '\u{1f680}'] {
                let s = scalar.to_string().repeat(length);
                assert_eq!(valid_id_part(&s), reference(&s));
            }
        }
    }
}
