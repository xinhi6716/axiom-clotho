//! Match measured electrode geometry to four declared area/perimeter cells.
//!
//! Areas are in square micrometres and perimeters in micrometres. Bounds
//! are closed absolute tolerances on each measured coordinate independently,
//! not confidence intervals or evidence for a current mechanism. The caller
//! supplies measured coordinates, not lateral dimensions inferred from current.

/// Independent area and perimeter measurements for one physical geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeometryPoint {
    pub area_um2: f64,
    pub perimeter_um: f64,
}

/// The caller fixes both coordinate grids and tolerances before matching cells.
/// On each axis low and high bands must be *strictly* disjoint: a shared
/// endpoint would give an ambiguous label. Only positive physical measurements
/// are admissible; no nearest-neighbour rounding or out-of-band clipping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FactorialGeometry {
    pub areas_um2: [f64; 2],
    pub perimeters_um: [f64; 2],
    pub area_tol_um2: f64,
    pub perimeter_tol_um: f64,
}

// Decide target <= exact(a + b) for nonnegative finite f64 arguments. If
// the rounded sum equals target it may have rounded *up* from below target;
// FastTwoSum recovers the rounding residue with the larger operand first.
fn within_sum(target: f64, a: f64, b: f64) -> bool {
    let (large, small) = if a >= b { (a, b) } else { (b, a) };
    let sum = large + small;
    if target != sum {
        return target < sum;
    }
    small - (sum - large) >= 0.
}

fn axis_valid(level: [f64; 2], tolerance: f64) -> bool {
    let [low, high] = level;
    if !(low.is_finite() && low > 0. && high.is_finite() && high > low
        && tolerance.is_finite() && tolerance >= 0.) {
        return false;
    }
    // Doubling a finite binary number is exact unless it overflows; a
    // doubled tolerance beyond the finite range cannot fit between centers.
    let twice = tolerance * 2.;
    twice.is_finite() && !within_sum(high, low, twice)
}

fn axis_cell(levels: [f64; 2], tolerance: f64, observed: f64) -> Option<usize> {
    if !observed.is_finite() || observed <= 0. {
        return None;
    }
    levels.iter().position(|&v| {
        within_sum(v.max(observed), v.min(observed), tolerance)
    })
}

impl FactorialGeometry {
    /// Validate two increasing positive centers and disjoint closed bands
    /// for each labeled coordinate. A zero tolerance means exact matching.
    pub fn validate(&self) -> Result<(), String> {
        if !axis_valid(self.areas_um2, self.area_tol_um2) {
            return Err("Area levels must be positive, finite and strictly separated by their two absolute tolerances".into());
        }
        if !axis_valid(self.perimeters_um, self.perimeter_tol_um) {
            return Err("Perimeter levels must be positive, finite and strictly separated by their two absolute tolerances".into());
        }
        Ok(())
    }

    /// Canonical order: 0 = low/low, 1 = low/high, 2 = high/low,
    /// 3 = high/high (area/perimeter). Unknown cells are errors.
    pub fn cell(&self, p: GeometryPoint) -> Result<usize, String> {
        self.validate()?;
        let a = axis_cell(self.areas_um2, self.area_tol_um2, p.area_um2)
            .ok_or("Measured area is nonpositive, nonfinite, or outside both declared bands")?;
        let b = axis_cell(self.perimeters_um, self.perimeter_tol_um, p.perimeter_um)
            .ok_or("Measured perimeter is nonpositive, nonfinite, or outside both declared bands")?;
        Ok(2 * a + b)
    }

    /// Verify exactly four labels and measured coordinates together, then
    /// return the input position for each canonical cell. Do not infer the
    /// expected label from the measurement when auditing a declared layout.
    pub fn roster(&self, labeled: &[(usize, GeometryPoint)]) -> Result<[usize; 4], String> {
        self.validate()?;
        if labeled.len() != 4 {
            return Err("A complete geometry roster must declare exactly four cells".into());
        }
        let mut out = [usize::MAX; 4];
        for (position, &(label, p)) in labeled.iter().enumerate() {
            let measured = self.cell(p)?;
            if label != measured {
                return Err("Declared factorial label does not match its measured area and perimeter".into());
            }
            if out[measured] != usize::MAX {
                return Err("Duplicate factorial cell in geometry roster".into());
            }
            out[measured] = position;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> FactorialGeometry {
        FactorialGeometry {
            areas_um2: [84.,100.], perimeters_um: [40.,50.],
            area_tol_um2: 0.5, perimeter_tol_um: 0.125,
        }
    }
    fn g(a: f64, p: f64) -> GeometryPoint { GeometryPoint { area_um2:a, perimeter_um:p } }

    #[test]
    fn canonical_measured_roster_is_order_invariant() {
        let grid = grid();
        let cells = [g(83.5,40.125), g(84.5,49.875), g(99.5,39.875), g(100.5,50.125)];
        let mut permutations = 0;
        for a in 0..4 { for b in 0..4 { for c in 0..4 { for d in 0..4 {
            let perm = [a,b,c,d];
            if perm.iter().enumerate().any(|(i,v)| perm[..i].contains(v)) { continue; }
            let rows = perm.map(|i| (i, cells[i]));
            let normalized = grid.roster(&rows).unwrap().map(|i| rows[i].1);
            assert_eq!(normalized, cells);
            permutations += 1;
        }}}}
        assert_eq!(permutations,24);
    }

    #[test]
    fn axes_are_labeled_and_one_ulp_outside_is_not_a_match() {
        let design = grid();
        assert_eq!(design.cell(g(84.5,40.125)).unwrap(),0);
        assert!(design.cell(g(f64::from_bits(84.5_f64.to_bits()+1),40.)).is_err());
        assert!(design.cell(g(84., f64::from_bits(40.125_f64.to_bits()+1))).is_err());
        assert!(design.cell(g(84.,40.25)).is_err()); // do not reuse area tolerance
        assert!(design.cell(g(40.,84.)).is_err());
        let mut touching = design;
        touching.area_tol_um2=8.;
        assert!(touching.validate().is_err());
        touching.area_tol_um2=f64::from_bits(8.0_f64.to_bits()-1);
        assert!(touching.validate().is_ok());
        let exact=FactorialGeometry{area_tol_um2:0.,perimeter_tol_um:0.,..design};
        assert_eq!(exact.cell(g(100.,50.)).unwrap(),3);
        assert!(exact.cell(g(100.,f64::from_bits(50.0_f64.to_bits()+1))).is_err());
    }

    #[test]
    fn detects_swapped_labels_and_missing_or_duplicate_corners() {
        let design=grid();
        let rows=[(0,g(84.,40.)),(1,g(84.,50.)),(2,g(100.,40.)),(3,g(100.,50.))];
        assert!(design.roster(&rows[..3]).is_err());
        let mut bad=rows;
        bad[1].0=2; bad[2].0=1;
        assert!(design.roster(&bad).is_err());
        bad=rows; bad[3]=rows[1];
        assert!(design.roster(&bad).is_err());
        bad=rows; bad[0].0=usize::MAX;
        assert!(design.roster(&bad).is_err());
    }

    #[test]
    fn comparison_uses_the_exact_binary_inputs_on_tolerance_boundaries() {
        let u=2_f64.powi(53);
        // Actual distance = 2^53 + 1 but binary64 subtraction rounds to 2^53.
        let g1=FactorialGeometry{areas_um2:[1.,4.*u],area_tol_um2:u,..grid()};
        assert_eq!((u+2.)-1.,u);
        assert!(g1.cell(g(u+2.,40.)).is_err());
        // Conversely, actual separation exceeds twice the tolerance even
        // though a rounded difference would suggest that the bands touch.
        let g2=FactorialGeometry{areas_um2:[1.,u+2.],area_tol_um2:u/2.,..grid()};
        assert!(g2.validate().is_ok());
        let sub=f64::from_bits(1);
        let g3=FactorialGeometry{areas_um2:[sub,4.*sub],area_tol_um2:sub,..grid()};
        assert_eq!(g3.cell(g(2.*sub,40.)).unwrap(),0);
        assert_eq!(g3.cell(g(3.*sub,40.)).unwrap(),2);
        let g4=FactorialGeometry{areas_um2:[1.,f64::MAX],area_tol_um2:f64::MAX,..grid()};
        assert!(g4.validate().is_err());
    }

    #[test]
    fn nonfinite_nonphysical_and_reversed_values_are_rejected() {
        let design=grid();
        for x in [0.,-0.,-1.,f64::NAN,f64::INFINITY,f64::NEG_INFINITY] {
            assert!(design.cell(g(x,40.)).is_err());
            assert!(design.cell(g(84.,x)).is_err());
            assert!(FactorialGeometry{areas_um2:[x,100.],..design}.validate().is_err());
        }
        for tol in [-1.,f64::NAN,f64::INFINITY] {
            assert!(FactorialGeometry{perimeter_tol_um:tol,..design}.validate().is_err());
        }
        for pair in [[50.,40.],[40.,40.],[40.,f64::NAN]] {
            assert!(FactorialGeometry{perimeters_um:pair,..design}.validate().is_err());
        }
    }
}
