//! Test the ACTUAL two registered functionals, not each one independently.
//! A held knot is used once even if it enters both axes.
use super::{band, cf, clip, hull, n, neg, rat, Band, Exact, Line, Support, P};

pub struct Score {
    pub axis_compatible: [bool; 2],
    pub held_vertices_cf: Vec<[Exact; 2]>,
    pub overlap_point_cf: Option<[Exact; 2]>,
}
fn bounds(p: &[P], j: usize) -> P {
    [
        p.iter().map(|v| &v[j]).min().unwrap().clone(),
        p.iter().map(|v| &v[j]).max().unwrap().clone(),
    ]
}
fn sides(p: &[P]) -> Vec<Line> {
    // Axis bounds alone describe a point. For a segment also impose its
    // supporting line in both directions; parallel disjoint segments matter.
    let [xl, xh] = bounds(p, 0);
    let [yl, yh] = bounds(p, 1);
    let mut lines = vec![
        [n(1), n(0), neg(&xl)],
        [n(-1), n(0), xh],
        [n(0), n(1), neg(&yl)],
        [n(0), n(-1), yh],
    ];
    if p.len() > 1 {
        for i in 0..p.len() {
            let a = &p[i];
            let b = &p[(i + 1) % p.len()];
            let dx = b[0].sub(&a[0]);
            let dy = b[1].sub(&a[1]);
            lines.push([neg(&dy), dx.clone(), dy.mul(&a[0]).sub(&dx.mul(&a[1]))]);
        }
    }
    lines
}
impl Support {
    /// Uses only the matrix saved in this support. The caller verifies the
    /// identity and order of observations against the frozen issue and
    /// receipts; held boxes are independently attainable closed hard boxes.
    pub fn score_summaries(&self, held: &[Band]) -> Result<Score, &'static str> {
        if self.weights.len() != held.len() || !(2..=16).contains(&held.len()) {
            return Err("one held band for each registered weight row required");
        }
        // Successive Minkowski sums of closed line segments preserve the
        // coupling caused by the same D_i in two summaries. At most 2n vertices.
        let mut observed = vec![[n(0), n(0)]];
        for (w, d) in self.weights.iter().zip(held) {
            let w = [rat(w[0])?, rat(w[1])?];
            let d = band(*d)?;
            let mut corners = Vec::with_capacity(2 * observed.len());
            for old in &observed {
                for v in &d {
                    corners.push(std::array::from_fn(|j| old[j].add(&w[j].mul(v))));
                }
            }
            observed = hull(corners);
        }
        let axis_compatible = std::array::from_fn(|j| {
            let a = bounds(&self.points, j);
            let b = bounds(&observed, j);
            a[0] <= b[1] && b[0] <= a[1]
        });
        let mut common = if axis_compatible == [true, true] {
            self.points.clone()
        } else {
            vec![]
        };
        for line in sides(&observed) {
            if common.is_empty() {
                break;
            }
            common = clip(&common, &line);
        }
        let encode = |a: &P| std::array::from_fn(|j| cf(&a[j]));
        Ok(Score {
            axis_compatible,
            held_vertices_cf: observed.iter().map(encode).collect(),
            overlap_point_cf: common.first().map(encode),
        })
    }
}
