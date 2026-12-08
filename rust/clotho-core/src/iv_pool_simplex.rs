//! Minimize a three-component RPS stacking objective over the simplex.
//! The active sets are the complete triangle, its three edges and vertices.
//! This is a numerical solution of an analytic quadratic, not an exact
//! arithmetic certificate. The caller supplies cross-fitted forecasts.

/// Minimize `w' gram w - 2 linear' w` for nonnegative weights summing to one.
pub fn solve_pool_simplex(gram: [[f64; 3]; 3], linear: [f64; 3]) -> Result<[f64; 3], String> {
    let mut scale: f64 = 0.0;
    for x in gram.iter().flatten().chain(&linear) {
        if !x.is_finite() {
            return Err("Pool quadratic contains a nonfinite coefficient".into());
        }
        scale = scale.max(x.abs());
    }
    if scale == 0.0 {
        return Ok([1.0, 0.0, 0.0]);
    }

    let mut g = gram.map(|r| r.map(|x| x / scale));
    let b = linear.map(|x| x / scale);
    for i in 0..3 {
        for j in 0..i {
            if (g[i][j] - g[j][i]).abs() > 32.0 * f64::EPSILON {
                return Err("Pool quadratic must have a symmetric Gram matrix".into());
            }
            let avg = 0.5 * (g[i][j] + g[j][i]);
            g[i][j] = avg;
            g[j][i] = avg;
        }
    }
    // Parameterize using weights of components 1 and 2; drop the constant
    // from the objective to avoid obscuring tiny gains by a large offset.
    let h = |i: usize, j: usize| (g[i][j] - g[i][0]) - (g[0][j] - g[0][0]);
    let a = h(1, 1);
    let d = h(2, 2);
    let c = 0.5 * (h(1, 2) + h(2, 1));
    let u = (b[1] - b[0]) - (g[1][0] - g[0][0]);
    let v = (b[2] - b[0]) - (g[2][0] - g[0][0]);
    let mut best = [1.0, 0.0, 0.0];
    let mut best_obj = 0.0;
    let mut try_candidate = |mut x: f64, mut y: f64| {
        // Accept candidates at most a few ULPs outside the active boundary
        // due to roundoff, but only score projected feasible weights.
        let tol = 8.0 * f64::EPSILON;
        if !x.is_finite() || !y.is_finite() || x < -tol || y < -tol || x + y > 1.0 + tol {
            return;
        }
        x = x.clamp(0.0, 1.0);
        y = y.clamp(0.0, 1.0 - x);
        let w = [(1.0 - x) - y, x, y];
        let score = x.mul_add(a.mul_add(x, c.mul_add(y, -2.0 * u)),
            y * c.mul_add(x, d.mul_add(y, -2.0 * v)));
        // Candidates are evaluated vertices first: exact ties retain a
        // vertex ahead of an edge, then an edge ahead of an interior fit.
        if score < best_obj {
            best = w;
            best_obj = score;
        }
    };

    try_candidate(1.0, 0.0);
    try_candidate(0.0, 1.0);
    if a > 0.0 {
        try_candidate(u / a, 0.0);
    }
    if d > 0.0 {
        try_candidate(0.0, v / d);
    }
    // On w0=0, express w2=t and w1=1-t.
    let edge = (a - c) + (d - c);
    if edge > 0.0 {
        let t = ((v - u) + (a - c)) / edge;
        try_candidate(1.0 - t, t);
    }

    // A positive definite Hessian can have an isolated interior minimum.
    // Eliminate using the larger diagonal as pivot to avoid division by a
    // tiny first pivot; an exactly flat singular direction already has a
    // minimizer on the boundary.
    if a >= d && a > 0.0 {
        let r = c / a;
        let schur = (-r).mul_add(c, d);
        if schur > 0.0 {
            let y = (-r).mul_add(u, v) / schur;
            try_candidate((-c).mul_add(y, u) / a, y);
        }
    } else if d > 0.0 {
        let r = c / d;
        let schur = (-r).mul_add(c, a);
        if schur > 0.0 {
            let x = (-r).mul_add(v, u) / schur;
            try_candidate(x, (-c).mul_add(x, v) / d);
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(y: [f64; 3], x: [f64; 3]) {
        assert!(y.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((y.iter().sum::<f64>() - 1.0).abs() < 3e-16, "{y:?}");
        for i in 0..3 {
            assert!((y[i] - x[i]).abs() < 2e-13, "{y:?} != {x:?}");
        }
    }

    #[test]
    fn covers_interiors_edges_and_vertices() {
        let g = [[1.0, 0., 0.], [0., 1.0, 0.], [0., 0., 1.0]];
        for (b, expect) in [
            ([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]),
            ([0.25, 0.75, -2.0], [0.25, 0.75, 0.0]),
            ([0.25, -2.0, 0.75], [0.25, 0.0, 0.75]),
            ([-2.0, 0.25, 0.75], [0.0, 0.25, 0.75]),
            ([0.0, 2.0, 0.0], [0.0, 1.0, 0.0]),
        ] {
            close(solve_pool_simplex(g, b).unwrap(), expect);
        }
    }

    #[test]
    fn flat_objective_and_duplicate_components_are_deterministic() {
        assert_eq!(solve_pool_simplex([[1.0; 3]; 3], [1.0; 3]).unwrap(), [1., 0., 0.]);
        let g = [[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]];
        close(solve_pool_simplex(g, [0.25, 0.25, 0.75]).unwrap(), [0.25, 0.0, 0.75]);
    }

    #[test]
    fn finite_rescalings_and_invalid_inputs() {
        for s in [1e-310, 1e-200, 1.0, 1e250, f64::MAX] {
            let g = [[s, 0., 0.], [0., s, 0.], [0., 0., s]];
            close(solve_pool_simplex(g, [0.25 * s, 0.25 * s, 0.5 * s]).unwrap(),
                [0.25, 0.25, 0.5]);
        }
        assert!(solve_pool_simplex([[f64::NAN; 3]; 3], [0.0; 3]).is_err());
        assert!(solve_pool_simplex([[0., 1., 0.], [0.; 3], [0.; 3]], [0.; 3]).is_err());
    }
}
