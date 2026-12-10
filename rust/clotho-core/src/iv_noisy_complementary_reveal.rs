//! Sharp complementary reveals with hard additive read errors on one immutable
//! trace. See docs/IV_NOISY_COMPLEMENTARY_REVEAL.md. No stochastic assumptions.
pub use crate::iv_complementary_reveal::{FirstChoice, Fraction, Key};
use crate::{
    iv_forest_rational::Rat as R, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};

type World = [R; 6]; // q,t,u,v,eA,eB
type Line = [R; 3]; // a*t + b*q <= d

fn n(i: i64) -> R {
    R::from_i64(i)
}
fn neg(x: &R) -> R {
    n(0).sub(x)
}
fn half() -> R {
    n(1).div(&n(2))
}
fn read([p, d]: Fraction) -> Result<R, &'static str> {
    if d <= 0 {
        Err("fraction denominator must be positive")
    } else {
        Ok(n(p).div(&n(d)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorMode {
    /// One unknown e is added to both A and B.
    Common,
    /// Any (eA,eB) in the full closed box is allowed; not a probability claim.
    Separate,
}

pub struct Certificate {
    pub width_cf: Exact,
    pub reports_cf: Vec<Exact>,
    pub low_qtuveaeb_cf: [Exact; 6],
    pub high_qtuveaeb_cf: [Exact; 6],
}
pub struct Menu {
    pub fixed: Vec<([Key; 2], Certificate)>,
    pub best_fixed: Vec<[Key; 2]>,
    pub best_fixed_width_cf: Exact,
    pub adaptive: Certificate,
}
pub struct Model {
    k: R,
    h: R,
    mode: ErrorMode,
}
impl Model {
    pub fn new(
        drift: Fraction,
        error_halfwidth: Fraction,
        mode: ErrorMode,
    ) -> Result<Self, &'static str> {
        let (k, h) = (read(drift)?, read(error_halfwidth)?);
        if h < n(0) {
            return Err("error halfwidth must be nonnegative");
        }
        Ok(Self { k, h, mode })
    }
    fn observe(&self, w: &World, key: Key) -> R {
        match key {
            Key::T => w[1].clone(),
            Key::A => w[0].add(&self.k.mul(&w[1])).add(&w[2]).add(&w[4]),
            Key::B => w[0].add(&self.k.mul(&w[1])).add(&w[3]).add(&w[5]),
        }
    }
    fn cert(&self, keys: &[Key], lo: &World, hi: &World) -> Certificate {
        Certificate {
            width_cf: cf(&hi[0].sub(&lo[0])),
            reports_cf: keys.iter().map(|&k| cf(&self.observe(lo, k))).collect(),
            low_qtuveaeb_cf: std::array::from_fn(|i| cf(&lo[i])),
            high_qtuveaeb_cf: std::array::from_fn(|i| cf(&hi[i])),
        }
    }
    // Convexly mix the entire high world, not its target alone. The report
    // is affine, so all selected keys remain indistinguishable after clipping.
    fn cap_cert(&self, keys: &[Key], lo: World, hi: World) -> (R, Certificate) {
        let width = hi[0].sub(&lo[0]);
        if width <= n(2) {
            return (width, self.cert(keys, &lo, &hi));
        }
        let r = n(2).div(&width);
        let hi = std::array::from_fn(|i| lo[i].add(&r.mul(&hi[i].sub(&lo[i]))));
        (n(2), self.cert(keys, &lo, &hi))
    }
    fn pair(&self, keys: [Key; 2]) -> (R, Certificate) {
        use Key::*;
        let world = |q, t, u, v| [n(q), n(t), n(u), n(v), n(0), n(0)];
        let (lo, hi) = match keys {
            [T, T] => (world(0, 0, 0, 0), world(2, 0, 0, 0)),
            [T, A] | [A, T] | [A, A] => (world(0, 1, 1, 0), world(2, 1, -1, 0)),
            [T, B] | [B, T] | [B, B] => (world(0, 0, 0, 1), world(2, 0, 0, -1)),
            [A, B] | [B, A] => {
                let (mut lo, mut hi) = if self.k < n(0) {
                    (world(0, 0, 0, 1), world(0, 1, -1, 0))
                } else {
                    (world(0, 1, 1, 0), world(0, 0, 0, -1))
                };
                lo[4] = self.h.clone();
                lo[5] = self.h.clone();
                hi[4] = neg(&self.h);
                hi[5] = neg(&self.h);
                hi[0] = self.observe(&lo, A).sub(&self.observe(&hi, A));
                (lo, hi)
            }
        };
        self.cap_cert(&keys, lo, hi)
    }
    pub fn plan(&self) -> Menu {
        use Key::*;
        let pairs = [[T, T], [T, A], [T, B], [A, A], [A, B], [B, B]];
        let fixed: Vec<_> = pairs.iter().map(|&p| (p, self.pair(p))).collect();
        let best = fixed.iter().map(|(_, x)| &x.0).min().unwrap().clone();
        let best_fixed = fixed
            .iter()
            .filter_map(|(p, x)| (x.0 == best).then_some(*p))
            .collect();
        // This pair agrees on ALL three keys. It defeats every deterministic
        // two-reveal tree, even a tree that starts with A or B rather than T.
        let lo = [n(0), half(), half(), half(), self.h.clone(), self.h.clone()];
        let hi = [
            n(1).add(&n(2).mul(&self.h)),
            half(),
            neg(&half()),
            neg(&half()),
            neg(&self.h),
            neg(&self.h),
        ];
        Menu {
            fixed: fixed.into_iter().map(|(p, (_, c))| (p, c)).collect(),
            best_fixed,
            best_fixed_width_cf: cf(&best),
            adaptive: self.cap_cert(&[T, A, B], lo, hi).1,
        }
    }

    pub fn adaptive_after_t(&self, first: Fraction) -> Result<Option<FirstChoice>, &'static str> {
        let t = read(first)?;
        if t < n(0) || t > n(1) {
            return Ok(None);
        }
        let s = n(1).sub(&t);
        let wa = n(2).min(n(2).mul(&t.add(&self.h)));
        let wb = n(2).min(n(2).mul(&s.add(&self.h)));
        let best = wa.clone().min(wb.clone());
        let mut minimizers = Vec::new();
        if best == n(2) {
            minimizers.push(Key::T);
        }
        if best == wa {
            minimizers.push(Key::A);
        }
        if best == wb {
            minimizers.push(Key::B);
        }
        Ok(Some(FirstChoice {
            selected: if t <= s { Key::A } else { Key::B },
            minimizers,
            width_cf: cf(&best),
        }))
    }

    /// Project one or two registered reports (not latent noise-free values).
    /// Repeating a key reveals the same original value, including its error.
    pub fn condition(
        &self,
        observations: &[(Key, Fraction)],
    ) -> Result<Option<Certificate>, &'static str> {
        if observations.is_empty() || observations.len() > 2 {
            return Err("one or two registered reveals required");
        }
        let mut lines: Vec<Line> = vec![
            [n(-1), n(0), n(0)],
            [n(1), n(0), n(1)],
            [n(0), n(-1), n(0)],
            [n(0), n(1), n(2)],
        ];
        let mut seen: [Option<R>; 3] = [None, None, None];
        let key_index = |k| match k {
            Key::T => 0,
            Key::A => 1,
            Key::B => 2,
        };
        for &(key, frac) in observations {
            let y = read(frac)?;
            let idx = key_index(key);
            if let Some(z) = &seen[idx] {
                if z != &y {
                    return Ok(None);
                }
                continue;
            }
            match key {
                Key::T => lines.extend([[n(1), n(0), y.clone()], [n(-1), n(0), neg(&y)]]),
                Key::A => lines.extend([
                    [self.k.sub(&n(1)), n(1), y.add(&self.h)],
                    [neg(&self.k.add(&n(1))), n(-1), self.h.sub(&y)],
                ]),
                Key::B => lines.extend([
                    [self.k.add(&n(1)), n(1), y.add(&n(1)).add(&self.h)],
                    [neg(&self.k.sub(&n(1))), n(-1), n(1).add(&self.h).sub(&y)],
                ]),
            }
            seen[idx] = Some(y);
        }
        if let (ErrorMode::Common, Some(a), Some(b)) = (self.mode, &seen[1], &seen[2]) {
            // For common e, residual intervals about a-base and b-base must
            // intersect each other as well as [-h,h]. Their radii sum to 1.
            if a.sub(b) > n(1) || b.sub(a) > n(1) {
                return Ok(None);
            }
        }
        let mut corners = Vec::new();
        for (i, l) in lines.iter().enumerate() {
            for m in &lines[..i] {
                let det = l[0].mul(&m[1]).sub(&m[0].mul(&l[1]));
                if det == n(0) {
                    continue;
                }
                let t = l[2].mul(&m[1]).sub(&m[2].mul(&l[1])).div(&det);
                let q = l[0].mul(&m[2]).sub(&m[0].mul(&l[2])).div(&det);
                if lines
                    .iter()
                    .all(|r| r[0].mul(&t).add(&r[1].mul(&q)) <= r[2])
                {
                    corners.push((q, t));
                }
            }
        }
        let Some(low)=corners.iter().min() else {return Ok(None);};
        let high = corners.iter().max().unwrap();
        let world = |(q, t): &(R, R)| {
            let base = q.add(&self.k.mul(t));
            let ra = seen[1].as_ref().map(|a| a.sub(&base));
            let rb = seen[2].as_ref().map(|b| b.sub(&base));
            // Pick the lower endpoint of the feasible error interval(s).
            let floor = |r: &Option<R>, s: &R| r.as_ref().map(|x| x.sub(s).max(neg(&self.h)));
            let ea = floor(&ra, t);
            let eb = floor(&rb, &n(1).sub(t));
            let (ea, eb) = match self.mode {
                ErrorMode::Common => {
                    let e = ea.into_iter().chain(eb).max().unwrap_or_else(|| n(0));
                    (e.clone(), e)
                }
                ErrorMode::Separate => (ea.unwrap_or_else(|| n(0)), eb.unwrap_or_else(|| n(0))),
            };
            let u = ra.map_or_else(|| n(0), |r| r.sub(&ea));
            let v = rb.map_or_else(|| n(0), |r| r.sub(&eb));
            [q.clone(), t.clone(), u, v, ea, eb]
        };
        let keys: Vec<_> = observations.iter().map(|(key, _)| *key).collect();
        Ok(Some(self.cert(&keys, &world(low), &world(high))))
    }
}
