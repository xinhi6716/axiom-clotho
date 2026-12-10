//! Exact optimal recovery from an equal-cost menu, without a mandatory first reveal.
//! These are offline masks on one fixed world, not physical actions. See
//! docs/IV_COMPLEMENTARY_REVEAL.md for the family, sharpness proof and boundaries.
use crate::{
    iv_forest_rational::Rat, iv_short_clock_moments::Exact, iv_square_joint_exact_triplet::cf,
};

type R = Rat;
pub type Fraction = [i64; 2];
type W = [R; 4]; // q,t,u,v
type Line = [R; 3]; // a*t + b*q <= d
fn n(i: i64) -> R {
    R::from_i64(i)
}
fn neg(x: &R) -> R {
    n(0).sub(x)
}
fn read([p, d]: Fraction) -> Result<R, &'static str> {
    if d <= 0 {
        return Err("fraction denominator must be positive");
    }
    Ok(n(p).div(&n(d)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    T,
    A,
    B,
}
impl Key {
    pub fn label(self) -> &'static str {
        match self {
            Self::T => "T",
            Self::A => "A",
            Self::B => "B",
        }
    }
    pub fn named(s: &str) -> Option<Self> {
        match s {
            "T" => Some(Self::T),
            "A" => Some(Self::A),
            "B" => Some(Self::B),
            _ => None,
        }
    }
}
pub struct Certificate {
    pub width_cf: Exact,
    pub reports_cf: Vec<Exact>,
    pub low_qtuv_cf: [Exact; 4],
    pub high_qtuv_cf: [Exact; 4],
}
pub struct Menu {
    pub fixed: Vec<([Key; 2], Certificate)>,
    pub best_fixed: Vec<[Key; 2]>,
    pub best_fixed_width_cf: Exact,
    pub adaptive: Certificate,
}
pub struct FirstChoice {
    pub selected: Key,
    pub minimizers: Vec<Key>,
    pub width_cf: Exact,
}
pub struct Model {
    h: R,
    c: R,
    k: R,
}
impl Model {
    pub fn new(h: Fraction, c: Fraction, k: Fraction) -> Result<Self, &'static str> {
        let (h, c, k) = (read(h)?, read(c)?, read(k)?);
        if h < n(0) || c < n(0) {
            return Err("span and complementary uncertainty budget must be nonnegative");
        }
        Ok(Self { h, c, k })
    }
    fn observe(&self, w: &W, key: Key) -> R {
        match key {
            Key::T => w[1].clone(),
            Key::A => w[0].add(&self.k.mul(&w[1])).add(&w[2]),
            Key::B => w[0].add(&self.k.mul(&w[1])).add(&w[3]),
        }
    }
    fn cert(&self, keys: &[Key], lo: W, hi: W) -> Certificate {
        Certificate {
            width_cf: cf(&hi[0].sub(&lo[0])),
            reports_cf: keys.iter().map(|&d| cf(&self.observe(&lo, d))).collect(),
            low_qtuv_cf: std::array::from_fn(|i| cf(&lo[i])),
            high_qtuv_cf: std::array::from_fn(|i| cf(&hi[i])),
        }
    }
    // Both worlds share the selected reports. Interpolation preserves them and
    // keeps every nuisance inequality valid while clipping the target span.
    fn cap(&self, lo: W, hi: W) -> (W, W) {
        let d = hi[0].sub(&lo[0]);
        if d <= self.h {
            return (lo, hi);
        }
        let f = self.h.div(&d);
        let clipped = std::array::from_fn(|i| lo[i].add(&f.mul(&hi[i].sub(&lo[i]))));
        (lo, clipped)
    }
    fn vertices(&self) -> [W; 4] {
        [
            [n(0), n(0), n(0), neg(&self.c)],
            [n(0), n(0), n(0), self.c.clone()],
            [n(0), n(1), neg(&self.c), n(0)],
            [n(0), n(1), self.c.clone(), n(0)],
        ]
    }
    fn pair(&self, keys: [Key; 2]) -> (R, Certificate) {
        use Key::*;
        let [bm, bp, am, ap] = self.vertices();
        let (lo, mut hi) = match keys {
            [T, T] => (bm.clone(), bm),
            [T, A] | [A, T] => (ap, am),
            [T, B] | [B, T] => (bp, bm),
            [A, B] | [B, A] => {
                if self.k < n(0) {
                    (bp, am)
                } else {
                    (ap, bm)
                }
            }
            [k, _] => {
                let corners = [bm, bp, am, ap];
                let min = corners.iter().min_by_key(|w| self.observe(w, k)).unwrap();
                let max = corners.iter().max_by_key(|w| self.observe(w, k)).unwrap();
                (max.clone(), min.clone())
            }
        };
        let y = if keys == [T, T] {
            self.h.clone()
        } else {
            let probe = keys.iter().find(|&&a| a != T).unwrap();
            self.observe(&lo, *probe).sub(&self.observe(&hi, *probe))
        };
        hi[0] = y;
        let (lo, hi) = self.cap(lo, hi);
        (hi[0].clone(), self.cert(&keys, lo, hi))
    }
    pub fn plan(&self) -> Menu {
        use Key::*;
        let pairs = [[T, T], [T, A], [T, B], [A, A], [A, B], [B, B]];
        let f: Vec<_> = pairs.iter().map(|&p| (p, self.pair(p))).collect();
        let best = f.iter().map(|(_, x)| &x.0).min().unwrap().clone();
        let best_fixed = f
            .iter()
            .filter_map(|(p, x)| if x.0 == best { Some(*p) } else { None })
            .collect();
        let h = n(1).div(&n(2));
        let a = self.c.mul(&h);
        let (lo, hi) = self.cap(
            [n(0), h.clone(), a.clone(), a.clone()],
            [self.c.clone(), h, neg(&a), neg(&a)],
        );
        Menu {
            fixed: f.into_iter().map(|(p, (_, c))| (p, c)).collect(),
            best_fixed,
            best_fixed_width_cf: cf(&best),
            adaptive: self.cert(&[T, A, B], lo, hi),
        }
    }
    pub fn adaptive_after_t(&self, first: Fraction) -> Result<Option<FirstChoice>, &'static str> {
        let t = read(first)?;
        if t < n(0) || t > n(1) {
            return Ok(None);
        }
        let s = n(1).sub(&t);
        let wa = self.h.clone().min(n(2).mul(&self.c).mul(&t));
        let wb = self.h.clone().min(n(2).mul(&self.c).mul(&s));
        let best = wa.clone().min(wb.clone());
        let selected = if t <= s { Key::A } else { Key::B };
        let mut minimizers = Vec::new();
        if self.h == best {
            minimizers.push(Key::T);
        }
        if wa == best {
            minimizers.push(Key::A);
        }
        if wb == best {
            minimizers.push(Key::B);
        }
        Ok(Some(FirstChoice {
            selected,
            minimizers,
            width_cf: cf(&best),
        }))
    }

    /// Simultaneously condition on exact reports, including an unobserved t
    /// when both values are A/B. Repeated reveals are of one frozen value.
    pub fn condition(
        &self,
        observations: &[(Key, Fraction)],
    ) -> Result<Option<Certificate>, &'static str> {
        if observations.is_empty() || observations.len() > 2 {
            return Err("one or two revealed values required");
        }
        let mut lines: Vec<Line> = vec![
            [n(-1), n(0), n(0)],
            [n(1), n(0), n(1)],
            [n(0), n(-1), n(0)],
            [n(0), n(1), self.h.clone()],
        ];
        let mut seen: Vec<(Key, R)> = Vec::new();
        for &(key, frac) in observations {
            let y = read(frac)?;
            if let Some((_, v)) = seen.iter().find(|(k, _)| k == &key) {
                if v != &y {
                    return Ok(None);
                } else {
                    continue;
                }
            }
            match key {
                Key::T => lines.extend([[n(1), n(0), y.clone()], [n(-1), n(0), neg(&y)]]),
                Key::A => lines.extend([
                    [self.k.sub(&self.c), n(1), y.clone()],
                    [neg(&self.k.add(&self.c)), n(-1), neg(&y)],
                ]),
                Key::B => lines.extend([
                    [self.k.add(&self.c), n(1), y.add(&self.c)],
                    [neg(&self.k.sub(&self.c)), n(-1), self.c.sub(&y)],
                ]),
            }
            seen.push((key, y));
        }
        // The closed polygon is bounded, even when it is only a line or a
        // single point. Every extremum is attained at a feasible intersection.
        let mut vertices = Vec::new();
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
                    vertices.push((q, t));
                }
            }
        }
        let w = |(q, t): &(R, R)| {
            let base = q.add(&self.k.mul(t));
            let e = |key| {
                seen.iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, y)| y.sub(&base))
                    .unwrap_or_else(|| n(0))
            };
            [q.clone(), t.clone(), e(Key::A), e(Key::B)]
        };
        let Some(lo)=vertices.iter().min() else{return Ok(None)};
        let hi = vertices.iter().max().unwrap();
        let keys: Vec<_> = observations.iter().map(|x| x.0).collect();
        Ok(Some(self.cert(&keys, w(lo), w(hi))))
    }
}
