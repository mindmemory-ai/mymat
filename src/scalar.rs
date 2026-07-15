use std::fmt::Debug;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

use num_complex::Complex;

pub trait Scalar:
    Copy
    + Clone
    + Debug
    + PartialEq
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + Sum
    + Default
    + 'static
{
    fn zero() -> Self;
    fn one() -> Self;
    fn from_f64(x: f64) -> Self;
    fn to_f64(self) -> f64;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn is_finite(&self) -> bool;
    fn epsilon() -> Self;
    fn max(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;
    /// Complex conjugate. For real types, identity.
    fn conj(self) -> Self;
}

impl Scalar for f64 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn from_f64(x: f64) -> Self {
        x
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn is_finite(&self) -> bool {
        f64::is_finite(*self)
    }
    fn epsilon() -> Self {
        f64::EPSILON
    }
    fn max(self, other: Self) -> Self {
        f64::max(self, other)
    }
    fn min(self, other: Self) -> Self {
        f64::min(self, other)
    }
    fn conj(self) -> Self {
        self
    }
}

impl Scalar for f32 {
    fn zero() -> Self {
        0.0f32
    }
    fn one() -> Self {
        1.0f32
    }
    fn from_f64(x: f64) -> Self {
        x as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn abs(self) -> Self {
        f32::abs(self)
    }
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    fn is_finite(&self) -> bool {
        f32::is_finite(*self)
    }
    fn epsilon() -> Self {
        f32::EPSILON
    }
    fn max(self, other: Self) -> Self {
        f32::max(self, other)
    }
    fn min(self, other: Self) -> Self {
        f32::min(self, other)
    }
    fn conj(self) -> Self {
        self
    }
}

/// Complex number newtype for linear algebra. Wraps `num_complex::Complex<f64>`.
/// PartialOrd is implemented using lexicographic ordering (re first, then im).
#[derive(Copy, Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Complex64(pub Complex<f64>);

impl Complex64 {
    pub fn new(re: f64, im: f64) -> Self {
        Complex64(Complex::new(re, im))
    }

    pub fn norm(self) -> f64 {
        self.0.norm()
    }
}

// --- Arithmetic ops (delegate to inner Complex<f64>) ---

impl Add for Complex64 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Complex64(self.0 + rhs.0)
    }
}

impl Sub for Complex64 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Complex64(self.0 - rhs.0)
    }
}

impl Mul for Complex64 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Complex64(self.0 * rhs.0)
    }
}

impl Div for Complex64 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        Complex64(self.0 / rhs.0)
    }
}

impl Neg for Complex64 {
    type Output = Self;
    fn neg(self) -> Self {
        Complex64(-self.0)
    }
}

impl AddAssign for Complex64 {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

impl SubAssign for Complex64 {
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}

impl MulAssign for Complex64 {
    fn mul_assign(&mut self, rhs: Self) {
        self.0 *= rhs.0;
    }
}

impl Sum for Complex64 {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Complex64::zero(), |a, b| a + b)
    }
}

impl Default for Complex64 {
    fn default() -> Self {
        Complex64::zero()
    }
}

impl PartialOrd for Complex64 {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        // Lexicographic ordering: compare real parts first, then imaginary.
        // This is consistent with derived PartialEq (which compares both fields).
        match self.0.re.partial_cmp(&other.0.re) {
            Some(std::cmp::Ordering::Equal) => self.0.im.partial_cmp(&other.0.im),
            ordering => ordering,
        }
    }
}

impl Scalar for Complex64 {
    fn zero() -> Self {
        Complex64::new(0.0, 0.0)
    }
    fn one() -> Self {
        Complex64::new(1.0, 0.0)
    }
    fn from_f64(x: f64) -> Self {
        Complex64::new(x, 0.0)
    }
    fn to_f64(self) -> f64 {
        self.norm()
    }
    fn abs(self) -> Self {
        Complex64::new(self.norm(), 0.0)
    }
    fn sqrt(self) -> Self {
        Complex64(self.0.sqrt())
    }
    fn is_finite(&self) -> bool {
        self.0.re.is_finite() && self.0.im.is_finite()
    }
    fn epsilon() -> Self {
        Complex64::new(f64::EPSILON, 0.0)
    }
    /// Max by PartialOrd (lexicographic: re first, then im).
    /// Consistent with Complex64's PartialOrd implementation.
    /// In practice, max/min are called on .abs() results (pure real), so
    /// this gives the same result as norm-based comparison.
    fn max(self, other: Self) -> Self {
        if self >= other {
            self
        } else {
            other
        }
    }
    fn min(self, other: Self) -> Self {
        if self <= other {
            self
        } else {
            other
        }
    }
    fn conj(self) -> Self {
        Complex64(self.0.conj())
    }
}
