//! Stack-allocated static vector with compile-time size.
//!
//! `SVector<T, N>` stores data in a fixed-size `[T; N]` array on the stack,
//! avoiding heap allocation. Ideal for small vectors in performance-critical
//! loops (e.g., quantum state vectors).

use crate::Scalar;
use std::fmt;

/// Static vector with size known at compile time. Data lives on the stack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SVector<T: Scalar, const N: usize> {
    pub data: [T; N],
}

impl<T: Scalar, const N: usize> SVector<T, N> {
    /// Create a zero-initialized vector.
    pub fn zeros() -> Self {
        SVector {
            data: [T::zero(); N],
        }
    }

    /// Create from a fixed-size array.
    pub fn from_array(data: [T; N]) -> Self {
        SVector { data }
    }

    pub fn get(&self, index: usize) -> T {
        assert!(
            index < N,
            "SVector::get: index {} out of bounds (len={})",
            index,
            N
        );
        self.data[index]
    }

    pub fn set(&mut self, index: usize, value: T) {
        assert!(
            index < N,
            "SVector::set: index {} out of bounds (len={})",
            index,
            N
        );
        self.data[index] = value;
    }

    pub fn len(&self) -> usize {
        N
    }
    pub fn is_empty(&self) -> bool {
        N == 0
    }
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Dot product with another SVector.
    pub fn dot(&self, other: &Self) -> T {
        let mut sum = T::zero();
        for i in 0..N {
            sum += self.data[i].conj() * other.data[i];
        }
        sum
    }

    /// Euclidean norm.
    pub fn norm(&self) -> T {
        self.dot(self).sqrt()
    }

    /// Normalize to unit length (returns zero vector if norm is zero).
    pub fn normalize(&self) -> Self {
        let n = self.norm();
        if n > T::zero() {
            let mut out = *self;
            for i in 0..N {
                out.data[i] = out.data[i] / n;
            }
            out
        } else {
            Self::zeros()
        }
    }
}

impl<T: Scalar + fmt::Display, const N: usize> fmt::Display for SVector<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for i in 0..N {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{:.3}", self.data[i])?;
        }
        write!(f, "]")
    }
}

// ── Conversion: SVector → Vector ──
impl<T: Scalar, const N: usize> From<SVector<T, N>> for crate::Vector<T> {
    fn from(v: SVector<T, N>) -> crate::Vector<T> {
        crate::Vector::from_raw_parts(N, v.data.to_vec())
    }
}

// ── Conversion: Vector → SVector (fallible) ──
impl<T: Scalar, const N: usize> TryFrom<crate::Vector<T>> for SVector<T, N> {
    type Error = crate::MatError;
    fn try_from(v: crate::Vector<T>) -> crate::MatResult<Self> {
        if v.len() != N {
            return Err(crate::MatError::DimensionMismatch {
                expected: format!("{}", N),
                got: format!("{}", v.len()),
            });
        }
        let mut out = SVector::zeros();
        out.data.copy_from_slice(v.as_slice());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_svector_creation() {
        let v = SVector::<f64, 3>::from_array([1.0, 2.0, 3.0]);
        assert_eq!(v.len(), 3);
        assert!((v.get(0) - 1.0).abs() < 1e-10);
        assert!((v.get(2) - 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_svector_dot() {
        let a = SVector::<f64, 3>::from_array([1.0, 2.0, 3.0]);
        let b = SVector::<f64, 3>::from_array([4.0, 5.0, 6.0]);
        assert!((a.dot(&b) - 32.0).abs() < 1e-10); // 1*4 + 2*5 + 3*6 = 32
    }

    #[test]
    fn test_svector_normalize() {
        let v = SVector::<f64, 2>::from_array([3.0, 4.0]);
        let n = v.normalize();
        assert!((n.norm() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_svector_conversion_roundtrip() {
        let sv = SVector::<f64, 3>::from_array([1.0, 2.0, 3.0]);
        let v: crate::Vector<f64> = sv.into();
        let back: SVector<f64, 3> = v.try_into().unwrap();
        assert!((sv.get(0) - back.get(0)).abs() < 1e-10);
    }
}
