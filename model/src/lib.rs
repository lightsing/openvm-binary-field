#![no_std]

pub const CUSTOM_OPCODE: u8 = 0x2b;
pub const CUSTOM_FUNCT3: u8 = 4;
pub const CLASS_OFFSET: usize = 0x1000;
pub const OPCODES_PER_FIELD: usize = 4;
pub const MAX_FIELDS: usize = 32;
pub const DESCRIPTOR_BYTES: usize = 32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Operation {
    Mul = 0,
    Setup = 1,
    MulBase = 2,
}

impl Operation {
    pub const fn decode(value: usize) -> Option<Self> {
        match value {
            0 => Some(Self::Mul),
            1 => Some(Self::Setup),
            2 => Some(Self::MulBase),
            _ => None,
        }
    }

    pub const fn function(self, index: usize) -> usize {
        assert!(index < MAX_FIELDS);
        index * OPCODES_PER_FIELD + self as usize
    }
}

/// A monic binary field definition. The leading term of a polynomial field is implicit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub enum Field {
    Polynomial {
        degree: u16,
        tail: u128,
    },
    Quadratic {
        base_tail: u64,
        coefficients: [u64; 3],
    },
}

impl Field {
    pub const fn poly64(tail: u64) -> Self {
        Self::Polynomial {
            degree: 64,
            tail: tail as u128,
        }
    }

    pub const fn poly128(tail: u128) -> Self {
        Self::Polynomial { degree: 128, tail }
    }

    pub const fn quadratic(base_tail: u64, coefficients: [u64; 3]) -> Self {
        Self::Quadratic {
            base_tail,
            coefficients,
        }
    }

    pub fn validate(self) -> Result<(), &'static str> {
        match self {
            Self::Polynomial { degree, tail } => {
                if degree != 64 && degree != 128 {
                    return Err("polynomial degree must be 64 or 128");
                }
                if degree == 64 && tail > u64::MAX as u128 {
                    return Err("polynomial tail exceeds degree 64");
                }
                if !is_irreducible(degree, tail) {
                    return Err("reducible binary polynomial");
                }
            }
            Self::Quadratic {
                base_tail,
                coefficients: [b, a, monic],
            } => {
                if monic != 1 {
                    return Err("quadratic leading coefficient must equal one");
                }
                if !is_irreducible(64, base_tail.into()) {
                    return Err("reducible quadratic base polynomial");
                }
                if a == 0 {
                    return Err("quadratic linear coefficient must be nonzero");
                }
                let reciprocal = pow64(a, u64::MAX - 1, base_tail);
                let mut conjugate = mul64(b, mul64(reciprocal, reciprocal, base_tail), base_tail);
                let mut trace = 0;
                for _ in 0..64 {
                    trace ^= conjugate;
                    conjugate = mul64(conjugate, conjugate, base_tail);
                }
                if trace != 1 {
                    return Err("reducible quadratic polynomial");
                }
            }
        }
        Ok(())
    }

    pub const fn is_quadratic(self) -> bool {
        matches!(self, Self::Quadratic { .. })
    }

    pub const fn bytes(self) -> usize {
        match self {
            Self::Polynomial { degree: 64, .. } => 8,
            _ => 16,
        }
    }

    /// Canonical ABI encoding. Call after validation when accepting a field from outside the crate.
    pub const fn descriptor(self) -> [u8; DESCRIPTOR_BYTES] {
        let mut bytes = [0; DESCRIPTOR_BYTES];
        match self {
            Self::Polynomial { degree, tail } => {
                bytes[0] = if degree == 64 { 1 } else { 2 };
                let tail = tail.to_le_bytes();
                let mut i = 0;
                while i < tail.len() {
                    bytes[8 + i] = tail[i];
                    i += 1;
                }
            }
            Self::Quadratic {
                base_tail,
                coefficients: [b, a, _],
            } => {
                bytes[0] = 3;
                let base_tail = base_tail.to_le_bytes();
                let b = b.to_le_bytes();
                let a = a.to_le_bytes();
                let mut i = 0;
                while i < 8 {
                    bytes[8 + i] = base_tail[i];
                    bytes[16 + i] = b[i];
                    bytes[24 + i] = a[i];
                    i += 1;
                }
            }
        }
        bytes
    }

    pub fn multiply(self, lhs: u128, rhs: u128) -> u128 {
        match self {
            Self::Polynomial { degree, tail } => poly_mul(lhs, rhs, degree, tail),
            Self::Quadratic {
                base_tail,
                coefficients: [b, a, _],
            } => {
                let (x0, x1) = coordinates(lhs);
                let (y0, y1) = coordinates(rhs);
                let p00 = mul64(x0, y0, base_tail);
                let p11 = mul64(x1, y1, base_tail);
                let constant = p00 ^ mul64(b, p11, base_tail);
                let linear =
                    mul64(x0, y1, base_tail) ^ mul64(x1, y0, base_tail) ^ mul64(a, p11, base_tail);
                join(constant, linear)
            }
        }
    }

    pub fn multiply_base(self, lhs: u128, rhs: u64) -> u128 {
        let Self::Quadratic { base_tail, .. } = self else {
            unreachable!("mixed multiplication requires a quadratic field");
        };
        let (x0, x1) = coordinates(lhs);
        join(mul64(x0, rhs, base_tail), mul64(x1, rhs, base_tail))
    }
}

pub const fn coordinates(value: u128) -> (u64, u64) {
    (value as u64, (value >> 64) as u64)
}

pub const fn join(constant: u64, linear: u64) -> u128 {
    constant as u128 | ((linear as u128) << 64)
}

pub fn poly_mul(mut lhs: u128, mut rhs: u128, degree: u16, tail: u128) -> u128 {
    let high_bit = 1u128 << (degree - 1);
    let mask = high_bit | (high_bit - 1);
    let mut result = 0;
    while rhs != 0 {
        if rhs & 1 == 1 {
            result ^= lhs;
        }
        let carry = lhs & high_bit != 0;
        lhs = (lhs << 1) & mask;
        if carry {
            lhs ^= tail;
        }
        rhs >>= 1;
    }
    result
}

fn mul64(lhs: u64, rhs: u64, tail: u64) -> u64 {
    poly_mul(lhs.into(), rhs.into(), 64, tail.into()) as u64
}

fn pow64(mut value: u64, mut power: u64, tail: u64) -> u64 {
    let mut result = 1;
    while power != 0 {
        if power & 1 != 0 {
            result = mul64(result, value, tail);
        }
        value = mul64(value, value, tail);
        power >>= 1;
    }
    result
}

fn poly_remainder(mut dividend: u128, divisor: u128) -> u128 {
    while dividend != 0 && dividend.leading_zeros() <= divisor.leading_zeros() {
        dividend ^= divisor << (divisor.leading_zeros() - dividend.leading_zeros());
    }
    dividend
}

fn coprime_to_monic(mut divisor: u128, degree: u16, tail: u128) -> bool {
    if divisor == 0 {
        return false;
    }
    // Reduce x^(degree - 1) before shifting, so x^128 never needs a u128 bit.
    let top_remainder = poly_remainder(1u128 << (degree - 1), divisor) << 1;
    let mut remainder = poly_remainder(top_remainder ^ tail, divisor);
    while remainder != 0 {
        (divisor, remainder) = (remainder, poly_remainder(divisor, remainder));
    }
    divisor == 1
}

fn is_irreducible(degree: u16, tail: u128) -> bool {
    if tail & 1 == 0 {
        return false;
    }
    // Both supported degrees are powers of two. Rabin therefore has one GCD test.
    let mut frobenius = 2;
    for _ in 0..degree / 2 {
        frobenius = poly_mul(frobenius, frobenius, degree, tail);
    }
    if !coprime_to_monic(frobenius ^ 2, degree, tail) {
        return false;
    }
    for _ in 0..degree / 2 {
        frobenius = poly_mul(frobenius, frobenius, degree, tail);
    }
    frobenius == 2
}
