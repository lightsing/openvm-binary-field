use openvm_binary_field::{BinaryFields, BinaryVmConfig, ConfigError, Field};
use openvm_binary_field_guest::{binary_extension_declare, binary_field_declare};

binary_field_declare! { struct Lean64 { degree: 64, tail: 27 } }
binary_field_declare! { struct Poly128 { degree: 128, tail: 0x87 } }
binary_extension_declare! {
    struct Lean128 { base: Lean64, tail: 0b11011, coefficients: [1, 2, 1] }
}

fn reference_mul(a: u128, b: u128, n: usize, tail: u128) -> u128 {
    // Multiply in the unreduced polynomial ring, then do long division.
    let mut product = [false; 256];
    for i in 0..n {
        for j in 0..n {
            product[i + j] ^= ((a >> i) & (b >> j) & 1) != 0;
        }
    }
    for i in (n..2 * n - 1).rev() {
        if product[i] {
            product[i] = false;
            for j in 0..n {
                product[i - n + j] ^= tail >> j & 1 != 0;
            }
        }
    }
    product[..n]
        .iter()
        .enumerate()
        .fold(0, |acc, (i, bit)| acc | (u128::from(*bit) << i))
}

fn reference_quadratic(a: u128, b: u128) -> u128 {
    let a = [a & u64::MAX as u128, a >> 64];
    let b = [b & u64::MAX as u128, b >> 64];
    let mul = |x, y| reference_mul(x, y, 64, 0x1b);
    let mut coefficients = [0; 3];
    for (i, x) in a.into_iter().enumerate() {
        for (j, y) in b.into_iter().enumerate() {
            coefficients[i + j] ^= mul(x, y);
        }
    }
    coefficients[0] ^= mul(coefficients[2], 1);
    coefficients[1] ^= mul(coefficients[2], 2);
    coefficients[0] | coefficients[1] << 64
}

#[test]
fn independent_vectors_and_in_place_wrappers() {
    assert_eq!((size_of::<Lean64>(), align_of::<Lean64>()), (8, 4));
    assert_eq!((size_of::<Poly128>(), align_of::<Poly128>()), (16, 4));
    assert_eq!((size_of::<Lean128>(), align_of::<Lean128>()), (16, 4));
    assert_eq!(Lean64::FIELD.descriptor(), Field::poly64(0x1b).descriptor());
    assert_ne!(Lean128::FIELD.descriptor(), Poly128::FIELD.descriptor());

    let mut rng = 0xe930_185b_59b2_19b4_9a41_810f_3c62_eda2u128;
    let mut next = || {
        rng ^= rng << 23;
        rng ^= rng >> 41;
        rng ^= rng << 31;
        rng
    };

    let edges = [
        0,
        1,
        2,
        u64::MAX as u128,
        1 << 63,
        1 << 64,
        1 << 127,
        u128::MAX,
    ];
    let vectors = edges
        .into_iter()
        .flat_map(|a| edges.into_iter().map(move |b| (a, b)))
        .chain((0..96).map(|_| (next(), next())));
    for (a, b) in vectors {
        let base_a = Lean64::from_bits(a & u64::MAX as u128);
        let base_b = Lean64::from_bits(b & u64::MAX as u128);
        let base_product = reference_mul(base_a.to_bits(), base_b.to_bits(), 64, 0x1b);
        let mut base = base_a;
        base.mul_assign(&base_b);
        assert_eq!(base.to_bits(), base_product);
        assert_eq!(base_a.mul(&base_b), base);

        let poly_a = Poly128::from_bits(a);
        let poly_b = Poly128::from_bits(b);
        let product = reference_mul(a, b, 128, 0x87);
        let mut inplace = poly_a;
        inplace.mul_assign(&poly_b);
        assert_eq!(poly_a.mul(&poly_b).to_bits(), product);
        assert_eq!(inplace.to_bits(), product);
        inplace = poly_a;
        inplace.square_assign();
        assert_eq!(inplace.to_bits(), reference_mul(a, a, 128, 0x87));

        let quad_a = Lean128::from_bits(a);
        let quad_b = Lean128::from_bits(b);
        let product = reference_quadratic(a, b);
        assert_eq!(quad_a.mul(&quad_b).to_bits(), product);
        let mut inplace = quad_a;
        inplace.mul_assign(&quad_b);
        assert_eq!(inplace.to_bits(), product);
        inplace = quad_a;
        inplace.mul_base_assign(&base_b);
        assert_eq!(quad_a.mul_base(&base_b), inplace);
        assert_eq!(inplace.to_bits(), reference_quadratic(a, base_b.to_bits()));
    }
}

#[test]
fn config_validates_all_paths_and_canonical_identities() {
    let base = Field::poly64(0x1b);
    let poly = Field::poly128(0x87);
    let quad = Field::quadratic(0x1b, [1, 2, 1]);
    let config = BinaryVmConfig::new(vec![base, poly, quad]).unwrap();
    let json = serde_json::to_string(&config).unwrap();
    let recovered: BinaryVmConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(recovered.binary.fields(), &[base, poly, quad]);
    let extra_coefficient = r#"[{"Polynomial":{"degree":64,"tail":27,"monic":0}}]"#;
    assert!(serde_json::from_str::<BinaryFields>(extra_coefficient).is_err());

    for bad in [
        Field::Polynomial {
            degree: 65,
            tail: 0x1b,
        },
        Field::Polynomial {
            degree: 64,
            tail: 1u128 << 64 | 0x1b,
        },
        Field::poly64(0x1a),
        Field::poly64(1),
        Field::poly128(1),
        Field::quadratic(1, [1, 2, 1]),
        Field::quadratic(0x1b, [1, 2, 3]),
        Field::quadratic(0x1b, [1, 0, 1]),
        Field::quadratic(0x1b, [0, 2, 1]),
    ] {
        assert!(matches!(
            BinaryVmConfig::new(vec![base, bad]),
            Err(ConfigError::Invalid { index: 1, .. })
        ));
        let serialized = serde_json::to_string(&vec![base, bad]).unwrap();
        assert!(serde_json::from_str::<BinaryFields>(&serialized).is_err());
    }
    assert!(matches!(
        BinaryVmConfig::new(vec![quad]),
        Err(ConfigError::MissingBase(0))
    ));
    assert!(matches!(
        BinaryVmConfig::new(vec![base, Lean64::FIELD]),
        Err(ConfigError::Duplicate(1))
    ));
    assert!(matches!(
        BinaryVmConfig::new(vec![base; 33]),
        Err(ConfigError::TooMany(33))
    ));
    // Deserialization must reject the same duplicate that the constructor rejects.
    let serialized = serde_json::to_string(&vec![base, Lean64::FIELD]).unwrap();
    assert!(serde_json::from_str::<BinaryFields>(&serialized).is_err());
}
