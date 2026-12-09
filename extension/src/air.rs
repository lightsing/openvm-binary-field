use std::{
    array::from_fn,
    borrow::{Borrow, BorrowMut},
    ops::Range,
    sync::Arc,
};

use openvm_binary_field_model::{coordinates, join, poly_mul, Field, Operation};
use openvm_circuit::{
    arch::{get_record_from_slice, ExecutionBridge, ExecutionState, TraceFiller},
    circuit_derive::AlignedBorrow,
    system::memory::{
        offline_checker::{MemoryBridge, MemoryReadAuxCols, MemoryWriteAuxCols},
        MemoryAddress, MemoryAuxColsFactory,
    },
};
use openvm_circuit_primitives::{
    var_range::{SharedVariableRangeCheckerChip, VariableRangeCheckerBus},
    ColumnsAir,
};
use openvm_instructions::{
    program::DEFAULT_PC_STEP,
    riscv::{RV32_MEMORY_AS, RV32_REGISTER_AS},
};

use crate::{
    execution::{
        InstructionSpec, Record, BLOCK, LHS, MAX_READS, MAX_WRITES, OUTPUT, POINTER_BITS, RHS,
    },
    stark::{
        interaction::InteractionBuilder,
        p3_air::{Air, AirBuilder, BaseAir},
        p3_field::{PrimeCharacteristicRing, PrimeField32},
        p3_matrix::Matrix,
        BaseAirWithPublicValues, PartitionedBaseAir,
    },
};

const REGISTER_BITS: usize = 5;
const PRODUCT_Q_BITS: usize = 7;
const REDUCTION_Q_BITS: usize = 8;

#[repr(C)]
#[derive(AlignedBorrow)]
struct AdapterCols<T> {
    active: T,
    from: ExecutionState<T>,
    reg_index: [[T; REGISTER_BITS]; 3],
    address_bits: [[T; POINTER_BITS]; 3],
    slack_bits: [[T; POINTER_BITS]; 3],
    reg_aux: [MemoryReadAuxCols<T>; 3],
    read_aux: [MemoryReadAuxCols<T>; MAX_READS],
    write_aux: [MemoryWriteAuxCols<T, BLOCK>; MAX_WRITES],
}

const ADAPTER_WIDTH: usize = size_of::<AdapterCols<u8>>();

#[derive(Clone, Copy, Debug)]
struct Product {
    lhs_offset: usize,
    rhs_offset: usize,
    degree: usize,
}

#[derive(Debug)]
struct ArithmeticPlan {
    lhs: Range<usize>,
    rhs: Range<usize>,
    product_bits: Range<usize>,
    product_q: Range<usize>,
    output_bits: Range<usize>,
    output_q: Range<usize>,
    products: Vec<Product>,
    reduction: Vec<Vec<usize>>,
}

impl ArithmeticPlan {
    fn new(spec: InstructionSpec) -> Self {
        let [out, lhs, rhs] = spec.sizes().map(|size| size * 8);
        let mut products = Vec::new();
        let mut reduction = vec![Vec::new(); out];
        let mut raw_offset = 0;
        let mut add_product = |degree, tail, lhs_offset, rhs_offset, constant, linear| {
            let mut reduced_monomial = 1;
            for k in 0..2 * degree - 1 {
                let image = if spec.field.is_quadratic() {
                    let (low, high) = coordinates(reduced_monomial);
                    debug_assert_eq!(high, 0);
                    join(
                        poly_mul(low.into(), constant, 64, tail) as u64,
                        poly_mul(low.into(), linear, 64, tail) as u64,
                    )
                } else {
                    reduced_monomial
                };
                for (i, terms) in reduction.iter_mut().enumerate() {
                    if (image >> i) & 1 != 0 {
                        terms.push(raw_offset + k);
                    }
                }
                reduced_monomial = poly_mul(reduced_monomial, 2, degree as u16, tail);
            }
            raw_offset += 2 * degree - 1;
            products.push(Product {
                lhs_offset,
                rhs_offset,
                degree,
            });
        };

        match (spec.field, spec.operation) {
            (_, Operation::Setup) => {}
            (Field::Polynomial { degree, tail }, Operation::Mul) => {
                add_product(usize::from(degree), tail, 0, 0, 0, 0);
            }
            (
                Field::Quadratic {
                    base_tail,
                    coefficients: [b, a, _],
                },
                Operation::Mul,
            ) => {
                let tail = u128::from(base_tail);
                add_product(64, tail, 0, 0, 1, 0);
                add_product(64, tail, 0, 64, 0, 1);
                add_product(64, tail, 64, 0, 0, 1);
                add_product(64, tail, 64, 64, b.into(), a.into());
            }
            (Field::Quadratic { base_tail, .. }, Operation::MulBase) => {
                let tail = u128::from(base_tail);
                add_product(64, tail, 0, 0, 1, 0);
                add_product(64, tail, 64, 0, 0, 1);
            }
            _ => unreachable!("unsupported field operation"),
        }
        let mut end = 0;
        let mut reserve = |width| {
            let start = end;
            end += width;
            start..end
        };

        Self {
            lhs: reserve(if out == 0 { 0 } else { lhs }),
            rhs: reserve(rhs),
            product_bits: reserve(raw_offset),
            product_q: reserve(raw_offset),
            output_bits: reserve(out),
            output_q: reserve(out),
            products,
            reduction,
        }
    }

    fn width(&self) -> usize {
        self.output_q.end
    }

    // Terms in the coefficient of x^k of the raw polynomial product.
    fn terms(&self) -> impl Iterator<Item = impl Iterator<Item = (usize, usize)>> + '_ {
        self.products.iter().copied().flat_map(|product| {
            (0..2 * product.degree - 1).map(move |k| {
                let start = (k + 1).saturating_sub(product.degree);
                let end = k.min(product.degree - 1);
                (start..=end).map(move |i| (product.lhs_offset + i, product.rhs_offset + k - i))
            })
        })
    }

    fn eval<AB: InteractionBuilder>(
        &self,
        builder: &mut AB,
        row: &[AB::Var],
        range: VariableRangeCheckerBus,
        active: AB::Var,
    ) {
        let lhs = &row[self.lhs.clone()];
        let rhs = &row[self.rhs.clone()];
        let raw = &row[self.product_bits.clone()];
        let output = &row[self.output_bits.clone()];
        for &bit in lhs.iter().chain(rhs).chain(raw).chain(output) {
            builder.assert_bool(bit);
        }

        // The sums are at most 128 and 508. The range checks bound 2*q + bit
        // by 255 and 511 respectively, so these equalities hold over the integers.
        for (k, terms) in self.terms().enumerate() {
            let sum: AB::Expr = terms.map(|(i, j)| lhs[i] * rhs[j]).sum();
            let q = row[self.product_q.start + k];
            builder.assert_eq(sum, q.into() * AB::F::TWO + raw[k]);
            range.range_check(q, PRODUCT_Q_BITS).eval(builder, active);
        }
        for (i, terms) in self.reduction.iter().enumerate() {
            let sum: AB::Expr = terms.iter().map(|&k| raw[k].into()).sum();
            let q = row[self.output_q.start + i];
            builder.assert_eq(sum, q.into() * AB::F::TWO + output[i]);
            range.range_check(q, REDUCTION_Q_BITS).eval(builder, active);
        }
    }

    fn fill<F: PrimeField32>(
        &self,
        inputs: [[u8; 32]; 2],
        row: &mut [F],
        range: &SharedVariableRangeCheckerChip,
    ) {
        let bit = |input: usize, i: usize| u32::from((inputs[input][i / 8] >> (i % 8)) & 1);
        for (input, indices) in [self.lhs.clone(), self.rhs.clone()].into_iter().enumerate() {
            for (i, cell) in row[indices].iter_mut().enumerate() {
                *cell = F::from_u32(bit(input, i));
            }
        }

        for (k, terms) in self.terms().enumerate() {
            let sum = terms.map(|(i, j)| bit(0, i) * bit(1, j)).sum::<u32>();
            row[self.product_bits.start + k] = F::from_u32(sum % 2);
            row[self.product_q.start + k] = F::from_u32(sum / 2);
            range.add_count(sum / 2, PRODUCT_Q_BITS);
        }

        for (i, terms) in self.reduction.iter().enumerate() {
            let sum = terms
                .iter()
                .map(|&k| row[self.product_bits.start + k].as_canonical_u32())
                .sum::<u32>();
            row[self.output_bits.start + i] = F::from_u32(sum % 2);
            row[self.output_q.start + i] = F::from_u32(sum / 2);
            range.add_count(sum / 2, REDUCTION_Q_BITS);
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BinaryAir {
    spec: InstructionSpec,
    plan: Arc<ArithmeticPlan>,
    execution: ExecutionBridge,
    memory: MemoryBridge,
    range: VariableRangeCheckerBus,
}

impl BinaryAir {
    pub fn new(
        spec: InstructionSpec,
        execution: ExecutionBridge,
        memory: MemoryBridge,
        range: VariableRangeCheckerBus,
    ) -> Self {
        Self {
            spec,
            plan: Arc::new(ArithmeticPlan::new(spec)),
            execution,
            memory,
            range,
        }
    }

    pub fn filler(&self, range: SharedVariableRangeCheckerChip) -> BinaryFiller {
        BinaryFiller {
            spec: self.spec,
            plan: self.plan.clone(),
            range,
        }
    }
}

impl<F> BaseAir<F> for BinaryAir {
    fn width(&self) -> usize {
        ADAPTER_WIDTH + self.plan.width()
    }
}

impl ColumnsAir for BinaryAir {}
impl<F> BaseAirWithPublicValues<F> for BinaryAir {}
impl<F> PartitionedBaseAir<F> for BinaryAir {}

fn compose<AB: InteractionBuilder>(bits: &[AB::Var]) -> AB::Expr {
    bits.iter()
        .enumerate()
        .map(|(i, &bit)| bit * AB::F::from_usize(1 << i))
        .sum()
}

fn bytes<AB: InteractionBuilder>(bits: &[AB::Var]) -> [AB::Expr; BLOCK] {
    from_fn(|i| compose::<AB>(&bits[i * 8..(i + 1) * 8]))
}

impl<AB: InteractionBuilder> Air<AB> for BinaryAir {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let row = main.row_slice(0).unwrap();
        let (adapter, core) = (*row).split_at(ADAPTER_WIDTH);
        let cols: &AdapterCols<AB::Var> = adapter.borrow();
        let active = cols.active;
        builder.assert_bool(active);
        self.plan.eval(builder, core, self.range, active);

        let sizes = self.spec.sizes();
        let mut register = [AB::Expr::ZERO, AB::Expr::ZERO, AB::Expr::ZERO];
        let mut address = register.clone();
        let mut delta = 0;
        let mut next_timestamp = || {
            let timestamp = cols.from.timestamp + AB::F::from_usize(delta);
            delta += 1;
            timestamp
        };
        let register_space = AB::F::from_u32(RV32_REGISTER_AS);
        let memory_space = AB::F::from_u32(RV32_MEMORY_AS);

        for (i, size) in sizes.into_iter().enumerate().filter(|&(_, size)| size != 0) {
            let address_bits = &cols.address_bits[i];
            let slack_bits = &cols.slack_bits[i];
            for &bit in cols.reg_index[i]
                .iter()
                .chain(address_bits)
                .chain(slack_bits)
            {
                builder.assert_bool(bit);
            }
            builder.assert_zero(address_bits[0]);
            builder.assert_zero(address_bits[1]);
            register[i] = compose::<AB>(&cols.reg_index[i]) * AB::F::from_usize(BLOCK);
            address[i] = compose::<AB>(address_bits);
            // Each addend is below 2^29, so their sum cannot wrap in BabyBear.
            builder.when(active).assert_eq(
                address[i].clone() + compose::<AB>(slack_bits),
                AB::F::from_u32(self.spec.limit - size as u32),
            );
            let register_data: [AB::Expr; BLOCK] = from_fn(|byte| {
                let start = byte * 8;
                compose::<AB>(&address_bits[start..(start + 8).min(POINTER_BITS)])
            });
            self.memory
                .read(
                    MemoryAddress::new(register_space, register[i].clone()),
                    register_data,
                    next_timestamp(),
                    &cols.reg_aux[i],
                )
                .eval(builder, active);
        }

        let descriptor = self.spec.field.descriptor();
        let mut read_aux = cols.read_aux.iter();
        for (i, indices) in [(LHS, &self.plan.lhs), (RHS, &self.plan.rhs)] {
            for j in 0..sizes[i] / BLOCK {
                let data: [AB::Expr; BLOCK] = if self.spec.operation == Operation::Setup {
                    from_fn(|byte| AB::Expr::from_u8(descriptor[j * BLOCK + byte]))
                } else {
                    let start = indices.start + j * BLOCK * 8;
                    bytes::<AB>(&core[start..start + BLOCK * 8])
                };
                self.memory
                    .read(
                        MemoryAddress::new(
                            memory_space,
                            address[i].clone() + AB::F::from_usize(j * BLOCK),
                        ),
                        data,
                        next_timestamp(),
                        read_aux.next().unwrap(),
                    )
                    .eval(builder, active);
            }
        }

        for j in 0..sizes[OUTPUT] / BLOCK {
            let start = self.plan.output_bits.start + j * BLOCK * 8;
            self.memory
                .write(
                    MemoryAddress::new(
                        memory_space,
                        address[OUTPUT].clone() + AB::F::from_usize(j * BLOCK),
                    ),
                    bytes::<AB>(&core[start..start + BLOCK * 8]),
                    next_timestamp(),
                    &cols.write_aux[j],
                )
                .eval(builder, active);
        }

        let [a, b, c] = register;
        self.execution
            .execute_and_increment_or_set_pc(
                self.spec.opcode.to_field::<AB::F>(),
                [
                    a,
                    b,
                    c,
                    register_space.into(),
                    memory_space.into(),
                    AB::Expr::ZERO,
                    AB::Expr::ZERO,
                ],
                cols.from,
                AB::F::from_usize(delta),
                (DEFAULT_PC_STEP, None),
            )
            .eval(builder, active);
    }
}

pub(crate) struct BinaryFiller {
    spec: InstructionSpec,
    plan: Arc<ArithmeticPlan>,
    range: SharedVariableRangeCheckerChip,
}

fn write_bits<F: PrimeField32>(bits: &mut [F], value: u32) {
    for (i, bit) in bits.iter_mut().enumerate() {
        *bit = F::from_u32((value >> i) & 1);
    }
}

impl<F: PrimeField32> TraceFiller<F> for BinaryFiller {
    fn fill_trace_row(&self, mem: &MemoryAuxColsFactory<F>, mut row: &mut [F]) {
        // SAFETY: the executor previously stored a Record in the arena row.
        let record = *unsafe { get_record_from_slice::<&mut Record, _, _>(&mut row, ()) };
        row.fill(F::ZERO);
        let (adapter, core) = (*row).split_at_mut(ADAPTER_WIDTH);
        let cols: &mut AdapterCols<F> = adapter.borrow_mut();
        cols.active = F::ONE;
        cols.from = ExecutionState::new(F::from_u32(record.pc), F::from_u32(record.timestamp));
        let mut timestamp = record.timestamp;
        let mut next_timestamp = || {
            let current = timestamp;
            timestamp += 1;
            current
        };
        let sizes = self.spec.sizes();
        for (i, size) in sizes.into_iter().enumerate().filter(|&(_, size)| size != 0) {
            write_bits(
                &mut cols.reg_index[i],
                u32::from(record.registers[i]) / BLOCK as u32,
            );
            write_bits(&mut cols.address_bits[i], record.addresses[i]);
            write_bits(
                &mut cols.slack_bits[i],
                self.spec.limit - size as u32 - record.addresses[i],
            );
            mem.fill(
                record.reg_prev[i],
                next_timestamp(),
                cols.reg_aux[i].as_mut(),
            );
        }
        for j in 0..(sizes[LHS] + sizes[RHS]) / BLOCK {
            mem.fill(
                record.read_prev[j],
                next_timestamp(),
                cols.read_aux[j].as_mut(),
            );
        }
        for j in 0..sizes[OUTPUT] / BLOCK {
            mem.fill(
                record.write_prev[j],
                next_timestamp(),
                cols.write_aux[j].as_mut(),
            );
            cols.write_aux[j].set_prev_data(record.prev_data[j].map(F::from_u8));
        }
        self.plan.fill(record.inputs, core, &self.range);
    }
}

#[cfg(feature = "cuda")]
pub(crate) mod cuda;

#[cfg(test)]
mod tests;
