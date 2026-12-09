use openvm_circuit::arch::{Arena, DenseRecordArena, EmptyMultiRowLayout, MatrixRecordArena};

use crate::{execution::Record, stark::p3_field::PrimeField32};

pub(crate) fn dense_to_matrix<F: PrimeField32>(
    mut arena: DenseRecordArena,
    width: usize,
) -> MatrixRecordArena<F> {
    assert!(width * size_of::<F>() >= size_of::<Record>());
    assert_eq!(arena.allocated().len() % size_of::<Record>(), 0);
    let rows = arena.allocated().len() / size_of::<Record>();
    let mut matrix = MatrixRecordArena::with_capacity(rows, width);
    arena
        .get_record_seeker::<&mut Record, EmptyMultiRowLayout>()
        .transfer_to_matrix_arena(&mut matrix);
    matrix
}
