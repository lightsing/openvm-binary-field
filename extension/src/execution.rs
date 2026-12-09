use std::borrow::{Borrow, BorrowMut};

use openvm_binary_field_model::{Field, Operation, DESCRIPTOR_BYTES};
use openvm_circuit::{
    arch::{
        E2PreCompute, EmptyMultiRowLayout, ExecuteFunc, ExecutionCtxTrait, ExecutionError,
        InterpreterExecutor, InterpreterMeteredExecutor, MeteredExecutionCtxTrait,
        PreflightExecutor, RecordArena, StaticProgramError, VmExecState, VmStateMut,
    },
    system::memory::online::{GuestMemory, TracingMemory},
};
use openvm_circuit_derive::create_handler;
use openvm_circuit_primitives::AlignedBytesBorrow;
use openvm_instructions::{
    instruction::Instruction,
    program::DEFAULT_PC_STEP,
    riscv::{RV32_MEMORY_AS, RV32_REGISTER_AS},
    VmOpcode,
};
use openvm_rv32im_circuit::adapters::{tracing_read, tracing_write};

use crate::stark::p3_field::PrimeField32;

pub(crate) const BLOCK: usize = 4;
pub(crate) const POINTER_BITS: usize = 29;
pub(crate) const MAX_READS: usize = 8;
pub(crate) const MAX_WRITES: usize = 4;
pub(crate) const OUTPUT: usize = 0;
pub(crate) const LHS: usize = 1;
pub(crate) const RHS: usize = 2;

#[derive(Clone, Copy, Debug)]
pub(crate) struct InstructionSpec {
    pub opcode: VmOpcode,
    pub field: Field,
    pub operation: Operation,
    pub limit: u32,
}

impl InstructionSpec {
    pub fn sizes(self) -> [usize; 3] {
        let width = self.field.bytes();
        match self.operation {
            Operation::Setup => [0, DESCRIPTOR_BYTES, 0],
            Operation::Mul => [width, width, width],
            Operation::MulBase => [width, width, 8],
        }
    }

    pub fn name(self) -> &'static str {
        match self.operation {
            Operation::Mul => "BINARY_FIELD_MUL",
            Operation::Setup => "BINARY_FIELD_SETUP",
            Operation::MulBase => "BINARY_FIELD_MUL_BASE",
        }
    }

    fn decode<F: PrimeField32>(
        &self,
        pc: u32,
        instruction: &Instruction<F>,
    ) -> Result<Precompute<'_>, StaticProgramError> {
        let [a, b, c, d, e, f, g] = [
            instruction.a,
            instruction.b,
            instruction.c,
            instruction.d,
            instruction.e,
            instruction.f,
            instruction.g,
        ]
        .map(|value| value.as_canonical_u32());
        let registers = [a, b, c];
        if instruction.opcode != self.opcode
            || d != RV32_REGISTER_AS
            || e != RV32_MEMORY_AS
            || f != 0
            || g != 0
            || registers.iter().zip(self.sizes()).any(|(&offset, size)| {
                offset >= 32 * BLOCK as u32
                    || offset % BLOCK as u32 != 0
                    || (size == 0 && offset != 0)
            })
        {
            return Err(StaticProgramError::InvalidInstruction(pc));
        }
        Ok(Precompute {
            registers: registers.map(|offset| offset as u8),
            spec: self,
        })
    }
}

#[derive(Clone, Copy, AlignedBytesBorrow)]
#[repr(C)]
struct Precompute<'a> {
    registers: [u8; 3],
    // OpenVM keeps the executor inventory borrowed for the interpreter's lifetime.
    spec: &'a InstructionSpec,
}

#[derive(Clone, Copy, Default, AlignedBytesBorrow)]
#[repr(C)]
pub(crate) struct Record {
    pub pc: u32,
    pub timestamp: u32,
    pub registers: [u8; 3],
    pub addresses: [u32; 3],
    pub reg_prev: [u32; 3],
    pub read_prev: [u32; MAX_READS],
    pub write_prev: [u32; MAX_WRITES],
    pub prev_data: [[u8; BLOCK]; MAX_WRITES],
    pub inputs: [[u8; DESCRIPTOR_BYTES]; 2],
}

impl Precompute<'_> {
    fn read(
        self,
        pc: u32,
        mut read: impl FnMut(u32, u32) -> [u8; BLOCK],
    ) -> Result<Record, ExecutionError> {
        let sizes = self.spec.sizes();
        let mut record = Record {
            pc,
            registers: self.registers,
            ..Record::default()
        };
        for (i, size) in sizes.into_iter().enumerate().filter(|&(_, size)| size != 0) {
            let address = u32::from_le_bytes(read(RV32_REGISTER_AS, self.registers[i].into()));
            if address % BLOCK as u32 != 0 || address > self.spec.limit - size as u32 {
                return Err(ExecutionError::Fail {
                    pc,
                    msg: "binary-field pointer is unaligned or out of bounds",
                });
            }
            record.addresses[i] = address;
        }

        for i in [LHS, RHS] {
            for (j, input) in record.inputs[i - 1][..sizes[i]]
                .chunks_exact_mut(BLOCK)
                .enumerate()
            {
                input.copy_from_slice(&read(
                    RV32_MEMORY_AS,
                    record.addresses[i] + (j * BLOCK) as u32,
                ));
            }
        }
        Ok(record)
    }

    fn compute(self, record: &Record) -> Result<[u8; 16], ExecutionError> {
        if self.spec.operation == Operation::Setup {
            return if record.inputs[0] == self.spec.field.descriptor() {
                Ok([0; 16])
            } else {
                Err(ExecutionError::Fail {
                    pc: record.pc,
                    msg: "binary-field setup descriptor mismatch",
                })
            };
        }

        // Unused input bytes are zero, including the high half of a mixed right operand.
        let [lhs, rhs] = record
            .inputs
            .map(|bytes| u128::from_le_bytes(bytes[..16].try_into().unwrap()));
        let result = match self.spec.operation {
            Operation::Mul => self.spec.field.multiply(lhs, rhs),
            Operation::MulBase => self.spec.field.multiply_base(lhs, rhs as u64),
            Operation::Setup => unreachable!(),
        };
        Ok(result.to_le_bytes())
    }

    fn write(self, address: u32, output: [u8; 16], mut write: impl FnMut(u32, [u8; BLOCK])) {
        for (i, bytes) in output[..self.spec.sizes()[OUTPUT]]
            .chunks_exact(BLOCK)
            .enumerate()
        {
            write(address + (i * BLOCK) as u32, bytes.try_into().unwrap());
        }
    }
}

#[derive(Clone)]
pub struct BinaryExecutor(pub(crate) InstructionSpec);

impl<F: PrimeField32> InterpreterExecutor<F> for BinaryExecutor {
    fn pre_compute_size(&self) -> usize {
        size_of::<Precompute<'_>>()
    }

    fn pre_compute<Ctx: ExecutionCtxTrait>(
        &self,
        pc: u32,
        instruction: &Instruction<F>,
        data: &mut [u8],
    ) -> Result<ExecuteFunc<F, Ctx>, StaticProgramError> {
        *data.borrow_mut() = self.0.decode(pc, instruction)?;
        Ok(execute_handler::<F, Ctx>)
    }
}

impl<F: PrimeField32> InterpreterMeteredExecutor<F> for BinaryExecutor {
    fn metered_pre_compute_size(&self) -> usize {
        size_of::<E2PreCompute<Precompute<'_>>>()
    }

    fn metered_pre_compute<Ctx: MeteredExecutionCtxTrait>(
        &self,
        chip_idx: usize,
        pc: u32,
        instruction: &Instruction<F>,
        data: &mut [u8],
    ) -> Result<ExecuteFunc<F, Ctx>, StaticProgramError> {
        *data.borrow_mut() = E2PreCompute {
            chip_idx: chip_idx as u32,
            data: self.0.decode(pc, instruction)?,
        };
        Ok(execute_metered_handler::<F, Ctx>)
    }
}

fn execute_runtime<F: PrimeField32, Ctx: ExecutionCtxTrait>(
    precompute: Precompute<'_>,
    state: &mut VmExecState<F, GuestMemory, Ctx>,
) -> Result<(), ExecutionError> {
    let record = precompute.read(state.pc(), |space, ptr| state.vm_read(space, ptr))?;
    let output = precompute.compute(&record)?;
    precompute.write(record.addresses[OUTPUT], output, |ptr, bytes| {
        state.vm_write(RV32_MEMORY_AS, ptr, &bytes)
    });
    state.set_pc(record.pc.wrapping_add(DEFAULT_PC_STEP));
    Ok(())
}

#[create_handler]
unsafe fn execute_impl<F: PrimeField32, Ctx: ExecutionCtxTrait>(
    data: *const u8,
    state: &mut VmExecState<F, GuestMemory, Ctx>,
) -> Result<(), ExecutionError> {
    // SAFETY: the interpreter reserves and initializes pre_compute_size bytes.
    let args: &Precompute<'_> =
        unsafe { std::slice::from_raw_parts(data, size_of::<Precompute<'_>>()) }.borrow();
    execute_runtime(*args, state)
}

#[create_handler]
unsafe fn execute_metered_impl<F: PrimeField32, Ctx: MeteredExecutionCtxTrait>(
    data: *const u8,
    state: &mut VmExecState<F, GuestMemory, Ctx>,
) -> Result<(), ExecutionError> {
    // SAFETY: the interpreter reserves and initializes metered_pre_compute_size bytes.
    let args: &E2PreCompute<Precompute<'_>> =
        unsafe { std::slice::from_raw_parts(data, size_of::<E2PreCompute<Precompute<'_>>>()) }
            .borrow();
    state.ctx.on_height_change(args.chip_idx as usize, 1);
    execute_runtime(args.data, state)
}

impl<F: PrimeField32, RA> PreflightExecutor<F, RA> for BinaryExecutor
where
    for<'a> RA: RecordArena<'a, EmptyMultiRowLayout, &'a mut Record>,
{
    fn execute(
        &self,
        state: VmStateMut<F, TracingMemory, RA>,
        instruction: &Instruction<F>,
    ) -> Result<(), ExecutionError> {
        let precompute = self.0.decode(*state.pc, instruction)?;
        let timestamp = state.memory.timestamp;
        let mut reg_prev = [0; 3];
        let mut active_regs = self
            .0
            .sizes()
            .into_iter()
            .enumerate()
            .filter_map(|(i, size)| (size != 0).then_some(i));
        let mut read_prev = [0; MAX_READS];
        let mut heap_reads = read_prev.iter_mut();
        let mut record = precompute.read(*state.pc, |space, ptr| {
            let prev = if space == RV32_REGISTER_AS {
                &mut reg_prev[active_regs.next().unwrap()]
            } else {
                heap_reads.next().unwrap()
            };
            tracing_read(state.memory, space, ptr, prev)
        })?;
        let output = precompute.compute(&record)?;
        record.timestamp = timestamp;
        record.reg_prev = reg_prev;
        record.read_prev = read_prev;
        let mut writes = record.write_prev.iter_mut().zip(&mut record.prev_data);
        precompute.write(record.addresses[OUTPUT], output, |ptr, bytes| {
            let (prev, data) = writes.next().unwrap();
            tracing_write(state.memory, RV32_MEMORY_AS, ptr, bytes, prev, data);
        });
        *state.ctx.alloc(EmptyMultiRowLayout::default()) = record;
        *state.pc = state.pc.wrapping_add(DEFAULT_PC_STEP);
        Ok(())
    }

    fn get_opcode_name(&self, _: usize) -> String {
        self.0.name().to_string()
    }
}
