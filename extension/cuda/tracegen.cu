#include <cstddef>
#include <cstdint>

#include "fp.h"
#include "launcher.cuh"

namespace {

constexpr uint32_t BLOCK_BYTES = 4;
constexpr uint32_t REGISTER_BITS = 5;
constexpr uint32_t POINTER_BITS = 29;
constexpr uint32_t MAX_READS = 8;
constexpr uint32_t MAX_WRITES = 4;
constexpr uint32_t READ_AUX = 3;
constexpr uint32_t WRITE_AUX = READ_AUX + BLOCK_BYTES;

struct Record {
    uint32_t pc;
    uint32_t timestamp;
    uint8_t registers[3];
    uint32_t addresses[3];
    uint32_t reg_prev[3];
    uint32_t read_prev[MAX_READS];
    uint32_t write_prev[MAX_WRITES];
    uint8_t prev_data[MAX_WRITES][BLOCK_BYTES];
    uint32_t inputs[2][8];
};

static_assert(alignof(Record) == 4 && sizeof(Record) == 164);
static_assert(offsetof(Record, pc) == 0 && offsetof(Record, timestamp) == 4);
static_assert(offsetof(Record, registers) == 8 && offsetof(Record, addresses) == 12);
static_assert(offsetof(Record, reg_prev) == 24 && offsetof(Record, read_prev) == 36);
static_assert(offsetof(Record, write_prev) == 68 && offsetof(Record, prev_data) == 84);
static_assert(offsetof(Record, inputs) == 100);
static_assert(alignof(Fp) == 4 && sizeof(Fp) == 4);

struct ColumnOffsets {
    uint32_t active, pc, timestamp;
    uint32_t reg_index, address_bits, slack_bits;
    uint32_t reg_aux, read_aux, write_aux;
    uint32_t lhs, rhs, product_bits, product_q, output_bits, output_q;
};

struct GpuPlan {
    ColumnOffsets columns;
    uint32_t sizes[3];
    uint32_t limit;
    uint32_t timestamp_bits;
    uint32_t range_bits;
    uint32_t product_degree;
    uint32_t product_inputs[4][2];
    uint32_t product_count;
    uint32_t output_len;
    uint32_t product_q_bits;
    uint32_t reduction_q_bits;
};

static_assert(sizeof(ColumnOffsets) == 60);
static_assert(alignof(GpuPlan) == 4 && sizeof(GpuPlan) == 136);
static_assert(offsetof(GpuPlan, columns) == 0 && offsetof(GpuPlan, sizes) == 60);
static_assert(offsetof(GpuPlan, limit) == 72 && offsetof(GpuPlan, timestamp_bits) == 76);
static_assert(offsetof(GpuPlan, range_bits) == 80 && offsetof(GpuPlan, product_degree) == 84);
static_assert(offsetof(GpuPlan, product_inputs) == 88 && offsetof(GpuPlan, product_count) == 120);
static_assert(offsetof(GpuPlan, output_len) == 124 && offsetof(GpuPlan, product_q_bits) == 128);
static_assert(offsetof(GpuPlan, reduction_q_bits) == 132);

struct Row {
    Fp *first;
    size_t stride;

    __device__ void set(uint32_t column, uint32_t value) const {
        first[column * stride] = Fp(value);
    }

    __device__ void set_bit(uint32_t column, bool bit) const {
        first[column * stride] = bit ? Fp::one() : Fp::zero();
    }

    __device__ void zero(uint32_t begin, uint32_t len) const {
        for (uint32_t i = 0; i < len; ++i) {
            first[(begin + i) * stride] = Fp::zero();
        }
    }

    __device__ void write_bits(uint32_t begin, uint64_t value, uint32_t len) const {
        for (uint32_t i = 0; i < len; ++i) {
            set_bit(begin + i, (value >> i) & 1);
        }
    }
};

// The pinned GPU checker stores plain u32 counts and field-encodes them in its own trace.
// Aggregate matching requests within a warp, especially the frequent zero quotients.
__device__ void add_count(uint32_t *counts, uint32_t value, uint32_t bits) {
    const uint32_t bin = (1u << bits) - 1 + value;
    const uint32_t matches = __match_any_sync(__activemask(), bin);
    const uint32_t lane = threadIdx.x % WARP_SIZE;
    if (lane == static_cast<uint32_t>(__ffs(matches) - 1)) {
        atomicAdd(counts + bin, __popc(matches));
    }
}

__device__ void fill_memory_aux(
    Row row, uint32_t first, uint32_t previous, uint32_t current, const GpuPlan &plan,
    uint32_t *counts
) {
    row.set(first, previous);
    uint32_t difference = current - previous - 1;
    uint32_t remaining = plan.timestamp_bits;
    const uint32_t mask = (1u << plan.range_bits) - 1;
    #pragma unroll
    for (uint32_t limb = 0; limb < READ_AUX - 1; ++limb) {
        const uint32_t value = difference & mask;
        const uint32_t bits = min(remaining, plan.range_bits);
        row.set(first + limb + 1, value);
        add_count(counts, value, bits);
        remaining -= bits;
        difference >>= plan.range_bits;
    }
}

__device__ void fill_adapter(Row row, const Record &record, const GpuPlan &plan, uint32_t *counts) {
    const auto &col = plan.columns;
    row.set(col.active, 1);
    row.set(col.pc, record.pc % Fp::P);
    row.set(col.timestamp, record.timestamp);
    uint32_t timestamp = record.timestamp;

    #pragma unroll
    for (uint32_t i = 0; i < 3; ++i) {
        const bool active = plan.sizes[i] != 0;
        const uint32_t address = active ? record.addresses[i] : 0;
        const uint32_t slack = active ? plan.limit - plan.sizes[i] - address : 0;
        row.write_bits(
            col.reg_index + i * REGISTER_BITS, active ? record.registers[i] / BLOCK_BYTES : 0,
            REGISTER_BITS
        );
        row.write_bits(col.address_bits + i * POINTER_BITS, address, POINTER_BITS);
        row.write_bits(col.slack_bits + i * POINTER_BITS, slack, POINTER_BITS);
        const uint32_t first = col.reg_aux + i * READ_AUX;
        if (active) {
            fill_memory_aux(row, first, record.reg_prev[i], timestamp++, plan, counts);
        } else {
            row.zero(first, READ_AUX);
        }
    }

    const uint32_t reads = (plan.sizes[1] + plan.sizes[2]) / BLOCK_BYTES;
    for (uint32_t i = 0; i < reads; ++i) {
        fill_memory_aux(row, col.read_aux + i * READ_AUX, record.read_prev[i], timestamp++, plan, counts);
    }
    row.zero(col.read_aux + reads * READ_AUX, (MAX_READS - reads) * READ_AUX);

    const uint32_t writes = plan.sizes[0] / BLOCK_BYTES;
    for (uint32_t i = 0; i < writes; ++i) {
        const uint32_t first = col.write_aux + i * WRITE_AUX;
        fill_memory_aux(row, first, record.write_prev[i], timestamp++, plan, counts);
        #pragma unroll
        for (uint32_t j = 0; j < BLOCK_BYTES; ++j) {
            row.set(first + READ_AUX + j, record.prev_data[i][j]);
        }
    }
    row.zero(col.write_aux + writes * WRITE_AUX, (MAX_WRITES - writes) * WRITE_AUX);
}

__device__ uint64_t input_word(const uint32_t *words, uint32_t index) {
    return uint64_t(words[index * 2]) | (uint64_t(words[index * 2 + 1]) << 32);
}

// Extract a window of the reversed right operand. An index below zero or
// above the operand width contributes zero to the convolution.
__device__ uint64_t window(uint64_t lo, uint64_t hi, int start) {
    if (start <= -64 || start >= 128) {
        return 0;
    }
    if (start < 0) {
        return lo << -start;
    }
    if (start == 0) {
        return lo;
    }
    if (start < 64) {
        return (lo >> start) | (hi << (64 - start));
    }
    return hi >> (start - 64);
}

template <uint32_t DEGREE, uint32_t PRODUCTS>
__device__ void fill_arithmetic(
    Row row, const Record &record, const GpuPlan &plan, const uint64_t *masks, uint32_t *counts
) {
    constexpr uint32_t WORDS_PER_PRODUCT = 2 * DEGREE / 64;
    constexpr uint32_t RAW_WORDS = WORDS_PER_PRODUCT * PRODUCTS;
    const auto &col = plan.columns;
    const uint32_t lhs_words = plan.sizes[1] / sizeof(uint64_t);
    const uint32_t rhs_words = plan.sizes[2] / sizeof(uint64_t);

    const uint64_t lhs[2] = {
        input_word(record.inputs[0], 0),
        lhs_words == 2 ? input_word(record.inputs[0], 1) : 0
    };
    const uint64_t rhs[2] = {
        input_word(record.inputs[1], 0),
        rhs_words == 2 ? input_word(record.inputs[1], 1) : 0
    };
    const uint64_t reversed_rhs[2] = {__brevll(rhs[0]), __brevll(rhs[1])};

    for (uint32_t i = 0; i < lhs_words; ++i) {
        row.write_bits(col.lhs + i * 64, lhs[i], 64);
    }
    for (uint32_t i = 0; i < rhs_words; ++i) {
        row.write_bits(col.rhs + i * 64, rhs[i], 64);
    }

    uint64_t raw[RAW_WORDS];
    #pragma unroll
    for (uint32_t p = 0; p < PRODUCTS; ++p) {
        const uint32_t lhs_word = plan.product_inputs[p][0];
        const uint32_t rhs_word = plan.product_inputs[p][1];
        const uint64_t reversed_low = DEGREE == 128 ? reversed_rhs[1] : reversed_rhs[rhs_word];
        const uint64_t reversed_high = DEGREE == 128 ? reversed_rhs[0] : 0;
        #pragma unroll
        for (uint32_t w = 0; w < WORDS_PER_PRODUCT; ++w) {
            // Leave the final bit of each product unset to align the next product.
            const uint32_t width = w + 1 == WORDS_PER_PRODUCT ? 63 : 64;
            uint64_t packed = 0;
            for (uint32_t bit = 0; bit < width; ++bit) {
                const uint32_t k = w * 64 + bit;
                const int start = int(DEGREE - 1) - int(k);
                uint32_t sum = __popcll(lhs[lhs_word] & window(reversed_low, reversed_high, start));
                if constexpr (DEGREE == 128) {
                    sum += __popcll(lhs[1] & window(reversed_low, reversed_high, start + 64));
                }
                const uint32_t column = p * (2 * DEGREE - 1) + k;
                row.set_bit(col.product_bits + column, sum & 1);
                row.set(col.product_q + column, sum >> 1);
                add_count(counts, sum >> 1, plan.product_q_bits);
                packed |= uint64_t(sum & 1) << bit;
            }
            raw[p * WORDS_PER_PRODUCT + w] = packed;
        }
    }

    for (uint32_t i = 0; i < plan.output_len; ++i) {
        uint32_t sum = 0;
        #pragma unroll
        for (uint32_t w = 0; w < RAW_WORDS; ++w) {
            sum += __popcll(raw[w] & masks[i * RAW_WORDS + w]);
        }
        row.set_bit(col.output_bits + i, sum & 1);
        row.set(col.output_q + i, sum >> 1);
        add_count(counts, sum >> 1, plan.reduction_q_bits);
    }
}

template <uint32_t DEGREE, uint32_t PRODUCTS>
__global__ void tracegen(
    Fp *trace, size_t height, uint32_t width, const Record *records, size_t rows_used,
    const __grid_constant__ GpuPlan plan, const uint64_t *masks, uint32_t *counts
) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= height) {
        return;
    }
    Row row{trace + index, height};
    if (index >= rows_used) {
        row.zero(0, width);
        return;
    }

    const Record &record = records[index];
    fill_adapter(row, record, plan, counts);
    if constexpr (PRODUCTS != 0) {
        fill_arithmetic<DEGREE, PRODUCTS>(row, record, plan, masks, counts);
    }
}

} // namespace

extern "C" int openvm_binary_field_tracegen(
    Fp *trace, size_t height, uint32_t width, const void *records, size_t rows_used,
    const void *host_plan, const uint64_t *masks, uint32_t *counts, cudaStream_t stream
) {
    const auto &plan = *static_cast<const GpuPlan *>(host_plan);
    const auto *input = static_cast<const Record *>(records);
    const auto [grid, block] = kernel_launch_params(height, 128);

    if (plan.product_count == 0) {
        tracegen<0, 0><<<grid, block, 0, stream>>>(trace, height, width, input, rows_used, plan, masks, counts);
    } else if (plan.product_degree == 128) {
        tracegen<128, 1><<<grid, block, 0, stream>>>(trace, height, width, input, rows_used, plan, masks, counts);
    } else if (plan.product_count == 4) {
        tracegen<64, 4><<<grid, block, 0, stream>>>(trace, height, width, input, rows_used, plan, masks, counts);
    } else if (plan.product_count == 2) {
        tracegen<64, 2><<<grid, block, 0, stream>>>(trace, height, width, input, rows_used, plan, masks, counts);
    } else {
        tracegen<64, 1><<<grid, block, 0, stream>>>(trace, height, width, input, rows_used, plan, masks, counts);
    }
    return cudaGetLastError();
}
