fn main() {
    #[cfg(feature = "cuda")]
    {
        use openvm_cuda_builder::{cuda_available, CudaBuilder};

        if !cuda_available() {
            return;
        }
        assert!(
            std::env::var_os("DEP_CUDA_COMMON_INCLUDE").is_some(),
            "openvm-cuda-common did not export its CUDA headers"
        );
        let builder = CudaBuilder::new()
            .include_from_dep("DEP_CUDA_COMMON_INCLUDE")
            .watch("cuda")
            .library_name("tracegen_gpu_binary_field")
            .file("cuda/tracegen.cu");
        builder.emit_link_directives();
        builder.build();
    }
}
