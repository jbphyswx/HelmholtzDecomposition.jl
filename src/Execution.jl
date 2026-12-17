# Where the loops of one decomposition run. The operators are FlowGeometries': `FaceMetrics`,
# `gradient!`, `divergence!`, `curl!`, `rotational_velocity!`, `to_faces!`, `to_centres!` and the
# assembled `LaplacianCoefficients` with its multigrid hierarchy, all under `FlowGeometries.Operators`.

"""
    resolve_execution_backend(backend) -> concrete backend

The backend a single decomposition's own loops run on, resolved once at plan time and passed to
`FlowGeometries.Execution` as it is.

`AutoBackend` is [`LoopSizedThreads`](@ref). A `GPUBackend` runs FlowGeometries' loops through its
KernelAbstractions extension, which FlowGeometries asks for where it first allocates or moves an array.

`DistributedBackend` and `MPIBackend` spread *fields across processes*, which is
[`helmholtz_decompose_batch`](@ref)'s axis; one field's own loops run on the calling process under the
inner backend.
"""
resolve_execution_backend(b::ComputationalBackends.AbstractSerialBackend) = b
resolve_execution_backend(b::ComputationalBackends.AbstractThreadedBackend) = b
resolve_execution_backend(b::ComputationalBackends.AbstractGPUBackend) = b
resolve_execution_backend(::ComputationalBackends.AbstractAutoBackend) = LoopSizedThreads()

"""
    LoopSizedThreads(min_per_thread = 16384)

The loops of one decomposition under `AutoBackend`: a loop over `n` indices runs threaded when Julia runs
more than one thread and each gets at least `min_per_thread` of them, serially otherwise, so the coarse
levels of a multigrid cycle and the small reductions run on one thread.
"""
struct LoopSizedThreads <: ComputationalBackends.AbstractThreadedBackend
    min_per_thread::Int
end

LoopSizedThreads() = LoopSizedThreads(16384)

"""
    loop_backend(backend, n) -> backend

The backend a loop over `n` cells runs on: [`LoopSizedThreads`](@ref) resolved by `n`, any other
backend as it is. An operator sweeping a grid of `n` cells is handed this, so every loop inside it,
whatever it counts, runs on the one choice.
"""
@inline loop_backend(b, ::Integer) = b
@inline loop_backend(b::LoopSizedThreads, n::Integer) =
    Threads.nthreads() > 1 && n >= b.min_per_thread * Threads.nthreads() ?
        ComputationalBackends.ThreadedBackend() : ComputationalBackends.SerialBackend()

FlowGeometries.Execution.run_indices(f::F, n::Integer, b::LoopSizedThreads,
                                     outs::FlowGeometries.Execution.Written...) where {F} =
    FlowGeometries.Execution.run_indices(f, n, loop_backend(b, n), outs...)

FlowGeometries.Execution.run_chunks(f::F, n::Integer, b::LoopSizedThreads,
                                    outs::FlowGeometries.Execution.Written...) where {F} =
    FlowGeometries.Execution.run_chunks(f, n, loop_backend(b, n), outs...)

FlowGeometries.Execution.reduce_indices(f::F, op::O, init, n::Integer, b::LoopSizedThreads) where {F,O} =
    FlowGeometries.Execution.reduce_indices(f, op, init, n, loop_backend(b, n))

FlowGeometries.Execution.reduce_cells(f::F, op::O, init, dims::NTuple{N,Int}, b::LoopSizedThreads) where {F,O,N} =
    FlowGeometries.Execution.reduce_cells(f, op, init, dims, loop_backend(b, prod(dims)))

FlowGeometries.Execution.run_cells(f::F, dims::NTuple{N,Int}, b::LoopSizedThreads,
                                   outs::FlowGeometries.Execution.Written...) where {F,N} =
    FlowGeometries.Execution.run_cells(f, dims, loop_backend(b, prod(dims)), outs...)

resolve_execution_backend(b::Union{ComputationalBackends.AbstractDistributedBackend,
                                   ComputationalBackends.AbstractMPIBackend}) =
    resolve_execution_backend(ComputationalBackends.local_backend(b))

# The backends whose loops run on the host, over host memory.
const _HostBackend = Union{ComputationalBackends.AbstractSerialBackend,
                           ComputationalBackends.AbstractThreadedBackend}

# Whether a capability is loaded: `true` from the extension that provides it. `_Threads` is the threaded
# batch (OhMyThreads); `_HostFFT` an FFT of host arrays (from any FFT package); `_DeviceFFT` an FFT of device arrays
# through their package's AbstractFFTs implementation (KernelAbstractions with AbstractFFTs).
abstract type _Capability end
struct _Threads <: _Capability end
struct _HostFFT <: _Capability end
struct _DeviceFFT <: _Capability end
_available(::_Capability) = false

# A host buffer of `dims` for a library that transforms host memory alone (FastSphericalHarmonics, FFTW's
# real-to-real transforms), which a field from `backend`'s memory passes through: `nothing` on a host backend,
# whose fields are host arrays.
_host_stage(::_HostBackend, ::Type{T}, ::Dims) where {T} = nothing
_host_stage(::ComputationalBackends.AbstractGPUBackend, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)

# `A`'s values in host memory: `A` itself, or its copy in `stage`.
_to_host(::Nothing, A) = A
_to_host(stage::Array, A) = copyto!(stage, A)

# Where a solve writes the host values of its output `A`, and `A` filled from them.
_host_out(A, ::Nothing) = A
_host_out(_, stage::Array) = stage
_from_host!(A, ::Nothing) = A
_from_host!(A, stage::Array) = copyto!(A, stage)

# Every buffer this package owns: zeroed, in the memory `backend`'s loops write.
@inline _zeros(backend, ::Type{T}, dims::Dims) where {T} =
    fill!(FlowGeometries.Execution.allocate(backend, T, dims...), zero(T))

# Component `c` of a component-last `(dims..., N)` array.
@inline _component(U::AbstractArray, c::Integer, ::Val{N}) where {N} =
    @view U[ntuple(_ -> Colon(), Val(N))..., c]

# The `N` components of a component-last array, as the tuple FlowGeometries' operators take.
@inline _components(U::AbstractArray, ::Val{N}) where {N} = ntuple(c -> _component(U, c, Val(N)), Val(N))
