"""
    HelmholtzDecompositionMPIExt — batch decomposition across MPI ranks.

Splits [`helmholtz_decompose_batch`](@ref)'s batch into contiguous per-rank blocks, decomposes each
block locally, and `Allgatherv`s so every rank ends with the whole batch in input order.

A [`HelmholtzBatch`](@ref) stores the batch axis last, so a rank's block is a contiguous run of
elements in every one of its arrays and is gathered in place — no packing buffer, and no
`Vector{NamedTuple}` with an abstract element type.

Call `MPI.Init()` first.
"""
module HelmholtzDecompositionMPIExt

using HelmholtzDecomposition: HelmholtzDecomposition as HD
using ComputationalBackends: ComputationalBackends
using MPI: MPI

# Contiguous block (1-based, inclusive) of `n` items for `rank` of `nranks`.
function _block(n::Int, nranks::Int, rank::Int)
    base, rem = divrem(n, nranks)
    len = base + (rank < rem ? 1 : 0)
    start = rank * base + min(rank, rem) + 1
    return start:(start + len - 1)
end

# Every array carrying the batch axis, in a fixed order shared by all ranks.
_arrays(b::HD.HelmholtzBatch) =
    (b.u_rot, b.u_div, b.u_harm, b.χ, b.divergence, b.rotation_potential...)

# Gather one array whose last axis is the batch: each rank owns a contiguous run of `stride`
# elements per field.
function _gather!(A, nf::Int, nranks::Int, rank::Int, comm)
    stride = length(A) ÷ nf
    mine = _block(nf, nranks, rank)
    counts = Cint[stride * length(_block(nf, nranks, r)) for r in 0:(nranks - 1)]
    send = view(vec(A), (stride * (first(mine) - 1) + 1):(stride * last(mine)))
    MPI.Allgatherv!(collect(send), MPI.VBuffer(vec(A), counts), comm)
    return A
end

# `N`, `P` and `T` are read from the plan. `HelmholtzBatch`'s later parameters are constrained by
# `T`, so a method parameterising the batch is ambiguous with the generic refusal.
function HD._decompose_batch!(
    b::ComputationalBackends.AbstractMPIBackend, batch::HD.HelmholtzBatch, fields,
    plan::HD.HelmholtzPlan{N,P,T},
) where {N,P,T}
    MPI.Initialized() || throw(ArgumentError(
        "MPI is not initialized — call `MPI.Init()` before `helmholtz_decompose_batch`."))
    comm = b.comm === nothing ? MPI.COMM_WORLD : b.comm
    rank = MPI.Comm_rank(comm)
    nranks = MPI.Comm_size(comm)

    items = collect(fields)
    nf = length(items)
    nf == 0 && return batch

    # The rank's own inner backend, as named on the `MPIBackend`, on a host plan: a rank owns a block of
    # the batch, so how it works through that block is a separate choice from how ranks divide it.
    exec = HD._field_execution(plan, ComputationalBackends.local_backend(b))
    ws = HD._allocate_workspace(plan, exec)
    try
        for i in _block(nf, nranks, rank)
            HD._decompose_slice!(batch, i, items[i], plan, ws, exec)
        end
    finally
        HD.close!(ws)
    end

    for A in _arrays(batch)
        _gather!(A, nf, nranks, rank, comm)
    end
    _gather!(batch.harmonic_fraction, nf, nranks, rank, comm)
    _gather!(batch.residual_fraction, nf, nranks, rank, comm)

    # The solve outcomes are structs, so they ride in one scalar buffer: `converged`, `iterations` and
    # `residual` for each of the primal and dual solves that reports one; an exact transform reports none.
    outcomes(i) = (HD._outcome_at(batch.χ_solve, i), batch.rot_solve[i]...)
    w = 3 * count(!isnothing, outcomes(1))
    w == 0 && return batch
    flat = zeros(T, w * nf)
    for i in _block(nf, nranks, rank)
        _pack!(flat, w * (i - 1), outcomes(i))
    end
    _gather!(flat, nf, nranks, rank, comm)
    for i in 1:nf
        got = _unpack(outcomes(i), flat, w * (i - 1), T)
        HD._set_outcome!(batch.χ_solve, i, first(got))
        batch.rot_solve[i] = Base.tail(got)
    end
    return batch
end

function _pack!(flat, o::Int, outcomes::Tuple)
    for s in outcomes
        s === nothing && continue
        flat[o + 1], flat[o + 2], flat[o + 3] = s.converged, s.iterations, s.residual
        o += 3
    end
    return flat
end

# `outcomes` with each reported one read back from `flat` at offset `o` on.
_unpack(::Tuple{}, flat, o::Int, ::Type{T}) where {T} = ()
function _unpack(outcomes::Tuple, flat, o::Int, ::Type{T}) where {T}
    s, o′ = _unpack_one(first(outcomes), flat, o, T)
    return (s, _unpack(Base.tail(outcomes), flat, o′, T)...)
end
_unpack_one(::Nothing, flat, o::Int, ::Type{T}) where {T} = (nothing, o)
_unpack_one(::HD.FlowTransformBindings.SolverResult, flat, o::Int, ::Type{T}) where {T} =
    (HD.FlowTransformBindings.SolverResult{T}(!iszero(flat[o + 1]), Int(flat[o + 2]), flat[o + 3]), o + 3)

end # module
