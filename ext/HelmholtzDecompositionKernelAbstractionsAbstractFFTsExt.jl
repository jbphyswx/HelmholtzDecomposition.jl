# The Cartesian FFT solvers run on the device a `GPUBackend` names, through the AbstractFFTs
# implementation of that device's array package (CUFFT for a `CuArray`).
module HelmholtzDecompositionKernelAbstractionsAbstractFFTsExt

using HelmholtzDecomposition: HelmholtzDecomposition as HD
using KernelAbstractions: KernelAbstractions
using AbstractFFTs: AbstractFFTs

HD._available(::HD._DeviceFFT) = true

end # module
