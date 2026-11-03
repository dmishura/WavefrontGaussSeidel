#include "CudaIH1.H"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace smootherTest::cudaIH1
{
namespace
{
void check(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error
        (
            std::string(operation) + ": " + cudaGetErrorString(status)
        );
}

__global__ void ih1LevelKernel
(
    int levelBegin,
    int levelEnd,
    const int* waveCells,
    const int* rowStarts,
    const int* cols,
    const double* coeffs,
    const double* diag,
    const double* source,
    double* psi
)
{
    const int row = levelBegin + blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= levelEnd) return;

    const int cell = waveCells[row];
    double value = source[cell];
    for (int p=rowStarts[row]; p<rowStarts[row + 1]; ++p)
        value -= coeffs[p]*psi[cols[p]];
    psi[cell] = value/diag[row];
}
} // namespace

struct Context
{
    int nCells;
    int nLevels;
    int nCoeffs;
    int* levelStarts = nullptr;
    int* waveCells = nullptr;
    int* rowStarts = nullptr;
    int* cols = nullptr;
    double* coeffs = nullptr;
    double* diag = nullptr;
    double* source = nullptr;
    double* psi = nullptr;
    std::vector<int> hostLevelStarts;
};

std::string deviceName()
{
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    return properties.name;
}

Context* create(const int nCells, const int nLevels, const int nCoeffs)
{
    if (nCells <= 0 || nLevels <= 0 || nCoeffs < 0)
        throw std::runtime_error("invalid CUDA IH1 dimensions");
    Context* context = new Context{nCells, nLevels, nCoeffs};
    try
    {
        check(cudaMalloc(&context->levelStarts, (nLevels + 1)*sizeof(int)), "cudaMalloc levelStarts");
        check(cudaMalloc(&context->waveCells, nCells*sizeof(int)), "cudaMalloc waveCells");
        check(cudaMalloc(&context->rowStarts, (nCells + 1)*sizeof(int)), "cudaMalloc rowStarts");
        if (nCoeffs)
        {
            check(cudaMalloc(&context->cols, nCoeffs*sizeof(int)), "cudaMalloc cols");
            check(cudaMalloc(&context->coeffs, nCoeffs*sizeof(double)), "cudaMalloc coeffs");
        }
        check(cudaMalloc(&context->diag, nCells*sizeof(double)), "cudaMalloc diag");
        check(cudaMalloc(&context->source, nCells*sizeof(double)), "cudaMalloc source");
        check(cudaMalloc(&context->psi, nCells*sizeof(double)), "cudaMalloc psi");
    }
    catch (...)
    {
        destroy(context);
        throw;
    }
    return context;
}

void destroy(Context* context) noexcept
{
    if (!context) return;
    if (context->levelStarts) cudaFree(context->levelStarts);
    if (context->waveCells) cudaFree(context->waveCells);
    if (context->rowStarts) cudaFree(context->rowStarts);
    if (context->cols) cudaFree(context->cols);
    if (context->coeffs) cudaFree(context->coeffs);
    if (context->diag) cudaFree(context->diag);
    if (context->source) cudaFree(context->source);
    if (context->psi) cudaFree(context->psi);
    delete context;
}

void uploadSchedule
(
    Context* c,
    const int* levelStarts,
    const int* waveCells,
    const int* rowStarts,
    const int* cols,
    const double* coeffs,
    const double* diag
)
{
    c->hostLevelStarts.assign(levelStarts, levelStarts + c->nLevels + 1);
    check(cudaMemcpy(c->levelStarts, levelStarts, (c->nLevels + 1)*sizeof(int), cudaMemcpyHostToDevice), "copy levelStarts");
    check(cudaMemcpy(c->waveCells, waveCells, c->nCells*sizeof(int), cudaMemcpyHostToDevice), "copy waveCells");
    check(cudaMemcpy(c->rowStarts, rowStarts, (c->nCells + 1)*sizeof(int), cudaMemcpyHostToDevice), "copy rowStarts");
    if (c->nCoeffs)
    {
        check(cudaMemcpy(c->cols, cols, c->nCoeffs*sizeof(int), cudaMemcpyHostToDevice), "copy cols");
        check(cudaMemcpy(c->coeffs, coeffs, c->nCoeffs*sizeof(double), cudaMemcpyHostToDevice), "copy coeffs");
    }
    check(cudaMemcpy(c->diag, diag, c->nCells*sizeof(double), cudaMemcpyHostToDevice), "copy diag");
}

void uploadSource(Context* c, const double* source)
{
    check(cudaMemcpy(c->source, source, c->nCells*sizeof(double), cudaMemcpyHostToDevice), "copy source");
}

void uploadPsi(Context* c, const double* psi)
{
    check(cudaMemcpy(c->psi, psi, c->nCells*sizeof(double), cudaMemcpyHostToDevice), "copy psi");
}

void downloadPsi(Context* c, double* psi)
{
    check(cudaMemcpy(psi, c->psi, c->nCells*sizeof(double), cudaMemcpyDeviceToHost), "copy psi back");
}

double runSweeps(Context* c, const int nSweeps, const int threadsPerBlock)
{
    if (nSweeps < 1 || threadsPerBlock < 1)
        throw std::runtime_error("invalid CUDA IH1 launch parameters");
    cudaEvent_t begin{}, end{};
    check(cudaEventCreate(&begin), "cudaEventCreate begin");
    try
    {
        check(cudaEventCreate(&end), "cudaEventCreate end");
        check(cudaEventRecord(begin), "cudaEventRecord begin");
        for (int sweep=0; sweep<nSweeps; ++sweep)
        {
            for (int level=0; level<c->nLevels; ++level)
            {
                // Event-ordered launches on the default stream provide the
                // global dependency barrier between consecutive wavefronts.
                // Rows within one level have no LDU dependency edges.
                const int beginRow = c->hostLevelStarts[level];
                const int endRow = c->hostLevelStarts[level + 1];
                const int rowCount = endRow - beginRow;
                if (!rowCount) continue;
                const int blocks = (rowCount + threadsPerBlock - 1)/threadsPerBlock;
                ih1LevelKernel<<<blocks, threadsPerBlock>>>
                (
                    beginRow, endRow, c->waveCells, c->rowStarts, c->cols,
                    c->coeffs, c->diag, c->source, c->psi
                );
                check(cudaGetLastError(), "launch IH1 wavefront level");
            }
        }
        check(cudaEventRecord(end), "cudaEventRecord end");
        check(cudaEventSynchronize(end), "cudaEventSynchronize end");
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, begin, end), "cudaEventElapsedTime");
        cudaEventDestroy(end);
        cudaEventDestroy(begin);
        return elapsed;
    }
    catch (...)
    {
        cudaEventDestroy(end);
        cudaEventDestroy(begin);
        throw;
    }
}

} // namespace smootherTest::cudaIH1
