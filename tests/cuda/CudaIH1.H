#ifndef SmootherTest_CudaIH1_H
#define SmootherTest_CudaIH1_H

#include <cstddef>
#include <string>

namespace smootherTest::cudaIH1
{

struct Context;

std::string deviceName();
Context* create(int nCells, int nLevels, int nCoeffs);
void destroy(Context* context) noexcept;
void uploadSchedule
(
    Context* context,
    const int* levelStarts,
    const int* waveCells,
    const int* rowStarts,
    const int* cols,
    const double* coeffs,
    const double* diag
);
void uploadSource(Context* context, const double* source);
void uploadPsi(Context* context, const double* psi);
void downloadPsi(Context* context, double* psi);
double buildOneSweepGraph(Context* context, int threadsPerBlock);
double runSweeps
(
    Context* context,
    int nSweeps,
    int threadsPerBlock,
    bool useGraph
);

} // namespace smootherTest::cudaIH1

#endif
