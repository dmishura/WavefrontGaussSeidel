#ifndef WavefrontGaussSeidel_H
#define WavefrontGaussSeidel_H

#include "lduMatrix.H"

#include <cstdint>
#include <vector>

namespace smootherTest
{

// Packed gather rows in the original lexicographic cell order. Unlike the
// wavefront schedules, row i always represents original cell i.
struct LexicographicPackedSchedule
{
    std::vector<Foam::label> rowStarts;
    std::vector<Foam::label> cols;
    std::vector<Foam::scalar> coeffs;
    std::vector<Foam::scalar> diag;
};

LexicographicPackedSchedule makeLexicographicPackedSchedule
(
    const Foam::lduMatrix& matrix
);

struct WavefrontSchedule
{
    std::vector<Foam::label> levelStarts;
    std::vector<Foam::label> waveCells;
    std::vector<Foam::label> rowStarts;
    std::vector<Foam::label> cols;
    std::vector<Foam::label> localCols;
    std::vector<Foam::label> incomingCounts;
    std::vector<Foam::scalar> coeffs;
    std::vector<Foam::scalar> diag;
};

// Topology-only Index-Kahn ordering shared by the smoother harness and
// multigrid implementations. newToOld is grouped by dependency level.
struct IndexKahnOrdering
{
    std::vector<Foam::label> levelStarts;
    std::vector<Foam::label> newToOld;
    std::vector<Foam::label> oldToNew;
};

struct AdaptiveReadyChunkDiagnostic
{
    Foam::label readySize = 0;
    Foam::label targetWidth = 0;
    Foam::label searchMinWidth = 0;
    Foam::label searchMaxWidth = 0;
    Foam::label chosenChunkSize = 0;
    Foam::label largestGap = 0;
};

struct OneShotGapChunkDiagnostic
{
    Foam::label readySize = 0;
    Foam::label maxWidthBefore = 0;
    Foam::label chosenCut = 0;
    Foam::label largestGap = 0;
    Foam::label processedCellsBefore = 0;
    Foam::label eligibleSample = 0;
    Foam::label upperEdgeCountAfter = 0;
    bool observationStarted = false;
    bool eligible = false;
    bool sampled = false;
    bool upperEdge = false;
    bool decisionAfterChunk = false;
    Foam::label maxWidthAfter = 0;
};

struct OneShotGapExpansionDiagnostics
{
    bool firstEligibleSeen = false;
    Foam::label firstEligibleChunk = -1;
    Foam::label processedCellsBeforeFirstEligible = 0;
    Foam::label readySizeBeforeFirstEligible = 0;
    Foam::label eligibleSamples = 0;
    Foam::label upperEdgeCount = 0;
    bool decisionMade = false;
    bool expanded = false;
    Foam::label decisionChunk = -1;
    Foam::label processedCellsAtDecision = 0;
    Foam::label readySizeBeforeDecision = 0;
    Foam::label switchChunk = -1;
    Foam::label finalMaxWidth = 2048;
    std::uint64_t permutationHash = 0;
    std::vector<OneShotGapChunkDiagnostic> chunks;
};

// Diagnostic-only counters collected directly in the ordinary bounded IH1W
// successor-release path.  A negative head value means that ready was empty.
struct ReleaseImpactChunkDiagnostic
{
    Foam::label chosenChunkSize = 0;
    Foam::label headBefore = -1;
    Foam::label headAfter = -1;
    Foam::label cut = -1;
    Foam::label releasedCount = 0;
    Foam::label releasedBelowCut = 0;
    Foam::label releasedBeforeHead = 0;
    Foam::label headBackstep = 0;
    bool headChanged = false;
};

IndexKahnOrdering makeIndexKahnOrdering
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    Foam::label targetWidth
);

// Ordinary fixed-width IH1W ordering with setup-only release-impact tracing.
// The ordering semantics are identical to makeIndexKahnOrdering.
IndexKahnOrdering makeIndexKahnOrderingReleaseDiagnostic
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    Foam::label targetWidth,
    std::vector<ReleaseImpactChunkDiagnostic>* diagnostics
);

// The same bounded incremental Index-Kahn chunks as makeIndexKahnOrdering,
// with only the orientation of each completed chunk chosen to minimise the
// jump from the final cell of the preceding chunk.
IndexKahnOrdering makeIndexKahnOrderingOriented
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    Foam::label targetWidth
);

// Incremental Kahn ordering with a FIFO active window.  Up to advanceStep
// cells are executed and released at a time; the window is then refilled to
// activeWidth from the smallest currently-ready cell indices.
IndexKahnOrdering makeIndexKahnOrderingSlidingWindow
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    Foam::label activeWidth,
    Foam::label advanceStep
);

// Incremental Index-Kahn ordering with ordinary IH1W ready-set semantics and
// an adaptive chunk boundary.  Chunk membership is the smallest ready cells;
// the cut is placed immediately before the largest adjacent index gap in the
// inclusive [minWidth,maxWidth] range.  Successors are released only after
// the complete selected chunk has been appended.
IndexKahnOrdering makeIndexKahnOrderingAdaptiveGap
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    Foam::label minWidth,
    Foam::label targetWidth,
    Foam::label maxWidth
);

// Experimental one-shot W5: starts as W4_B and can expand once to 8192
// after observing sustained upper-edge selections from the first strict
// full-range ready chunk. Production W4 is intentionally unchanged.
IndexKahnOrdering makeIndexKahnOrderingOneShotAdaptiveGap
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    OneShotGapExpansionDiagnostics* diagnostics = nullptr
);

// IH1W5: incremental IH1W ready-set semantics with target width derived from
// the current ready frontier.  The selected prefix remains ascending and
// successors are released only after the complete chunk.
IndexKahnOrdering makeIndexKahnOrderingReadyFractionAdaptiveGap
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    Foam::label readyDivisor,
    std::vector<AdaptiveReadyChunkDiagnostic>* diagnostics = nullptr
);

// Index-Kahn ordering using complete natural dependency levels.  Unlike the
// fixed-width builder, this never splits the current ready set.
IndexKahnOrdering makeIndexKahnOrderingUnbounded
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr
);

// Index-Kahn ordering using complete natural dependency frontiers for the
// permutation, with each frozen frontier sliced into bounded execution levels.
IndexKahnOrdering makeIndexKahnOrderingSliced
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    Foam::label targetWidth
);

// Incremental Index-Kahn ordering that continues the next ready-set selection
// after the final cell selected by the preceding bounded chunk.
IndexKahnOrdering makeIndexKahnOrderingContinuing
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    Foam::label targetWidth
);

// Incremental Index-Kahn ordering with continuation confined to the cells
// that belonged to a natural frontier when that frontier began.  Successors
// are released after every bounded chunk, but enter only the next frontier.
IndexKahnOrdering makeIndexKahnOrderingFrontierContinuing
(
    Foam::label nCells,
    const Foam::labelField& ownerStarts,
    const Foam::labelField& upperAddr,
    Foam::label targetWidth
);

struct HybridWavefrontSchedule
{
    const WavefrontSchedule* packed = nullptr;
    const Foam::scalarField* lowerCoeffs = nullptr;
    std::vector<Foam::label> incomingStarts;
    std::vector<Foam::label> incomingFaces;
    std::vector<Foam::label> outgoingFaceStarts;
    std::vector<Foam::label> outgoingFaceEnds;
    Foam::label nInternalFaces = 0;
};

struct RowDegreeSchedule
{
    const WavefrontSchedule* packed = nullptr;
    std::vector<std::uint8_t> degrees;
};

struct BlockedRowDegreeSchedule
{
    const WavefrontSchedule* packed = nullptr;
    std::vector<std::uint8_t> degrees;
    std::vector<Foam::label> levelBlockStarts;
    std::vector<Foam::label> blockRowStarts;
    std::vector<Foam::label> blockRowEnds;
    std::vector<Foam::label> blockPStarts;
};

struct AdaptiveBlockedRowDegreeSchedule
{
    const BlockedRowDegreeSchedule* blocked = nullptr;
    Foam::label minWidth2Threads = 0;
    Foam::label minWidthFullTeam = 0;
    int configuredThreads = 1;
    std::vector<std::uint8_t> activeThreads;
};

// Topology-only packed rows. Coefficients and diagonal remain in the live
// lduMatrix, so this representation needs no per-matrix coefficient copy.
struct DirectCoefficientSchedule
{
    std::vector<Foam::label> levelStarts;
    std::vector<Foam::label> waveCells;
    std::vector<Foam::label> cols;
    std::vector<Foam::label> faceIds;
    std::vector<std::uint8_t> degrees;
    std::vector<std::uint8_t> incomingDegrees;
    std::vector<Foam::label> levelBlockStarts;
    std::vector<Foam::label> blockRowStarts;
    std::vector<Foam::label> blockRowEnds;
    std::vector<Foam::label> blockPStarts;
};

struct WholeRowInt16Schedule
{
    std::vector<Foam::label> levelStarts, waveCells, rowStarts;
    std::vector<Foam::label> compactStarts, fallbackStarts, fallbackCols;
    std::vector<std::int16_t> offsets;
    std::vector<unsigned char> compactRows;
    std::vector<Foam::scalar> coeffs, diag;
};

struct DeltaEscapeInt16Schedule
{
    std::vector<Foam::label> levelStarts, waveCells, rowStarts;
    std::vector<Foam::label> firstCols, deltaStarts, escapeStarts, escapeCols;
    std::vector<std::int16_t> deltas;
    std::vector<Foam::scalar> coeffs, diag;
};

struct PackedUint24Schedule
{
    std::vector<Foam::label> levelStarts, waveCells, rowStarts;
    std::vector<std::uint8_t> cols;
    std::vector<Foam::scalar> coeffs, diag;
};

void serialLexicographicPackedSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const LexicographicPackedSchedule& schedule,
    Foam::label nSweeps
);

void serialGatherSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

// OpenFOAM-style bPrime scatter over an existing natural-psi IH1 packing.
// workspace is row-indexed and must be zero-initialized before its first use;
// every row slot is cleared as it is consumed, so it is ready for reuse after
// each complete sweep without a full-array reset.
void serialBPrimeSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    const Foam::lduMatrix& matrix,
    std::vector<Foam::scalar>& workspace,
    Foam::label nSweeps
);

void serialSymmetricGatherSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

void serialRowDegreeSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const RowDegreeSchedule& schedule,
    Foam::label nSweeps
);

void serialDirectCoefficientSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const Foam::lduMatrix& matrix,
    const DirectCoefficientSchedule& schedule,
    Foam::label nSweeps
);

void persistentOpenMpDirectCoefficientSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const Foam::lduMatrix& matrix,
    const DirectCoefficientSchedule& schedule,
    Foam::label nSweeps,
    int& detectedThreads
);

void serialRowDegreeUnrolled8Smooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const RowDegreeSchedule& schedule,
    Foam::label nSweeps
);

void serialRowDegreeAvx512DivideSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const RowDegreeSchedule& schedule,
    Foam::label nSweeps
);

void persistentOpenMpBlockedRowDegreeSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const BlockedRowDegreeSchedule& schedule,
    Foam::label nSweeps,
    int& detectedThreads
);

void persistentOpenMpAdaptiveBlockedRowDegreeSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const AdaptiveBlockedRowDegreeSchedule& schedule,
    Foam::label nSweeps,
    int& detectedThreads
);

void persistentOpenMpThresholdBlockedRowDegreeSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const AdaptiveBlockedRowDegreeSchedule& schedule,
    Foam::label nSweeps,
    int& detectedThreads
);

void serialHybridSmooth
(
    Foam::scalarField& psi,
    Foam::scalarField& edgeValues,
    const Foam::scalarField& source,
    const HybridWavefrontSchedule& schedule,
    Foam::label nSweeps
);

void persistentOpenMpHybridSmooth
(
    Foam::scalarField& psi,
    Foam::scalarField& edgeValues,
    const Foam::scalarField& source,
    const HybridWavefrontSchedule& schedule,
    Foam::label nSweeps,
    int& detectedThreads
);

void serialWholeRowInt16Smooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WholeRowInt16Schedule& schedule,
    Foam::label nSweeps
);

void serialDeltaEscapeInt16Smooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const DeltaEscapeInt16Schedule& schedule,
    Foam::label nSweeps
);

void serialPackedUint24Smooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const PackedUint24Schedule& schedule,
    Foam::label nSweeps
);

void serialGatherInterleavedRowsSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

void serialGatherDegree6Smooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

void serialGatherDegree6InterleavedRowsSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

void serialGatherPrefetchSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps,
    Foam::label rowDistance,
    Foam::label neighboursToPrefetch
);

void serialGatherFirstPsiPrefetchSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps,
    Foam::label rowDistance
);

void serialReorderedPsiSmooth
(
    Foam::scalarField& originalPsi,
    Foam::scalarField& reorderedPsi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

bool avx512GatherAvailable();

bool avx512FAvailable();

bool avx2GatherAvailable();

void serialGatherAvx2Smooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

void serialGatherAvx2AcrossRowsSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

void serialGatherAvx512Smooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

void serialGatherAvx512AcrossRowsSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps
);

void perLevelOpenMpSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps,
    int& detectedThreads
);

void persistentOpenMpSmooth
(
    Foam::scalarField& psi,
    const Foam::scalarField& source,
    const WavefrontSchedule& schedule,
    Foam::label nSweeps,
    int& detectedThreads
);

}

#endif
